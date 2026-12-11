//! Extended Image Backbones & Conditioning Fusers:
//! 1. `GligenFuserEngine`: Native GPU `PositionNet` (`FourierEmbedder` + 3-layer SiLU MLP) +
//!    per-block `GatedSelfAttentionDense` / `GatedCrossAttentionDense` (`fuser`) implementing
//!    `UnetAttentionHook::on_middle_patch` on `ConvUNetEngine` (`SD1.5` & `SDXL`).
//! 2. `PhotoMakerEncoder`: Dual CLIP-ViT-L `id_encoder` projection (`768 + 1280 = 2048`) +
//!    `FuseModule` residual MLPs scattering fused identity tokens into SDXL `[B, S, 2048]` context.
//! 3. `AuraFlowEngine`: `BlockStreamer`-backed `AuraFlow` MMDiT (`4` `double_layers` + `32` `single_layers`,
//!    `8` `register_tokens`, bilinear/center-cropped `positional_encoding`, post-attn pre-MLP LayerNorm).
//! 4. `SanaImageEngine`: `BlockStreamer`-backed `Sana` linear-attention DiT (`CustomLiteLA` `ReLU(Q)/ReLU(K)`
//!    FP32 `O(S * D_h^2)` kernel attention + `CrossAttention` + `GLUMBConv` depthwise-separable gated conv FFN +
//!    `[6, D]` `scale_shift_table` `adaLN-single`), sharing `LiteLA` & `GLUMBConv` primitives with `ACE-Step v1`.
//! 5. `StableCascadeEngine`: `StageC` (`16ch` text-to-prior) & `StageB` (`4ch` prior-to-latent) ConvNeXt-V2
//!    UNets (`PixelUnshuffle`/`PixelShuffle`, depthwise `3x3` + `GlobalResponseNorm`, `TimestepBlock` `['sca','crp']`,
//!    and hybrid self+cross `AttnBlock`).

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, pack_conv2d_nhwc_bf16, Conv2dNhwcSpec, IM2COL_TILE_CAP_BYTES,
};
use crate::flux::build_flux_timestep_embedding_bf16;
use crate::unet::{
    exec_dense_mat_bf16, exec_layernorm_bf16, pack_dense_mat, pack_layernorm_bf16, ConvUNetEngine,
    DenseMatSpec, LayerNormBf16Spec, UnetAttentionHook,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_cast_bf16_to_f32, dk_concat_last_dim_bf16, dk_conv1d_f32,
    dk_copy_2d_strided_bf16, dk_gated_residual_adaln_bf16, dk_geglu_bf16, dk_gelu_exact_bf16,
    dk_gelu_tanh_bf16, dk_layernorm_adaln_bf16, dk_patchify_3d_ex_to_bf16, dk_rms_modulate_bf16,
    dk_rms_norm_bf16, dk_scaled_add_bf16, dk_silu_bf16, dk_swiglu_bf16, dk_transpose_to_f32,
    dk_unpatchify_3d_from_bf16, flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc};
use dinkster_nn::orchestrator::{park_vmm_with_mirror, resume_vmm_from_mirror, ParkableStage};
use dinkster_nn::runtime_ext::flash_attn_bf16_pag_aware;
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, par_copy_bytes,
    BlobBuilder, BlobSink, BlockStreamer, LinearEncoding, LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

fn upload_vmm_blob(backend: &Arc<CudaBackend>, bytes: &[u8]) -> Result<VmmAllocation> {
    let vmm = VmmAllocation::alloc(backend, bytes.len().max(4096))?;
    if !bytes.is_empty() {
        let chunk_cap = bytes.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < bytes.len() {
            let take = (bytes.len() - off).min(chunk_cap);
            par_copy_bytes(&mut pinned.as_mut_slice()[..take], &bytes[off..off + take]);
            vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    Ok(vmm)
}

fn detect_archive_prefix(st: &SafetensorsFile, probes: &[&str]) -> String {
    const CANDIDATES: &[&str] = &[
        "",
        "model.diffusion_model.",
        "diffusion_model.",
        "transformer.",
        "model.",
    ];
    for pfx in CANDIDATES {
        for probe in probes {
            if st.contains(&format!("{pfx}{probe}")) {
                return (*pfx).to_string();
            }
        }
    }
    String::new()
}

// ============================================================================
// 1. `GligenFuserEngine` (`PositionNet` + `GatedSelfAttentionDense` / `GatedCrossAttentionDense`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct GligenBoxPrompt {
    /// `[x1, y1, x2, y2]` normalized in `[0.0, 1.0]`.
    pub box_xyxy_norm: [f32; 4],
    /// `[key_dim]` CLIP pooled/token vector (`768` for SD1.5, `2048` or `768` for SDXL).
    pub positive_embed_f32: Vec<f32>,
}

#[derive(Debug, Clone)]
struct GligenPositionNetHost {
    in_dim: usize,
    out_dim: usize,
    fourier_freqs: usize,
    null_pos_feat: Vec<f32>,
    null_xyxy_feat: Vec<f32>,
    l0_w: Vec<f32>,
    l0_b: Vec<f32>,
    l0_out: usize,
    l2_w: Vec<f32>,
    l2_b: Vec<f32>,
    l2_out: usize,
    l4_w: Vec<f32>,
    l4_b: Vec<f32>,
}

impl GligenPositionNetHost {
    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let null_pos_feat = st.read_f32_vec(&format!("{pfx}position_net.null_positive_feature"))?;
        let null_xyxy_feat =
            st.read_f32_vec(&format!("{pfx}position_net.null_position_feature"))?;
        let in_dim = null_pos_feat.len();
        let pos_dim = null_xyxy_feat.len();
        if pos_dim == 0 || pos_dim % 8 != 0 {
            bail!("Invalid GLIGEN null_position_feature dim {pos_dim}");
        }
        let fourier_freqs = pos_dim / 8;
        let m0 = st.meta(&format!("{pfx}position_net.linears.0.weight"))?;
        let l0_out = m0.shape[0];
        let l0_w = st.read_f32_vec(&format!("{pfx}position_net.linears.0.weight"))?;
        let l0_b = st.read_f32_vec(&format!("{pfx}position_net.linears.0.bias"))?;
        let m2 = st.meta(&format!("{pfx}position_net.linears.2.weight"))?;
        let l2_out = m2.shape[0];
        let l2_w = st.read_f32_vec(&format!("{pfx}position_net.linears.2.weight"))?;
        let l2_b = st.read_f32_vec(&format!("{pfx}position_net.linears.2.bias"))?;
        let m4 = st.meta(&format!("{pfx}position_net.linears.4.weight"))?;
        let out_dim = m4.shape[0];
        let l4_w = st.read_f32_vec(&format!("{pfx}position_net.linears.4.weight"))?;
        let l4_b = st.read_f32_vec(&format!("{pfx}position_net.linears.4.bias"))?;
        Ok(Self {
            in_dim,
            out_dim,
            fourier_freqs,
            null_pos_feat,
            null_xyxy_feat,
            l0_w,
            l0_b,
            l0_out,
            l2_w,
            l2_b,
            l2_out,
            l4_w,
            l4_b,
        })
    }

    fn encode_objs_bf16(
        &self,
        batch: usize,
        max_objs: usize,
        boxes: &[GligenBoxPrompt],
    ) -> Vec<bf16> {
        let pos_dim = self.fourier_freqs * 8;
        let cat_dim = self.in_dim + pos_dim;
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let dense =
            |x: &[f32], w: &[f32], b: &[f32], in_d: usize, out_d: usize, act: bool| -> Vec<f32> {
                let mut y = vec![0.0f32; out_d];
                for o in 0..out_d {
                    let mut acc = b[o];
                    let row = &w[o * in_d..(o + 1) * in_d];
                    for i in 0..in_d {
                        acc += row[i] * x[i];
                    }
                    y[o] = if act { silu(acc) } else { acc };
                }
                y
            };

        // `FourierEmbedder(num_freqs=8, temperature=100)` iterates `freq = 100^(f / num_freqs)`,
        // appending `[sin(freq * box[0..4]), cos(freq * box[0..4])]` (`8 * num_freqs = 64` floats).
        let mut single_objs = Vec::with_capacity(max_objs * self.out_dim);
        for oi in 0..max_objs {
            let mut cat = vec![0.0f32; cat_dim];
            if let Some(item) = boxes.get(oi) {
                for i in 0..self.in_dim {
                    cat[i] = item.positive_embed_f32.get(i).copied().unwrap_or(0.0);
                }
                let mut p_off = self.in_dim;
                for fi in 0..self.fourier_freqs {
                    let freq = 100.0f32.powf(fi as f32 / self.fourier_freqs as f32);
                    for &coord in &item.box_xyxy_norm {
                        cat[p_off] = (freq * coord).sin();
                        p_off += 1;
                    }
                    for &coord in &item.box_xyxy_norm {
                        cat[p_off] = (freq * coord).cos();
                        p_off += 1;
                    }
                }
            } else {
                cat[..self.in_dim].copy_from_slice(&self.null_pos_feat);
                cat[self.in_dim..].copy_from_slice(&self.null_xyxy_feat);
            }
            let h0 = dense(&cat, &self.l0_w, &self.l0_b, cat_dim, self.l0_out, true);
            let h2 = dense(&h0, &self.l2_w, &self.l2_b, self.l0_out, self.l2_out, true);
            let h4 = dense(
                &h2,
                &self.l4_w,
                &self.l4_b,
                self.l2_out,
                self.out_dim,
                false,
            );
            for v in h4 {
                single_objs.push(bf16::from_f32(v));
            }
        }

        let mut out = Vec::with_capacity(batch.max(1) * single_objs.len());
        for _ in 0..batch.max(1) {
            out.extend_from_slice(&single_objs);
        }
        out
    }
}

#[derive(Debug, Clone)]
struct GligenFuserModuleSpec {
    query_dim: usize,
    heads: usize,
    head_dim: usize,
    ff_inter: usize,
    linear_obj: Option<DenseMatSpec>, // Some for `GatedSelfAttentionDense`, None for `GatedCrossAttentionDense`
    norm1: LayerNormBf16Spec,
    to_q: DenseMatSpec,
    to_k: DenseMatSpec,
    to_v: DenseMatSpec,
    to_out: DenseMatSpec,
    norm2: LayerNormBf16Spec,
    ff_proj: DenseMatSpec,
    ff_out: DenseMatSpec,
    tanh_alpha_attn: f32,
    tanh_alpha_dense: f32,
}

pub struct GligenFuserEngine {
    backend: Arc<CudaBackend>,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
    pos_net: GligenPositionNetHost,
    fusers: Vec<GligenFuserModuleSpec>,
    key_to_fuser: HashMap<String, usize>,
    slot_to_fuser: Vec<Option<usize>>,
    objs_vmm: Option<VmmAllocation>,
    objs_batch: usize,
    n_objs: usize,
    scale: f32,
    positive_only: bool,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

unsafe impl Send for GligenFuserEngine {}

impl GligenFuserEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open GLIGEN archive {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_archive_prefix(st, &["position_net.null_positive_feature"]);
        if !st.contains(&format!("{pfx}position_net.null_positive_feature")) {
            bail!(
                "GligenFuserEngine: missing `position_net.null_positive_feature` in {}",
                st.path().display()
            );
        }
        let pos_net = GligenPositionNetHost::load(st, &pfx)?;

        let mut fuser_pfxs: Vec<String> = st
            .tensor_names()
            .filter_map(|k| {
                let rel = k.strip_prefix(&pfx).unwrap_or(k);
                rel.strip_suffix(".fuser.alpha_attn").map(str::to_string)
            })
            .collect();
        fuser_pfxs.sort();
        fuser_pfxs.dedup();
        if fuser_pfxs.is_empty() {
            bail!(
                "GligenFuserEngine: no `*.fuser.alpha_attn` blocks found in {}",
                st.path().display()
            );
        }

        let mut builder = BlobBuilder::with_capacity(128 << 20);
        let mut fusers = Vec::with_capacity(fuser_pfxs.len());
        let mut key_to_fuser = HashMap::with_capacity(fuser_pfxs.len());

        for blk_rel in fuser_pfxs {
            let fp = format!("{pfx}{blk_rel}.fuser");
            let linear_obj = if st.contains(&format!("{fp}.linear.weight")) {
                Some(pack_dense_mat(st, &format!("{fp}.linear"), &mut builder)?)
            } else {
                None
            };
            let to_q = pack_dense_mat(st, &format!("{fp}.attn.to_q"), &mut builder)?;
            let to_k = pack_dense_mat(st, &format!("{fp}.attn.to_k"), &mut builder)?;
            let to_v = pack_dense_mat(st, &format!("{fp}.attn.to_v"), &mut builder)?;
            let to_out = pack_dense_mat(st, &format!("{fp}.attn.to_out.0"), &mut builder)?;
            let query_dim = to_q.in_features;
            let (heads, head_dim) = if query_dim % 8 == 0
                && (query_dim / 8 == 40 || query_dim / 8 == 80 || query_dim / 8 == 160)
            {
                (8usize, query_dim / 8)
            } else if query_dim % 64 == 0 {
                (query_dim / 64, 64)
            } else {
                (8usize, query_dim / 8)
            };
            let norm1 = pack_layernorm_bf16(st, &format!("{fp}.norm1"), 1e-5, &mut builder)?;
            let norm2 = pack_layernorm_bf16(st, &format!("{fp}.norm2"), 1e-5, &mut builder)?;
            let ff_proj = pack_dense_mat(st, &format!("{fp}.ff.net.0.proj"), &mut builder)?;
            let ff_out = pack_dense_mat(st, &format!("{fp}.ff.net.2"), &mut builder)?;
            let alpha_attn = st.read_f32_vec(&format!("{fp}.alpha_attn"))?[0].tanh();
            let alpha_dense = st.read_f32_vec(&format!("{fp}.alpha_dense"))?[0].tanh();

            let lllite_key = format!("lllite_unet_{}", blk_rel.replace('.', "_"));
            let idx = fusers.len();
            key_to_fuser.insert(lllite_key, idx);
            fusers.push(GligenFuserModuleSpec {
                query_dim,
                heads,
                head_dim,
                ff_inter: ff_out.in_features,
                linear_obj,
                norm1,
                to_q,
                to_k,
                to_v,
                to_out,
                norm2,
                ff_proj,
                ff_out,
                tanh_alpha_attn: alpha_attn,
                tanh_alpha_dense: alpha_dense,
            });
        }

        let weights_vmm = upload_vmm_blob(backend, &builder.finish_vec())?;
        Ok(Self {
            backend: Arc::clone(backend),
            weights_vmm,
            weights_mirror: None,
            parked: false,
            pos_net,
            fusers,
            key_to_fuser,
            slot_to_fuser: Vec::new(),
            objs_vmm: None,
            objs_batch: 0,
            n_objs: 30,
            scale: 1.0,
            positive_only: false,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn bind_to_unet(&mut self, unet: &ConvUNetEngine) -> usize {
        let descs = unet.transformer_block_descriptors();
        let max_slot = descs.iter().map(|d| d.0 + 1).max().unwrap_or(0);
        let mut slots = vec![None; max_slot];
        let mut matched = 0usize;
        for (slot, _dim, _cdim, _ds, pfx) in descs {
            if let Some(&fi) = self.key_to_fuser.get(&pfx) {
                slots[slot] = Some(fi);
                matched += 1;
            }
        }
        self.slot_to_fuser = slots;
        matched
    }

    pub fn set_boxes(
        &mut self,
        batch: usize,
        boxes: &[GligenBoxPrompt],
        scale: f32,
        positive_only: bool,
    ) -> Result<()> {
        let max_objs = 30usize;
        let objs_bf16 = self.pos_net.encode_objs_bf16(batch.max(1), max_objs, boxes);
        let bytes = bytemuck::cast_slice::<bf16, u8>(&objs_bf16);
        let vmm = VmmAllocation::alloc(&self.backend, bytes.len().max(256))?;
        vmm.copy_from_host_async(0, bytes, self.backend.compute_stream())?;
        self.backend.sync_compute()?;
        self.objs_vmm = Some(vmm);
        self.objs_batch = batch.max(1);
        self.n_objs = max_objs;
        self.scale = scale;
        self.positive_only = positive_only;
        Ok(())
    }

    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale;
    }

    pub fn key_dim(&self) -> usize {
        self.pos_net.in_dim
    }

    pub fn num_fusers(&self) -> usize {
        self.fusers.len()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .objs_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }
}

impl ParkableStage for GligenFuserEngine {
    fn stage_name(&self) -> &str {
        "gligen_fuser"
    }
    fn is_parked(&self) -> bool {
        self.parked
    }
    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        freed += park_vmm_with_mirror(
            &self.backend,
            &mut self.weights_vmm,
            &mut self.weights_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.weights_mirror)?;
        self.parked = false;
        Ok(mapped)
    }
}

impl UnetAttentionHook for GligenFuserEngine {
    unsafe fn on_middle_patch(
        &mut self,
        backend: &CudaBackend,
        blk_slot: usize,
        seq_cur_bf16: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
        dim: usize,
        b_lanes: usize,
        _video_frames: usize,
    ) -> Result<()> {
        if self.scale.abs() < 1e-8 || self.objs_vmm.is_none() {
            return Ok(());
        }
        let Some(&Some(fuser_idx)) = self.slot_to_fuser.get(blk_slot) else {
            return Ok(());
        };
        let fuser = self.fusers[fuser_idx].clone();
        if fuser.query_dim != dim {
            return Ok(());
        }
        let n_eff = if self.positive_only && b_lanes == 2 && n >= 2 && n % 2 == 0 {
            n / 2
        } else {
            n
        };
        let n_vis = h * w;
        let n_obj = self.n_objs;
        let s_cat = n_vis + n_obj;
        let obj_dim = self.pos_net.out_dim;

        let align = |v: usize| (v + 255) & !255;
        let mut cur = 0usize;
        let off_objs_rep = cur;
        cur += align(n_eff * n_obj * obj_dim * 2);
        let off_objs_proj = cur;
        cur += align(n_eff * n_obj * dim.max(obj_dim) * 2);
        let off_cat = cur;
        cur += align(n_eff * s_cat * dim * 2);
        let off_norm = cur;
        cur += align(n_eff * s_cat * dim * 2);
        let off_q = cur;
        cur += align(n_eff * s_cat * dim * 2);
        let off_k = cur;
        cur += align(n_eff * s_cat * dim * 2);
        let off_v = cur;
        cur += align(n_eff * s_cat * dim * 2);
        let off_attn = cur;
        cur += align(n_eff * s_cat * dim * 2);
        let off_out = cur;
        cur += align(n_eff * n_vis * dim * 2);
        let off_ff_2x = cur;
        cur += align(n_eff * n_vis * 2 * fuser.ff_inter * 2);
        let off_ff_1x = cur;
        cur += align(n_eff * n_vis * fuser.ff_inter * 2);

        let s_base = self.ensure_scratch(cur)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let stream = backend.compute_stream();
        let objs_src = self.objs_vmm.as_ref().unwrap().as_ptr() as *const u8;

        // Broadcast `[objs_batch, n_obj, obj_dim]` across `n_eff` frames/lanes
        let objs_rep = s_base.add(off_objs_rep);
        let per_b_bytes = n_obj * obj_dim * 2;
        for ni in 0..n_eff {
            let src_bi = (ni % self.objs_batch).min(self.objs_batch - 1);
            dk_copy_2d_strided_bf16(
                objs_src.add(src_bi * per_b_bytes) as *const c_void,
                (n_obj * obj_dim) as i64,
                obj_dim as i64,
                objs_rep.add(ni * per_b_bytes) as *mut c_void,
                (n_obj * obj_dim) as i64,
                obj_dim as i64,
                1,
                n_obj as i32,
                obj_dim as i32,
                stream,
            );
        }

        let scale_attn = self.scale * fuser.tanh_alpha_attn;
        if scale_attn.abs() > 1e-8 {
            if let Some(ref lin) = fuser.linear_obj {
                let objs_proj = s_base.add(off_objs_proj) as *mut c_void;
                exec_dense_mat_bf16(
                    backend,
                    lin,
                    w_base,
                    objs_rep as *const c_void,
                    objs_proj,
                    std::ptr::null(),
                    0.0,
                    n_eff * n_obj,
                )?;
                let cat_buf = s_base.add(off_cat);
                dk_copy_2d_strided_bf16(
                    seq_cur_bf16,
                    (n_vis * dim) as i64,
                    dim as i64,
                    cat_buf as *mut c_void,
                    (s_cat * dim) as i64,
                    dim as i64,
                    n_eff as i32,
                    n_vis as i32,
                    dim as i32,
                    stream,
                );
                dk_copy_2d_strided_bf16(
                    objs_proj,
                    (n_obj * dim) as i64,
                    dim as i64,
                    cat_buf.add(n_vis * dim * 2) as *mut c_void,
                    (s_cat * dim) as i64,
                    dim as i64,
                    n_eff as i32,
                    n_obj as i32,
                    dim as i32,
                    stream,
                );
                let norm_buf = s_base.add(off_norm) as *mut c_void;
                exec_layernorm_bf16(
                    backend,
                    &fuser.norm1,
                    w_base,
                    cat_buf as *const c_void,
                    norm_buf,
                    n_eff * s_cat,
                );
                let q_buf = s_base.add(off_q) as *mut c_void;
                let k_buf = s_base.add(off_k) as *mut c_void;
                let v_buf = s_base.add(off_v) as *mut c_void;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_q,
                    w_base,
                    norm_buf,
                    q_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * s_cat,
                )?;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_k,
                    w_base,
                    norm_buf,
                    k_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * s_cat,
                )?;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_v,
                    w_base,
                    norm_buf,
                    v_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * s_cat,
                )?;
                let attn_buf = s_base.add(off_attn) as *mut c_void;
                flash_attn_bf16_checked(
                    q_buf,
                    s_cat * dim,
                    dim,
                    k_buf,
                    s_cat * dim,
                    dim,
                    v_buf,
                    s_cat * dim,
                    dim,
                    attn_buf,
                    n_eff,
                    s_cat,
                    s_cat,
                    fuser.heads,
                    fuser.heads,
                    fuser.head_dim,
                    false,
                    stream,
                )?;
                let vis_slice = s_base.add(off_norm) as *mut c_void;
                dk_copy_2d_strided_bf16(
                    attn_buf,
                    (s_cat * dim) as i64,
                    dim as i64,
                    vis_slice,
                    (n_vis * dim) as i64,
                    dim as i64,
                    n_eff as i32,
                    n_vis as i32,
                    dim as i32,
                    stream,
                );
                let out_buf = s_base.add(off_out) as *mut c_void;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_out,
                    w_base,
                    vis_slice,
                    out_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * n_vis,
                )?;
                dk_scaled_add_bf16(
                    seq_cur_bf16,
                    out_buf,
                    scale_attn,
                    (n_eff * n_vis * dim) as i64,
                    stream,
                );
            } else {
                let norm_buf = s_base.add(off_norm) as *mut c_void;
                exec_layernorm_bf16(
                    backend,
                    &fuser.norm1,
                    w_base,
                    seq_cur_bf16,
                    norm_buf,
                    n_eff * n_vis,
                );
                let q_buf = s_base.add(off_q) as *mut c_void;
                let k_buf = s_base.add(off_k) as *mut c_void;
                let v_buf = s_base.add(off_v) as *mut c_void;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_q,
                    w_base,
                    norm_buf,
                    q_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * n_vis,
                )?;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_k,
                    w_base,
                    objs_rep as *const c_void,
                    k_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * n_obj,
                )?;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_v,
                    w_base,
                    objs_rep as *const c_void,
                    v_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * n_obj,
                )?;
                let attn_buf = s_base.add(off_attn) as *mut c_void;
                flash_attn_bf16_checked(
                    q_buf,
                    n_vis * dim,
                    dim,
                    k_buf,
                    n_obj * dim,
                    dim,
                    v_buf,
                    n_obj * dim,
                    dim,
                    attn_buf,
                    n_eff,
                    n_vis,
                    n_obj,
                    fuser.heads,
                    fuser.heads,
                    fuser.head_dim,
                    false,
                    stream,
                )?;
                let out_buf = s_base.add(off_out) as *mut c_void;
                exec_dense_mat_bf16(
                    backend,
                    &fuser.to_out,
                    w_base,
                    attn_buf,
                    out_buf,
                    std::ptr::null(),
                    0.0,
                    n_eff * n_vis,
                )?;
                dk_scaled_add_bf16(
                    seq_cur_bf16,
                    out_buf,
                    scale_attn,
                    (n_eff * n_vis * dim) as i64,
                    stream,
                );
            }
        }

        let scale_dense = self.scale * fuser.tanh_alpha_dense;
        if scale_dense.abs() > 1e-8 {
            let norm_buf = s_base.add(off_norm) as *mut c_void;
            let ff_2x = s_base.add(off_ff_2x) as *mut c_void;
            let ff_1x = s_base.add(off_ff_1x) as *mut c_void;
            let out_buf = s_base.add(off_out) as *mut c_void;
            exec_layernorm_bf16(
                backend,
                &fuser.norm2,
                w_base,
                seq_cur_bf16,
                norm_buf,
                n_eff * n_vis,
            );
            exec_dense_mat_bf16(
                backend,
                &fuser.ff_proj,
                w_base,
                norm_buf,
                ff_2x,
                std::ptr::null(),
                0.0,
                n_eff * n_vis,
            )?;
            dk_geglu_bf16(
                ff_2x,
                ff_1x,
                (n_eff * n_vis) as i64,
                fuser.ff_inter as i32,
                stream,
            );
            exec_dense_mat_bf16(
                backend,
                &fuser.ff_out,
                w_base,
                ff_1x,
                out_buf,
                std::ptr::null(),
                0.0,
                n_eff * n_vis,
            )?;
            dk_scaled_add_bf16(
                seq_cur_bf16,
                out_buf,
                scale_dense,
                (n_eff * n_vis * dim) as i64,
                stream,
            );
        }
        Ok(())
    }
}

// ============================================================================
// 2. `PhotoMakerEncoder` (`FuseModule` + Dual CLIP-ViT-L `id_encoder` Projections)
// ============================================================================

#[derive(Debug, Clone)]
struct HostLayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
    eps: f32,
}

impl HostLayerNorm {
    fn load(st: &SafetensorsFile, prefix: &str, eps: f32) -> Result<Self> {
        Ok(Self {
            w: st.read_f32_vec(&format!("{prefix}.weight"))?,
            b: st.read_f32_vec(&format!("{prefix}.bias"))?,
            eps,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let d = self.w.len();
        let mean = x.iter().copied().sum::<f32>() / d.max(1) as f32;
        let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d.max(1) as f32;
        let inv = 1.0 / (var + self.eps).sqrt();
        let mut out = vec![0.0f32; d];
        for i in 0..d {
            out[i] = (x[i] - mean) * inv * self.w[i] + self.b[i];
        }
        out
    }
}

#[derive(Debug, Clone)]
struct HostLinear {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    in_d: usize,
    out_d: usize,
}

impl HostLinear {
    fn load(st: &SafetensorsFile, prefix: &str) -> Result<Self> {
        let wk = format!("{prefix}.weight");
        let m = st.meta(&wk)?;
        let out_d = m.shape[0];
        let in_d = m.shape[1];
        let w = st.read_f32_vec(&wk)?;
        let bk = format!("{prefix}.bias");
        let b = if st.contains(&bk) {
            Some(st.read_f32_vec(&bk)?)
        } else {
            None
        };
        Ok(Self { w, b, in_d, out_d })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; self.out_d];
        for o in 0..self.out_d {
            let mut acc = self.b.as_ref().map(|b| b[o]).unwrap_or(0.0);
            let row = &self.w[o * self.in_d..(o + 1) * self.in_d];
            for i in 0..self.in_d {
                acc += row[i] * x[i];
            }
            y[o] = acc;
        }
        y
    }
}

pub struct PhotoMakerEncoder {
    embed_dim: usize,                  // 2048
    visual_proj_1: Option<HostLinear>, // [768, 1024]
    visual_proj_2: Option<HostLinear>, // [1280, 1024]
    mlp1_ln: HostLayerNorm,
    mlp1_fc1: HostLinear,
    mlp1_fc2: HostLinear,
    mlp2_ln: HostLayerNorm,
    mlp2_fc1: HostLinear,
    mlp2_fc2: HostLinear,
    out_ln: HostLayerNorm,
}

impl PhotoMakerEncoder {
    pub fn load(ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        Self::from_archive(&st)
    }

    pub fn from_archive(st: &SafetensorsFile) -> Result<Self> {
        let pfx = if st.contains("id_encoder.fuse_module.layer_norm.weight") {
            "id_encoder."
        } else if st.contains("fuse_module.layer_norm.weight") {
            ""
        } else {
            bail!(
                "PhotoMakerEncoder: missing `fuse_module.layer_norm.weight` in {}",
                st.path().display()
            );
        };

        let visual_proj_1 = if st.contains(&format!("{pfx}visual_projection.weight")) {
            Some(HostLinear::load(st, &format!("{pfx}visual_projection"))?)
        } else {
            None
        };
        let visual_proj_2 = if st.contains(&format!("{pfx}visual_projection_2.weight")) {
            Some(HostLinear::load(st, &format!("{pfx}visual_projection_2"))?)
        } else {
            None
        };
        let fm = format!("{pfx}fuse_module");
        let out_ln = HostLayerNorm::load(st, &format!("{fm}.layer_norm"), 1e-5)?;
        let embed_dim = out_ln.w.len();
        let mlp1_ln = HostLayerNorm::load(st, &format!("{fm}.mlp1.layernorm"), 1e-5)?;
        let mlp1_fc1 = HostLinear::load(st, &format!("{fm}.mlp1.fc1"))?;
        let mlp1_fc2 = HostLinear::load(st, &format!("{fm}.mlp1.fc2"))?;
        let mlp2_ln = HostLayerNorm::load(st, &format!("{fm}.mlp2.layernorm"), 1e-5)?;
        let mlp2_fc1 = HostLinear::load(st, &format!("{fm}.mlp2.fc1"))?;
        let mlp2_fc2 = HostLinear::load(st, &format!("{fm}.mlp2.fc2"))?;

        Ok(Self {
            embed_dim,
            visual_proj_1,
            visual_proj_2,
            mlp1_ln,
            mlp1_fc1,
            mlp1_fc2,
            mlp2_ln,
            mlp2_fc1,
            mlp2_fc2,
            out_ln,
        })
    }

    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    pub fn project_id_states(
        &self,
        raw_id_embeds: &[f32],
        num_id_images: usize,
    ) -> Result<Vec<f32>> {
        if num_id_images == 0 {
            return Ok(Vec::new());
        }
        let in_d = raw_id_embeds.len() / num_id_images;
        if in_d == self.embed_dim {
            return Ok(raw_id_embeds.to_vec());
        }
        let (Some(ref p1), Some(ref p2)) = (&self.visual_proj_1, &self.visual_proj_2) else {
            bail!(
                "PhotoMakerEncoder: raw ID dim {in_d} != {} and visual_projection weights are absent",
                self.embed_dim
            );
        };
        if in_d != p1.in_d {
            bail!(
                "PhotoMakerEncoder: expected ViT-L dim {}, got {in_d}",
                p1.in_d
            );
        }
        let mut out = Vec::with_capacity(num_id_images * self.embed_dim);
        for i in 0..num_id_images {
            let slice = &raw_id_embeds[i * in_d..(i + 1) * in_d];
            out.extend_from_slice(&p1.apply(slice));
            out.extend_from_slice(&p2.apply(slice));
        }
        Ok(out)
    }

    pub fn fuse_sdxl_context(
        &self,
        prompt_embeds: &[f32],
        b: usize,
        s_txt: usize,
        raw_id_embeds: &[f32],
        num_id_images: usize,
        trigger_token_indices: &[usize],
    ) -> Result<Vec<f32>> {
        let d = self.embed_dim;
        if prompt_embeds.len() != b * s_txt * d {
            bail!(
                "PhotoMakerEncoder::fuse_sdxl_context: prompt len {} != B({b})*S({s_txt})*D({d})",
                prompt_embeds.len()
            );
        }
        if num_id_images == 0 || trigger_token_indices.is_empty() {
            return Ok(prompt_embeds.to_vec());
        }
        let id_2048 = self.project_id_states(raw_id_embeds, num_id_images)?;
        let gelu = |v: f32| -> f32 {
            let k = 0.7978845608028654f32;
            0.5 * v * (1.0 + (k * (v + 0.044715 * v * v * v)).tanh())
        };

        let mut out = prompt_embeds.to_vec();
        for bi in 0..b {
            for (k_pos, &tok_idx) in trigger_token_indices.iter().enumerate() {
                if tok_idx >= s_txt {
                    continue;
                }
                let id_idx = k_pos.min(num_id_images - 1);
                let p_off = (bi * s_txt + tok_idx) * d;
                let p_tok = &prompt_embeds[p_off..p_off + d];
                let i_tok = &id_2048[id_idx * d..(id_idx + 1) * d];

                let mut cat = Vec::with_capacity(2 * d);
                cat.extend_from_slice(p_tok);
                cat.extend_from_slice(i_tok);

                let n1 = self.mlp1_ln.apply(&cat);
                let mut h1 = self.mlp1_fc1.apply(&n1);
                for v in &mut h1 {
                    *v = gelu(*v);
                }
                let mut x = self.mlp1_fc2.apply(&h1);
                for i in 0..d {
                    x[i] += p_tok[i];
                }

                let n2 = self.mlp2_ln.apply(&x);
                let mut h2 = self.mlp2_fc1.apply(&n2);
                for v in &mut h2 {
                    *v = gelu(*v);
                }
                let r2 = self.mlp2_fc2.apply(&h2);
                for i in 0..d {
                    x[i] += r2[i];
                }
                let fused = self.out_ln.apply(&x);
                out[p_off..p_off + d].copy_from_slice(&fused);
            }
        }
        Ok(out)
    }
}

// ============================================================================
// 3. `AuraFlowEngine` (`AuraFlow` 0.1 / 0.2 / 0.3 MMDiT)
// ============================================================================

#[derive(Debug, Clone)]
struct AuraSwiGluSpec {
    inter_dim: usize,
    fc12: LinearSpec, // `[2 * inter_dim, D]` (`[c_fc1; c_fc2]` for `dk_swiglu_bf16`)
    proj: LinearSpec,
    hook_fc12: usize,
    hook_proj: usize,
}

#[derive(Debug, Clone)]
enum AuraBlockKind {
    Double {
        is_last: bool,
        mod_c: LinearSpec, // `[6*D, D]` or `[2*D, D]`
        mod_x: LinearSpec, // `[6*D, D]`
        w1_qkv: LinearSpec,
        w1_o: LinearSpec,
        q_norm1_off: Option<usize>,
        k_norm1_off: Option<usize>,
        w2_qkv: LinearSpec,
        w2_o: LinearSpec,
        q_norm2_off: Option<usize>,
        k_norm2_off: Option<usize>,
        mlp_c: Option<AuraSwiGluSpec>,
        mlp_x: AuraSwiGluSpec,
        hook_mod_c: usize,
        hook_mod_x: usize,
        hook_w1_qkv: usize,
        hook_w1_o: usize,
        hook_w2_qkv: usize,
        hook_w2_o: usize,
    },
    Single {
        mod_cx: LinearSpec, // `[6*D, D]`
        w1_qkv: LinearSpec,
        w1_o: LinearSpec,
        q_norm1_off: Option<usize>,
        k_norm1_off: Option<usize>,
        mlp: AuraSwiGluSpec,
        hook_mod_cx: usize,
        hook_w1_qkv: usize,
        hook_w1_o: usize,
    },
}

pub struct AuraFlowEngine {
    backend: Arc<CudaBackend>,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    cond_seq_dim: usize,
    n_double: usize,
    n_single: usize,
    num_register_tokens: usize,
    has_quant: bool,
    max_inter_dim: usize,

    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
    t_fc0: LinearSpec,
    t_fc2: LinearSpec,
    cond_seq_linear: LinearSpec,
    init_x_linear: LinearSpec,
    register_tokens_off: usize,
    mod_f: LinearSpec,
    final_linear: LinearSpec,

    pos_embed_host_f32: Vec<f32>,
    pos_grid_side: usize,
    pos_crop_vmm: Option<VmmAllocation>,
    pos_crop_key: (usize, usize),
    pos_crop_cap: usize,

    blocks: Vec<AuraBlockKind>,
    streamer: BlockStreamer,
    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,
    warmed_sigs: HashSet<u64>,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl AuraFlowEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_archive_prefix(st, &["init_x_linear.weight", "register_tokens"]);
        let init_m = st.meta(&format!("{pfx}init_x_linear.weight"))?;
        let hidden_size = init_m.shape[0];
        let patch_in = init_m.shape[1];
        let patch_size = 2usize;
        let in_channels = patch_in / (patch_size * patch_size);
        let final_m = st.meta(&format!("{pfx}final_linear.weight"))?;
        let out_channels = final_m.shape[0] / (patch_size * patch_size);
        let cond_m = st.meta(&format!("{pfx}cond_seq_linear.weight"))?;
        let cond_seq_dim = cond_m.shape[1];
        let reg_m = st.meta(&format!("{pfx}register_tokens"))?;
        let num_register_tokens = reg_m.shape[1];
        let head_dim = 256usize;
        let num_heads = hidden_size / head_dim;

        let pos_m = st.meta(&format!("{pfx}positional_encoding"))?;
        let num_pe = pos_m.shape[1];
        let pos_grid_side = (num_pe as f64).sqrt().round() as usize;
        if pos_grid_side * pos_grid_side != num_pe {
            bail!("AuraFlow positional_encoding tokens {num_pe} is not a square grid");
        }
        let pos_embed_host_f32 = st.read_f32_vec(&format!("{pfx}positional_encoding"))?;

        let mut n_double = 0usize;
        while st.contains(&format!("{pfx}double_layers.{n_double}.attn.w2q.weight")) {
            n_double += 1;
        }
        let mut n_single = 0usize;
        while st.contains(&format!("{pfx}single_layers.{n_single}.attn.w1q.weight")) {
            n_single += 1;
        }
        if n_double + n_single == 0 {
            bail!(
                "AuraFlowEngine: 0 double/single layers found in {}",
                st.path().display()
            );
        }

        let mut stem = BlobBuilder::with_capacity(64 << 20);
        let mut hook_targets = Vec::new();
        let mut has_quant = false;
        let mut max_inter_dim = hidden_size * 3;

        let t_fc0 = pack_linear(
            st,
            &format!("{pfx}t_embedder.mlp.0"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let t_fc2 = pack_linear(
            st,
            &format!("{pfx}t_embedder.mlp.2"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let cond_seq_linear = pack_linear(
            st,
            &format!("{pfx}cond_seq_linear"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let init_x_linear = pack_linear(
            st,
            &format!("{pfx}init_x_linear"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        let reg_bytes = st.read_bf16_bytes(&format!("{pfx}register_tokens"))?;
        let register_tokens_off = stem.push_aligned(&reg_bytes);
        let mod_f = pack_linear(st, &format!("{pfx}modF.1"), DType::BF16, None, &mut stem)?;
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_linear"),
            DType::BF16,
            None,
            &mut stem,
        )?;
        has_quant |= t_fc0.needs_quant_scratch()
            || t_fc2.needs_quant_scratch()
            || cond_seq_linear.needs_quant_scratch()
            || init_x_linear.needs_quant_scratch()
            || mod_f.needs_quant_scratch()
            || final_linear.needs_quant_scratch();

        let stem_vmm = upload_vmm_blob(backend, &stem.finish_vec())?;

        let pack_opt_ln = |key: &str, sink: &mut BlobBuilder| -> Result<Option<usize>> {
            let wk = format!("{key}.weight");
            if st.contains(&wk) {
                Ok(Some(sink.push_aligned(&st.read_bf16_bytes(&wk)?)))
            } else {
                Ok(None)
            }
        };

        let pack_swiglu = |mp: &str,
                           alias: &str,
                           sink: &mut BlobBuilder,
                           ht: &mut Vec<LayerTargetDesc>,
                           hq: &mut bool,
                           max_inter: &mut usize|
         -> Result<AuraSwiGluSpec> {
            let fc12 = pack_combined_linears(
                st,
                &[&format!("{mp}.c_fc1"), &format!("{mp}.c_fc2")],
                DType::BF16,
                sink,
            )?;
            let inter_dim = fc12.out_features / 2;
            *max_inter = (*max_inter).max(inter_dim);
            let proj = pack_linear(st, &format!("{mp}.c_proj"), DType::BF16, None, sink)?;
            *hq |= fc12.needs_quant_scratch() || proj.needs_quant_scratch();
            let hook_fc12 = ht.len();
            ht.push(LayerTargetDesc::fused_siblings(
                format!("{alias}.fc12"),
                vec![
                    (format!("{alias}.c_fc1"), inter_dim),
                    (format!("{alias}.c_fc2"), inter_dim),
                ],
                hidden_size,
            ));
            let hook_proj = ht.len();
            ht.push(LayerTargetDesc::single(
                format!("{alias}.c_proj"),
                format!("{alias}.c_proj"),
                inter_dim,
                hidden_size,
                false,
            ));
            Ok(AuraSwiGluSpec {
                inter_dim,
                fc12,
                proj,
                hook_fc12,
                hook_proj,
            })
        };

        let mut host_blobs = Vec::with_capacity(n_double + n_single);
        let mut blocks = Vec::with_capacity(n_double + n_single);

        for i in 0..n_double {
            let bp = format!("{pfx}double_layers.{i}");
            let al = format!("double_layers.{i}");
            let mut est = 65536usize;
            for sub in [
                "modC.1",
                "modX.1",
                "attn.w1q",
                "attn.w1k",
                "attn.w1v",
                "attn.w1o",
                "attn.w2q",
                "attn.w2k",
                "attn.w2v",
                "attn.w2o",
                "mlpC.c_fc1",
                "mlpC.c_fc2",
                "mlpC.c_proj",
                "mlpX.c_fc1",
                "mlpX.c_fc2",
                "mlpX.c_proj",
            ] {
                let fp = format!("{bp}.{sub}");
                if st.contains(&format!("{fp}.weight")) {
                    est += estimate_packed_linear_bytes(st, &fp, DType::BF16)? + 512;
                }
            }
            let mut sink = BlobBuilder::with_capacity(est);
            let mod_c = pack_linear(st, &format!("{bp}.modC.1"), DType::BF16, None, &mut sink)?;
            let is_last = mod_c.out_features == 2 * hidden_size;
            let mod_x = pack_linear(st, &format!("{bp}.modX.1"), DType::BF16, None, &mut sink)?;
            let w1_qkv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn.w1q"),
                    &format!("{bp}.attn.w1k"),
                    &format!("{bp}.attn.w1v"),
                ],
                DType::BF16,
                &mut sink,
            )?;
            let w1_o = pack_linear(st, &format!("{bp}.attn.w1o"), DType::BF16, None, &mut sink)?;
            let q_norm1_off = pack_opt_ln(&format!("{bp}.attn.q_norm1"), &mut sink)?;
            let k_norm1_off = pack_opt_ln(&format!("{bp}.attn.k_norm1"), &mut sink)?;

            let w2_qkv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn.w2q"),
                    &format!("{bp}.attn.w2k"),
                    &format!("{bp}.attn.w2v"),
                ],
                DType::BF16,
                &mut sink,
            )?;
            let w2_o = pack_linear(st, &format!("{bp}.attn.w2o"), DType::BF16, None, &mut sink)?;
            let q_norm2_off = pack_opt_ln(&format!("{bp}.attn.q_norm2"), &mut sink)?;
            let k_norm2_off = pack_opt_ln(&format!("{bp}.attn.k_norm2"), &mut sink)?;

            let mlp_c = if !is_last && st.contains(&format!("{bp}.mlpC.c_fc1.weight")) {
                Some(pack_swiglu(
                    &format!("{bp}.mlpC"),
                    &format!("{al}.mlpC"),
                    &mut sink,
                    &mut hook_targets,
                    &mut has_quant,
                    &mut max_inter_dim,
                )?)
            } else {
                None
            };
            let mlp_x = pack_swiglu(
                &format!("{bp}.mlpX"),
                &format!("{al}.mlpX"),
                &mut sink,
                &mut hook_targets,
                &mut has_quant,
                &mut max_inter_dim,
            )?;
            has_quant |= mod_c.needs_quant_scratch()
                || mod_x.needs_quant_scratch()
                || w1_qkv.needs_quant_scratch()
                || w1_o.needs_quant_scratch()
                || w2_qkv.needs_quant_scratch()
                || w2_o.needs_quant_scratch();

            let hook_mod_c = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("{al}.modC.1"),
                format!("{al}.modC.1"),
                hidden_size,
                mod_c.out_features,
                false,
            ));
            let hook_mod_x = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("{al}.modX.1"),
                format!("{al}.modX.1"),
                hidden_size,
                mod_x.out_features,
                false,
            ));
            let hook_w1_qkv = hook_targets.len();
            hook_targets.push(LayerTargetDesc::fused_siblings(
                format!("{al}.attn.w1_qkv"),
                vec![
                    (format!("{al}.attn.w1q"), hidden_size),
                    (format!("{al}.attn.w1k"), hidden_size),
                    (format!("{al}.attn.w1v"), hidden_size),
                ],
                hidden_size,
            ));
            let hook_w1_o = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("{al}.attn.w1o"),
                format!("{al}.attn.w1o"),
                hidden_size,
                hidden_size,
                false,
            ));
            let hook_w2_qkv = hook_targets.len();
            hook_targets.push(LayerTargetDesc::fused_siblings(
                format!("{al}.attn.w2_qkv"),
                vec![
                    (format!("{al}.attn.w2q"), hidden_size),
                    (format!("{al}.attn.w2k"), hidden_size),
                    (format!("{al}.attn.w2v"), hidden_size),
                ],
                hidden_size,
            ));
            let hook_w2_o = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("{al}.attn.w2o"),
                format!("{al}.attn.w2o"),
                hidden_size,
                hidden_size,
                false,
            ));

            host_blobs.push(sink.finish_vec());
            blocks.push(AuraBlockKind::Double {
                is_last,
                mod_c,
                mod_x,
                w1_qkv,
                w1_o,
                q_norm1_off,
                k_norm1_off,
                w2_qkv,
                w2_o,
                q_norm2_off,
                k_norm2_off,
                mlp_c,
                mlp_x,
                hook_mod_c,
                hook_mod_x,
                hook_w1_qkv,
                hook_w1_o,
                hook_w2_qkv,
                hook_w2_o,
            });
        }

        for i in 0..n_single {
            let bp = format!("{pfx}single_layers.{i}");
            let al = format!("single_layers.{i}");
            let mut est = 65536usize;
            for sub in [
                "modCX.1",
                "attn.w1q",
                "attn.w1k",
                "attn.w1v",
                "attn.w1o",
                "mlp.c_fc1",
                "mlp.c_fc2",
                "mlp.c_proj",
            ] {
                let fp = format!("{bp}.{sub}");
                if st.contains(&format!("{fp}.weight")) {
                    est += estimate_packed_linear_bytes(st, &fp, DType::BF16)? + 512;
                }
            }
            let mut sink = BlobBuilder::with_capacity(est);
            let mod_cx = pack_linear(st, &format!("{bp}.modCX.1"), DType::BF16, None, &mut sink)?;
            let w1_qkv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn.w1q"),
                    &format!("{bp}.attn.w1k"),
                    &format!("{bp}.attn.w1v"),
                ],
                DType::BF16,
                &mut sink,
            )?;
            let w1_o = pack_linear(st, &format!("{bp}.attn.w1o"), DType::BF16, None, &mut sink)?;
            let q_norm1_off = pack_opt_ln(&format!("{bp}.attn.q_norm1"), &mut sink)?;
            let k_norm1_off = pack_opt_ln(&format!("{bp}.attn.k_norm1"), &mut sink)?;
            let mlp = pack_swiglu(
                &format!("{bp}.mlp"),
                &format!("{al}.mlp"),
                &mut sink,
                &mut hook_targets,
                &mut has_quant,
                &mut max_inter_dim,
            )?;
            has_quant |= mod_cx.needs_quant_scratch()
                || w1_qkv.needs_quant_scratch()
                || w1_o.needs_quant_scratch();

            let hook_mod_cx = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("{al}.modCX.1"),
                format!("{al}.modCX.1"),
                hidden_size,
                mod_cx.out_features,
                false,
            ));
            let hook_w1_qkv = hook_targets.len();
            hook_targets.push(LayerTargetDesc::fused_siblings(
                format!("{al}.attn.w1_qkv"),
                vec![
                    (format!("{al}.attn.w1q"), hidden_size),
                    (format!("{al}.attn.w1k"), hidden_size),
                    (format!("{al}.attn.w1v"), hidden_size),
                ],
                hidden_size,
            ));
            let hook_w1_o = hook_targets.len();
            hook_targets.push(LayerTargetDesc::single(
                format!("{al}.attn.w1o"),
                format!("{al}.attn.w1o"),
                hidden_size,
                hidden_size,
                false,
            ));

            host_blobs.push(sink.finish_vec());
            blocks.push(AuraBlockKind::Single {
                mod_cx,
                w1_qkv,
                w1_o,
                q_norm1_off,
                k_norm1_off,
                mlp,
                hook_mod_cx,
                hook_w1_qkv,
                hook_w1_o,
            });
        }

        let headroom = (1280 << 20)
            .min(backend.vram_budget_bytes() / 4)
            .max(256 << 20);
        let streamer = BlockStreamer::build(backend, host_blobs, headroom)?;

        Ok(Self {
            backend: Arc::clone(backend),
            in_channels,
            out_channels,
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            cond_seq_dim,
            n_double,
            n_single,
            num_register_tokens,
            has_quant,
            max_inter_dim,
            stem_vmm,
            stem_mirror: None,
            parked: false,
            t_fc0,
            t_fc2,
            cond_seq_linear,
            init_x_linear,
            register_tokens_off,
            mod_f,
            final_linear,
            pos_embed_host_f32,
            pos_grid_side,
            pos_crop_vmm: None,
            pos_crop_key: (0, 0),
            pos_crop_cap: 0,
            blocks,
            streamer,
            hook_targets,
            hook_rt: None,
            warmed_sigs: HashSet::new(),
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
        self.cond_seq_dim
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn total_blocks(&self) -> usize {
        self.n_double + self.n_single
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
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

    fn ensure_pos_embed_crop(&mut self, h_p: usize, w_p: usize) -> Result<*const c_void> {
        if self.pos_crop_key == (h_p, w_p) && self.pos_crop_vmm.is_some() {
            return Ok(self.pos_crop_vmm.as_ref().unwrap().as_ptr());
        }
        let d = self.hidden_size;
        let m = self.pos_grid_side;
        let max_dim = h_p.max(w_p);
        let (grid_f32, cur_dim) = if max_dim <= m {
            (None, m)
        } else {
            let mut up = vec![0.0f32; max_dim * max_dim * d];
            let scale = m as f32 / max_dim as f32;
            for oy in 0..max_dim {
                let sy = ((oy as f32 + 0.5) * scale - 0.5).clamp(0.0, (m - 1) as f32);
                let y0 = sy.floor() as usize;
                let y1 = (y0 + 1).min(m - 1);
                let wy = sy - y0 as f32;
                for ox in 0..max_dim {
                    let sx = ((ox as f32 + 0.5) * scale - 0.5).clamp(0.0, (m - 1) as f32);
                    let x0 = sx.floor() as usize;
                    let x1 = (x0 + 1).min(m - 1);
                    let wx = sx - x0 as f32;
                    let dst = &mut up[(oy * max_dim + ox) * d..(oy * max_dim + ox + 1) * d];
                    let p00 = &self.pos_embed_host_f32[(y0 * m + x0) * d..(y0 * m + x0 + 1) * d];
                    let p01 = &self.pos_embed_host_f32[(y0 * m + x1) * d..(y0 * m + x1 + 1) * d];
                    let p10 = &self.pos_embed_host_f32[(y1 * m + x0) * d..(y1 * m + x0 + 1) * d];
                    let p11 = &self.pos_embed_host_f32[(y1 * m + x1) * d..(y1 * m + x1 + 1) * d];
                    let w00 = (1.0 - wy) * (1.0 - wx);
                    let w01 = (1.0 - wy) * wx;
                    let w10 = wy * (1.0 - wx);
                    let w11 = wy * wx;
                    for c in 0..d {
                        dst[c] = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
                    }
                }
            }
            (Some(up), max_dim)
        };
        let src = grid_f32.as_deref().unwrap_or(&self.pos_embed_host_f32);
        let top = (cur_dim - h_p) / 2;
        let left = (cur_dim - w_p) / 2;
        let mut crop_bf16 = Vec::with_capacity(h_p * w_p * d);
        for ry in 0..h_p {
            for rx in 0..w_p {
                let off = ((top + ry) * cur_dim + (left + rx)) * d;
                for &v in &src[off..off + d] {
                    crop_bf16.push(bf16::from_f32(v));
                }
            }
        }
        let needed = (crop_bf16.len() * 2).max(256);
        if self.pos_crop_cap < needed || self.pos_crop_vmm.is_none() {
            if self.pos_crop_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.warmed_sigs.clear();
            self.streamer.invalidate_graphs();
            self.pos_crop_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.pos_crop_cap = needed;
        }
        let vmm = self.pos_crop_vmm.as_ref().unwrap();
        vmm.copy_from_host_async(
            0,
            bytemuck::cast_slice(&crop_bf16),
            self.backend.compute_stream(),
        )?;
        self.pos_crop_key = (h_p, w_p);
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
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt_raw: usize,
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
        let h_p = h_orig / p;
        let w_p = w_orig / p;
        let s_img = h_p * w_p;
        let s_c = self.num_register_tokens + s_txt_raw;
        let s_tot = s_c + s_img;
        let d = self.hidden_size;
        let pos_ptr = self.ensure_pos_embed_crop(h_p, w_p)?;

        let max_rows = b * s_tot.max(1);
        let max_k = self.max_inter_dim.max(self.cond_seq_dim).max(d);
        let max_n = (6 * d).max(2 * self.max_inter_dim);
        let align = |v: usize| (v + 255) & !255;

        let mut cur = 0usize;
        let off_patch = cur;
        cur += align(b * s_img * self.init_x_linear.in_features * 2);
        let off_cx = cur;
        cur += align(b * s_tot * d * 2);
        let off_c_sep = cur;
        cur += align(b * s_c * d * 2);
        let off_x_sep = cur;
        cur += align(b * s_img * d * 2);
        let off_c_proj = cur;
        cur += align(b * s_txt_raw.max(1) * d * 2);
        let off_t_sin = cur;
        cur += align(b * 256 * 2);
        let off_g_cond = cur;
        cur += align(b * d * 2);
        let off_silu_g = cur;
        cur += align(b * d * 2);
        let off_mod_c = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_x = cur;
        cur += align(b * 6 * d * 2);
        let off_norm = cur;
        cur += align(max_rows * d * 2);
        let off_qkv_c = cur;
        cur += align(b * s_c * 3 * d * 2);
        let off_qkv_x = cur;
        cur += align(max_rows * 3 * d * 2);
        let off_jq = cur;
        cur += align(max_rows * d * 2);
        let off_jk = cur;
        cur += align(max_rows * d * 2);
        let off_jv = cur;
        cur += align(max_rows * d * 2);
        let off_attn = cur;
        cur += align(max_rows * d * 2);
        let off_proj = cur;
        cur += align(max_rows * d * 2);
        let off_mid_2x = cur;
        cur += align(max_rows * 2 * self.max_inter_dim * 2);
        let off_mid_1x = cur;
        cur += align(max_rows * self.max_inter_dim * 2);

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
        let stem_base = self.stem_vmm.as_ptr();
        let stream = self.backend.compute_stream();
        let hook_mid = s_base.add(off_hook_mid) as *mut c_void;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        // 1. Patchify (`c_innermost = 0`) -> `init_x_linear` + `positional_encoding` -> `x_sep`
        let in_code = match x_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_ex_to_bf16(
            x_dev,
            s_base.add(off_patch) as *mut c_void,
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
        let x_sep = s_base.add(off_x_sep) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.init_x_linear,
            stem_base,
            s_base.add(off_patch) as *const c_void,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-5,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            x_sep,
            &lscratch,
        )?;
        for bi in 0..b {
            dk_add_inplace_bf16(
                (x_sep as *mut u8).add(bi * s_img * d * 2) as *mut c_void,
                pos_ptr,
                (s_img * d) as i64,
                stream,
            );
        }

        // 2. `c = cat([register_tokens, cond_seq_linear(context)], dim=1)` -> `c_sep`
        let c_sep = s_base.add(off_c_sep);
        let reg_ptr = (stem_base as *const u8).add(self.register_tokens_off) as *const c_void;
        if s_txt_raw > 0 {
            exec_linear(
                &self.backend,
                &self.cond_seq_linear,
                stem_base,
                context_bf16_dev,
                b * s_txt_raw,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-5,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_c_proj) as *mut c_void,
                &lscratch,
            )?;
        }
        dk_copy_2d_strided_bf16(
            reg_ptr,
            0,
            d as i64,
            c_sep as *mut c_void,
            (s_c * d) as i64,
            d as i64,
            b as i32,
            self.num_register_tokens as i32,
            d as i32,
            stream,
        );
        if s_txt_raw > 0 {
            dk_copy_2d_strided_bf16(
                s_base.add(off_c_proj) as *const c_void,
                (s_txt_raw * d) as i64,
                d as i64,
                c_sep.add(self.num_register_tokens * d * 2) as *mut c_void,
                (s_c * d) as i64,
                d as i64,
                b as i32,
                s_txt_raw as i32,
                d as i32,
                stream,
            );
        }

        // 3. `t_embedder`: `freqs = 1000 * exp(-ln(10000) * i / 128)` (`time_factor = 1000.0`)
        let mut t_vec = Vec::with_capacity(b);
        for bi in 0..b {
            let tr = timesteps_host[bi.min(timesteps_host.len() - 1)];
            let t_norm = if tr > 1.0001 { tr / 1000.0 } else { tr };
            t_vec.push(t_norm * 1000.0);
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_vec, 256, 1.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        let g_cond = s_base.add(off_g_cond) as *mut c_void;
        let silu_g = s_base.add(off_silu_g) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.t_fc0,
            stem_base,
            s_base.add(off_t_sin) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-5,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            silu_g,
            &lscratch,
        )?;
        dk_silu_bf16(silu_g, silu_g, (b * d) as i64, stream);
        exec_linear(
            &self.backend,
            &self.t_fc2,
            stem_base,
            silu_g,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-5,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            g_cond,
            &lscratch,
        )?;
        dk_silu_bf16(g_cond, silu_g, (b * d) as i64, stream);

        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let apply_qk_ln = |buf_bf16: *mut c_void,
                           rows_seq: usize,
                           w_off: Option<usize>,
                           blk_ptr: *const c_void,
                           st_stream: *mut c_void| {
            let total_heads = rows_seq * num_heads;
            let w_ptr = w_off
                .map(|o| (blk_ptr as *const u8).add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_layernorm_adaln_bf16(
                buf_bf16,
                w_ptr,
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                buf_bf16,
                1,
                total_heads as i32,
                head_dim as i32,
                1e-5,
                st_stream,
            );
        };

        // 4. Stream `double_layers` + `single_layers` via `BlockStreamer`
        let cx_buf = s_base.add(off_cx);
        let blocks_ref = &self.blocks;
        let hook_rt_ref = self.hook_rt.as_ref();
        let n_double = self.n_double;

        self.streamer.run_all(None, |blk_idx, blk_ptr, be_ref| {
            let b_stream = be_ref.compute_stream();
            if blk_idx == n_double {
                dk_copy_2d_strided_bf16(
                    c_sep as *const c_void,
                    (s_c * d) as i64,
                    d as i64,
                    cx_buf as *mut c_void,
                    (s_tot * d) as i64,
                    d as i64,
                    b as i32,
                    s_c as i32,
                    d as i32,
                    b_stream,
                );
                dk_copy_2d_strided_bf16(
                    x_sep,
                    (s_img * d) as i64,
                    d as i64,
                    cx_buf.add(s_c * d * 2) as *mut c_void,
                    (s_tot * d) as i64,
                    d as i64,
                    b as i32,
                    s_img as i32,
                    d as i32,
                    b_stream,
                );
            }

            let mod_c_ptr = s_base.add(off_mod_c);
            let mod_x_ptr = s_base.add(off_mod_x);
            let norm_ptr = s_base.add(off_norm) as *mut c_void;
            let qkv_c_ptr = s_base.add(off_qkv_c) as *mut c_void;
            let qkv_x_ptr = s_base.add(off_qkv_x) as *mut c_void;
            let jq = s_base.add(off_jq);
            let jk = s_base.add(off_jk);
            let jv = s_base.add(off_jv);
            let attn_out = s_base.add(off_attn) as *mut c_void;
            let proj_out = s_base.add(off_proj) as *mut c_void;
            let mid_2x = s_base.add(off_mid_2x) as *mut c_void;
            let mid_1x = s_base.add(off_mid_1x) as *mut c_void;

            match &blocks_ref[blk_idx] {
                AuraBlockKind::Double {
                    is_last,
                    mod_c,
                    mod_x,
                    w1_qkv,
                    w1_o,
                    q_norm1_off,
                    k_norm1_off,
                    w2_qkv,
                    w2_o,
                    q_norm2_off,
                    k_norm2_off,
                    mlp_c,
                    mlp_x,
                    hook_mod_c,
                    hook_mod_x,
                    hook_w1_qkv,
                    hook_w1_o,
                    hook_w2_qkv,
                    hook_w2_o,
                } => {
                    exec_linear(
                        be_ref,
                        mod_c,
                        blk_ptr,
                        silu_g,
                        b,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_c_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_mod_c,
                            silu_g,
                            mod_c_ptr as *mut c_void,
                            hook_mid,
                            b,
                            1,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    exec_linear(
                        be_ref,
                        mod_x,
                        blk_ptr,
                        silu_g,
                        b,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_x_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_mod_x,
                            silu_g,
                            mod_x_ptr as *mut c_void,
                            hook_mid,
                            b,
                            1,
                            std::ptr::null(),
                            false,
                        )?;
                    }

                    let c_mod_stride = (if *is_last { 2 * d } else { 6 * d }) as i64;
                    dk_layernorm_adaln_bf16(
                        c_sep as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_c_ptr as *const c_void,
                        c_mod_stride,
                        0,
                        mod_c_ptr.add(d * 2) as *const c_void,
                        c_mod_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_c as i32,
                        d as i32,
                        1e-5,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        w1_qkv,
                        blk_ptr,
                        norm_ptr,
                        b * s_c,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_c_ptr,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_w1_qkv,
                            norm_ptr,
                            qkv_c_ptr,
                            hook_mid,
                            b,
                            s_c,
                            std::ptr::null(),
                            false,
                        )?;
                    }

                    dk_layernorm_adaln_bf16(
                        x_sep,
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_x_ptr as *const c_void,
                        (6 * d) as i64,
                        0,
                        mod_x_ptr.add(d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        1e-5,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        w2_qkv,
                        blk_ptr,
                        norm_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_x_ptr,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_w2_qkv,
                            norm_ptr,
                            qkv_x_ptr,
                            hook_mid,
                            b,
                            s_img,
                            std::ptr::null(),
                            false,
                        )?;
                    }

                    for (comp, dst_base) in [(0usize, jq), (1usize, jk), (2usize, jv)] {
                        dk_copy_2d_strided_bf16(
                            (qkv_c_ptr as *const u8).add(comp * d * 2) as *const c_void,
                            (s_c * 3 * d) as i64,
                            (3 * d) as i64,
                            dst_base as *mut c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            b as i32,
                            s_c as i32,
                            d as i32,
                            b_stream,
                        );
                        dk_copy_2d_strided_bf16(
                            (qkv_x_ptr as *const u8).add(comp * d * 2) as *const c_void,
                            (s_img * 3 * d) as i64,
                            (3 * d) as i64,
                            dst_base.add(s_c * d * 2) as *mut c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );
                        for bi in 0..b {
                            let c_dst = dst_base.add(bi * s_tot * d * 2) as *mut c_void;
                            let x_dst = dst_base.add((bi * s_tot + s_c) * d * 2) as *mut c_void;
                            if comp == 0 {
                                apply_qk_ln(c_dst, s_c, *q_norm1_off, blk_ptr, b_stream);
                                apply_qk_ln(x_dst, s_img, *q_norm2_off, blk_ptr, b_stream);
                            } else if comp == 1 {
                                apply_qk_ln(c_dst, s_c, *k_norm1_off, blk_ptr, b_stream);
                                apply_qk_ln(x_dst, s_img, *k_norm2_off, blk_ptr, b_stream);
                            }
                        }
                    }

                    flash_attn_bf16_pag_aware(
                        jq as *const c_void,
                        s_tot * d,
                        d,
                        jk as *const c_void,
                        s_tot * d,
                        d,
                        jv as *const c_void,
                        s_tot * d,
                        d,
                        attn_out,
                        b,
                        s_tot,
                        s_tot,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;

                    if !*is_last {
                        dk_copy_2d_strided_bf16(
                            attn_out,
                            (s_tot * d) as i64,
                            d as i64,
                            norm_ptr,
                            (s_c * d) as i64,
                            d as i64,
                            b as i32,
                            s_c as i32,
                            d as i32,
                            b_stream,
                        );
                        exec_linear(
                            be_ref,
                            w1_o,
                            blk_ptr,
                            norm_ptr,
                            b * s_c,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-5,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            proj_out,
                            &lscratch,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                *hook_w1_o,
                                norm_ptr,
                                proj_out,
                                hook_mid,
                                b,
                                s_c,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        dk_copy_2d_strided_bf16(
                            c_sep as *const c_void,
                            (s_c * d) as i64,
                            d as i64,
                            qkv_c_ptr,
                            (s_c * d) as i64,
                            d as i64,
                            b as i32,
                            s_c as i32,
                            d as i32,
                            b_stream,
                        );
                        dk_gated_residual_adaln_bf16(
                            qkv_c_ptr,
                            proj_out,
                            (s_c * d) as i64,
                            d as i64,
                            mod_c_ptr.add(2 * d * 2) as *const c_void,
                            (6 * d) as i64,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_c as i32,
                            d as i32,
                            b_stream,
                        );
                        if let Some(ref mc) = mlp_c {
                            dk_layernorm_adaln_bf16(
                                qkv_c_ptr,
                                std::ptr::null(),
                                std::ptr::null(),
                                mod_c_ptr.add(3 * d * 2) as *const c_void,
                                (6 * d) as i64,
                                0,
                                mod_c_ptr.add(4 * d * 2) as *const c_void,
                                (6 * d) as i64,
                                0,
                                std::ptr::null(),
                                std::ptr::null(),
                                1,
                                norm_ptr,
                                b as i32,
                                s_c as i32,
                                d as i32,
                                1e-5,
                                b_stream,
                            );
                            exec_linear(
                                be_ref,
                                &mc.fc12,
                                blk_ptr,
                                norm_ptr,
                                b * s_c,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-5,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                mid_2x,
                                &lscratch,
                            )?;
                            if let Some(rt) = hook_rt_ref {
                                rt.exec_site_idx_bf16(
                                    mc.hook_fc12,
                                    norm_ptr,
                                    mid_2x,
                                    hook_mid,
                                    b,
                                    s_c,
                                    std::ptr::null(),
                                    false,
                                )?;
                            }
                            dk_swiglu_bf16(
                                mid_2x,
                                mid_1x,
                                (b * s_c) as i64,
                                mc.inter_dim as i64,
                                b_stream,
                            );
                            exec_linear(
                                be_ref,
                                &mc.proj,
                                blk_ptr,
                                mid_1x,
                                b * s_c,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                1e-5,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                proj_out,
                                &lscratch,
                            )?;
                            if let Some(rt) = hook_rt_ref {
                                rt.exec_site_idx_bf16(
                                    mc.hook_proj,
                                    mid_1x,
                                    proj_out,
                                    hook_mid,
                                    b,
                                    s_c,
                                    std::ptr::null(),
                                    false,
                                )?;
                            }
                            dk_gated_residual_adaln_bf16(
                                c_sep as *mut c_void,
                                proj_out,
                                (s_c * d) as i64,
                                d as i64,
                                mod_c_ptr.add(5 * d * 2) as *const c_void,
                                (6 * d) as i64,
                                0,
                                std::ptr::null(),
                                1,
                                b as i32,
                                s_c as i32,
                                d as i32,
                                b_stream,
                            );
                        }
                    }

                    dk_copy_2d_strided_bf16(
                        (attn_out as *const u8).add(s_c * d * 2) as *const c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        norm_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        w2_o,
                        blk_ptr,
                        norm_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        proj_out,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_w2_o,
                            norm_ptr,
                            proj_out,
                            hook_mid,
                            b,
                            s_img,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_copy_2d_strided_bf16(
                        x_sep,
                        (s_img * d) as i64,
                        d as i64,
                        qkv_x_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_gated_residual_adaln_bf16(
                        qkv_x_ptr,
                        proj_out,
                        (s_img * d) as i64,
                        d as i64,
                        mod_x_ptr.add(2 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_layernorm_adaln_bf16(
                        qkv_x_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_x_ptr.add(3 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        mod_x_ptr.add(4 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        1e-5,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        &mlp_x.fc12,
                        blk_ptr,
                        norm_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mid_2x,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            mlp_x.hook_fc12,
                            norm_ptr,
                            mid_2x,
                            hook_mid,
                            b,
                            s_img,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_swiglu_bf16(
                        mid_2x,
                        mid_1x,
                        (b * s_img) as i64,
                        mlp_x.inter_dim as i64,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        &mlp_x.proj,
                        blk_ptr,
                        mid_1x,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        proj_out,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            mlp_x.hook_proj,
                            mid_1x,
                            proj_out,
                            hook_mid,
                            b,
                            s_img,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_gated_residual_adaln_bf16(
                        x_sep,
                        proj_out,
                        (s_img * d) as i64,
                        d as i64,
                        mod_x_ptr.add(5 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );
                }
                AuraBlockKind::Single {
                    mod_cx,
                    w1_qkv,
                    w1_o,
                    q_norm1_off,
                    k_norm1_off,
                    mlp,
                    hook_mod_cx,
                    hook_w1_qkv,
                    hook_w1_o,
                } => {
                    exec_linear(
                        be_ref,
                        mod_cx,
                        blk_ptr,
                        silu_g,
                        b,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_x_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_mod_cx,
                            silu_g,
                            mod_x_ptr as *mut c_void,
                            hook_mid,
                            b,
                            1,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_layernorm_adaln_bf16(
                        cx_buf as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_x_ptr as *const c_void,
                        (6 * d) as i64,
                        0,
                        mod_x_ptr.add(d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        1e-5,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        w1_qkv,
                        blk_ptr,
                        norm_ptr,
                        b * s_tot,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_x_ptr,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_w1_qkv,
                            norm_ptr,
                            qkv_x_ptr,
                            hook_mid,
                            b,
                            s_tot,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    for (comp, dst_base) in [(0usize, jq), (1usize, jk), (2usize, jv)] {
                        dk_copy_2d_strided_bf16(
                            (qkv_x_ptr as *const u8).add(comp * d * 2) as *const c_void,
                            (s_tot * 3 * d) as i64,
                            (3 * d) as i64,
                            dst_base as *mut c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            b as i32,
                            s_tot as i32,
                            d as i32,
                            b_stream,
                        );
                    }
                    apply_qk_ln(
                        jq as *mut c_void,
                        b * s_tot,
                        *q_norm1_off,
                        blk_ptr,
                        b_stream,
                    );
                    apply_qk_ln(
                        jk as *mut c_void,
                        b * s_tot,
                        *k_norm1_off,
                        blk_ptr,
                        b_stream,
                    );
                    flash_attn_bf16_pag_aware(
                        jq as *const c_void,
                        s_tot * d,
                        d,
                        jk as *const c_void,
                        s_tot * d,
                        d,
                        jv as *const c_void,
                        s_tot * d,
                        d,
                        attn_out,
                        b,
                        s_tot,
                        s_tot,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;
                    exec_linear(
                        be_ref,
                        w1_o,
                        blk_ptr,
                        attn_out,
                        b * s_tot,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        proj_out,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            *hook_w1_o,
                            attn_out,
                            proj_out,
                            hook_mid,
                            b,
                            s_tot,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_copy_2d_strided_bf16(
                        cx_buf as *const c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        qkv_x_ptr,
                        (s_tot * d) as i64,
                        d as i64,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_gated_residual_adaln_bf16(
                        qkv_x_ptr,
                        proj_out,
                        (s_tot * d) as i64,
                        d as i64,
                        mod_x_ptr.add(2 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_layernorm_adaln_bf16(
                        qkv_x_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        mod_x_ptr.add(3 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        mod_x_ptr.add(4 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_ptr,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        1e-5,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        &mlp.fc12,
                        blk_ptr,
                        norm_ptr,
                        b * s_tot,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mid_2x,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            mlp.hook_fc12,
                            norm_ptr,
                            mid_2x,
                            hook_mid,
                            b,
                            s_tot,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_swiglu_bf16(
                        mid_2x,
                        mid_1x,
                        (b * s_tot) as i64,
                        mlp.inter_dim as i64,
                        b_stream,
                    );
                    exec_linear(
                        be_ref,
                        &mlp.proj,
                        blk_ptr,
                        mid_1x,
                        b * s_tot,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-5,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        proj_out,
                        &lscratch,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            mlp.hook_proj,
                            mid_1x,
                            proj_out,
                            hook_mid,
                            b,
                            s_tot,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    dk_gated_residual_adaln_bf16(
                        cx_buf as *mut c_void,
                        proj_out,
                        (s_tot * d) as i64,
                        d as i64,
                        mod_x_ptr.add(5 * d * 2) as *const c_void,
                        (6 * d) as i64,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        b_stream,
                    );
                }
            }
            Ok(())
        })?;

        if self.n_single > 0 {
            dk_copy_2d_strided_bf16(
                cx_buf.add(s_c * d * 2) as *const c_void,
                (s_tot * d) as i64,
                d as i64,
                x_sep,
                (s_img * d) as i64,
                d as i64,
                b as i32,
                s_img as i32,
                d as i32,
                stream,
            );
        }

        // 5. `modF` (`(1 + fscale) * x + fshift`) -> `final_linear` -> `unpatchify` (`c_innermost = 1`!)
        let mod_f_out = s_base.add(off_mod_x) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.mod_f,
            stem_base,
            silu_g,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-5,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mod_f_out,
            &lscratch,
        )?;
        let mut x_h = vec![0u16; b * s_img * d];
        let mut mf_h = vec![0u16; b * 2 * d];
        self.backend
            .d2h_copy_sync(bytemuck::cast_slice_mut(&mut x_h), x_sep)?;
        self.backend
            .d2h_copy_sync(bytemuck::cast_slice_mut(&mut mf_h), mod_f_out)?;
        self.backend.sync_compute()?;
        for bi in 0..b {
            let sh = &mf_h[bi * 2 * d..bi * 2 * d + d];
            let sc = &mf_h[bi * 2 * d + d..(bi + 1) * 2 * d];
            for si in 0..s_img {
                let row = &mut x_h[(bi * s_img + si) * d..(bi * s_img + si + 1) * d];
                for c in 0..d {
                    let xv = bf16::from_bits(row[c]).to_f32();
                    let sv = 1.0 + bf16::from_bits(sc[c]).to_f32();
                    let bv = bf16::from_bits(sh[c]).to_f32();
                    row[c] = bf16::from_f32(xv * sv + bv).to_bits();
                }
            }
        }
        let norm_ptr = s_base.add(off_norm) as *mut c_void;
        self.backend
            .h2d_copy_sync(norm_ptr, bytemuck::cast_slice(&x_h))?;

        let patch_out = s_base.add(off_patch) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_base,
            norm_ptr,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-5,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            patch_out,
            &lscratch,
        )?;
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            patch_out,
            (s_img * self.final_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            1,
            h_p as i32,
            w_p as i32,
            1,
            p as i32,
            p as i32,
            1, // AuraFlow `unpatchify` uses `einsum("nhwpqc->nchpwq")` (`c_innermost = 1`)
            out_code,
            stream,
        );
        Ok(())
    }
}

impl ParkableStage for AuraFlowEngine {
    fn stage_name(&self) -> &str {
        "auraflow_mmdit"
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
        if let Some(v) = self.pos_crop_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.pos_crop_key = (0, 0);
        self.pos_crop_cap = 0;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        freed += park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self
            .streamer
            .resume_from_pinned_host(headroom_bytes.max(512 << 20))?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 4. Shared `Sana` / `ACE-Step v1` Primitives (`CustomLiteLA` & `GLUMBConv`) + `SanaImageEngine`
// ============================================================================

/// Executes `RMSNorm(x, no affine) * (1 + scale) + shift` on `[B, S, D]` BF16 using `tmp_bsd_bf16` `[B, S, D]`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn exec_rms_adaln_sana_bf16(
    x_bf16: *const c_void,
    scale_bf16: *const c_void,
    shift_bf16: *const c_void,
    mod_b_stride: usize,
    out_bf16: *mut c_void,
    tmp_bsd_bf16: *mut c_void,
    b: usize,
    s: usize,
    d: usize,
    eps: f32,
    stream: *mut c_void,
) {
    dk_rms_modulate_bf16(
        x_bf16,
        std::ptr::null(),
        scale_bf16,
        mod_b_stride as i64,
        out_bf16,
        b as i32,
        s as i32,
        d as i32,
        eps,
        stream,
    );
    dk_copy_2d_strided_bf16(
        shift_bf16,
        mod_b_stride as i64,
        0,
        tmp_bsd_bf16,
        (s * d) as i64,
        d as i64,
        b as i32,
        s as i32,
        d as i32,
        stream,
    );
    dk_add_inplace_bf16(out_bf16, tmp_bsd_bf16, (b * s * d) as i64, stream);
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn exec_lite_linear_attn_bf16(
    backend: &CudaBackend,
    q_bf16: *const c_void,
    k_bf16: *const c_void,
    v_bf16: *const c_void,
    out_bf16: *mut c_void,
    b: usize,
    s: usize,
    heads: usize,
    head_dim: usize,
) -> Result<()> {
    let inner = heads * head_dim;
    let total = b * s * inner;
    let mut q_h = vec![0u16; total];
    let mut k_h = vec![0u16; total];
    let mut v_h = vec![0u16; total];
    backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut q_h), q_bf16)?;
    backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut k_h), k_bf16)?;
    backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut v_h), v_bf16)?;
    backend.sync_compute()?;

    let mut out_h = vec![0u16; total];
    let dp1 = head_dim + 1;
    let mut kv = vec![0.0f32; head_dim * dp1];
    let mut q_row = vec![0.0f32; head_dim];

    for bi in 0..b {
        for hi in 0..heads {
            kv.fill(0.0);
            let h_off = hi * head_dim;
            for ti in 0..s {
                let base = (bi * s + ti) * inner + h_off;
                for d_k in 0..head_dim {
                    let kv_val = bf16::from_bits(k_h[base + d_k]).to_f32().max(0.0);
                    if kv_val == 0.0 {
                        continue;
                    }
                    let kv_row = &mut kv[d_k * dp1..(d_k + 1) * dp1];
                    for d_v in 0..head_dim {
                        kv_row[d_v] += kv_val * bf16::from_bits(v_h[base + d_v]).to_f32();
                    }
                    kv_row[head_dim] += kv_val;
                }
            }
            for ti in 0..s {
                let base = (bi * s + ti) * inner + h_off;
                for d_q in 0..head_dim {
                    q_row[d_q] = bf16::from_bits(q_h[base + d_q]).to_f32().max(0.0);
                }
                let mut denom = 1e-15f32;
                for d_q in 0..head_dim {
                    denom += q_row[d_q] * kv[d_q * dp1 + head_dim];
                }
                let inv_den = 1.0 / denom;
                for d_v in 0..head_dim {
                    let mut num = 0.0f32;
                    for d_q in 0..head_dim {
                        num += q_row[d_q] * kv[d_q * dp1 + d_v];
                    }
                    out_h[base + d_v] = bf16::from_f32(num * inv_den).to_bits();
                }
            }
        }
    }

    backend.h2d_copy_sync(out_bf16, bytemuck::cast_slice(&out_h))?;
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct GluMbConvSpec {
    pub(crate) hidden_features: usize,
    pub(crate) is_2d: bool,
    pub(crate) inverted_conv: LinearSpec,
    pub(crate) depth_w_f32_off: usize,
    pub(crate) depth_b_f32_off: Option<usize>,
    pub(crate) point_conv: LinearSpec,
}

pub(crate) fn pack_conv_1x1_as_linear(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let wk = format!("{prefix}.weight");
    let m = st.meta(&wk)?;
    let out_c = m.shape[0];
    let in_c = m.shape[1];
    let w_bytes = st.read_bf16_bytes(&wk)?;
    let w_off = builder.push_aligned(&w_bytes);
    let bk = format!("{prefix}.bias");
    let bias_off = if st.contains(&bk) {
        Some(builder.push_aligned(&st.read_bf16_bytes(&bk)?))
    } else {
        None
    };
    Ok(LinearSpec {
        out_features: out_c,
        in_features: in_c,
        encoding: LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            bias_off,
        },
    })
}

pub(crate) fn pack_glumbconv(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<GluMbConvSpec> {
    let inv_pfx = if st.contains(&format!("{prefix}.inverted_conv.conv.weight")) {
        format!("{prefix}.inverted_conv.conv")
    } else {
        format!("{prefix}.inverted_conv")
    };
    let dep_pfx = if st.contains(&format!("{prefix}.depth_conv.conv.weight")) {
        format!("{prefix}.depth_conv.conv")
    } else {
        format!("{prefix}.depth_conv")
    };
    let pt_pfx = if st.contains(&format!("{prefix}.point_conv.conv.weight")) {
        format!("{prefix}.point_conv.conv")
    } else {
        format!("{prefix}.point_conv")
    };

    let inverted_conv = pack_conv_1x1_as_linear(st, &inv_pfx, builder)?;
    let point_conv = pack_conv_1x1_as_linear(st, &pt_pfx, builder)?;
    let hidden_features = point_conv.in_features;

    let dm = st.meta(&format!("{dep_pfx}.weight"))?;
    let is_2d = dm.shape.len() == 4;
    let dw_f32 = st.read_f32_vec(&format!("{dep_pfx}.weight"))?;
    let depth_w_f32_off = builder.push_aligned(bytemuck::cast_slice(&dw_f32));
    let db_key = format!("{dep_pfx}.bias");
    let depth_b_f32_off = if st.contains(&db_key) {
        let db = st.read_f32_vec(&db_key)?;
        Some(builder.push_aligned(bytemuck::cast_slice(&db)))
    } else {
        None
    };

    Ok(GluMbConvSpec {
        hidden_features,
        is_2d,
        inverted_conv,
        depth_w_f32_off,
        depth_b_f32_off,
        point_conv,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn exec_glumbconv_bf16(
    backend: &CudaBackend,
    spec: &GluMbConvSpec,
    base_ptr: *const c_void,
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    b: usize,
    h_grid: usize,
    w_grid: usize,
    mid_2h_bf16: *mut c_void,
    mid_1h_bf16: *mut c_void,
    f32_nchw_a: *mut f32,
    f32_nchw_b: *mut f32,
    lscratch: &LinearScratch,
) -> Result<()> {
    let s = h_grid * w_grid;
    let c2 = 2 * spec.hidden_features;
    let ch = spec.hidden_features;
    let stream = backend.compute_stream();

    exec_linear(
        backend,
        &spec.inverted_conv,
        base_ptr,
        x_bf16,
        b * s,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        mid_2h_bf16,
        lscratch,
    )?;
    dk_silu_bf16(mid_2h_bf16, mid_2h_bf16, (b * s * c2) as i64, stream);

    let w_f32 = (base_ptr as *const u8).add(spec.depth_w_f32_off) as *const f32;
    let b_f32 = spec
        .depth_b_f32_off
        .map(|o| (base_ptr as *const u8).add(o) as *const f32)
        .unwrap_or(std::ptr::null());

    if !spec.is_2d {
        dk_cast_bf16_to_f32(mid_2h_bf16, f32_nchw_b, (b * s * c2) as i64, stream);
        for bi in 0..b {
            dk_transpose_to_f32(
                (mid_2h_bf16 as *const u8).add(bi * s * c2 * 2) as *const c_void,
                f32_nchw_a.add(bi * c2 * s),
                s as i64,
                c2 as i64,
                1,
                stream,
            );
        }
        dk_conv1d_f32(
            f32_nchw_a, w_f32, b_f32, f32_nchw_b, b as i32, c2 as i32, s as i32, c2 as i32,
            s as i32, 3, 1, 1, 1, c2 as i32, 0, stream,
        );
        let mut conv_out = vec![0.0f32; b * c2 * s];
        backend.d2h_copy_sync(
            bytemuck::cast_slice_mut(&mut conv_out),
            f32_nchw_b as *const c_void,
        )?;
        backend.sync_compute()?;
        let mut gated = vec![0u16; b * s * ch];
        for bi in 0..b {
            let plane = &conv_out[bi * c2 * s..(bi + 1) * c2 * s];
            for ti in 0..s {
                let dst = &mut gated[(bi * s + ti) * ch..(bi * s + ti + 1) * ch];
                for c in 0..ch {
                    let u = plane[c * s + ti];
                    let g = plane[(ch + c) * s + ti];
                    let sg = g / (1.0 + (-g).exp());
                    dst[c] = bf16::from_f32(u * sg).to_bits();
                }
            }
        }
        backend.h2d_copy_sync(mid_1h_bf16, bytemuck::cast_slice(&gated))?;
    } else {
        let mut h_in = vec![0u16; b * s * c2];
        let mut dw = vec![0.0f32; c2 * 9];
        let mut db = vec![0.0f32; c2];
        backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut h_in), mid_2h_bf16)?;
        backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut dw), w_f32 as *const c_void)?;
        if !b_f32.is_null() {
            backend.d2h_copy_sync(bytemuck::cast_slice_mut(&mut db), b_f32 as *const c_void)?;
        }
        backend.sync_compute()?;
        let mut gated = vec![0u16; b * s * ch];
        for bi in 0..b {
            for y in 0..h_grid {
                for x in 0..w_grid {
                    let dst = &mut gated
                        [(bi * s + y * w_grid + x) * ch..(bi * s + y * w_grid + x + 1) * ch];
                    for c in 0..ch {
                        let mut acc_u = db[c];
                        let mut acc_g = db[ch + c];
                        for ky in 0..3isize {
                            let sy = y as isize + ky - 1;
                            if sy < 0 || sy >= h_grid as isize {
                                continue;
                            }
                            for kx in 0..3isize {
                                let sx = x as isize + kx - 1;
                                if sx < 0 || sx >= w_grid as isize {
                                    continue;
                                }
                                let k_idx = (ky as usize) * 3 + (kx as usize);
                                let in_base =
                                    (bi * s + (sy as usize) * w_grid + (sx as usize)) * c2;
                                acc_u +=
                                    bf16::from_bits(h_in[in_base + c]).to_f32() * dw[c * 9 + k_idx];
                                acc_g += bf16::from_bits(h_in[in_base + ch + c]).to_f32()
                                    * dw[(ch + c) * 9 + k_idx];
                            }
                        }
                        let sg = acc_g / (1.0 + (-acc_g).exp());
                        dst[c] = bf16::from_f32(acc_u * sg).to_bits();
                    }
                }
            }
        }
        backend.h2d_copy_sync(mid_1h_bf16, bytemuck::cast_slice(&gated))?;
    }

    exec_linear(
        backend,
        &spec.point_conv,
        base_ptr,
        mid_1h_bf16,
        b * s,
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

#[derive(Debug, Clone)]
struct SanaBlockSpec {
    scale_shift_off: usize, // `[6, D]` BF16
    attn1_qkv: LinearSpec,
    attn1_q_norm_off: Option<usize>,
    attn1_k_norm_off: Option<usize>,
    attn1_out: LinearSpec,
    attn2_q: LinearSpec,
    attn2_kv: LinearSpec,
    attn2_out: LinearSpec,
    ff: GluMbConvSpec,
}

pub struct SanaImageEngine {
    backend: Arc<CudaBackend>,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    hidden_size: usize,
    self_heads: usize,
    self_head_dim: usize,
    cross_heads: usize,
    cross_head_dim: usize,
    caption_in_dim: usize,
    depth: usize,
    has_quant: bool,
    max_mb_hidden: usize,

    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,
    patch_embed: LinearSpec,
    t_fc1: LinearSpec,
    t_fc2: LinearSpec,
    t_block_lin: LinearSpec,
    cap_fc1: LinearSpec,
    cap_fc2: LinearSpec,
    cap_norm_off: Option<usize>,
    final_scale_shift_off: usize,
    proj_out: LinearSpec,

    blocks: Vec<SanaBlockSpec>,
    streamer: BlockStreamer,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl SanaImageEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_archive_prefix(
            st,
            &[
                "transformer_blocks.0.ff.inverted_conv.conv.weight",
                "transformer_blocks.0.ff.inverted_conv.weight",
            ],
        );
        let patch_pfx = if st.contains(&format!("{pfx}patch_embed.proj.weight")) {
            format!("{pfx}patch_embed.proj")
        } else {
            format!("{pfx}pos_embed.proj")
        };
        let pm = st.meta(&format!("{patch_pfx}.weight"))?;
        let hidden_size = pm.shape[0];
        let in_channels = pm.shape[1];
        let patch_size = if pm.shape.len() == 4 { pm.shape[2] } else { 1 };

        let mut depth = 0usize;
        while st.contains(&format!(
            "{pfx}transformer_blocks.{depth}.scale_shift_table"
        )) {
            depth += 1;
        }
        if depth == 0 {
            bail!(
                "SanaImageEngine: 0 `transformer_blocks` found in {}",
                st.path().display()
            );
        }

        let a1_pfx = if st.contains(&format!("{pfx}transformer_blocks.0.attn1.to_q.weight")) {
            "attn1"
        } else {
            "attn"
        };
        let a2_pfx = if st.contains(&format!("{pfx}transformer_blocks.0.attn2.to_q.weight")) {
            "attn2"
        } else {
            "cross_attn"
        };
        let q1_m = st.meta(&format!("{pfx}transformer_blocks.0.{a1_pfx}.to_q.weight"))?;
        let self_inner = q1_m.shape[0];
        let self_head_dim =
            if st.contains(&format!("{pfx}transformer_blocks.0.{a1_pfx}.norm_q.weight")) {
                st.meta(&format!("{pfx}transformer_blocks.0.{a1_pfx}.norm_q.weight"))?
                    .shape[0]
            } else {
                32
            };
        let self_heads = self_inner / self_head_dim;

        let q2_m = st.meta(&format!("{pfx}transformer_blocks.0.{a2_pfx}.to_q.weight"))?;
        let cross_inner = q2_m.shape[0];
        let cross_head_dim = if cross_inner % 64 == 0 { 64 } else { 32 };
        let cross_heads = cross_inner / cross_head_dim;

        let mut stem = BlobBuilder::with_capacity(64 << 20);
        let pw_f32 = st.read_f32_vec(&format!("{patch_pfx}.weight"))?;
        let pw_bf16: Vec<bf16> = pw_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let pw_off = stem.push_aligned(bytemuck::cast_slice(&pw_bf16));
        let pb_off = if st.contains(&format!("{patch_pfx}.bias")) {
            Some(stem.push_aligned(&st.read_bf16_bytes(&format!("{patch_pfx}.bias"))?))
        } else {
            None
        };
        let patch_embed = LinearSpec {
            out_features: hidden_size,
            in_features: in_channels * patch_size * patch_size,
            encoding: LinearEncoding::Dense {
                dtype: DType::BF16,
                w_off: pw_off,
                bias_off: pb_off,
            },
        };

        let (t1_p, t2_p, tb_p) = if st.contains(&format!(
            "{pfx}time_embed.emb.timestep_embedder.linear_1.weight"
        )) {
            (
                format!("{pfx}time_embed.emb.timestep_embedder.linear_1"),
                format!("{pfx}time_embed.emb.timestep_embedder.linear_2"),
                format!("{pfx}time_embed.linear"),
            )
        } else {
            (
                format!("{pfx}t_embedder.mlp.0"),
                format!("{pfx}t_embedder.mlp.2"),
                format!("{pfx}t_block.1"),
            )
        };
        let t_fc1 = pack_linear(st, &t1_p, DType::BF16, None, &mut stem)?;
        let t_fc2 = pack_linear(st, &t2_p, DType::BF16, None, &mut stem)?;
        let t_block_lin = pack_linear(st, &tb_p, DType::BF16, None, &mut stem)?;

        let cap1_p = if st.contains(&format!("{pfx}caption_projection.linear_1.weight")) {
            format!("{pfx}caption_projection.linear_1")
        } else {
            format!("{pfx}y_embedder.y_proj.fc1")
        };
        let cap2_p = if st.contains(&format!("{pfx}caption_projection.linear_2.weight")) {
            format!("{pfx}caption_projection.linear_2")
        } else {
            format!("{pfx}y_embedder.y_proj.fc2")
        };
        let cap_fc1 = pack_linear(st, &cap1_p, DType::BF16, None, &mut stem)?;
        let cap_fc2 = pack_linear(st, &cap2_p, DType::BF16, None, &mut stem)?;
        let caption_in_dim = cap_fc1.in_features;
        let cap_norm_off = if st.contains(&format!("{pfx}caption_norm.weight")) {
            Some(stem.push_aligned(&st.read_bf16_bytes(&format!("{pfx}caption_norm.weight"))?))
        } else {
            None
        };

        let fst_key = if st.contains(&format!("{pfx}scale_shift_table")) {
            format!("{pfx}scale_shift_table")
        } else {
            format!("{pfx}final_layer.scale_shift_table")
        };
        let final_scale_shift_off = stem.push_aligned(&st.read_bf16_bytes(&fst_key)?);
        let pout_p = if st.contains(&format!("{pfx}proj_out.weight")) {
            format!("{pfx}proj_out")
        } else {
            format!("{pfx}final_layer.linear")
        };
        let proj_out = pack_linear(st, &pout_p, DType::BF16, None, &mut stem)?;
        let out_channels = proj_out.out_features / (patch_size * patch_size);
        let mut has_quant = t_fc1.needs_quant_scratch()
            || t_fc2.needs_quant_scratch()
            || t_block_lin.needs_quant_scratch()
            || cap_fc1.needs_quant_scratch()
            || cap_fc2.needs_quant_scratch()
            || proj_out.needs_quant_scratch();

        let stem_vmm = upload_vmm_blob(backend, &stem.finish_vec())?;

        let mut host_blobs = Vec::with_capacity(depth);
        let mut blocks = Vec::with_capacity(depth);
        let mut max_mb_hidden = hidden_size * 2;

        for i in 0..depth {
            let bp = format!("{pfx}transformer_blocks.{i}");
            let mut est = 65536usize + hidden_size * hidden_size * 12;
            for sub in [
                format!("{a1_pfx}.to_q"),
                format!("{a1_pfx}.to_k"),
                format!("{a1_pfx}.to_v"),
                format!("{a1_pfx}.to_out.0"),
                format!("{a2_pfx}.to_q"),
                format!("{a2_pfx}.to_k"),
                format!("{a2_pfx}.to_v"),
                format!("{a2_pfx}.to_out.0"),
            ] {
                let fp = format!("{bp}.{sub}");
                if st.contains(&format!("{fp}.weight")) {
                    est += estimate_packed_linear_bytes(st, &fp, DType::BF16)? + 512;
                }
            }
            let mut sink = BlobBuilder::with_capacity(est);
            let scale_shift_off =
                sink.push_aligned(&st.read_bf16_bytes(&format!("{bp}.scale_shift_table"))?);
            let attn1_qkv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.{a1_pfx}.to_q"),
                    &format!("{bp}.{a1_pfx}.to_k"),
                    &format!("{bp}.{a1_pfx}.to_v"),
                ],
                DType::BF16,
                &mut sink,
            )?;
            let attn1_q_norm_off =
                if st.contains(&format!("{bp}.{a1_pfx}.norm_q.weight")) {
                    Some(sink.push_aligned(
                        &st.read_bf16_bytes(&format!("{bp}.{a1_pfx}.norm_q.weight"))?,
                    ))
                } else {
                    None
                };
            let attn1_k_norm_off =
                if st.contains(&format!("{bp}.{a1_pfx}.norm_k.weight")) {
                    Some(sink.push_aligned(
                        &st.read_bf16_bytes(&format!("{bp}.{a1_pfx}.norm_k.weight"))?,
                    ))
                } else {
                    None
                };
            let attn1_out = pack_linear(
                st,
                &format!("{bp}.{a1_pfx}.to_out.0"),
                DType::BF16,
                None,
                &mut sink,
            )?;
            let attn2_q = pack_linear(
                st,
                &format!("{bp}.{a2_pfx}.to_q"),
                DType::BF16,
                None,
                &mut sink,
            )?;
            let attn2_kv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.{a2_pfx}.to_k"),
                    &format!("{bp}.{a2_pfx}.to_v"),
                ],
                DType::BF16,
                &mut sink,
            )?;
            let attn2_out = pack_linear(
                st,
                &format!("{bp}.{a2_pfx}.to_out.0"),
                DType::BF16,
                None,
                &mut sink,
            )?;
            let ff = pack_glumbconv(st, &format!("{bp}.ff"), &mut sink)?;
            max_mb_hidden = max_mb_hidden.max(ff.hidden_features);
            has_quant |= attn1_qkv.needs_quant_scratch()
                || attn1_out.needs_quant_scratch()
                || attn2_q.needs_quant_scratch()
                || attn2_kv.needs_quant_scratch()
                || attn2_out.needs_quant_scratch();

            host_blobs.push(sink.finish_vec());
            blocks.push(SanaBlockSpec {
                scale_shift_off,
                attn1_qkv,
                attn1_q_norm_off,
                attn1_k_norm_off,
                attn1_out,
                attn2_q,
                attn2_kv,
                attn2_out,
                ff,
            });
        }
        let headroom = (1024 << 20)
            .min(backend.vram_budget_bytes() / 4)
            .max(256 << 20);
        let streamer = BlockStreamer::build(backend, host_blobs, headroom)?;

        Ok(Self {
            backend: Arc::clone(backend),
            in_channels,
            out_channels,
            patch_size,
            hidden_size,
            self_heads,
            self_head_dim,
            cross_heads,
            cross_head_dim,
            caption_in_dim,
            depth,
            has_quant,
            max_mb_hidden,
            stem_vmm,
            stem_mirror: None,
            parked: false,
            patch_embed,
            t_fc1,
            t_fc2,
            t_block_lin,
            cap_fc1,
            cap_fc2,
            cap_norm_off,
            final_scale_shift_off,
            proj_out,
            blocks,
            streamer,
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
        self.caption_in_dim
    }
    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }
    pub fn total_blocks(&self) -> usize {
        self.depth
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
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
        let p = self.patch_size;
        let h_p = h_orig / p;
        let w_p = w_orig / p;
        let s_img = h_p * w_p;
        let d = self.hidden_size;
        let s_eff_txt = s_txt.max(1);
        let self_inner = self.self_heads * self.self_head_dim;
        let cross_inner = self.cross_heads * self.cross_head_dim;
        let max_rows = b * s_img.max(s_eff_txt);
        let max_k = (2 * self.max_mb_hidden).max(self.caption_in_dim).max(d);
        let max_n = (6 * d)
            .max(3 * self_inner.max(cross_inner))
            .max(2 * self.max_mb_hidden);
        let align = |v: usize| (v + 255) & !255;

        let mut cur = 0usize;
        let off_patch = cur;
        cur += align(b * s_img * self.patch_embed.in_features * 2);
        let off_x = cur;
        cur += align(b * s_img * d * 2);
        let off_cap = cur;
        cur += align(b * s_eff_txt * d * 2);
        let off_cap_tmp = cur;
        cur += align(b * s_eff_txt * self.cap_fc1.out_features * 2);
        let off_t_sin = cur;
        cur += align(b * 256 * 2);
        let off_t_emb = cur;
        cur += align(b * d * 2);
        let off_temb_6 = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_6 = cur;
        cur += align(b * 6 * d * 2);
        let off_norm = cur;
        cur += align(max_rows * d * 2);
        let off_shift_tmp = cur;
        cur += align(max_rows * d * 2);
        let off_qkv = cur;
        cur += align(max_rows * 3 * self_inner.max(cross_inner).max(d) * 2);
        let off_q = cur;
        cur += align(max_rows * self_inner.max(cross_inner) * 2);
        let off_k = cur;
        cur += align(max_rows * self_inner.max(cross_inner) * 2);
        let off_v = cur;
        cur += align(max_rows * self_inner.max(cross_inner) * 2);
        let off_attn = cur;
        cur += align(max_rows * self_inner.max(cross_inner) * 2);
        let off_proj = cur;
        cur += align(max_rows * d * 2);
        let off_mb_2h = cur;
        cur += align(b * s_img * 2 * self.max_mb_hidden * 2);
        let off_mb_1h = cur;
        cur += align(b * s_img * self.max_mb_hidden * 2);
        let off_f32_a = cur;
        cur += align(b * s_img * 2 * self.max_mb_hidden * 4);
        let off_f32_b = cur;
        cur += align(b * s_img * 2 * self.max_mb_hidden * 4);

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
        let stem_base = self.stem_vmm.as_ptr();
        let stream = self.backend.compute_stream();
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
        dk_patchify_3d_ex_to_bf16(
            x_dev,
            s_base.add(off_patch) as *mut c_void,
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
        let x_buf = s_base.add(off_x) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.patch_embed,
            stem_base,
            s_base.add(off_patch) as *const c_void,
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

        let cap_buf = s_base.add(off_cap) as *mut c_void;
        if s_txt > 0 && !context_bf16_dev.is_null() {
            let cap_tmp = s_base.add(off_cap_tmp) as *mut c_void;
            exec_linear(
                &self.backend,
                &self.cap_fc1,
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
                cap_tmp,
                &lscratch,
            )?;
            dk_gelu_tanh_bf16(
                cap_tmp,
                cap_tmp,
                (b * s_txt * self.cap_fc1.out_features) as i64,
                stream,
            );
            exec_linear(
                &self.backend,
                &self.cap_fc2,
                stem_base,
                cap_tmp,
                b * s_txt,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                cap_buf,
                &lscratch,
            )?;
            if let Some(cn_off) = self.cap_norm_off {
                dk_rms_norm_bf16(
                    cap_buf,
                    (stem_base as *const u8).add(cn_off) as *const c_void,
                    cap_buf,
                    (b * s_txt) as i64,
                    d as i64,
                    1e-6,
                    0,
                    stream,
                );
            }
        } else {
            dinkster_hal::memset_async(cap_buf, 0, b * s_eff_txt * d * 2, stream)?;
        }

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
        let t_emb = s_base.add(off_t_emb) as *mut c_void;
        let temb_6 = s_base.add(off_temb_6) as *mut c_void;
        let mod_6 = s_base.add(off_mod_6);
        exec_linear(
            &self.backend,
            &self.t_fc1,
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
            mod_6 as *mut c_void,
            &lscratch,
        )?;
        dk_silu_bf16(
            mod_6 as *const c_void,
            mod_6 as *mut c_void,
            (b * d) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.t_fc2,
            stem_base,
            mod_6 as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            t_emb,
            &lscratch,
        )?;
        dk_silu_bf16(t_emb, mod_6 as *mut c_void, (b * d) as i64, stream);
        exec_linear(
            &self.backend,
            &self.t_block_lin,
            stem_base,
            mod_6 as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            temb_6,
            &lscratch,
        )?;

        let blocks_ref = &self.blocks;
        let self_heads = self.self_heads;
        let self_hd = self.self_head_dim;
        let cross_heads = self.cross_heads;
        let cross_hd = self.cross_head_dim;

        self.streamer.run_all(None, |blk_idx, blk_ptr, be_ref| {
            let b_stream = be_ref.compute_stream();
            let blk = &blocks_ref[blk_idx];
            let norm_ptr = s_base.add(off_norm) as *mut c_void;
            let shift_tmp = s_base.add(off_shift_tmp) as *mut c_void;
            let qkv_ptr = s_base.add(off_qkv) as *mut c_void;
            let q_ptr = s_base.add(off_q) as *mut c_void;
            let k_ptr = s_base.add(off_k) as *mut c_void;
            let v_ptr = s_base.add(off_v) as *mut c_void;
            let attn_ptr = s_base.add(off_attn) as *mut c_void;
            let proj_ptr = s_base.add(off_proj) as *mut c_void;

            dk_copy_2d_strided_bf16(
                temb_6,
                (6 * d) as i64,
                (6 * d) as i64,
                mod_6 as *mut c_void,
                (6 * d) as i64,
                (6 * d) as i64,
                b as i32,
                1,
                (6 * d) as i32,
                b_stream,
            );
            let tbl_ptr = (blk_ptr as *const u8).add(blk.scale_shift_off) as *const c_void;
            for bi in 0..b {
                dk_add_inplace_bf16(
                    mod_6.add(bi * 6 * d * 2) as *mut c_void,
                    tbl_ptr,
                    (6 * d) as i64,
                    b_stream,
                );
            }

            exec_rms_adaln_sana_bf16(
                x_buf,
                mod_6.add(d * 2) as *const c_void,
                mod_6 as *const c_void,
                6 * d,
                norm_ptr,
                shift_tmp,
                b,
                s_img,
                d,
                1e-6,
                b_stream,
            );

            exec_linear(
                be_ref,
                &blk.attn1_qkv,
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
                qkv_ptr,
                &lscratch,
            )?;
            for (comp, dst) in [(0usize, q_ptr), (1usize, k_ptr), (2usize, v_ptr)] {
                dk_copy_2d_strided_bf16(
                    (qkv_ptr as *const u8).add(comp * self_inner * 2) as *const c_void,
                    (s_img * 3 * self_inner) as i64,
                    (3 * self_inner) as i64,
                    dst,
                    (s_img * self_inner) as i64,
                    self_inner as i64,
                    b as i32,
                    s_img as i32,
                    self_inner as i32,
                    b_stream,
                );
            }
            if let Some(qn) = blk.attn1_q_norm_off {
                dk_rms_norm_bf16(
                    q_ptr,
                    (blk_ptr as *const u8).add(qn) as *const c_void,
                    q_ptr,
                    (b * s_img * self_heads) as i64,
                    self_hd as i64,
                    1e-6,
                    0,
                    b_stream,
                );
            }
            if let Some(kn) = blk.attn1_k_norm_off {
                dk_rms_norm_bf16(
                    k_ptr,
                    (blk_ptr as *const u8).add(kn) as *const c_void,
                    k_ptr,
                    (b * s_img * self_heads) as i64,
                    self_hd as i64,
                    1e-6,
                    0,
                    b_stream,
                );
            }
            exec_lite_linear_attn_bf16(
                be_ref, q_ptr, k_ptr, v_ptr, attn_ptr, b, s_img, self_heads, self_hd,
            )?;
            exec_linear(
                be_ref,
                &blk.attn1_out,
                blk_ptr,
                attn_ptr,
                b * s_img,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                proj_ptr,
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                x_buf,
                proj_ptr,
                (s_img * d) as i64,
                d as i64,
                mod_6.add(2 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_img as i32,
                d as i32,
                b_stream,
            );

            // `attn2` (Cross-attention to caption tokens)
            exec_linear(
                be_ref,
                &blk.attn2_q,
                blk_ptr,
                x_buf,
                b * s_img,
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
            exec_linear(
                be_ref,
                &blk.attn2_kv,
                blk_ptr,
                cap_buf,
                b * s_eff_txt,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ptr,
                &lscratch,
            )?;
            for (comp, dst) in [(0usize, k_ptr), (1usize, v_ptr)] {
                dk_copy_2d_strided_bf16(
                    (qkv_ptr as *const u8).add(comp * cross_inner * 2) as *const c_void,
                    (s_eff_txt * 2 * cross_inner) as i64,
                    (2 * cross_inner) as i64,
                    dst,
                    (s_eff_txt * cross_inner) as i64,
                    cross_inner as i64,
                    b as i32,
                    s_eff_txt as i32,
                    cross_inner as i32,
                    b_stream,
                );
            }
            flash_attn_bf16_checked(
                q_ptr,
                s_img * cross_inner,
                cross_inner,
                k_ptr,
                s_eff_txt * cross_inner,
                cross_inner,
                v_ptr,
                s_eff_txt * cross_inner,
                cross_inner,
                attn_ptr,
                b,
                s_img,
                s_eff_txt,
                cross_heads,
                cross_heads,
                cross_hd,
                false,
                b_stream,
            )?;
            exec_linear(
                be_ref,
                &blk.attn2_out,
                blk_ptr,
                attn_ptr,
                b * s_img,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::AddResidual,
                x_buf,
                std::ptr::null(),
                std::ptr::null(),
                x_buf,
                &lscratch,
            )?;

            exec_rms_adaln_sana_bf16(
                x_buf,
                mod_6.add(4 * d * 2) as *const c_void,
                mod_6.add(3 * d * 2) as *const c_void,
                6 * d,
                norm_ptr,
                shift_tmp,
                b,
                s_img,
                d,
                1e-6,
                b_stream,
            );
            exec_glumbconv_bf16(
                be_ref,
                &blk.ff,
                blk_ptr,
                norm_ptr,
                proj_ptr,
                b,
                h_p,
                w_p,
                s_base.add(off_mb_2h) as *mut c_void,
                s_base.add(off_mb_1h) as *mut c_void,
                s_base.add(off_f32_a) as *mut f32,
                s_base.add(off_f32_b) as *mut f32,
                &lscratch,
            )?;
            dk_gated_residual_adaln_bf16(
                x_buf,
                proj_ptr,
                (s_img * d) as i64,
                d as i64,
                mod_6.add(5 * d * 2) as *const c_void,
                (6 * d) as i64,
                0,
                std::ptr::null(),
                1,
                b as i32,
                s_img as i32,
                d as i32,
                b_stream,
            );
            Ok(())
        })?;

        let ftbl = (stem_base as *const u8).add(self.final_scale_shift_off) as *const c_void;
        dk_copy_2d_strided_bf16(
            ftbl,
            0,
            (2 * d) as i64,
            mod_6 as *mut c_void,
            (2 * d) as i64,
            (2 * d) as i64,
            b as i32,
            1,
            (2 * d) as i32,
            stream,
        );
        for bi in 0..b {
            let te_bi = (t_emb as *const u8).add(bi * d * 2) as *const c_void;
            dk_add_inplace_bf16(
                mod_6.add(bi * 2 * d * 2) as *mut c_void,
                te_bi,
                d as i64,
                stream,
            );
            dk_add_inplace_bf16(
                mod_6.add((bi * 2 * d + d) * 2) as *mut c_void,
                te_bi,
                d as i64,
                stream,
            );
        }
        let norm_ptr = s_base.add(off_norm) as *mut c_void;
        let shift_tmp = s_base.add(off_shift_tmp) as *mut c_void;
        exec_rms_adaln_sana_bf16(
            x_buf,
            mod_6.add(d * 2) as *const c_void,
            mod_6 as *const c_void,
            2 * d,
            norm_ptr,
            shift_tmp,
            b,
            s_img,
            d,
            1e-6,
            stream,
        );
        let patch_out = s_base.add(off_patch) as *mut c_void;
        exec_linear(
            &self.backend,
            &self.proj_out,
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
            patch_out,
            &lscratch,
        )?;
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            patch_out,
            (s_img * self.proj_out.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            1,
            h_p as i32,
            w_p as i32,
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

impl ParkableStage for SanaImageEngine {
    fn stage_name(&self) -> &str {
        "sana_dit"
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
        freed += park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self
            .streamer
            .resume_from_pinned_host(headroom_bytes.max(512 << 20))?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 5. `StableCascadeEngine` (`StageC` Text-to-Prior & `StageB` Prior-to-Latent)
// ============================================================================

#[derive(Debug, Clone)]
enum CascadeOpSpec {
    ResBlock {
        c: usize,
        c_skip: usize,
        dw_w_f32_off: usize,
        dw_b_f32_off: Option<usize>,
        fc1: DenseMatSpec,
        grn_gamma_f32_off: usize,
        grn_beta_f32_off: usize,
        fc2: DenseMatSpec,
    },
    TimestepBlock {
        c: usize,
        mappers: Vec<DenseMatSpec>,
    },
    AttnBlock {
        c: usize,
        nhead: usize,
        kv_mapper: DenseMatSpec,
        to_q: DenseMatSpec,
        to_k: DenseMatSpec,
        to_v: DenseMatSpec,
        out_proj: DenseMatSpec,
    },
}

#[derive(Debug, Clone)]
enum CascadeScalerKind {
    Identity,
    DownConvStride2(Conv2dNhwcSpec),
    DownConv1x1 {
        conv: Conv2dNhwcSpec,
    },
    UpConvTranspose2x2 {
        w_f32_off: usize,
        b_f32_off: Option<usize>,
        c_in: usize,
        c_out: usize,
    },
    UpConv1x1 {
        conv: Conv2dNhwcSpec,
    },
}

pub struct StableCascadeEngine {
    backend: Arc<CudaBackend>,
    is_stage_b: bool,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    c_cond: usize,
    c_clip_seq: usize,
    c_hidden: Vec<usize>,
    weights_vmm: VmmAllocation,
    weights_mirror: Option<(PinnedHostBuffer, usize)>,
    parked: bool,

    embed_conv: Conv2dNhwcSpec,
    clf_conv: Conv2dNhwcSpec,
    clip_txt_mapper: Option<DenseMatSpec>,
    clip_txt_pooled_mapper: Option<DenseMatSpec>,
    clip_img_mapper: Option<DenseMatSpec>,
    clip_mapper_b: Option<DenseMatSpec>,
    effnet_c0: Option<Conv2dNhwcSpec>,
    effnet_c2: Option<Conv2dNhwcSpec>,
    effnet_latent: Option<(Vec<f32>, [usize; 4])>,

    down_scalers: Vec<CascadeScalerKind>,
    down_levels: Vec<Vec<CascadeOpSpec>>,
    down_repeats: Vec<Vec<Conv2dNhwcSpec>>,
    up_scalers: Vec<CascadeScalerKind>,
    up_levels: Vec<Vec<CascadeOpSpec>>,
    up_repeats: Vec<Vec<Conv2dNhwcSpec>>,

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl StableCascadeEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_archive_prefix(st, &["embedding.1.weight", "clf.1.weight"]);
        if !st.contains(&format!("{pfx}embedding.1.weight")) {
            bail!(
                "StableCascadeEngine: missing `embedding.1.weight` in {}",
                st.path().display()
            );
        }
        let is_stage_b = st.contains(&format!("{pfx}effnet_mapper.0.weight"));
        let patch_size = if is_stage_b { 2usize } else { 1usize };
        let emb_m = st.meta(&format!("{pfx}embedding.1.weight"))?;
        let in_channels = emb_m.shape[1] / (patch_size * patch_size);
        let clf_m = st.meta(&format!("{pfx}clf.1.weight"))?;
        let out_channels = clf_m.shape[0] / (patch_size * patch_size);

        let mut builder = BlobBuilder::with_capacity(512 << 20);
        let embed_conv = pack_conv2d_nhwc_bf16(st, &format!("{pfx}embedding.1"), &mut builder)?;
        let clf_conv = pack_conv2d_nhwc_bf16(st, &format!("{pfx}clf.1"), &mut builder)?;

        let c_clip_seq = 4usize;
        let (
            c_cond,
            clip_txt_mapper,
            clip_txt_pooled_mapper,
            clip_img_mapper,
            clip_mapper_b,
            effnet_c0,
            effnet_c2,
        ) = if is_stage_b {
            let cm = pack_dense_mat(st, &format!("{pfx}clip_mapper"), &mut builder)?;
            let c_cond = cm.out_features / c_clip_seq;
            let ec0 = pack_conv2d_nhwc_bf16(st, &format!("{pfx}effnet_mapper.0"), &mut builder)?;
            let ec2 = pack_conv2d_nhwc_bf16(st, &format!("{pfx}effnet_mapper.2"), &mut builder)?;
            (c_cond, None, None, None, Some(cm), Some(ec0), Some(ec2))
        } else {
            let tm = pack_dense_mat(st, &format!("{pfx}clip_txt_mapper"), &mut builder)?;
            let tpm = pack_dense_mat(st, &format!("{pfx}clip_txt_pooled_mapper"), &mut builder)?;
            let im = pack_dense_mat(st, &format!("{pfx}clip_img_mapper"), &mut builder)?;
            (
                tm.out_features,
                Some(tm),
                Some(tpm),
                Some(im),
                None,
                None,
                None,
            )
        };

        let pack_attn_qkv = |ap: &str,
                             c: usize,
                             b: &mut BlobBuilder|
         -> Result<(DenseMatSpec, DenseMatSpec, DenseMatSpec)> {
            if st.contains(&format!("{ap}.to_q.weight")) {
                Ok((
                    pack_dense_mat(st, &format!("{ap}.to_q"), b)?,
                    pack_dense_mat(st, &format!("{ap}.to_k"), b)?,
                    pack_dense_mat(st, &format!("{ap}.to_v"), b)?,
                ))
            } else {
                let w_all = st.read_f32_vec(&format!("{ap}.in_proj_weight"))?;
                let b_all = st.read_f32_vec(&format!("{ap}.in_proj_bias"))?;
                let mk = |idx: usize, bld: &mut BlobBuilder| -> DenseMatSpec {
                    let w_s: Vec<bf16> = w_all[idx * c * c..(idx + 1) * c * c]
                        .iter()
                        .map(|&v| bf16::from_f32(v))
                        .collect();
                    let w_off = bld.push_pod(&w_s);
                    let b_off = bld.push_pod(&b_all[idx * c..(idx + 1) * c]);
                    DenseMatSpec {
                        in_features: c,
                        out_features: c,
                        w_bf16_off: w_off,
                        bias_f32_off: Some(b_off),
                    }
                };
                Ok((mk(0, b), mk(1, b), mk(2, b)))
            }
        };

        let pack_level_ops =
            |lvl_pfx: &str, b: &mut BlobBuilder| -> Result<(usize, Vec<CascadeOpSpec>)> {
                let mut ops = Vec::new();
                let mut bi = 0usize;
                let mut level_c = 0usize;
                loop {
                    let bp = format!("{lvl_pfx}.{bi}");
                    if st.contains(&format!("{bp}.depthwise.weight")) {
                        let dm = st.meta(&format!("{bp}.depthwise.weight"))?;
                        let c = dm.shape[0];
                        level_c = c;
                        let dw_f32 = st.read_f32_vec(&format!("{bp}.depthwise.weight"))?;
                        let dw_w_f32_off = b.push_pod(&dw_f32);
                        let dw_b_f32_off = if st.contains(&format!("{bp}.depthwise.bias")) {
                            Some(b.push_pod(&st.read_f32_vec(&format!("{bp}.depthwise.bias"))?))
                        } else {
                            None
                        };
                        let fc1 = pack_dense_mat(st, &format!("{bp}.channelwise.0"), b)?;
                        let c_skip = fc1.in_features - c;
                        let grn_gamma_f32_off =
                            b.push_pod(&st.read_f32_vec(&format!("{bp}.channelwise.2.gamma"))?);
                        let grn_beta_f32_off =
                            b.push_pod(&st.read_f32_vec(&format!("{bp}.channelwise.2.beta"))?);
                        let fc2 = pack_dense_mat(st, &format!("{bp}.channelwise.4"), b)?;
                        ops.push(CascadeOpSpec::ResBlock {
                            c,
                            c_skip,
                            dw_w_f32_off,
                            dw_b_f32_off,
                            fc1,
                            grn_gamma_f32_off,
                            grn_beta_f32_off,
                            fc2,
                        });
                    } else if st.contains(&format!("{bp}.mapper.weight")) {
                        let m0 = pack_dense_mat(st, &format!("{bp}.mapper"), b)?;
                        let c = m0.out_features / 2;
                        level_c = c;
                        let mut mappers = vec![m0];
                        if st.contains(&format!("{bp}.mapper_sca.weight")) {
                            mappers.push(pack_dense_mat(st, &format!("{bp}.mapper_sca"), b)?);
                        }
                        if st.contains(&format!("{bp}.mapper_crp.weight")) {
                            mappers.push(pack_dense_mat(st, &format!("{bp}.mapper_crp"), b)?);
                        }
                        ops.push(CascadeOpSpec::TimestepBlock { c, mappers });
                    } else if st.contains(&format!("{bp}.kv_mapper.1.weight")) {
                        let kv_mapper = pack_dense_mat(st, &format!("{bp}.kv_mapper.1"), b)?;
                        let c = kv_mapper.out_features;
                        level_c = c;
                        let ap = format!("{bp}.attention.attn");
                        let (to_q, to_k, to_v) = pack_attn_qkv(&ap, c, b)?;
                        let out_proj = pack_dense_mat(st, &format!("{ap}.out_proj"), b)?;
                        let nhead = if c % 64 == 0 { c / 64 } else { 20 };
                        ops.push(CascadeOpSpec::AttnBlock {
                            c,
                            nhead,
                            kv_mapper,
                            to_q,
                            to_k,
                            to_v,
                            out_proj,
                        });
                    } else {
                        break;
                    }
                    bi += 1;
                }
                Ok((level_c, ops))
            };

        let mut num_levels = 0usize;
        while st.contains(&format!("{pfx}down_blocks.{num_levels}.0.depthwise.weight")) {
            num_levels += 1;
        }
        let mut c_hidden = Vec::with_capacity(num_levels);
        let mut down_scalers = Vec::with_capacity(num_levels);
        let mut down_levels = Vec::with_capacity(num_levels);
        let mut down_repeats = Vec::with_capacity(num_levels);

        for i in 0..num_levels {
            if i == 0 {
                down_scalers.push(CascadeScalerKind::Identity);
            } else if st.contains(&format!("{pfx}down_downscalers.{i}.1.weight")) {
                let cv = pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}down_downscalers.{i}.1"),
                    &mut builder,
                )?;
                down_scalers.push(CascadeScalerKind::DownConvStride2(cv));
            } else if st.contains(&format!("{pfx}down_downscalers.{i}.1.blocks.0.weight")) {
                let cv = pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}down_downscalers.{i}.1.blocks.0"),
                    &mut builder,
                )?;
                down_scalers.push(CascadeScalerKind::DownConv1x1 { conv: cv });
            } else {
                down_scalers.push(CascadeScalerKind::Identity);
            }
            let (lc, ops) = pack_level_ops(&format!("{pfx}down_blocks.{i}"), &mut builder)?;
            c_hidden.push(lc);
            down_levels.push(ops);
            let mut reps = Vec::new();
            let mut ri = 0usize;
            while st.contains(&format!("{pfx}down_repeat_mappers.{i}.{ri}.weight")) {
                reps.push(pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}down_repeat_mappers.{i}.{ri}"),
                    &mut builder,
                )?);
                ri += 1;
            }
            down_repeats.push(reps);
        }

        let mut up_scalers = Vec::with_capacity(num_levels);
        let mut up_levels = Vec::with_capacity(num_levels);
        let mut up_repeats = Vec::with_capacity(num_levels);
        for i in 0..num_levels {
            let (_lc, ops) = pack_level_ops(&format!("{pfx}up_blocks.{i}"), &mut builder)?;
            up_levels.push(ops);
            let mut reps = Vec::new();
            let mut ri = 0usize;
            while st.contains(&format!("{pfx}up_repeat_mappers.{i}.{ri}.weight")) {
                reps.push(pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}up_repeat_mappers.{i}.{ri}"),
                    &mut builder,
                )?);
                ri += 1;
            }
            up_repeats.push(reps);
            if st.contains(&format!("{pfx}up_upscalers.{i}.1.weight")) {
                let wm = st.meta(&format!("{pfx}up_upscalers.{i}.1.weight"))?;
                let c_in_u = wm.shape[0];
                let c_out_u = wm.shape[1];
                let wf = st.read_f32_vec(&format!("{pfx}up_upscalers.{i}.1.weight"))?;
                let w_f32_off = builder.push_pod(&wf);
                let b_f32_off = if st.contains(&format!("{pfx}up_upscalers.{i}.1.bias")) {
                    Some(
                        builder
                            .push_pod(&st.read_f32_vec(&format!("{pfx}up_upscalers.{i}.1.bias"))?),
                    )
                } else {
                    None
                };
                up_scalers.push(CascadeScalerKind::UpConvTranspose2x2 {
                    w_f32_off,
                    b_f32_off,
                    c_in: c_in_u,
                    c_out: c_out_u,
                });
            } else if st.contains(&format!("{pfx}up_upscalers.{i}.1.blocks.1.weight")) {
                let cv = pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}up_upscalers.{i}.1.blocks.1"),
                    &mut builder,
                )?;
                up_scalers.push(CascadeScalerKind::UpConv1x1 { conv: cv });
            } else {
                up_scalers.push(CascadeScalerKind::Identity);
            }
        }

        let weights_vmm = upload_vmm_blob(backend, &builder.finish_vec())?;
        Ok(Self {
            backend: Arc::clone(backend),
            is_stage_b,
            in_channels,
            out_channels,
            patch_size,
            c_cond,
            c_clip_seq,
            c_hidden,
            weights_vmm,
            weights_mirror: None,
            parked: false,
            embed_conv,
            clf_conv,
            clip_txt_mapper,
            clip_txt_pooled_mapper,
            clip_img_mapper,
            clip_mapper_b,
            effnet_c0,
            effnet_c2,
            effnet_latent: None,
            down_scalers,
            down_levels,
            down_repeats,
            up_scalers,
            up_levels,
            up_repeats,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn is_stage_b(&self) -> bool {
        self.is_stage_b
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
        if self.is_stage_b {
            self.clip_mapper_b
                .as_ref()
                .map(|m| m.in_features)
                .unwrap_or(1280)
        } else {
            self.clip_txt_mapper
                .as_ref()
                .map(|m| m.in_features)
                .unwrap_or(1280)
        }
    }
    pub fn total_blocks(&self) -> usize {
        self.down_levels.iter().map(|v| v.len()).sum::<usize>()
            + self.up_levels.iter().map(|v| v.len()).sum::<usize>()
    }
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn set_stage_b_effnet(&mut self, effnet_f32: Vec<f32>, shape: [usize; 4]) {
        self.effnet_latent = Some((effnet_f32, shape));
    }
    pub fn clear_stage_b_effnet(&mut self) {
        self.effnet_latent = None;
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    fn gen_r_embed_bf16(r_vals: &[f32], num_chunks: usize) -> Vec<bf16> {
        let c_r = 64usize;
        let half = c_r / 2;
        let step = (10000.0f32).ln() / ((half - 1) as f32);
        let mut out = Vec::with_capacity(r_vals.len() * num_chunks * c_r);
        for &rv in r_vals {
            for chunk_i in 0..num_chunks {
                let r_scaled = if chunk_i == 0 { rv * 10000.0 } else { 0.0 };
                for i in 0..half {
                    let freq = (-(i as f32) * step).exp();
                    out.push(bf16::from_f32((r_scaled * freq).sin()));
                }
                for i in 0..half {
                    let freq = (-(i as f32) * step).exp();
                    out.push(bf16::from_f32((r_scaled * freq).cos()));
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_host_f32(
        &mut self,
        x_nchw_f32: &[f32],
        b: usize,
        h_orig: usize,
        w_orig: usize,
        r_timesteps: &[f32],
        clip_txt_f32: &[f32],
        s_txt: usize,
        clip_pooled_f32: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        if self.parked {
            self.resume_on_gpu(512 << 20)?;
        }
        let p = self.patch_size;
        let mut h = h_orig / p;
        let mut w = w_orig / p;
        let max_c = self.c_hidden.iter().copied().max().unwrap_or(2048);
        let max_hw = h * w;
        let s_clip_tot = if self.is_stage_b {
            self.c_clip_seq
        } else {
            s_txt.max(1) + 2 * self.c_clip_seq
        };

        let align = |v: usize| (v + 255) & !255;
        let mut cur = 0usize;
        let off_cur = cur;
        cur += align(b * max_hw * max_c * 2);
        let off_tmp1 = cur;
        cur += align(b * max_hw * (max_c * 4) * 2);
        let off_tmp2 = cur;
        cur += align(b * max_hw * (max_c * 4) * 2);
        let off_im2col = cur;
        cur += align(IM2COL_TILE_CAP_BYTES.max(8 << 20));
        let off_clip = cur;
        cur += align(b * s_clip_tot.max(16) * self.c_cond * 2);
        let off_clip_in = cur;
        cur += align(b * (s_txt.max(16)) * 2048 * 2);
        let off_r_emb = cur;
        cur += align(b * 3 * 64 * 2);
        let off_ab = cur;
        cur += align(b * max_c.max(self.c_cond * self.c_clip_seq) * 4);
        let off_q = cur;
        cur += align(b * max_hw * max_c * 2);
        let off_k = cur;
        cur += align(b * (max_hw + s_clip_tot) * max_c * 2);
        let off_v = cur;
        cur += align(b * (max_hw + s_clip_tot) * max_c * 2);

        let mut skip_offs = Vec::with_capacity(self.c_hidden.len());
        for &lc in &self.c_hidden {
            skip_offs.push(cur);
            cur += align(b * max_hw * lc * 2);
        }

        let s_base = self.ensure_scratch(cur)?;
        let w_base = self.weights_vmm.as_ptr() as *const u8;
        let be = Arc::clone(&self.backend);
        let stream = be.compute_stream();

        unsafe {
            let c_unshuf = self.in_channels * p * p;
            let mut unshuf_nhwc = vec![0u16; b * h * w * c_unshuf];
            for bi in 0..b {
                for y in 0..h {
                    for x in 0..w {
                        let dst = &mut unshuf_nhwc[((bi * h + y) * w + x) * c_unshuf
                            ..((bi * h + y) * w + x + 1) * c_unshuf];
                        for ci in 0..self.in_channels {
                            for ry in 0..p {
                                for rx in 0..p {
                                    let sy = y * p + ry;
                                    let sx = x * p + rx;
                                    let ch_out = (ci * p + ry) * p + rx;
                                    let v = x_nchw_f32[((bi * self.in_channels + ci) * h_orig
                                        + sy)
                                        * w_orig
                                        + sx];
                                    dst[ch_out] = bf16::from_f32(v).to_bits();
                                }
                            }
                        }
                    }
                }
            }
            let x_cur = s_base.add(off_cur) as *mut c_void;
            let tmp1 = s_base.add(off_tmp1) as *mut c_void;
            let tmp2 = s_base.add(off_tmp2) as *mut c_void;
            let im2col = s_base.add(off_im2col) as *mut c_void;
            be.h2d_copy_sync(tmp1, bytemuck::cast_slice(&unshuf_nhwc))?;
            exec_conv2d_nhwc_bf16(
                &be,
                &self.embed_conv,
                w_base,
                tmp1,
                im2col,
                x_cur,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
            let ln_no_affine = |buf: *const c_void, dst: *mut c_void, rows: usize, c: usize| {
                dk_layernorm_adaln_bf16(
                    buf,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    dst,
                    1,
                    rows as i32,
                    c as i32,
                    1e-6,
                    stream,
                );
            };
            ln_no_affine(x_cur, x_cur, b * h * w, self.c_hidden[0]);

            if self.is_stage_b {
                if let (Some(ref ec0), Some(ref ec2)) = (&self.effnet_c0, &self.effnet_c2) {
                    let eff_nhwc = if let Some((ref ef, sh)) = self.effnet_latent {
                        let (eb, ec, eh, ew) = (sh[0], sh[1], sh[2], sh[3]);
                        let mut out_e = vec![0u16; b * h * w * ec];
                        for bi in 0..b {
                            let sb = bi.min(eb - 1);
                            for oy in 0..h {
                                let sy = if h > 1 {
                                    oy as f32 * (eh.saturating_sub(1) as f32) / ((h - 1) as f32)
                                } else {
                                    0.0
                                };
                                let y0 = sy.floor() as usize;
                                let y1 = (y0 + 1).min(eh - 1);
                                let wy = sy - y0 as f32;
                                for ox in 0..w {
                                    let sx = if w > 1 {
                                        ox as f32 * (ew.saturating_sub(1) as f32) / ((w - 1) as f32)
                                    } else {
                                        0.0
                                    };
                                    let x0 = sx.floor() as usize;
                                    let x1 = (x0 + 1).min(ew - 1);
                                    let wx = sx - x0 as f32;
                                    let dst = &mut out_e[((bi * h + oy) * w + ox) * ec
                                        ..((bi * h + oy) * w + ox + 1) * ec];
                                    for ci in 0..ec {
                                        let pl = &ef[(sb * ec + ci) * eh * ew
                                            ..(sb * ec + ci + 1) * eh * ew];
                                        let v = pl[y0 * ew + x0] * (1.0 - wy) * (1.0 - wx)
                                            + pl[y0 * ew + x1] * (1.0 - wy) * wx
                                            + pl[y1 * ew + x0] * wy * (1.0 - wx)
                                            + pl[y1 * ew + x1] * wy * wx;
                                        dst[ci] = bf16::from_f32(v).to_bits();
                                    }
                                }
                            }
                        }
                        out_e
                    } else {
                        vec![0u16; b * h * w * ec0.c_in]
                    };
                    be.h2d_copy_sync(tmp1, bytemuck::cast_slice(&eff_nhwc))?;
                    exec_conv2d_nhwc_bf16(
                        &be,
                        ec0,
                        w_base,
                        tmp1,
                        im2col,
                        tmp2,
                        std::ptr::null(),
                        0.0,
                        b,
                        h,
                        w,
                        h,
                        w,
                        1,
                        1,
                        0,
                        0,
                    )?;
                    dk_gelu_exact_bf16(tmp2, tmp2, (b * h * w * ec0.c_out) as i64, stream);
                    exec_conv2d_nhwc_bf16(
                        &be,
                        ec2,
                        w_base,
                        tmp2,
                        im2col,
                        tmp1,
                        std::ptr::null(),
                        0.0,
                        b,
                        h,
                        w,
                        h,
                        w,
                        1,
                        1,
                        0,
                        0,
                    )?;
                    ln_no_affine(tmp1, tmp1, b * h * w, self.c_hidden[0]);
                    dk_add_inplace_bf16(x_cur, tmp1, (b * h * w * self.c_hidden[0]) as i64, stream);
                }
            }

            let num_r_chunks = if self.is_stage_b { 2 } else { 3 };
            let mut r_b = Vec::with_capacity(b);
            for bi in 0..b {
                r_b.push(r_timesteps[bi.min(r_timesteps.len() - 1)]);
            }
            let r_bf16 = Self::gen_r_embed_bf16(&r_b, num_r_chunks);
            let r_dev = s_base.add(off_r_emb) as *mut c_void;
            be.h2d_copy_sync(r_dev, bytemuck::cast_slice(&r_bf16))?;

            let clip_dev = s_base.add(off_clip) as *mut c_void;
            let clip_in = s_base.add(off_clip_in) as *mut c_void;
            if self.is_stage_b {
                let cm = self.clip_mapper_b.as_ref().unwrap();
                let mut pool_b = vec![bf16::ZERO; b * cm.in_features];
                if let Some(pf) = clip_pooled_f32 {
                    for (i, &v) in pf.iter().take(pool_b.len()).enumerate() {
                        pool_b[i] = bf16::from_f32(v);
                    }
                }
                be.h2d_copy_sync(clip_in, bytemuck::cast_slice(&pool_b))?;
                exec_dense_mat_bf16(&be, cm, w_base, clip_in, clip_dev, std::ptr::null(), 0.0, b)?;
                ln_no_affine(clip_dev, clip_dev, b * self.c_clip_seq, self.c_cond);
            } else {
                let tm = self.clip_txt_mapper.as_ref().unwrap();
                let tpm = self.clip_txt_pooled_mapper.as_ref().unwrap();
                let im = self.clip_img_mapper.as_ref().unwrap();
                let s_t = s_txt.max(1);
                let mut txt_bf16 = vec![bf16::ZERO; b * s_t * tm.in_features];
                for (i, &v) in clip_txt_f32.iter().take(txt_bf16.len()).enumerate() {
                    txt_bf16[i] = bf16::from_f32(v);
                }
                be.h2d_copy_sync(clip_in, bytemuck::cast_slice(&txt_bf16))?;
                exec_dense_mat_bf16(
                    &be,
                    tm,
                    w_base,
                    clip_in,
                    tmp1,
                    std::ptr::null(),
                    0.0,
                    b * s_t,
                )?;

                let mut pool_bf16 = vec![bf16::ZERO; b * tpm.in_features];
                if let Some(pf) = clip_pooled_f32 {
                    for (i, &v) in pf.iter().take(pool_bf16.len()).enumerate() {
                        pool_bf16[i] = bf16::from_f32(v);
                    }
                }
                be.h2d_copy_sync(clip_in, bytemuck::cast_slice(&pool_bf16))?;
                exec_dense_mat_bf16(&be, tpm, w_base, clip_in, tmp2, std::ptr::null(), 0.0, b)?;

                let zero_img = vec![bf16::ZERO; b * im.in_features];
                be.h2d_copy_sync(clip_in, bytemuck::cast_slice(&zero_img))?;
                let img_mapped = s_base.add(off_ab) as *mut c_void;
                exec_dense_mat_bf16(
                    &be,
                    im,
                    w_base,
                    clip_in,
                    img_mapped,
                    std::ptr::null(),
                    0.0,
                    b,
                )?;

                dk_copy_2d_strided_bf16(
                    tmp1,
                    (s_t * self.c_cond) as i64,
                    self.c_cond as i64,
                    clip_dev,
                    (s_clip_tot * self.c_cond) as i64,
                    self.c_cond as i64,
                    b as i32,
                    s_t as i32,
                    self.c_cond as i32,
                    stream,
                );
                dk_copy_2d_strided_bf16(
                    tmp2,
                    (self.c_clip_seq * self.c_cond) as i64,
                    self.c_cond as i64,
                    (clip_dev as *mut u8).add(s_t * self.c_cond * 2) as *mut c_void,
                    (s_clip_tot * self.c_cond) as i64,
                    self.c_cond as i64,
                    b as i32,
                    self.c_clip_seq as i32,
                    self.c_cond as i32,
                    stream,
                );
                dk_copy_2d_strided_bf16(
                    img_mapped,
                    (self.c_clip_seq * self.c_cond) as i64,
                    self.c_cond as i64,
                    (clip_dev as *mut u8).add((s_t + self.c_clip_seq) * self.c_cond * 2)
                        as *mut c_void,
                    (s_clip_tot * self.c_cond) as i64,
                    self.c_cond as i64,
                    b as i32,
                    self.c_clip_seq as i32,
                    self.c_cond as i32,
                    stream,
                );
                ln_no_affine(clip_dev, clip_dev, b * s_clip_tot, self.c_cond);
            }

            let run_op = |op: &CascadeOpSpec,
                          cur_h: usize,
                          cur_w: usize,
                          skip_ptr: Option<*const c_void>|
             -> Result<()> {
                let hw = cur_h * cur_w;
                match op {
                    CascadeOpSpec::ResBlock {
                        c,
                        c_skip,
                        dw_w_f32_off,
                        dw_b_f32_off,
                        fc1,
                        grn_gamma_f32_off,
                        grn_beta_f32_off,
                        fc2,
                    } => {
                        let mut x_h = vec![0u16; b * hw * c];
                        be.d2h_copy_sync(bytemuck::cast_slice_mut(&mut x_h), x_cur)?;
                        be.sync_compute()?;
                        let dw = std::slice::from_raw_parts(
                            w_base.add(*dw_w_f32_off) as *const f32,
                            c * 9,
                        );
                        let db = dw_b_f32_off
                            .map(|o| std::slice::from_raw_parts(w_base.add(o) as *const f32, *c));
                        let mut dw_out = vec![0u16; b * hw * c];
                        for bi in 0..b {
                            for y in 0..cur_h {
                                for x in 0..cur_w {
                                    let dst = &mut dw_out[((bi * cur_h + y) * cur_w + x) * c
                                        ..((bi * cur_h + y) * cur_w + x + 1) * c];
                                    for ch in 0..*c {
                                        let mut acc = db.map(|s| s[ch]).unwrap_or(0.0);
                                        for ky in 0..3isize {
                                            let sy = y as isize + ky - 1;
                                            if sy < 0 || sy >= cur_h as isize {
                                                continue;
                                            }
                                            for kx in 0..3isize {
                                                let sx = x as isize + kx - 1;
                                                if sx < 0 || sx >= cur_w as isize {
                                                    continue;
                                                }
                                                let v = bf16::from_bits(
                                                    x_h[((bi * cur_h + sy as usize) * cur_w
                                                        + sx as usize)
                                                        * c
                                                        + ch],
                                                )
                                                .to_f32();
                                                acc += v * dw
                                                    [ch * 9 + (ky as usize) * 3 + (kx as usize)];
                                            }
                                        }
                                        dst[ch] = bf16::from_f32(acc).to_bits();
                                    }
                                }
                            }
                        }
                        be.h2d_copy_sync(tmp1, bytemuck::cast_slice(&dw_out))?;
                        ln_no_affine(tmp1, tmp1, b * hw, *c);
                        let fc1_in = if *c_skip > 0 {
                            if let Some(sp) = skip_ptr {
                                dk_concat_last_dim_bf16(
                                    tmp1,
                                    *c as i32,
                                    sp,
                                    *c_skip as i32,
                                    tmp2,
                                    (b * hw) as i64,
                                    stream,
                                );
                            }
                            tmp2 as *const c_void
                        } else {
                            tmp1 as *const c_void
                        };
                        exec_dense_mat_bf16(
                            &be,
                            fc1,
                            w_base,
                            fc1_in,
                            tmp1,
                            std::ptr::null(),
                            0.0,
                            b * hw,
                        )?;
                        dk_gelu_exact_bf16(tmp1, tmp1, (b * hw * 4 * c) as i64, stream);
                        let c4 = 4 * c;
                        let mut g_h = vec![0u16; b * hw * c4];
                        be.d2h_copy_sync(bytemuck::cast_slice_mut(&mut g_h), tmp1)?;
                        be.sync_compute()?;
                        let gamma = std::slice::from_raw_parts(
                            w_base.add(*grn_gamma_f32_off) as *const f32,
                            c4,
                        );
                        let beta = std::slice::from_raw_parts(
                            w_base.add(*grn_beta_f32_off) as *const f32,
                            c4,
                        );
                        let mut gx = vec![0.0f32; c4];
                        for bi in 0..b {
                            gx.fill(0.0);
                            let plane = &mut g_h[bi * hw * c4..(bi + 1) * hw * c4];
                            for p_i in 0..hw {
                                let row = &plane[p_i * c4..(p_i + 1) * c4];
                                for ch in 0..c4 {
                                    let v = bf16::from_bits(row[ch]).to_f32();
                                    gx[ch] += v * v;
                                }
                            }
                            let mut mean_gx = 0.0f32;
                            for ch in 0..c4 {
                                gx[ch] = gx[ch].sqrt();
                                mean_gx += gx[ch];
                            }
                            let inv_m = 1.0 / (mean_gx / (c4 as f32) + 1e-6);
                            for ch in 0..c4 {
                                gx[ch] *= inv_m;
                            }
                            for p_i in 0..hw {
                                let row = &mut plane[p_i * c4..(p_i + 1) * c4];
                                for ch in 0..c4 {
                                    let v = bf16::from_bits(row[ch]).to_f32();
                                    let y = gamma[ch] * (v * gx[ch]) + beta[ch] + v;
                                    row[ch] = bf16::from_f32(y).to_bits();
                                }
                            }
                        }
                        be.h2d_copy_sync(tmp1, bytemuck::cast_slice(&g_h))?;
                        exec_dense_mat_bf16(&be, fc2, w_base, tmp1, x_cur, x_cur, 1.0, b * hw)?;
                    }
                    CascadeOpSpec::TimestepBlock { c, mappers } => {
                        let ab_dev = s_base.add(off_ab) as *mut c_void;
                        let mut a_acc = vec![0.0f32; b * c];
                        let mut b_acc = vec![0.0f32; b * c];
                        for (mi, mp) in mappers.iter().enumerate() {
                            dk_copy_2d_strided_bf16(
                                (r_dev as *const u8).add(mi * 64 * 2) as *const c_void,
                                (num_r_chunks * 64) as i64,
                                (num_r_chunks * 64) as i64,
                                clip_in,
                                64,
                                64,
                                b as i32,
                                1,
                                64,
                                stream,
                            );
                            exec_dense_mat_bf16(
                                &be,
                                mp,
                                w_base,
                                clip_in,
                                ab_dev,
                                std::ptr::null(),
                                0.0,
                                b,
                            )?;
                            let mut ab_h = vec![0u16; b * 2 * c];
                            be.d2h_copy_sync(bytemuck::cast_slice_mut(&mut ab_h), ab_dev)?;
                            be.sync_compute()?;
                            for bi in 0..b {
                                for ch in 0..*c {
                                    a_acc[bi * c + ch] +=
                                        bf16::from_bits(ab_h[bi * 2 * c + ch]).to_f32();
                                    b_acc[bi * c + ch] +=
                                        bf16::from_bits(ab_h[bi * 2 * c + c + ch]).to_f32();
                                }
                            }
                        }
                        let mut x_h = vec![0u16; b * hw * c];
                        be.d2h_copy_sync(bytemuck::cast_slice_mut(&mut x_h), x_cur)?;
                        be.sync_compute()?;
                        for bi in 0..b {
                            let aa = &a_acc[bi * c..(bi + 1) * c];
                            let bb = &b_acc[bi * c..(bi + 1) * c];
                            for p_i in 0..hw {
                                let row = &mut x_h[(bi * hw + p_i) * c..(bi * hw + p_i + 1) * c];
                                for ch in 0..*c {
                                    let xv = bf16::from_bits(row[ch]).to_f32();
                                    row[ch] =
                                        bf16::from_f32(xv * (1.0 + aa[ch]) + bb[ch]).to_bits();
                                }
                            }
                        }
                        be.h2d_copy_sync(x_cur, bytemuck::cast_slice(&x_h))?;
                    }
                    CascadeOpSpec::AttnBlock {
                        c,
                        nhead,
                        kv_mapper,
                        to_q,
                        to_k,
                        to_v,
                        out_proj,
                    } => {
                        let s_kv_tot = hw + s_clip_tot;
                        ln_no_affine(x_cur, tmp1, b * hw, *c);
                        dk_silu_bf16(
                            clip_dev,
                            clip_in,
                            (b * s_clip_tot * self.c_cond) as i64,
                            stream,
                        );
                        exec_dense_mat_bf16(
                            &be,
                            kv_mapper,
                            w_base,
                            clip_in,
                            tmp2,
                            std::ptr::null(),
                            0.0,
                            b * s_clip_tot,
                        )?;
                        let q_buf = s_base.add(off_q) as *mut c_void;
                        let k_buf = s_base.add(off_k) as *mut c_void;
                        let v_buf = s_base.add(off_v) as *mut c_void;
                        dk_copy_2d_strided_bf16(
                            tmp1,
                            (hw * c) as i64,
                            *c as i64,
                            k_buf,
                            (s_kv_tot * c) as i64,
                            *c as i64,
                            b as i32,
                            hw as i32,
                            *c as i32,
                            stream,
                        );
                        dk_copy_2d_strided_bf16(
                            tmp2,
                            (s_clip_tot * c) as i64,
                            *c as i64,
                            (k_buf as *mut u8).add(hw * c * 2) as *mut c_void,
                            (s_kv_tot * c) as i64,
                            *c as i64,
                            b as i32,
                            s_clip_tot as i32,
                            *c as i32,
                            stream,
                        );
                        exec_dense_mat_bf16(
                            &be,
                            to_q,
                            w_base,
                            tmp1,
                            q_buf,
                            std::ptr::null(),
                            0.0,
                            b * hw,
                        )?;
                        exec_dense_mat_bf16(
                            &be,
                            to_k,
                            w_base,
                            k_buf,
                            tmp2,
                            std::ptr::null(),
                            0.0,
                            b * s_kv_tot,
                        )?;
                        exec_dense_mat_bf16(
                            &be,
                            to_v,
                            w_base,
                            k_buf,
                            v_buf,
                            std::ptr::null(),
                            0.0,
                            b * s_kv_tot,
                        )?;
                        flash_attn_bf16_checked(
                            q_buf,
                            hw * (*c),
                            *c,
                            tmp2,
                            s_kv_tot * (*c),
                            *c,
                            v_buf,
                            s_kv_tot * (*c),
                            *c,
                            tmp1,
                            b,
                            hw,
                            s_kv_tot,
                            *nhead,
                            *nhead,
                            *c / *nhead,
                            false,
                            stream,
                        )?;
                        exec_dense_mat_bf16(
                            &be,
                            out_proj,
                            w_base,
                            tmp1,
                            x_cur,
                            x_cur,
                            1.0,
                            b * hw,
                        )?;
                    }
                }
                Ok(())
            };

            let num_lvls = self.down_levels.len();
            for i in 0..num_lvls {
                match &self.down_scalers[i] {
                    CascadeScalerKind::Identity => {}
                    CascadeScalerKind::DownConvStride2(cv) => {
                        ln_no_affine(x_cur, tmp1, b * h * w, cv.c_in);
                        let nh = h / 2;
                        let nw = w / 2;
                        exec_conv2d_nhwc_bf16(
                            &be,
                            cv,
                            w_base,
                            tmp1,
                            im2col,
                            x_cur,
                            std::ptr::null(),
                            0.0,
                            b,
                            h,
                            w,
                            nh,
                            nw,
                            2,
                            2,
                            0,
                            0,
                        )?;
                        h = nh;
                        w = nw;
                    }
                    CascadeScalerKind::DownConv1x1 { conv } => {
                        ln_no_affine(x_cur, tmp1, b * h * w, conv.c_in);
                        exec_conv2d_nhwc_bf16(
                            &be,
                            conv,
                            w_base,
                            tmp1,
                            im2col,
                            x_cur,
                            std::ptr::null(),
                            0.0,
                            b,
                            h,
                            w,
                            h,
                            w,
                            1,
                            1,
                            0,
                            0,
                        )?;
                    }
                    _ => {}
                }
                let reps = self.down_repeats[i].clone();
                let ops = self.down_levels[i].clone();
                for rep_i in 0..=reps.len() {
                    for op in &ops {
                        run_op(op, h, w, None)?;
                    }
                    if rep_i < reps.len() {
                        let lc = self.c_hidden[i];
                        dk_copy_2d_strided_bf16(
                            x_cur,
                            (h * w * lc) as i64,
                            lc as i64,
                            tmp1,
                            (h * w * lc) as i64,
                            lc as i64,
                            b as i32,
                            (h * w) as i32,
                            lc as i32,
                            stream,
                        );
                        exec_conv2d_nhwc_bf16(
                            &be,
                            &reps[rep_i],
                            w_base,
                            tmp1,
                            im2col,
                            x_cur,
                            std::ptr::null(),
                            0.0,
                            b,
                            h,
                            w,
                            h,
                            w,
                            1,
                            1,
                            0,
                            0,
                        )?;
                    }
                }
                let rev_idx = num_lvls - 1 - i;
                let lc = self.c_hidden[i];
                dk_copy_2d_strided_bf16(
                    x_cur,
                    (h * w * lc) as i64,
                    lc as i64,
                    s_base.add(skip_offs[rev_idx]) as *mut c_void,
                    (h * w * lc) as i64,
                    lc as i64,
                    b as i32,
                    (h * w) as i32,
                    lc as i32,
                    stream,
                );
            }

            for i in 0..num_lvls {
                let reps = self.up_repeats[i].clone();
                let ops = self.up_levels[i].clone();
                let skip_ptr = if i > 0 {
                    Some(s_base.add(skip_offs[i]) as *const c_void)
                } else {
                    None
                };
                for rep_i in 0..=reps.len() {
                    for (op_k, op) in ops.iter().enumerate() {
                        let sp = if op_k == 0 && i > 0 { skip_ptr } else { None };
                        run_op(op, h, w, sp)?;
                    }
                    if rep_i < reps.len() {
                        let lc = self.c_hidden[num_lvls - 1 - i];
                        dk_copy_2d_strided_bf16(
                            x_cur,
                            (h * w * lc) as i64,
                            lc as i64,
                            tmp1,
                            (h * w * lc) as i64,
                            lc as i64,
                            b as i32,
                            (h * w) as i32,
                            lc as i32,
                            stream,
                        );
                        exec_conv2d_nhwc_bf16(
                            &be,
                            &reps[rep_i],
                            w_base,
                            tmp1,
                            im2col,
                            x_cur,
                            std::ptr::null(),
                            0.0,
                            b,
                            h,
                            w,
                            h,
                            w,
                            1,
                            1,
                            0,
                            0,
                        )?;
                    }
                }
                match &self.up_scalers[i] {
                    CascadeScalerKind::Identity => {}
                    CascadeScalerKind::UpConv1x1 { conv } => {
                        ln_no_affine(x_cur, tmp1, b * h * w, conv.c_in);
                        exec_conv2d_nhwc_bf16(
                            &be,
                            conv,
                            w_base,
                            tmp1,
                            im2col,
                            x_cur,
                            std::ptr::null(),
                            0.0,
                            b,
                            h,
                            w,
                            h,
                            w,
                            1,
                            1,
                            0,
                            0,
                        )?;
                    }
                    CascadeScalerKind::UpConvTranspose2x2 {
                        w_f32_off,
                        b_f32_off,
                        c_in: ci_u,
                        c_out: co_u,
                    } => {
                        ln_no_affine(x_cur, tmp1, b * h * w, *ci_u);
                        let mut u_in = vec![0u16; b * h * w * ci_u];
                        be.d2h_copy_sync(bytemuck::cast_slice_mut(&mut u_in), tmp1)?;
                        be.sync_compute()?;
                        let wf = std::slice::from_raw_parts(
                            w_base.add(*w_f32_off) as *const f32,
                            ci_u * co_u * 4,
                        );
                        let bf = b_f32_off.map(|o| {
                            std::slice::from_raw_parts(w_base.add(o) as *const f32, *co_u)
                        });
                        let nh = h * 2;
                        let nw = w * 2;
                        let mut u_out = vec![0u16; b * nh * nw * co_u];
                        for bi in 0..b {
                            for y in 0..h {
                                for x in 0..w {
                                    let src = &u_in[((bi * h + y) * w + x) * ci_u
                                        ..((bi * h + y) * w + x + 1) * ci_u];
                                    for ky in 0..2usize {
                                        for kx in 0..2usize {
                                            let dy = y * 2 + ky;
                                            let dx = x * 2 + kx;
                                            let dst = &mut u_out[((bi * nh + dy) * nw + dx) * co_u
                                                ..((bi * nh + dy) * nw + dx + 1) * co_u];
                                            let k_idx = ky * 2 + kx;
                                            for co in 0..*co_u {
                                                let mut acc = bf.map(|s| s[co]).unwrap_or(0.0);
                                                for ci in 0..*ci_u {
                                                    acc += bf16::from_bits(src[ci]).to_f32()
                                                        * wf[(ci * co_u + co) * 4 + k_idx];
                                                }
                                                dst[co] = bf16::from_f32(acc).to_bits();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        be.h2d_copy_sync(x_cur, bytemuck::cast_slice(&u_out))?;
                        h = nh;
                        w = nw;
                    }
                    _ => {}
                }
            }

            ln_no_affine(x_cur, tmp1, b * h * w, self.c_hidden[0]);
            exec_conv2d_nhwc_bf16(
                &be,
                &self.clf_conv,
                w_base,
                tmp1,
                im2col,
                tmp2,
                std::ptr::null(),
                0.0,
                b,
                h,
                w,
                h,
                w,
                1,
                1,
                0,
                0,
            )?;
            let c_shuf = self.out_channels * p * p;
            let mut clf_nhwc = vec![0u16; b * h * w * c_shuf];
            be.d2h_copy_sync(bytemuck::cast_slice_mut(&mut clf_nhwc), tmp2)?;
            be.sync_compute()?;
            let mut out_nchw = vec![0.0f32; b * self.out_channels * h_orig * w_orig];
            for bi in 0..b {
                for y in 0..h {
                    for x in 0..w {
                        let src = &clf_nhwc
                            [((bi * h + y) * w + x) * c_shuf..((bi * h + y) * w + x + 1) * c_shuf];
                        for co in 0..self.out_channels {
                            for ry in 0..p {
                                for rx in 0..p {
                                    let dy = y * p + ry;
                                    let dx = x * p + rx;
                                    if dy < h_orig && dx < w_orig {
                                        let ci = (co * p + ry) * p + rx;
                                        out_nchw[((bi * self.out_channels + co) * h_orig + dy)
                                            * w_orig
                                            + dx] = bf16::from_bits(src[ci]).to_f32();
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Ok(out_nchw)
        }
    }
}

impl ParkableStage for StableCascadeEngine {
    fn stage_name(&self) -> &str {
        if self.is_stage_b {
            "stable_cascade_stage_b"
        } else {
            "stable_cascade_stage_c"
        }
    }
    fn is_parked(&self) -> bool {
        self.parked
    }
    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        freed += park_vmm_with_mirror(
            &self.backend,
            &mut self.weights_vmm,
            &mut self.weights_mirror,
        )?;
        self.parked = true;
        Ok(freed)
    }
    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mapped =
            resume_vmm_from_mirror(&self.backend, &mut self.weights_vmm, &self.weights_mirror)?;
        self.parked = false;
        Ok(mapped)
    }
}
