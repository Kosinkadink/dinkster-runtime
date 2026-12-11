//! Unified Zero-Copy `ControlNet` Runners for `dinkster-runtime`:
//! - `UnetControlNetEngine` & `UnetControlResidualSlots` (re-exported from `crate::unet`):
//!   Native NHWC `BF16` ControlNet runner for `SD1.5`, `SD2.x`, and `SDXL` across `.safetensors`,
//!   `.ckpt`, `.pt`/`.pth`, CompVis (`control_model.*` / bare `input_blocks.*`), and Diffusers
//!   (`controlnet_cond_embedding.*` / `down_blocks.*` / `controlnet_down_blocks.*`).
//! - `QwenImageControlNetEngine`:
//!   Native `Qwen-Image` InstantX ControlNet (`Union` 64-feature 5-block & `Inpainting` 68-feature 6-block)
//!   on `BlockStreamer`, producing zero-copy `ceil(60 / N)`-repeated device residual slots for
//!   `QwenImageEngine::set_control_residual_slots`.
//! - `FluxControlNetEngine`:
//!   Native `Flux` ControlNet supporting both Diffusers / InstantX (`x_embedder`, `controlnet_x_embedder`,
//!   `transformer_blocks.*`, `controlnet_blocks.*`, optional `single_transformer_blocks.*` & union mode embedder)
//!   and BFL / ComfyUI `ControlNetFlux` (`img_in`, `pos_embed_input`, `double_blocks.*`, `single_blocks.*`),
//!   producing zero-copy device residual slots for `FluxEngine::set_control_residual_slots`.

pub use crate::unet::{UnetControlNetEngine, UnetControlResidualSlots, UnetModulatedResidualOp};
use dinkster_nn::control_slots::ControlScheduleDeviceTable;

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16, FluxEngine};
use crate::qwen_image::{
    estimate_qwen_image_block_cap, pack_qwen_image_block, QwenImageBlockSpec, QwenImageEngine,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_copy_2d_strided_bf16, dk_flux_mlp_act_strided_bf16, dk_gated_residual_adaln_bf16,
    dk_layernorm_adaln_bf16, dk_patchify_3d_to_bf16, dk_rms_norm_bf16,
    dk_rms_rope_2x2_strided_bf16, dk_silu_bf16, flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::{
    park_vmm_with_mirror, resume_vmm_from_mirror, ExactFootprint, ParkableStage,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobBuilder,
    BlobSink, BlockStreamer, LinearScratch, LinearSpec, SliceBlobWriter,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const QWEN_EPS: f32 = 1e-6;
const FLUX_LN_EPS: f32 = 1e-6;
const FLUX_QK_RMS_EPS: f32 = f32::EPSILON;

fn pack_vec_bf16(st: &SafetensorsFile, key: &str, sink: &mut impl BlobSink) -> Result<usize> {
    let n_bytes = st.bf16_byte_len(key)?;
    let (off, dst) = sink.alloc_aligned_slice(n_bytes);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

// ============================================================================
// 1. `QwenImageControlNetEngine` (InstantX Union & Inpainting)
// ============================================================================

struct QwenControlBlockEntry {
    base: QwenImageBlockSpec,
    control_proj: LinearSpec, // `controlnet_blocks.{i}` `[dim, dim]`
}

pub struct QwenImageControlNetEngine {
    backend: Arc<CudaBackend>,
    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    streamer: BlockStreamer,
    parked: bool,
    in_channels: usize,
    hint_channels: usize,
    patch_size: usize,
    dim: usize,
    num_heads: usize,
    head_dim: usize,
    joint_attention_dim: usize,
    mlp_hidden_dim: usize,
    axes_dim: [usize; 3],
    theta: f64,
    num_layers: usize,
    img_in: LinearSpec,
    controlnet_x_embedder: LinearSpec,
    txt_norm_off: usize,
    txt_in: LinearSpec,
    time_linear_1: LinearSpec,
    time_linear_2: LinearSpec,
    blocks: Vec<QwenControlBlockEntry>,
    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize),
    residuals_vmm: Option<VmmAllocation>,
    residuals_cap: usize,
    last_s_img: usize,
    last_b: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl QwenImageControlNetEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open Qwen-Image ControlNet {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = ["model.diffusion_model.", "diffusion_model.", ""]
            .into_iter()
            .find(|p| {
                st.contains(&format!("{p}controlnet_x_embedder.weight"))
                    && st.contains(&format!("{p}transformer_blocks.0.attn.to_q.weight"))
            })
            .with_context(|| {
                format!(
                    "Could not find `controlnet_x_embedder.weight` in {}",
                    st.path().display()
                )
            })?;

        let patch_size = 2usize;
        let mut stem_builder = BlobBuilder::with_capacity(64 << 20);
        let img_in = pack_linear(
            st,
            &format!("{pfx}img_in"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let controlnet_x_embedder = pack_linear(
            st,
            &format!("{pfx}controlnet_x_embedder"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let dim = img_in.out_features;
        let in_channels = img_in.in_features / (patch_size * patch_size);
        let hint_channels = controlnet_x_embedder.in_features / (patch_size * patch_size);
        let txt_norm_off =
            pack_vec_bf16(st, &format!("{pfx}txt_norm.weight"), &mut stem_builder)?;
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

        let head_dim = st
            .meta(&format!("{pfx}transformer_blocks.0.attn.norm_q.weight"))?
            .shape[0];
        let num_heads = dim / head_dim;

        let stem_vec = stem_builder.finish_vec();
        let stem_vmm = VmmAllocation::alloc(backend, stem_vec.len().max(4096))?;
        stem_vmm.copy_from_host_async(0, &stem_vec, backend.compute_stream())?;
        backend.sync_compute()?;

        let mut num_layers = 0usize;
        while st.contains(&format!("{pfx}transformer_blocks.{num_layers}.attn.to_q.weight"))
            && st.contains(&format!("{pfx}controlnet_blocks.{num_layers}.weight"))
        {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("Qwen-Image ControlNet has 0 blocks");
        }

        let mut block_caps = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let cap = estimate_qwen_image_block_cap(st, pfx, i)?
                + estimate_packed_linear_bytes(
                    st,
                    &format!("{pfx}controlnet_blocks.{i}"),
                    DType::BF16,
                )?
                + (512 << 10);
            block_caps.push(cap);
        }

        let headroom = (512 << 20).min(backend.vram_budget_bytes() / 4);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| {
                let base = pack_qwen_image_block(st, pfx, idx, writer)?;
                let control_proj = pack_linear(
                    st,
                    &format!("{pfx}controlnet_blocks.{idx}"),
                    DType::BF16,
                    None,
                    writer,
                )?;
                Ok(QwenControlBlockEntry { base, control_proj })
            },
            |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps[idx]);
                let base = pack_qwen_image_block(st, pfx, idx, &mut b)?;
                let control_proj = pack_linear(
                    st,
                    &format!("{pfx}controlnet_blocks.{idx}"),
                    DType::BF16,
                    None,
                    &mut b,
                )?;
                Ok((QwenControlBlockEntry { base, control_proj }, b.finish_vec()))
            },
        )?;

        let mlp_hidden_dim = blocks
            .iter()
            .map(|b| b.base.mlp_hidden_dim)
            .max()
            .unwrap_or(4 * dim);

        Ok(Self {
            backend: Arc::clone(backend),
            stem_vmm,
            stem_mirror: None,
            streamer,
            parked: false,
            in_channels,
            hint_channels,
            patch_size,
            dim,
            num_heads,
            head_dim,
            joint_attention_dim,
            mlp_hidden_dim,
            axes_dim: [16, 56, 56],
            theta: 10000.0,
            num_layers,
            img_in,
            controlnet_x_embedder,
            txt_norm_off,
            txt_in,
            time_linear_1,
            time_linear_2,
            blocks,
            pe_vmm: None,
            pe_cap_bytes: 0,
            pe_key: (0, 0, 0),
            residuals_vmm: None,
            residuals_cap: 0,
            last_s_img: 0,
            last_b: 0,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn hint_channels(&self) -> usize {
        self.hint_channels
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .residuals_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    fn ensure_pe(&mut self, h_len: usize, w_len: usize, s_txt: usize) -> Result<*const f32> {
        let key = (h_len, w_len, s_txt);
        if self.pe_key == key && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }
        let s_img = h_len * w_len;
        let s_tot = s_txt + s_img;
        let mut ids = vec![0.0f32; s_tot * 3];
        let txt_start = (w_len / 2).max(h_len / 2) as f32;
        for t in 0..s_txt {
            let v = txt_start + (t as f32);
            ids[t * 3] = v;
            ids[t * 3 + 1] = v;
            ids[t * 3 + 2] = v;
        }
        let h_center = (h_len / 2) as f32;
        let w_center = (w_len / 2) as f32;
        for hp in 0..h_len {
            for wp in 0..w_len {
                let row = s_txt + hp * w_len + wp;
                ids[row * 3] = 0.0;
                ids[row * 3 + 1] = (hp as f32) - h_center;
                ids[row * 3 + 2] = (wp as f32) - w_center;
            }
        }
        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &self.axes_dim, self.theta);
        let needed = (pe_f32.len() * 4).max(256);
        if self.pe_cap_bytes < needed || self.pe_vmm.is_none() {
            self.pe_vmm = None;
            self.pe_cap_bytes = 0;
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.pe_cap_bytes = needed;
        }
        let vmm = self.pe_vmm.as_ref().unwrap();
        vmm.copy_from_host_async(0, bytemuck::cast_slice(&pe_f32), self.backend.compute_stream())?;
        self.pe_key = key;
        Ok(vmm.as_ptr() as *const f32)
    }

    /// Runs Qwen-Image ControlNet on GPU device pointers (`x_dev` `[B, C_in, H, W]`, `hint_dev` `[B, C_hint, H, W]`,
    /// `context_bf16_dev` `[B, S_txt, joint_attention_dim]`) and returns zero-copy `ceil(main_model_layers / N)`-repeated
    /// `(dev_ptr, strength)` residual slots ready for `QwenImageEngine::set_control_residual_slots`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        hint_dev: *const c_void,
        hint_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        main_model_layers: usize,
        strength: f32,
    ) -> Result<Vec<Option<(*const c_void, f32)>>> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let p = self.patch_size;
        let h_len = (h_orig + (p / 2)) / p;
        let w_len = (w_orig + (p / 2)) / p;
        let s_img = h_len * w_len;
        let s_tot = s_txt + s_img;
        let d = self.dim;
        let ffn = self.mlp_hidden_dim;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe(h_len, w_len, s_txt)?;
        let align = |v: usize| (v + 255) & !255;

        let single_res_bytes = align(b * s_img * d * 2);
        let total_res_bytes = (single_res_bytes * self.num_layers).max(4096);
        if self.residuals_cap < total_res_bytes {
            self.residuals_vmm = None;
            self.residuals_cap = 0;
            self.residuals_vmm = Some(VmmAllocation::alloc(&self.backend, total_res_bytes)?);
            self.residuals_cap = total_res_bytes;
        }
        self.last_s_img = s_img;
        self.last_b = b;

        let max_rows = b * s_tot;
        let max_k = ffn
            .max(self.joint_attention_dim)
            .max(d)
            .max(self.controlnet_x_embedder.in_features);
        let max_n = ffn.max(6 * d).max(3 * d);
        let patch_max_in = self.img_in.in_features.max(self.controlnet_x_embedder.in_features);

        let mut cursor = 0usize;
        let off_patch_in = cursor;
        cursor += align(b * s_img * patch_max_in * 2);
        let off_img = cursor;
        cursor += align(b * s_img * d * 2);
        let off_txt = cursor;
        cursor += align(b * s_txt * d * 2);
        let off_t_sin = cursor;
        cursor += align(b * 256 * 2);
        let off_temb = cursor;
        cursor += align(b * d * 2);
        let off_silu_temb = cursor;
        cursor += align(b * d * 2);
        let off_mod_img = cursor;
        cursor += align(b * 6 * d * 2);
        let off_mod_txt = cursor;
        cursor += align(b * 6 * d * 2);
        let off_norm_buf = cursor;
        cursor += align(max_rows * self.joint_attention_dim.max(d) * 2);
        let off_qkv_out = cursor;
        cursor += align(max_rows * ffn.max(3 * d) * 2);
        let off_mlp_act = cursor;
        cursor += align(max_rows * ffn * 2);
        let off_joint_q = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_joint_k = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_joint_v = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_attn_cat = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_proj_out = cursor;
        cursor += align(max_rows * d * 2);
        let off_q_act = cursor;
        cursor += align(max_rows * max_k);
        let off_row_sc = cursor;
        cursor += align(max_rows * 4);
        let off_c_i32 = cursor;
        cursor += align(max_rows * max_n * 4);
        let off_act_buf = cursor;
        cursor += align(max_rows * max_k * 2);

        if self.scratch_cap < cursor {
            self.scratch_vmm = None;
            self.scratch_cap = 0;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, cursor.max(4096))?);
            self.scratch_cap = cursor.max(4096);
        }

        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let r_base = self.residuals_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let stem_base = self.stem_vmm.as_ptr();
        let stream = self.backend.compute_stream();

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_act) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        let img_buf = s_base.add(off_img) as *mut c_void;
        let txt_buf = s_base.add(off_txt) as *mut c_void;

        // 1. `img = img_in(patchify(x)) + controlnet_x_embedder(patchify(hint))`
        let x_code = match x_dtype {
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
            x_code,
            stream,
        );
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

        let hint_code = match hint_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            hint_dev,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.hint_channels as i32,
            1,
            h_orig as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            hint_code,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.controlnet_x_embedder,
            stem_base,
            s_base.add(off_patch_in) as *const c_void,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::AddResidual,
            img_buf,
            std::ptr::null(),
            std::ptr::null(),
            img_buf,
            &lscratch,
        )?;

        // 2. `txt = txt_in(txt_norm(context))`
        dk_rms_norm_bf16(
            context_bf16_dev,
            (stem_base as *const u8).add(self.txt_norm_off) as *const c_void,
            s_base.add(off_norm_buf) as *mut c_void,
            (b * s_txt) as i64,
            self.joint_attention_dim as i64,
            QWEN_EPS,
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

        // 3. `silu_temb = silu(linear_2(silu(linear_1(t_sin))))`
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
        dk_silu_bf16(
            s_base.add(off_temb) as *const c_void,
            s_base.add(off_silu_temb) as *mut c_void,
            (b * d) as i64,
            stream,
        );

        let blocks_ref = &self.blocks;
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

        self.streamer.run_all(None, |block_idx, blk_gpu_ptr, be| {
            let b_stream = be.compute_stream();
            let blk_u8 = blk_gpu_ptr as *const u8;
            let entry = &blocks_ref[block_idx];
            let blk = &entry.base;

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
                QWEN_EPS,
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
                qkv_out_ptr as *mut c_void,
                &lscratch,
            )?;
            let img_qkv_b_stride = (s_img * 3 * d) as i64;
            dk_rms_rope_2x2_strided_bf16(
                qkv_out_ptr as *const c_void,
                img_qkv_b_stride,
                qkv_s_stride,
                blk_u8.add(blk.norm_q_off) as *const c_void,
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
                QWEN_EPS,
                b_stream,
            );
            dk_rms_rope_2x2_strided_bf16(
                qkv_out_ptr.add(d * 2) as *const c_void,
                img_qkv_b_stride,
                qkv_s_stride,
                blk_u8.add(blk.norm_k_off) as *const c_void,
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
                QWEN_EPS,
                b_stream,
            );
            dk_copy_2d_strided_bf16(
                qkv_out_ptr.add(2 * d * 2) as *const c_void,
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
                s_txt as i32,
                d as i32,
                QWEN_EPS,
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
                qkv_out_ptr as *mut c_void,
                &lscratch,
            )?;
            let txt_qkv_b_stride = (s_txt * 3 * d) as i64;
            dk_rms_rope_2x2_strided_bf16(
                qkv_out_ptr as *const c_void,
                txt_qkv_b_stride,
                qkv_s_stride,
                blk_u8.add(blk.norm_added_q_off) as *const c_void,
                pe_txt_ptr,
                1,
                rot_pairs as i32,
                joint_q_ptr as *mut c_void,
                joint_b_stride,
                d as i64,
                b as i32,
                s_txt as i32,
                num_heads as i32,
                head_dim as i32,
                1,
                QWEN_EPS,
                b_stream,
            );
            dk_rms_rope_2x2_strided_bf16(
                qkv_out_ptr.add(d * 2) as *const c_void,
                txt_qkv_b_stride,
                qkv_s_stride,
                blk_u8.add(blk.norm_added_k_off) as *const c_void,
                pe_txt_ptr,
                1,
                rot_pairs as i32,
                joint_k_ptr as *mut c_void,
                joint_b_stride,
                d as i64,
                b as i32,
                s_txt as i32,
                num_heads as i32,
                head_dim as i32,
                1,
                QWEN_EPS,
                b_stream,
            );
            dk_copy_2d_strided_bf16(
                qkv_out_ptr.add(2 * d * 2) as *const c_void,
                txt_qkv_b_stride,
                qkv_s_stride,
                joint_v_ptr as *mut c_void,
                joint_b_stride,
                d as i64,
                b as i32,
                s_txt as i32,
                d as i32,
                b_stream,
            );

            flash_attn_bf16_checked(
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
                QWEN_EPS,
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
            dk_flux_mlp_act_strided_bf16(
                qkv_out_ptr as *const c_void,
                blk.mlp_hidden_dim as i64,
                mlp_act_ptr,
                blk.mlp_hidden_dim as i64,
                (b * s_img) as i64,
                blk.mlp_hidden_dim as i32,
                0,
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
                s_txt as i32,
                d as i32,
                QWEN_EPS,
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

            // Project `controlnet_blocks[block_idx](img_buf)` directly into `residuals_vmm[block_idx]`.
            let res_dst = r_base.add(block_idx * single_res_bytes) as *mut c_void;
            exec_linear(
                be,
                &entry.control_proj,
                blk_gpu_ptr,
                img_buf,
                b * s_img,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                res_dst,
                &lscratch,
            )?;
            Ok(())
        })?;

        let repeat = (main_model_layers + self.num_layers - 1) / self.num_layers;
        let mut slots = Vec::with_capacity(main_model_layers);
        for bi in 0..self.num_layers {
            let ptr = r_base.add(bi * single_res_bytes) as *const c_void;
            for _ in 0..repeat {
                if slots.len() < main_model_layers {
                    slots.push(Some((ptr, strength)));
                }
            }
        }
        Ok(slots)
    }

    /// Builds `ControlScheduleDeviceTable`-modulated ops for `QwenImageEngine::add_modulated_control_ops`
    /// after `forward_device` has populated `residuals_vmm`.
    pub fn modulated_ops(
        &self,
        main_model_layers: usize,
        table_ptr: *const ControlScheduleDeviceTable,
    ) -> Vec<(usize, UnetModulatedResidualOp)> {
        let mut out = Vec::new();
        let Some(ref vmm) = self.residuals_vmm else {
            return out;
        };
        if self.last_b == 0 || self.last_s_img == 0 || self.num_layers == 0 || table_ptr.is_null() {
            return out;
        }
        let single_res_bytes = self.last_b * self.last_s_img * self.dim * 2;
        let r_base = vmm.as_ptr() as *const u8;
        let repeat = (main_model_layers + self.num_layers - 1) / self.num_layers;
        let mut target_idx = 0usize;
        for bi in 0..self.num_layers {
            let addr = unsafe { r_base.add(bi * single_res_bytes) } as usize;
            for _ in 0..repeat {
                if target_idx < main_model_layers {
                    out.push((
                        target_idx,
                        UnetModulatedResidualOp {
                            src_bf16_addr: addr,
                            src_b: self.last_b,
                            block_idx: target_idx,
                            table_ptr,
                        },
                    ));
                    target_idx += 1;
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_run_qwen_image_host_f32(
        &mut self,
        engine: &mut QwenImageEngine,
        strength: f32,
        x_nchw_f32: &[f32],
        hint_nchw_f32: &[f32],
        timesteps: &[f32],
        context_f32: &[f32],
        s_txt: usize,
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let stream = self.backend.compute_stream();
        let x_vmm = VmmAllocation::alloc(&self.backend, (x_nchw_f32.len() * 4).max(4096))?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_nchw_f32), stream)?;
        let h_vmm = VmmAllocation::alloc(&self.backend, (hint_nchw_f32.len() * 4).max(4096))?;
        h_vmm.copy_from_host_async(0, bytemuck::cast_slice(hint_nchw_f32), stream)?;

        let mut ctx_bf16 = vec![0u8; context_f32.len() * 2];
        for (dc, &fv) in ctx_bf16.chunks_exact_mut(2).zip(context_f32.iter()) {
            dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
        }
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len().max(4096))?;
        ctx_vmm.copy_from_host_async(0, &ctx_bf16, stream)?;

        let out_elems = b * engine.out_channels() * h * w;
        let out_vmm = VmmAllocation::alloc(&self.backend, (out_elems * 4).max(4096))?;

        unsafe {
            let slots = self.forward_device(
                x_vmm.ptr_offset(0),
                DType::F32,
                h_vmm.ptr_offset(0),
                DType::F32,
                timesteps,
                ctx_vmm.ptr_offset(0),
                s_txt,
                b,
                h,
                w,
                engine.num_layers(),
                strength,
            )?;
            engine.set_control_residual_slots(slots);
            let res = engine.forward_device(
                x_vmm.ptr_offset(0),
                DType::F32,
                timesteps,
                ctx_vmm.ptr_offset(0),
                s_txt,
                out_vmm.ptr_offset(0),
                DType::F32,
                b,
                h,
                w,
            );
            engine.clear_control_residual_slots();
            res?;
        }

        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "qwen_image_controlnet",
            self.stem_vmm.len_bytes(),
            scratch_estimate_bytes.max(self.scratch_cap + self.residuals_cap),
            self.streamer.block_caps_bytes(),
        )
    }
}

impl ParkableStage for QwenImageControlNetEngine {
    fn stage_name(&self) -> &str {
        "qwen_image_controlnet"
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
        if let Some(v) = self.residuals_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.residuals_cap = 0;
        if let Some(v) = self.pe_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.pe_cap_bytes = 0;
        self.pe_key = (0, 0, 0);
        freed += park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        mapped += resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 2. `FluxControlNetEngine` (Diffusers / InstantX & BFL / ComfyUI `ControlNetFlux`)
// ============================================================================

struct FluxCtrlDoubleSpec {
    img_mod: LinearSpec,
    txt_mod: LinearSpec,
    img_qkv: LinearSpec,
    txt_qkv: LinearSpec,
    norm_q_off: usize,
    norm_k_off: usize,
    norm_added_q_off: usize,
    norm_added_k_off: usize,
    img_out: LinearSpec,
    txt_out: LinearSpec,
    img_mlp_0: LinearSpec,
    img_mlp_2: LinearSpec,
    txt_mlp_0: LinearSpec,
    txt_mlp_2: LinearSpec,
    mlp_hidden_dim: usize,
    control_proj: LinearSpec,
}

struct FluxCtrlSingleSpec {
    modulation: LinearSpec, // [3 * dim, dim]
    linear1: LinearSpec,    // [3 * dim + mlp_hidden_dim, dim]
    norm_q_off: usize,
    norm_k_off: usize,
    linear2: LinearSpec, // [dim, dim + mlp_hidden_dim]
    mlp_hidden_dim: usize,
    control_proj: LinearSpec,
}

enum FluxCtrlBlockEntry {
    Double(FluxCtrlDoubleSpec),
    Single(FluxCtrlSingleSpec),
}

fn push_flux_ctrl_rms(
    st: &SafetensorsFile,
    cand1: &str,
    cand2: &str,
    sink: &mut impl BlobSink,
) -> Result<usize> {
    let key = if st.contains(cand1) { cand1 } else { cand2 };
    let n_bytes = st.bf16_byte_len(key)?;
    let (off, dst) = sink.alloc_aligned_slice(n_bytes);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

fn pack_flux_ctrl_block_into(
    st: &SafetensorsFile,
    pfx: &str,
    is_diffusers: bool,
    depth_double: usize,
    dim: usize,
    idx: usize,
    sink: &mut impl BlobSink,
) -> Result<FluxCtrlBlockEntry> {
    if idx < depth_double {
        let i = idx;
        if is_diffusers {
            let bp = format!("transformer_blocks.{i}");
            let img_mod = pack_linear(st, &format!("{bp}.norm1.linear"), DType::BF16, None, sink)?;
            let txt_mod = pack_linear(
                st,
                &format!("{bp}.norm1_context.linear"),
                DType::BF16,
                None,
                sink,
            )?;
            let img_qkv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn.to_q"),
                    &format!("{bp}.attn.to_k"),
                    &format!("{bp}.attn.to_v"),
                ],
                DType::BF16,
                sink,
            )?;
            let txt_qkv = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn.add_q_proj"),
                    &format!("{bp}.attn.add_k_proj"),
                    &format!("{bp}.attn.add_v_proj"),
                ],
                DType::BF16,
                sink,
            )?;
            let norm_q_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.attn.norm_q.weight"),
                &format!("{bp}.attn.norm_q.scale"),
                sink,
            )?;
            let norm_k_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.attn.norm_k.weight"),
                &format!("{bp}.attn.norm_k.scale"),
                sink,
            )?;
            let norm_added_q_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.attn.norm_added_q.weight"),
                &format!("{bp}.attn.norm_added_q.scale"),
                sink,
            )?;
            let norm_added_k_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.attn.norm_added_k.weight"),
                &format!("{bp}.attn.norm_added_k.scale"),
                sink,
            )?;
            let img_out = pack_linear(st, &format!("{bp}.attn.to_out.0"), DType::BF16, None, sink)?;
            let txt_out = pack_linear(
                st,
                &format!("{bp}.attn.to_add_out"),
                DType::BF16,
                None,
                sink,
            )?;
            let img_mlp_0 =
                pack_linear(st, &format!("{bp}.ff.net.0.proj"), DType::BF16, None, sink)?;
            let img_mlp_2 = pack_linear(st, &format!("{bp}.ff.net.2"), DType::BF16, None, sink)?;
            let txt_mlp_0 = pack_linear(
                st,
                &format!("{bp}.ff_context.net.0.proj"),
                DType::BF16,
                None,
                sink,
            )?;
            let txt_mlp_2 = pack_linear(
                st,
                &format!("{bp}.ff_context.net.2"),
                DType::BF16,
                None,
                sink,
            )?;
            let control_proj = pack_linear(
                st,
                &format!("controlnet_blocks.{i}"),
                DType::BF16,
                None,
                sink,
            )?;
            let mlp_hidden_dim = img_mlp_2.in_features;
            Ok(FluxCtrlBlockEntry::Double(FluxCtrlDoubleSpec {
                img_mod,
                txt_mod,
                img_qkv,
                txt_qkv,
                norm_q_off,
                norm_k_off,
                norm_added_q_off,
                norm_added_k_off,
                img_out,
                txt_out,
                img_mlp_0,
                img_mlp_2,
                txt_mlp_0,
                txt_mlp_2,
                mlp_hidden_dim,
                control_proj,
            }))
        } else {
            let bp = format!("{pfx}double_blocks.{i}");
            let img_mod = pack_linear(st, &format!("{bp}.img_mod.lin"), DType::BF16, None, sink)?;
            let txt_mod = pack_linear(st, &format!("{bp}.txt_mod.lin"), DType::BF16, None, sink)?;
            let img_qkv = pack_linear(st, &format!("{bp}.img_attn.qkv"), DType::BF16, None, sink)?;
            let txt_qkv = pack_linear(st, &format!("{bp}.txt_attn.qkv"), DType::BF16, None, sink)?;
            let norm_q_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.img_attn.norm.query_norm.scale"),
                &format!("{bp}.img_attn.norm.query_norm.weight"),
                sink,
            )?;
            let norm_k_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.img_attn.norm.key_norm.scale"),
                &format!("{bp}.img_attn.norm.key_norm.weight"),
                sink,
            )?;
            let norm_added_q_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.txt_attn.norm.query_norm.scale"),
                &format!("{bp}.txt_attn.norm.query_norm.weight"),
                sink,
            )?;
            let norm_added_k_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.txt_attn.norm.key_norm.scale"),
                &format!("{bp}.txt_attn.norm.key_norm.weight"),
                sink,
            )?;
            let img_out = pack_linear(st, &format!("{bp}.img_attn.proj"), DType::BF16, None, sink)?;
            let txt_out = pack_linear(st, &format!("{bp}.txt_attn.proj"), DType::BF16, None, sink)?;
            let img_mlp_0 = pack_linear(st, &format!("{bp}.img_mlp.0"), DType::BF16, None, sink)?;
            let img_mlp_2 = pack_linear(st, &format!("{bp}.img_mlp.2"), DType::BF16, None, sink)?;
            let txt_mlp_0 = pack_linear(st, &format!("{bp}.txt_mlp.0"), DType::BF16, None, sink)?;
            let txt_mlp_2 = pack_linear(st, &format!("{bp}.txt_mlp.2"), DType::BF16, None, sink)?;
            let cp_pfx = if st.contains(&format!("{pfx}controlnet_blocks.{i}.weight")) {
                format!("{pfx}controlnet_blocks.{i}")
            } else {
                format!("{pfx}controlnet_blocks.{i}.linear")
            };
            let control_proj = pack_linear(st, &cp_pfx, DType::BF16, None, sink)?;
            let mlp_hidden_dim = img_mlp_2.in_features;
            Ok(FluxCtrlBlockEntry::Double(FluxCtrlDoubleSpec {
                img_mod,
                txt_mod,
                img_qkv,
                txt_qkv,
                norm_q_off,
                norm_k_off,
                norm_added_q_off,
                norm_added_k_off,
                img_out,
                txt_out,
                img_mlp_0,
                img_mlp_2,
                txt_mlp_0,
                txt_mlp_2,
                mlp_hidden_dim,
                control_proj,
            }))
        }
    } else {
        let si = idx - depth_double;
        if is_diffusers {
            let bp = format!("single_transformer_blocks.{si}");
            let modulation =
                pack_linear(st, &format!("{bp}.norm.linear"), DType::BF16, None, sink)?;
            let linear1 = pack_combined_linears(
                st,
                &[
                    &format!("{bp}.attn.to_q"),
                    &format!("{bp}.attn.to_k"),
                    &format!("{bp}.attn.to_v"),
                    &format!("{bp}.proj_mlp"),
                ],
                DType::BF16,
                sink,
            )?;
            let norm_q_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.attn.norm_q.weight"),
                &format!("{bp}.attn.norm_q.scale"),
                sink,
            )?;
            let norm_k_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.attn.norm_k.weight"),
                &format!("{bp}.attn.norm_k.scale"),
                sink,
            )?;
            let linear2 = pack_linear(st, &format!("{bp}.proj_out"), DType::BF16, None, sink)?;
            let cp_pfx = if st.contains(&format!("controlnet_single_blocks.{si}.weight")) {
                format!("controlnet_single_blocks.{si}")
            } else {
                format!("single_controlnet_blocks.{si}")
            };
            let control_proj = pack_linear(st, &cp_pfx, DType::BF16, None, sink)?;
            let mlp_hidden_dim = linear1.out_features - 3 * dim;
            Ok(FluxCtrlBlockEntry::Single(FluxCtrlSingleSpec {
                modulation,
                linear1,
                norm_q_off,
                norm_k_off,
                linear2,
                mlp_hidden_dim,
                control_proj,
            }))
        } else {
            let bp = format!("{pfx}single_blocks.{si}");
            let modulation =
                pack_linear(st, &format!("{bp}.modulation.lin"), DType::BF16, None, sink)?;
            let linear1 = pack_linear(st, &format!("{bp}.linear1"), DType::BF16, None, sink)?;
            let norm_q_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.norm.query_norm.scale"),
                &format!("{bp}.norm.query_norm.weight"),
                sink,
            )?;
            let norm_k_off = push_flux_ctrl_rms(
                st,
                &format!("{bp}.norm.key_norm.scale"),
                &format!("{bp}.norm.key_norm.weight"),
                sink,
            )?;
            let linear2 = pack_linear(st, &format!("{bp}.linear2"), DType::BF16, None, sink)?;
            let cp_pfx = if st.contains(&format!("{pfx}controlnet_single_blocks.{si}.weight")) {
                format!("{pfx}controlnet_single_blocks.{si}")
            } else {
                format!("{pfx}single_controlnet_blocks.{si}")
            };
            let control_proj = pack_linear(st, &cp_pfx, DType::BF16, None, sink)?;
            let mlp_hidden_dim = linear1.out_features - 3 * dim;
            Ok(FluxCtrlBlockEntry::Single(FluxCtrlSingleSpec {
                modulation,
                linear1,
                norm_q_off,
                norm_k_off,
                linear2,
                mlp_hidden_dim,
                control_proj,
            }))
        }
    }
}

pub struct FluxControlNetEngine {
    backend: Arc<CudaBackend>,
    stem_vmm: VmmAllocation,
    stem_mirror: Option<(PinnedHostBuffer, usize)>,
    streamer: BlockStreamer,
    parked: bool,
    latent_input: bool,
    in_channels: usize,
    hint_channels: usize,
    patch_size: usize,
    dim: usize,
    num_heads: usize,
    head_dim: usize,
    context_in_dim: usize,
    vec_in_dim: usize,
    mlp_hidden_dim: usize,
    axes_dim: [usize; 3],
    theta: f64,
    depth_double: usize,
    depth_single: usize,
    img_in: LinearSpec,
    pos_embed_input: LinearSpec,
    txt_in: LinearSpec,
    time_in_0: LinearSpec,
    time_in_2: LinearSpec,
    guidance_in: Option<(LinearSpec, LinearSpec)>,
    vector_in: (LinearSpec, LinearSpec),
    mode_embed_f32: Option<(Vec<f32>, usize)>, // (flat [num_modes * dim], num_modes)
    blocks: Vec<FluxCtrlBlockEntry>,
    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize),
    residuals_vmm: Option<VmmAllocation>,
    residuals_cap: usize,
    last_b: usize,
    last_s_img: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl FluxControlNetEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open Flux ControlNet {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let is_diffusers = st.contains("x_embedder.weight")
            && st.contains("controlnet_x_embedder.weight")
            && st.contains("transformer_blocks.0.attn.to_q.weight");

        let pfx = if is_diffusers {
            ""
        } else {
            ["model.diffusion_model.", "diffusion_model.", ""]
                .into_iter()
                .find(|p| {
                    st.contains(&format!("{p}img_in.weight"))
                        && st.contains(&format!("{p}pos_embed_input.weight"))
                        && st.contains(&format!("{p}double_blocks.0.img_attn.qkv.weight"))
                })
                .with_context(|| {
                    format!(
                        "Checkpoint {} does not match Diffusers or BFL Flux ControlNet layout",
                        st.path().display()
                    )
                })?
        };

        let patch_size = 2usize;
        let mut stem_builder = BlobBuilder::with_capacity(64 << 20);
        let (
            img_in,
            pos_embed_input,
            txt_in,
            time_in_0,
            time_in_2,
            guidance_in,
            vector_in,
            head_dim,
            latent_input,
        ) = if is_diffusers {
            let img = pack_linear(st, "x_embedder", DType::BF16, None, &mut stem_builder)?;
            let pos = pack_linear(
                st,
                "controlnet_x_embedder",
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let txt = pack_linear(st, "context_embedder", DType::BF16, None, &mut stem_builder)?;
            let t0 = pack_linear(
                st,
                "time_text_embed.timestep_embedder.linear_1",
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let t2 = pack_linear(
                st,
                "time_text_embed.timestep_embedder.linear_2",
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let g_opt = if st.contains("time_text_embed.guidance_embedder.linear_1.weight") {
                Some((
                    pack_linear(
                        st,
                        "time_text_embed.guidance_embedder.linear_1",
                        DType::BF16,
                        None,
                        &mut stem_builder,
                    )?,
                    pack_linear(
                        st,
                        "time_text_embed.guidance_embedder.linear_2",
                        DType::BF16,
                        None,
                        &mut stem_builder,
                    )?,
                ))
            } else {
                None
            };
            let v0 = pack_linear(
                st,
                "time_text_embed.text_embedder.linear_1",
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let v2 = pack_linear(
                st,
                "time_text_embed.text_embedder.linear_2",
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let hd = st
                .meta("transformer_blocks.0.attn.norm_q.weight")?
                .shape[0];
            (img, pos, txt, t0, t2, g_opt, (v0, v2), hd, true)
        } else {
            let img = pack_linear(
                st,
                &format!("{pfx}img_in"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let pos = pack_linear(
                st,
                &format!("{pfx}pos_embed_input"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let txt = pack_linear(
                st,
                &format!("{pfx}txt_in"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let t0 = pack_linear(
                st,
                &format!("{pfx}time_in.in_layer"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let t2 = pack_linear(
                st,
                &format!("{pfx}time_in.out_layer"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let g_opt = if st.contains(&format!("{pfx}guidance_in.in_layer.weight")) {
                Some((
                    pack_linear(
                        st,
                        &format!("{pfx}guidance_in.in_layer"),
                        DType::BF16,
                        None,
                        &mut stem_builder,
                    )?,
                    pack_linear(
                        st,
                        &format!("{pfx}guidance_in.out_layer"),
                        DType::BF16,
                        None,
                        &mut stem_builder,
                    )?,
                ))
            } else {
                None
            };
            let v0 = pack_linear(
                st,
                &format!("{pfx}vector_in.in_layer"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let v2 = pack_linear(
                st,
                &format!("{pfx}vector_in.out_layer"),
                DType::BF16,
                None,
                &mut stem_builder,
            )?;
            let hd = st
                .meta(&format!(
                    "{pfx}double_blocks.0.img_attn.norm.query_norm.scale"
                ))
                .or_else(|_| {
                    st.meta(&format!(
                        "{pfx}double_blocks.0.img_attn.norm.query_norm.weight"
                    ))
                })?
                .shape[0];
            let has_rgb_hint = st.contains(&format!("{pfx}input_hint_block.0.weight"))
                || st.contains(&format!("{pfx}input_cond_block.encoder.0.weight"));
            (img, pos, txt, t0, t2, g_opt, (v0, v2), hd, !has_rgb_hint)
        };

        let dim = img_in.out_features;
        let num_heads = dim / head_dim;
        let in_channels = img_in.in_features / (patch_size * patch_size);
        let hint_channels = pos_embed_input.in_features / (patch_size * patch_size);
        let context_in_dim = txt_in.in_features;
        let vec_in_dim = vector_in.0.in_features;

        let mode_key = format!("{pfx}controlnet_mode_embedder.weight");
        let mode_embed_f32 = if st.contains(&mode_key) {
            let m = st.meta(&mode_key)?;
            Some((st.read_f32_vec(&mode_key)?, m.shape[0]))
        } else {
            None
        };

        let stem_vec = stem_builder.finish_vec();
        let stem_vmm = VmmAllocation::alloc(backend, stem_vec.len().max(4096))?;
        stem_vmm.copy_from_host_async(0, &stem_vec, backend.compute_stream())?;
        backend.sync_compute()?;

        let mut depth_double = 0usize;
        if is_diffusers {
            while st.contains(&format!("transformer_blocks.{depth_double}.attn.to_q.weight"))
                && st.contains(&format!("controlnet_blocks.{depth_double}.weight"))
            {
                depth_double += 1;
            }
        } else {
            while st.contains(&format!(
                "{pfx}double_blocks.{depth_double}.img_attn.qkv.weight"
            )) && (st.contains(&format!("{pfx}controlnet_blocks.{depth_double}.weight"))
                || st.contains(&format!(
                    "{pfx}controlnet_blocks.{depth_double}.linear.weight"
                )))
            {
                depth_double += 1;
            }
        }
        if depth_double == 0 {
            bail!("Flux ControlNet contains 0 double_blocks");
        }

        let mut depth_single = 0usize;
        if is_diffusers {
            while st.contains(&format!(
                "single_transformer_blocks.{depth_single}.attn.to_q.weight"
            )) && (st.contains(&format!("controlnet_single_blocks.{depth_single}.weight"))
                || st.contains(&format!("single_controlnet_blocks.{depth_single}.weight")))
            {
                depth_single += 1;
            }
        } else {
            while st.contains(&format!(
                "{pfx}single_blocks.{depth_single}.linear1.weight"
            )) && (st.contains(&format!(
                "{pfx}controlnet_single_blocks.{depth_single}.weight"
            )) || st.contains(&format!(
                "{pfx}single_controlnet_blocks.{depth_single}.weight"
            )))
            {
                depth_single += 1;
            }
        }

        let total_blocks = depth_double + depth_single;
        let mut block_caps = Vec::with_capacity(total_blocks);
        for i in 0..depth_double {
            let cap = if is_diffusers {
                let bp = format!("transformer_blocks.{i}");
                estimate_packed_linear_bytes(st, &format!("{bp}.norm1.linear"), DType::BF16)?
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.norm1_context.linear"),
                        DType::BF16,
                    )?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.attn.to_q"), DType::BF16)?
                        * 6
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.attn.to_out.0"),
                        DType::BF16,
                    )? * 2
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.ff.net.0.proj"),
                        DType::BF16,
                    )? * 2
                    + estimate_packed_linear_bytes(st, &format!("{bp}.ff.net.2"), DType::BF16)?
                        * 2
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("controlnet_blocks.{i}"),
                        DType::BF16,
                    )?
                    + (2 << 20)
            } else {
                let bp = format!("{pfx}double_blocks.{i}");
                estimate_packed_linear_bytes(st, &format!("{bp}.img_mod.lin"), DType::BF16)? * 2
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.img_attn.qkv"),
                        DType::BF16,
                    )? * 2
                    + estimate_packed_linear_bytes(
                        st,
                        &format!("{bp}.img_attn.proj"),
                        DType::BF16,
                    )? * 2
                    + estimate_packed_linear_bytes(st, &format!("{bp}.img_mlp.0"), DType::BF16)?
                        * 2
                    + estimate_packed_linear_bytes(st, &format!("{bp}.img_mlp.2"), DType::BF16)?
                        * 2
                    + dim * dim * 2
                    + (2 << 20)
            };
            block_caps.push(cap);
        }
        for si in 0..depth_single {
            let cap = if is_diffusers {
                let bp = format!("single_transformer_blocks.{si}");
                estimate_packed_linear_bytes(st, &format!("{bp}.norm.linear"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.attn.to_q"), DType::BF16)?
                        * 3
                    + estimate_packed_linear_bytes(st, &format!("{bp}.proj_mlp"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.proj_out"), DType::BF16)?
                    + dim * dim * 2
                    + (2 << 20)
            } else {
                let bp = format!("{pfx}single_blocks.{si}");
                estimate_packed_linear_bytes(st, &format!("{bp}.modulation.lin"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.linear1"), DType::BF16)?
                    + estimate_packed_linear_bytes(st, &format!("{bp}.linear2"), DType::BF16)?
                    + dim * dim * 2
                    + (2 << 20)
            };
            block_caps.push(cap);
        }

        let headroom = (512 << 20).min(backend.vram_budget_bytes() / 4);
        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| {
                pack_flux_ctrl_block_into(
                    st,
                    pfx,
                    is_diffusers,
                    depth_double,
                    dim,
                    idx,
                    writer,
                )
            },
            |idx| {
                let mut b = BlobBuilder::with_capacity(block_caps[idx]);
                let sp = pack_flux_ctrl_block_into(
                    st,
                    pfx,
                    is_diffusers,
                    depth_double,
                    dim,
                    idx,
                    &mut b,
                )?;
                Ok((sp, b.finish_vec()))
            },
        )?;

        let mlp_hidden_dim = blocks
            .iter()
            .map(|e| match e {
                FluxCtrlBlockEntry::Double(d) => d.mlp_hidden_dim,
                FluxCtrlBlockEntry::Single(s) => s.mlp_hidden_dim,
            })
            .max()
            .unwrap_or(4 * dim);

        Ok(Self {
            backend: Arc::clone(backend),
            stem_vmm,
            stem_mirror: None,
            streamer,
            parked: false,
            latent_input,
            in_channels,
            hint_channels,
            patch_size,
            dim,
            num_heads,
            head_dim,
            context_in_dim,
            vec_in_dim,
            mlp_hidden_dim,
            axes_dim: [16, 56, 56],
            theta: 10000.0,
            depth_double,
            depth_single,
            img_in,
            pos_embed_input,
            txt_in,
            time_in_0,
            time_in_2,
            guidance_in,
            vector_in,
            mode_embed_f32,
            blocks,
            pe_vmm: None,
            pe_cap_bytes: 0,
            pe_key: (0, 0, 0),
            residuals_vmm: None,
            residuals_cap: 0,
            last_b: 0,
            last_s_img: 0,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn hint_channels(&self) -> usize {
        self.hint_channels
    }

    pub fn context_in_dim(&self) -> usize {
        self.context_in_dim
    }

    pub fn vec_in_dim(&self) -> usize {
        self.vec_in_dim
    }

    pub fn depth_double(&self) -> usize {
        self.depth_double
    }

    pub fn depth_single(&self) -> usize {
        self.depth_single
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem_vmm.mapped_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.pe_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .residuals_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    fn ensure_pe(&mut self, h_len: usize, w_len: usize, s_txt_eff: usize) -> Result<*const f32> {
        let key = (h_len, w_len, s_txt_eff);
        if self.pe_key == key && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }
        let s_img = h_len * w_len;
        let s_tot = s_txt_eff + s_img;
        let mut ids = vec![0.0f32; s_tot * 3];
        for hp in 0..h_len {
            for wp in 0..w_len {
                let row = s_txt_eff + hp * w_len + wp;
                ids[row * 3] = 0.0;
                ids[row * 3 + 1] = hp as f32;
                ids[row * 3 + 2] = wp as f32;
            }
        }
        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &self.axes_dim, self.theta);
        let needed = (pe_f32.len() * 4).max(256);
        if self.pe_cap_bytes < needed || self.pe_vmm.is_none() {
            self.pe_vmm = None;
            self.pe_cap_bytes = 0;
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.pe_cap_bytes = needed;
        }
        let vmm = self.pe_vmm.as_ref().unwrap();
        vmm.copy_from_host_async(0, bytemuck::cast_slice(&pe_f32), self.backend.compute_stream())?;
        self.pe_key = key;
        Ok(vmm.as_ptr() as *const f32)
    }

    /// Runs Flux ControlNet on GPU device pointers and returns `(double_slots, single_slots)` ready for
    /// `FluxEngine::set_control_residual_slots`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        hint_dev: *const c_void,
        hint_dtype: DType,
        timesteps_host: &[f32],
        guidance_host: Option<&[f32]>,
        context_bf16_dev: *const c_void,
        s_txt: usize,
        y_vec_bf16_dev: *const c_void,
        control_mode: Option<usize>,
        b: usize,
        h_orig: usize,
        w_orig: usize,
        main_double_layers: usize,
        main_single_layers: usize,
        strength: f32,
    ) -> Result<(
        Vec<Option<(*const c_void, f32)>>,
        Vec<Option<(*const c_void, f32)>>,
    )> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let p = self.patch_size;
        let h_len = (h_orig + (p / 2)) / p;
        let w_len = (w_orig + (p / 2)) / p;
        let s_img = h_len * w_len;
        let mode_tok = usize::from(control_mode.is_some() && self.mode_embed_f32.is_some());
        let s_txt_eff = s_txt + mode_tok;
        let s_tot = s_txt_eff + s_img;
        let d = self.dim;
        let ffn = self.mlp_hidden_dim;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe(h_len, w_len, s_txt_eff)?;
        let align = |v: usize| (v + 255) & !255;

        let single_res_bytes = align(b * s_img * d * 2);
        let total_res_blocks = self.depth_double + self.depth_single;
        let total_res_bytes = (single_res_bytes * total_res_blocks).max(4096);
        if self.residuals_cap < total_res_bytes {
            self.residuals_vmm = None;
            self.residuals_cap = 0;
            self.residuals_vmm = Some(VmmAllocation::alloc(&self.backend, total_res_bytes)?);
            self.residuals_cap = total_res_bytes;
        }

        let max_rows = b * s_tot;
        let max_k = (d + ffn)
            .max(self.context_in_dim)
            .max(self.vec_in_dim)
            .max(self.pos_embed_input.in_features);
        let max_n = (3 * d + ffn).max(6 * d);
        let patch_max_in = self.img_in.in_features.max(self.pos_embed_input.in_features);

        let mut cursor = 0usize;
        let off_patch_in = cursor;
        cursor += align(b * s_img * patch_max_in * 2);
        let off_joint_x = cursor; // `[B, s_txt_eff + s_img, d]`
        cursor += align(b * s_tot * d * 2);
        let off_img = cursor;
        cursor += align(b * s_img * d * 2);
        let off_txt = cursor;
        cursor += align(b * s_txt_eff * d * 2);
        let off_sin = cursor;
        cursor += align(b * 256 * 2);
        let off_vec = cursor;
        cursor += align(b * d * 2);
        let off_silu_vec = cursor;
        cursor += align(b * d * 2);
        let off_vec_tmp = cursor;
        cursor += align(b * d * 2);
        let off_mod_img = cursor;
        cursor += align(b * 6 * d * 2);
        let off_mod_txt = cursor;
        cursor += align(b * 6 * d * 2);
        let off_norm_buf = cursor;
        cursor += align(max_rows * d * 2);
        let off_qkv_out = cursor;
        cursor += align(max_rows * (3 * d + ffn) * 2);
        let off_mlp_act = cursor;
        cursor += align(max_rows * (d + ffn) * 2);
        let off_joint_q = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_joint_k = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_joint_v = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_attn_cat = cursor;
        cursor += align(b * s_tot * d * 2);
        let off_proj_out = cursor;
        cursor += align(max_rows * d * 2);
        let off_q_act = cursor;
        cursor += align(max_rows * max_k);
        let off_row_sc = cursor;
        cursor += align(max_rows * 4);
        let off_c_i32 = cursor;
        cursor += align(max_rows * max_n * 4);
        let off_act_buf = cursor;
        cursor += align(max_rows * max_k * 2);

        if self.scratch_cap < cursor {
            self.scratch_vmm = None;
            self.scratch_cap = 0;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, cursor.max(4096))?);
            self.scratch_cap = cursor.max(4096);
        }

        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let r_base = self.residuals_vmm.as_ref().unwrap().as_ptr() as *mut u8;
        let stem_base = self.stem_vmm.as_ptr();
        let stream = self.backend.compute_stream();

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_act) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        let img_buf = s_base.add(off_img) as *mut c_void;
        let txt_buf = s_base.add(off_txt) as *mut c_void;

        // 1. `img = img_in(patchify(x)) + pos_embed_input(patchify(hint))`
        let x_code = match x_dtype {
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
            x_code,
            stream,
        );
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

        let hint_code = match hint_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            hint_dev,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.hint_channels as i32,
            1,
            h_orig as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            hint_code,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.pos_embed_input,
            stem_base,
            s_base.add(off_patch_in) as *const c_void,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::AddResidual,
            img_buf,
            std::ptr::null(),
            std::ptr::null(),
            img_buf,
            &lscratch,
        )?;

        // 2. `txt = txt_in(context)` (+ optional union mode token prepended at slot 0)
        if mode_tok == 0 {
            exec_linear(
                &self.backend,
                &self.txt_in,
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
                txt_buf,
                &lscratch,
            )?;
        } else {
            let proj_tmp = s_base.add(off_proj_out) as *mut c_void;
            exec_linear(
                &self.backend,
                &self.txt_in,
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
                proj_tmp,
                &lscratch,
            )?;
            let (ref tbl, num_modes) = self.mode_embed_f32.as_ref().unwrap();
            let mi = control_mode.unwrap().min(*num_modes - 1);
            let mut mode_bf16 = vec![0u8; d * 2];
            for (dc, &fv) in mode_bf16
                .chunks_exact_mut(2)
                .zip(tbl[mi * d..(mi + 1) * d].iter())
            {
                dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
            }
            for bi in 0..b {
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                    off_txt + bi * s_txt_eff * d * 2,
                    &mode_bf16,
                    stream,
                )?;
                dinkster_hal::d2d_copy_async(
                    s_base.add(off_txt + (bi * s_txt_eff + 1) * d * 2) as *mut c_void,
                    (proj_tmp as *const u8).add(bi * s_txt * d * 2) as *const c_void,
                    s_txt * d * 2,
                    stream,
                )?;
            }
        }

        // 3. `vec = time_in(t_sin) + guidance_in(g_sin) + vector_in(y)` -> `silu_vec = silu(vec)`
        let mut t_vec = Vec::with_capacity(b);
        for bi in 0..b {
            t_vec.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_vec, 256, 1000.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_sin,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        exec_linear(
            &self.backend,
            &self.time_in_0,
            stem_base,
            s_base.add(off_sin) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_vec_tmp) as *mut c_void,
            &lscratch,
        )?;
        dk_silu_bf16(
            s_base.add(off_vec_tmp) as *const c_void,
            s_base.add(off_vec_tmp) as *mut c_void,
            (b * d) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.time_in_2,
            stem_base,
            s_base.add(off_vec_tmp) as *const c_void,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_vec) as *mut c_void,
            &lscratch,
        )?;

        if let (Some((ref g0, ref g2)), Some(gh)) = (&self.guidance_in, guidance_host) {
            let mut g_vec = Vec::with_capacity(b);
            for bi in 0..b {
                g_vec.push(gh[bi.min(gh.len() - 1)]);
            }
            let g_sin = build_flux_timestep_embedding_bf16(&g_vec, 256, 1000.0);
            self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                off_sin,
                bytemuck::cast_slice(&g_sin),
                stream,
            )?;
            exec_linear(
                &self.backend,
                g0,
                stem_base,
                s_base.add(off_sin) as *const c_void,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_vec_tmp) as *mut c_void,
                &lscratch,
            )?;
            dk_silu_bf16(
                s_base.add(off_vec_tmp) as *const c_void,
                s_base.add(off_vec_tmp) as *mut c_void,
                (b * d) as i64,
                stream,
            );
            exec_linear(
                &self.backend,
                g2,
                stem_base,
                s_base.add(off_vec_tmp) as *const c_void,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::AddResidual,
                s_base.add(off_vec) as *mut c_void,
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_vec) as *mut c_void,
                &lscratch,
            )?;
        }

        if !y_vec_bf16_dev.is_null() {
            exec_linear(
                &self.backend,
                &self.vector_in.0,
                stem_base,
                y_vec_bf16_dev,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_vec_tmp) as *mut c_void,
                &lscratch,
            )?;
            dk_silu_bf16(
                s_base.add(off_vec_tmp) as *const c_void,
                s_base.add(off_vec_tmp) as *mut c_void,
                (b * d) as i64,
                stream,
            );
            exec_linear(
                &self.backend,
                &self.vector_in.1,
                stem_base,
                s_base.add(off_vec_tmp) as *const c_void,
                b,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::AddResidual,
                s_base.add(off_vec) as *mut c_void,
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_vec) as *mut c_void,
                &lscratch,
            )?;
        }
        dk_silu_bf16(
            s_base.add(off_vec) as *const c_void,
            s_base.add(off_silu_vec) as *mut c_void,
            (b * d) as i64,
            stream,
        );

        let blocks_ref = &self.blocks;
        let depth_double = self.depth_double;
        let depth_single = self.depth_single;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let pe_txt_ptr = pe_ptr;
        let pe_img_ptr = pe_ptr.add(s_txt_eff * rot_pairs * 4);
        let silu_vec_ptr = s_base.add(off_silu_vec) as *const c_void;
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
        let joint_x_ptr = s_base.add(off_joint_x);

        self.streamer.run_all(None, |block_idx, blk_gpu_ptr, be| {
            let b_stream = be.compute_stream();
            let blk_u8 = blk_gpu_ptr as *const u8;
            match &blocks_ref[block_idx] {
                FluxCtrlBlockEntry::Double(blk) => {
                    exec_linear(
                        be,
                        &blk.img_mod,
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
                    exec_linear(
                        be,
                        &blk.txt_mod,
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
                    let img_joint_byte_off = s_txt_eff * d * 2;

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
                        qkv_out_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    let img_qkv_b_stride = (s_img * 3 * d) as i64;
                    dk_rms_rope_2x2_strided_bf16(
                        qkv_out_ptr as *const c_void,
                        img_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(blk.norm_q_off) as *const c_void,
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
                        qkv_out_ptr.add(d * 2) as *const c_void,
                        img_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(blk.norm_k_off) as *const c_void,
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
                        qkv_out_ptr.add(2 * d * 2) as *const c_void,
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
                        s_txt_eff as i32,
                        d as i32,
                        FLUX_LN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &blk.txt_qkv,
                        blk_gpu_ptr,
                        norm_buf_ptr,
                        b * s_txt_eff,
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
                    let txt_qkv_b_stride = (s_txt_eff * 3 * d) as i64;
                    dk_rms_rope_2x2_strided_bf16(
                        qkv_out_ptr as *const c_void,
                        txt_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(blk.norm_added_q_off) as *const c_void,
                        pe_txt_ptr,
                        1,
                        rot_pairs as i32,
                        joint_q_ptr as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_txt_eff as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );
                    dk_rms_rope_2x2_strided_bf16(
                        qkv_out_ptr.add(d * 2) as *const c_void,
                        txt_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(blk.norm_added_k_off) as *const c_void,
                        pe_txt_ptr,
                        1,
                        rot_pairs as i32,
                        joint_k_ptr as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_txt_eff as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );
                    dk_copy_2d_strided_bf16(
                        qkv_out_ptr.add(2 * d * 2) as *const c_void,
                        txt_qkv_b_stride,
                        qkv_s_stride,
                        joint_v_ptr as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_txt_eff as i32,
                        d as i32,
                        b_stream,
                    );

                    flash_attn_bf16_checked(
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
                            (s_txt_eff * d) as i64,
                            d as i64,
                            b as i32,
                            s_txt_eff as i32,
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
                        &blk.txt_out,
                        blk_gpu_ptr,
                        txt_attn_src,
                        b * s_txt_eff,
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
                        (s_txt_eff * d) as i64,
                        d as i64,
                        txt_gt1,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_txt_eff as i32,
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
                    dk_flux_mlp_act_strided_bf16(
                        qkv_out_ptr as *const c_void,
                        blk.mlp_hidden_dim as i64,
                        mlp_act_ptr,
                        blk.mlp_hidden_dim as i64,
                        (b * s_img) as i64,
                        blk.mlp_hidden_dim as i32,
                        0,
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
                        s_txt_eff as i32,
                        d as i32,
                        FLUX_LN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &blk.txt_mlp_0,
                        blk_gpu_ptr,
                        norm_buf_ptr,
                        b * s_txt_eff,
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
                    dk_flux_mlp_act_strided_bf16(
                        qkv_out_ptr as *const c_void,
                        blk.mlp_hidden_dim as i64,
                        mlp_act_ptr,
                        blk.mlp_hidden_dim as i64,
                        (b * s_txt_eff) as i64,
                        blk.mlp_hidden_dim as i32,
                        0,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &blk.txt_mlp_2,
                        blk_gpu_ptr,
                        mlp_act_ptr,
                        b * s_txt_eff,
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
                        (s_txt_eff * d) as i64,
                        d as i64,
                        txt_gt2,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_txt_eff as i32,
                        d as i32,
                        b_stream,
                    );

                    // Write `controlnet_blocks[block_idx](img_buf)` into `residuals_vmm[block_idx]`
                    let res_dst = r_base.add(block_idx * single_res_bytes) as *mut c_void;
                    exec_linear(
                        be,
                        &blk.control_proj,
                        blk_gpu_ptr,
                        img_buf,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        res_dst,
                        &lscratch,
                    )?;

                    // If transitioning from last double block into single blocks, assemble `[txt; img]` into `joint_x_ptr`
                    if block_idx + 1 == depth_double && depth_single > 0 {
                        dk_copy_2d_strided_bf16(
                            txt_buf,
                            (s_txt_eff * d) as i64,
                            d as i64,
                            joint_x_ptr as *mut c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            b as i32,
                            s_txt_eff as i32,
                            d as i32,
                            b_stream,
                        );
                        dk_copy_2d_strided_bf16(
                            img_buf,
                            (s_img * d) as i64,
                            d as i64,
                            joint_x_ptr.add(s_txt_eff * d * 2) as *mut c_void,
                            (s_tot * d) as i64,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );
                    }
                }
                FluxCtrlBlockEntry::Single(sblk) => {
                    exec_linear(
                        be,
                        &sblk.modulation,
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
                    let mod3_b_stride = (3 * d) as i64;
                    let s_sh = mod_img_ptr as *const c_void;
                    let s_sc = mod_img_ptr.add(d * 2) as *const c_void;
                    let s_gt = mod_img_ptr.add(2 * d * 2) as *const c_void;

                    dk_layernorm_adaln_bf16(
                        joint_x_ptr as *const c_void,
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
                        &sblk.linear1,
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
                        qkv_out_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    let l1_width = 3 * d + sblk.mlp_hidden_dim;
                    let l1_b_stride = (s_tot * l1_width) as i64;
                    dk_rms_rope_2x2_strided_bf16(
                        qkv_out_ptr as *const c_void,
                        l1_b_stride,
                        l1_width as i64,
                        blk_u8.add(sblk.norm_q_off) as *const c_void,
                        pe_ptr,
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
                        qkv_out_ptr.add(d * 2) as *const c_void,
                        l1_b_stride,
                        l1_width as i64,
                        blk_u8.add(sblk.norm_k_off) as *const c_void,
                        pe_ptr,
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
                    dk_copy_2d_strided_bf16(
                        qkv_out_ptr.add(2 * d * 2) as *const c_void,
                        l1_b_stride,
                        l1_width as i64,
                        joint_v_ptr as *mut c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        b_stream,
                    );

                    // Assemble `[attn(d) | gelu(mlp(ffn))]` into `mlp_act_ptr` (`[b * s_tot, d + ffn]`)
                    let l2_in_width = d + sblk.mlp_hidden_dim;
                    flash_attn_bf16_checked(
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
                    dk_copy_2d_strided_bf16(
                        attn_cat_ptr as *const c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        mlp_act_ptr,
                        (s_tot * l2_in_width) as i64,
                        l2_in_width as i64,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        b_stream,
                    );
                    dk_flux_mlp_act_strided_bf16(
                        qkv_out_ptr.add(3 * d * 2) as *const c_void,
                        l1_width as i64,
                        (mlp_act_ptr as *mut u8).add(d * 2) as *mut c_void,
                        l2_in_width as i64,
                        (b * s_tot) as i64,
                        sblk.mlp_hidden_dim as i32,
                        0,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &sblk.linear2,
                        blk_gpu_ptr,
                        mlp_act_ptr,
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
                        joint_x_ptr as *mut c_void,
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

                    // Extract `joint_x[:, s_txt_eff..s_tot]` -> `img_buf`, then `control_proj(img_buf)` -> `residuals_vmm[block_idx]`
                    dk_copy_2d_strided_bf16(
                        joint_x_ptr.add(s_txt_eff * d * 2) as *const c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        img_buf,
                        (s_img * d) as i64,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );
                    let res_dst = r_base.add(block_idx * single_res_bytes) as *mut c_void;
                    exec_linear(
                        be,
                        &sblk.control_proj,
                        blk_gpu_ptr,
                        img_buf,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        res_dst,
                        &lscratch,
                    )?;
                }
            }
            Ok(())
        })?;

        self.last_b = b;
        self.last_s_img = s_img;
        let rep_d = (main_double_layers + self.depth_double - 1) / self.depth_double;
        let mut double_slots = Vec::with_capacity(main_double_layers);
        if self.latent_input {
            for bi in 0..self.depth_double {
                let ptr = r_base.add(bi * single_res_bytes) as *const c_void;
                for _ in 0..rep_d {
                    if double_slots.len() < main_double_layers {
                        double_slots.push(Some((ptr, strength)));
                    }
                }
            }
        } else {
            for _ in 0..rep_d {
                for bi in 0..self.depth_double {
                    if double_slots.len() < main_double_layers {
                        let ptr = r_base.add(bi * single_res_bytes) as *const c_void;
                        double_slots.push(Some((ptr, strength)));
                    }
                }
            }
        }

        let mut single_slots = Vec::new();
        if self.depth_single > 0 && main_single_layers > 0 {
            let rep_s = (main_single_layers + self.depth_single - 1) / self.depth_single;
            single_slots.reserve(main_single_layers);
            if self.latent_input {
                for si in 0..self.depth_single {
                    let ptr =
                        r_base.add((self.depth_double + si) * single_res_bytes) as *const c_void;
                    for _ in 0..rep_s {
                        if single_slots.len() < main_single_layers {
                            single_slots.push(Some((ptr, strength)));
                        }
                    }
                }
            } else {
                for _ in 0..rep_s {
                    for si in 0..self.depth_single {
                        if single_slots.len() < main_single_layers {
                            let ptr = r_base.add((self.depth_double + si) * single_res_bytes)
                                as *const c_void;
                            single_slots.push(Some((ptr, strength)));
                        }
                    }
                }
            }
        }

        Ok((double_slots, single_slots))
    }

    /// Builds `ControlScheduleDeviceTable`-modulated `(double_ops, single_ops)` for `FluxEngine::add_modulated_control_ops`
    /// after `forward_device` has populated `residuals_vmm`.
    /// Note: `double_ops` use `slot_idx = di` (`0..main_double_layers`) and `single_ops` use
    /// `slot_idx = main_double_layers + si` so `ControlWeights` `stream_multipliers: [double_mult, single_mult]`
    /// with `split_idx = Some(main_double_layers)` works natively!
    pub fn modulated_ops(
        &self,
        main_double_layers: usize,
        main_single_layers: usize,
        table_ptr: *const ControlScheduleDeviceTable,
    ) -> (
        Vec<(usize, UnetModulatedResidualOp)>,
        Vec<(usize, UnetModulatedResidualOp)>,
    ) {
        let (mut d_ops, mut s_ops) = (Vec::new(), Vec::new());
        let Some(ref vmm) = self.residuals_vmm else {
            return (d_ops, s_ops);
        };
        if self.last_b == 0
            || self.last_s_img == 0
            || self.depth_double == 0
            || table_ptr.is_null()
        {
            return (d_ops, s_ops);
        }
        let single_res_bytes = self.last_b * self.last_s_img * self.dim * 2;
        let r_base = vmm.as_ptr() as *const u8;
        let rep_d = (main_double_layers + self.depth_double - 1) / self.depth_double;
        let mut di = 0usize;
        if self.latent_input {
            for bi in 0..self.depth_double {
                let addr = unsafe { r_base.add(bi * single_res_bytes) } as usize;
                for _ in 0..rep_d {
                    if di < main_double_layers {
                        d_ops.push((
                            di,
                            UnetModulatedResidualOp {
                                src_bf16_addr: addr,
                                src_b: self.last_b,
                                block_idx: di,
                                table_ptr,
                            },
                        ));
                        di += 1;
                    }
                }
            }
        } else {
            for _ in 0..rep_d {
                for bi in 0..self.depth_double {
                    if di < main_double_layers {
                        let addr = unsafe { r_base.add(bi * single_res_bytes) } as usize;
                        d_ops.push((
                            di,
                            UnetModulatedResidualOp {
                                src_bf16_addr: addr,
                                src_b: self.last_b,
                                block_idx: di,
                                table_ptr,
                            },
                        ));
                        di += 1;
                    }
                }
            }
        }
        if self.depth_single > 0 && main_single_layers > 0 {
            let rep_s = (main_single_layers + self.depth_single - 1) / self.depth_single;
            let mut si = 0usize;
            if self.latent_input {
                for sbi in 0..self.depth_single {
                    let addr = unsafe {
                        r_base.add((self.depth_double + sbi) * single_res_bytes)
                    } as usize;
                    for _ in 0..rep_s {
                        if si < main_single_layers {
                            s_ops.push((
                                si,
                                UnetModulatedResidualOp {
                                    src_bf16_addr: addr,
                                    src_b: self.last_b,
                                    block_idx: main_double_layers + si,
                                    table_ptr,
                                },
                            ));
                            si += 1;
                        }
                    }
                }
            } else {
                for _ in 0..rep_s {
                    for sbi in 0..self.depth_single {
                        if si < main_single_layers {
                            let addr = unsafe {
                                r_base.add((self.depth_double + sbi) * single_res_bytes)
                            } as usize;
                            s_ops.push((
                                si,
                                UnetModulatedResidualOp {
                                    src_bf16_addr: addr,
                                    src_b: self.last_b,
                                    block_idx: main_double_layers + si,
                                    table_ptr,
                                },
                            ));
                            si += 1;
                        }
                    }
                }
            }
        }
        (d_ops, s_ops)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_and_run_flux_host_f32(
        &mut self,
        flux: &mut FluxEngine,
        strength: f32,
        x_nchw_f32: &[f32],
        hint_nchw_f32: &[f32],
        timesteps: &[f32],
        guidance: Option<&[f32]>,
        context_f32: &[f32],
        s_txt: usize,
        y_vec_f32: &[f32],
        control_mode: Option<usize>,
        b: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let stream = self.backend.compute_stream();
        let x_vmm = VmmAllocation::alloc(&self.backend, (x_nchw_f32.len() * 4).max(4096))?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_nchw_f32), stream)?;
        let h_vmm = VmmAllocation::alloc(&self.backend, (hint_nchw_f32.len() * 4).max(4096))?;
        h_vmm.copy_from_host_async(0, bytemuck::cast_slice(hint_nchw_f32), stream)?;

        let mut ctx_bf16 = vec![0u8; context_f32.len() * 2];
        for (dc, &fv) in ctx_bf16.chunks_exact_mut(2).zip(context_f32.iter()) {
            dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
        }
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len().max(4096))?;
        ctx_vmm.copy_from_host_async(0, &ctx_bf16, stream)?;

        let mut y_bf16 = vec![0u8; y_vec_f32.len() * 2];
        for (dc, &fv) in y_bf16.chunks_exact_mut(2).zip(y_vec_f32.iter()) {
            dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
        }
        let y_vmm = VmmAllocation::alloc(&self.backend, y_bf16.len().max(4096))?;
        y_vmm.copy_from_host_async(0, &y_bf16, stream)?;

        let out_elems = b * flux.out_channels() * h * w;
        let out_vmm = VmmAllocation::alloc(&self.backend, (out_elems * 4).max(4096))?;

        unsafe {
            let (d_slots, s_slots) = self.forward_device(
                x_vmm.ptr_offset(0),
                DType::F32,
                h_vmm.ptr_offset(0),
                DType::F32,
                timesteps,
                guidance,
                ctx_vmm.ptr_offset(0),
                s_txt,
                y_vmm.ptr_offset(0),
                control_mode,
                b,
                h,
                w,
                flux.depth_double(),
                flux.depth_single(),
                strength,
            )?;
            flux.set_control_residual_slots(d_slots, s_slots);
            let res = flux.forward_device(
                x_vmm.ptr_offset(0),
                DType::F32,
                timesteps,
                ctx_vmm.ptr_offset(0),
                s_txt,
                y_vmm.ptr_offset(0) as *const c_void,
                guidance,
                out_vmm.ptr_offset(0),
                DType::F32,
                b,
                h,
                w,
            );
            flux.clear_control_residual_slots();
            res?;
        }

        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "flux_controlnet",
            self.stem_vmm.len_bytes(),
            scratch_estimate_bytes.max(self.scratch_cap + self.residuals_cap),
            self.streamer.block_caps_bytes(),
        )
    }
}

impl ParkableStage for FluxControlNetEngine {
    fn stage_name(&self) -> &str {
        "flux_controlnet"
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
        if let Some(v) = self.residuals_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.residuals_cap = 0;
        if let Some(v) = self.pe_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.pe_cap_bytes = 0;
        self.pe_key = (0, 0, 0);
        freed += park_vmm_with_mirror(&self.backend, &mut self.stem_vmm, &mut self.stem_mirror)?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        mapped += resume_vmm_from_mirror(&self.backend, &mut self.stem_vmm, &self.stem_mirror)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}
