//! DiT & Block-Wise ControlNet Engines for `dinkster-runtime`:
//.
//! Unifies DiT and `"MODEL_PATCH"` control networks under the `ControlSlotEnvelope` /
//! `ControlScheduleDeviceTable` modulation system (2D `(Timestep x LatentFrame)` schedules, universal
//! Soft/Custom per-block weight curves, `PositiveOnly` CFG lane scoping, spatial/temporal soft
//! `weight_mask`, and multi-slot stacking):
//! 1. `QwenImageDiffSynthBlockWiseEngine` (`qwen_image_{canny,depth,inpaint}_diffsynth_controlnet`)
//! 2. `QwenImageFunControlEngine` (`Qwen-Image-2512-Fun-Controlnet-Union*`)
//! 3. `NextDiTFunControlEngine` (`Z-Image-Turbo-Fun-Controlnet-Union-2.1*` & `lite`, including `broken` checkpoint detection)
//! 4. `MiniMaxH3FunControlEngine` (`minimax_h3_fun_controlnet_union_pruned_int8_convrot`)
//! 5. `WanUni3CControlEngine` (`WanUni3CControlnet`)

use crate::flux::{build_comfy_embed_nd_2x2_f32, build_flux_timestep_embedding_bf16};
use crate::host_layout::{CheckpointHost, HostSpec};
use crate::minimax_h3::{DitBlockSpec, MiniMaxH3ControlHook, MiniMaxH3Model, WorkspaceLayout};
use crate::nextdit::{
    NextDiTBlockHookIds, NextDiTBlockSpec, NextDiTControlHook, NextDiTEngine, NextDiTStageKind,
};
use crate::qwen_image::{QwenBlockWiseControlHook, QwenImageBlockSpec, QwenImageEngine};
use crate::unet::UnetModulatedResidualOp;
use crate::wan::WanEngine;
use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, ManagedWorkspace, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_cast_f32_to_bf16, dk_copy_2d_strided_bf16,
    dk_flux_mlp_act_strided_bf16, dk_gated_residual_adaln_bf16, dk_gelu_exact_bf16,
    dk_layernorm_adaln_bf16, dk_patchify_3d_ex_to_bf16, dk_patchify_3d_to_bf16, dk_rms_norm_bf16,
    dk_rms_rope_2x2_strided_bf16, dk_scaled_add_bf16, dk_silu_bf16, flash_attn_bf16_checked,
    EpilogueMode, InputAct,
};
use dinkster_nn::control_slots::{wan_process_latent_in_inplace, ControlScheduleDeviceTable};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::runtime_ext::{AttentionConfig, DenseAttentionKind, SequenceLayout};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobSink,
    BlockStreamer, LinearEncoding, LinearScratch, LinearSpec, WindowBlobSink,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const QWEN_EPS: f32 = 1e-6;
const UNI3C_LN_EPS: f32 = 1e-5;
const UNI3C_QK_EPS: f32 = 1e-6;

fn pack_bf16_vec(st: &SafetensorsFile, key: &str, sink: &mut impl BlobSink) -> Result<usize> {
    let n = st.bf16_byte_len(key)?;
    let (off, dst) = sink.alloc_aligned_slice(n);
    if !dst.is_empty() {
        st.write_bf16_into(key, dst)?;
    }
    Ok(off)
}

fn build_wan_sinusoidal_bf16(timesteps: &[f32], freq_dim: usize) -> Vec<bf16> {
    let half = freq_dim / 2;
    let b = timesteps.len();
    let mut out = vec![bf16::ZERO; b * freq_dim];
    let log_10000 = (10000.0f64).ln();
    for (bi, &t_val) in timesteps.iter().enumerate() {
        let t_f64 = t_val as f64;
        for i in 0..half {
            let freq = (-log_10000 * (i as f64) / (half as f64)).exp();
            let arg = t_f64 * freq;
            out[bi * freq_dim + i] = bf16::from_f32(arg.cos() as f32);
            out[bi * freq_dim + half + i] = bf16::from_f32(arg.sin() as f32);
        }
    }
    out
}

// ============================================================================
// 1. `QwenImageDiffSynthBlockWiseEngine` (`qwen_image_*_diffsynth_controlnet`)
// ============================================================================

#[derive(Clone)]
struct DiffSynthBlockWiseSpec {
    x_rms_off: usize,
    y_rms_off: usize,
    input_proj: LinearSpec,
    output_proj: LinearSpec,
}

#[derive(Clone)]
struct ControlLatent {
    values: Arc<crate::unified::ConditioningBuffer>,
    b: usize,
    h: usize,
    w: usize,
}

impl ControlLatent {
    fn projected_bytes(&self, dim: usize) -> usize {
        self.b * self.h.div_ceil(2) * self.w.div_ceil(2) * dim * 2
    }
}

pub struct QwenImageDiffSynthBlockWiseEngine {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    dim: usize,
    lowrank_dim: usize,
    in_features: usize,
    hint_channels: usize, // 16 (Canny/Depth) or 17 (Inpaint `[latent(16), 1.0 - mask(1)]`)
    img_in: LinearSpec,
    blocks: Vec<DiffSynthBlockWiseSpec>,
    y_vmm: Option<VmmAllocation>,
    hint: Option<ControlLatent>,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    strength: f32,
    schedule_table: *const ControlScheduleDeviceTable,
}

unsafe impl Send for QwenImageDiffSynthBlockWiseEngine {}

impl QwenImageDiffSynthBlockWiseEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open Qwen DiffSynth BlockWise ControlNet {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = ["model.diffusion_model.", "diffusion_model.", ""]
            .into_iter()
            .find(|p| {
                st.contains(&format!("{p}img_in.weight"))
                    && st.contains(&format!("{p}controlnet_blocks.0.y_rms.weight"))
            })
            .with_context(|| {
                format!(
                    "Checkpoint {} is not a Qwen DiffSynth BlockWise ControlNet",
                    st.path().display()
                )
            })?;

        let mut num_layers = 0usize;
        while st.contains(&format!("{pfx}controlnet_blocks.{num_layers}.y_rms.weight")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("Qwen DiffSynth BlockWise ControlNet has 0 blocks");
        }

        let cap = crate::stem_capacity(st, pfx, &["img_in.", "controlnet_blocks."])?;
        let (mut specs, weights) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "qwen_diffsynth.weights",
            &[cap],
            0,
            move |st, _, writer| {
                let img_in = pack_linear(st, &format!("{pfx}img_in"), DType::BF16, None, writer)?;
                let dim = img_in.out_features;
                if !matches!(img_in.in_features, 64 | 68) {
                    bail!("DiffSynth ControlNet requires 16 or 17 latent channels");
                }

                let mut blocks = Vec::with_capacity(num_layers);
                let mut lowrank_dim = 0usize;
                for i in 0..num_layers {
                    let bp = format!("{pfx}controlnet_blocks.{i}");
                    let x_rms_off = pack_bf16_vec(st, &format!("{bp}.x_rms.weight"), writer)?;
                    let y_rms_off = pack_bf16_vec(st, &format!("{bp}.y_rms.weight"), writer)?;
                    let input_proj =
                        pack_linear(st, &format!("{bp}.input_proj"), DType::BF16, None, writer)?;
                    let output_proj =
                        pack_linear(st, &format!("{bp}.output_proj"), DType::BF16, None, writer)?;
                    if input_proj.in_features != dim
                        || output_proj.in_features != input_proj.out_features
                        || output_proj.out_features != dim
                    {
                        bail!("Incompatible DiffSynth projection dimensions in {bp}");
                    }
                    lowrank_dim = lowrank_dim.max(input_proj.out_features);
                    blocks.push(DiffSynthBlockWiseSpec {
                        x_rms_off,
                        y_rms_off,
                        input_proj,
                        output_proj,
                    });
                }

                Ok((img_in, blocks, lowrank_dim))
            },
        )?;
        let (img_in, blocks, lowrank_dim) = specs
            .pop()
            .context("missing DiffSynth ControlNet weights")?;
        let dim = img_in.out_features;
        let in_features = img_in.in_features;
        let hint_channels = in_features / 4;

        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            dim,
            lowrank_dim,
            in_features,
            hint_channels,
            img_in,
            blocks,
            y_vmm: None,
            hint: None,
            scratch_vmm: None,
            scratch_cap: 0,
            strength: 1.0,
            schedule_table: std::ptr::null(),
        })
    }

    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    pub fn hint_channels(&self) -> usize {
        self.hint_channels
    }

    pub(crate) fn check_latent_size(&self, h: usize, w: usize) -> Result<()> {
        let hint = self
            .hint
            .as_ref()
            .context("DiffSynth control requires a prepared hint")?;
        if (hint.h, hint.w) != (h, w) {
            bail!("DiffSynth hint is {}x{}, expected {h}x{w}", hint.h, hint.w);
        }
        Ok(())
    }

    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength;
    }

    pub unsafe fn set_schedule_table(&mut self, table: *const ControlScheduleDeviceTable) {
        self.schedule_table = table;
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = None;
            let v = VmmAllocation::alloc(&self.backend, aligned)?;
            self.scratch_cap = aligned;
            self.scratch_vmm = Some(v);
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Encodes `latent_hint` (`[B, 16, H, W]` or `[B, 17, H, W]`) + optional `[B, 1, H, W]` keep/inpaint mask
    /// (`inpaint_mask_is_regen == true` applies ComfyUI's `1.0 - mask` flip) into cached `y` (`[B, S_img, dim]` BF16).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_latent_hint_host_f32(
        &mut self,
        latent_nchw_f32: &[f32],
        mask_nchw_f32: Option<&[f32]>,
        inpaint_mask_is_regen: bool,
        apply_wan21_process_in: bool,
        b: usize,
        c_in: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        crate::controlnet::check_input(
            "DiffSynth latent",
            latent_nchw_f32.len(),
            &[b, c_in, h_lat, w_lat],
        )?;
        let hw = h_lat * w_lat;
        let full_c = self.hint_channels;
        if c_in != 16 && c_in != full_c {
            bail!("DiffSynth expects 16 latent channels or a packed {full_c}-channel hint");
        }
        if let Some(mask) = mask_nchw_f32 {
            if full_c != 17 || c_in != 16 || (mask.len() != hw && mask.len() != b * hw) {
                bail!("DiffSynth inpaint requires a 16-channel latent and one mask or one per batch item");
            }
        }
        let mut cond_nchw = vec![0.0; b * full_c * hw];
        for (bi, (src, dst)) in latent_nchw_f32
            .chunks_exact(c_in * hw)
            .zip(cond_nchw.chunks_exact_mut(full_c * hw))
            .enumerate()
        {
            dst[..src.len()].copy_from_slice(src);
            if apply_wan21_process_in {
                wan_process_latent_in_inplace(&mut dst[..16 * hw], 1, 16, hw)?;
            }
            if c_in < full_c {
                let keep = &mut dst[16 * hw..];
                if let Some(mask) = mask_nchw_f32 {
                    let start = if mask.len() == hw { 0 } else { bi * hw };
                    keep.copy_from_slice(&mask[start..start + hw]);
                    if inpaint_mask_is_regen {
                        for value in keep {
                            *value = 1.0 - *value;
                        }
                    }
                } else {
                    keep.fill(1.0);
                }
            }
        }

        // The source latent is much smaller than its projected tokens and can rebuild them after parking.
        let hint = ControlLatent {
            values: crate::unified::ConditioningBuffer::shared(cond_nchw),
            b,
            h: h_lat,
            w: w_lat,
        };
        let y = self.project_hint(&hint)?;
        self.hint = Some(hint);
        self.y_vmm = Some(y);
        Ok(())
    }

    fn project_hint(&mut self, hint: &ControlLatent) -> Result<VmmAllocation> {
        let weights = self.weights.hold_all()?;
        let (b, h_lat, w_lat) = (hint.b, hint.h, hint.w);
        let full_c = self.hint_channels;
        let s_img = h_lat.div_ceil(2) * w_lat.div_ceil(2);
        let y = VmmAllocation::alloc(&self.backend, hint.projected_bytes(self.dim))?;
        let align = |v: usize| (v + 255) & !255;
        let mut cur = 0usize;
        let off_in_f32 = cur;
        cur += align(hint.values.len() * 4);
        let off_patch_bf16 = cur;
        cur += align(b * s_img * self.in_features * 2);
        let max_stem_k = self.dim.max(self.lowrank_dim).max(self.in_features);
        let off_q_i8 = cur;
        cur += align(b * s_img * max_stem_k);
        let off_rsc = cur;
        cur += align(b * s_img * 4);
        let off_ci32 = cur;
        cur += align(b * s_img * max_stem_k * 4);
        let off_act = cur;
        cur += align(2 * b * s_img * max_stem_k * 2);
        let s_base = self.ensure_scratch(cur)?;
        let stream = self.backend.compute_stream();
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_in_f32,
            bytemuck::cast_slice(hint.values.as_slice()),
            stream,
        )?;

        unsafe {
            dk_patchify_3d_to_bf16(
                s_base.add(off_in_f32) as *const c_void,
                s_base.add(off_patch_bf16) as *mut c_void,
                b as i32,
                full_c as i32,
                1,
                h_lat as i32,
                w_lat as i32,
                1,
                2,
                2,
                0,
                stream,
            );
            let lscratch = LinearScratch {
                q_act_i8: s_base.add(off_q_i8) as *mut i8,
                row_scales: s_base.add(off_rsc) as *mut f32,
                c_i32: s_base.add(off_ci32) as *mut i32,
                act_buf: s_base.add(off_act) as *mut c_void,
            };
            exec_linear(
                &self.backend,
                &self.img_in,
                weights[0],
                s_base.add(off_patch_bf16) as *const c_void,
                b * s_img,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                y.as_ptr() as *mut c_void,
                &lscratch,
            )?;
        }
        self.backend.sync_compute()?;
        Ok(y)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self.y_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "qwen_diffsynth_blockwise_controlnet",
            self.weights.block_caps_bytes()[0],
            scratch_estimate_bytes.max(
                self.scratch_cap
                    + self
                        .hint
                        .as_ref()
                        .map_or(0, |hint| hint.projected_bytes(self.dim)),
            ),
            Vec::new(),
        )
    }
}

impl QwenBlockWiseControlHook for QwenImageDiffSynthBlockWiseEngine {
    unsafe fn on_after_block(
        &mut self,
        backend: &CudaBackend,
        block_idx: usize,
        img_bf16_ptr: *mut c_void,
        b_lanes: usize,
        h_tok: usize,
        w_tok: usize,
        dim: usize,
    ) -> Result<()> {
        if block_idx >= self.blocks.len() {
            return Ok(());
        }
        let hint = self
            .hint
            .as_ref()
            .context("DiffSynth control requires a prepared hint")?;
        let hint_b = hint.b;
        if b_lanes == 0
            || b_lanes % hint_b != 0
            || (h_tok, w_tok) != (hint.h.div_ceil(2), hint.w.div_ceil(2))
            || dim != self.dim
        {
            bail!("DiffSynth control expected batches of {hint_b} with {}x{} tokens of width {}, got {b_lanes}x{h_tok}x{w_tok}x{dim}", hint.h.div_ceil(2), hint.w.div_ceil(2), self.dim);
        }
        if self.is_parked() {
            self.resume_on_gpu(0)?;
        }
        let s_img = h_tok * w_tok;
        let align = |v: usize| (v + 255) & !255;
        let rows = b_lanes * s_img;
        let mut cur = 0usize;
        let off_x_norm = cur;
        cur += align(rows * dim * 2);
        let off_y_norm = cur;
        cur += align(hint_b * s_img * dim * 2);
        let off_mid = cur;
        cur += align(rows * self.lowrank_dim * 2);
        let off_delta = cur;
        cur += align(rows * dim * 2);
        let max_blk_k = dim.max(self.lowrank_dim);
        let off_q_i8 = cur;
        cur += align(rows * max_blk_k);
        let off_rsc = cur;
        cur += align(rows * 4);
        let off_ci32 = cur;
        cur += align(rows * max_blk_k * 4);
        let off_act = cur;
        cur += align(2 * rows * max_blk_k * 2);
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        let s_base = self.ensure_scratch(cur)?;
        let stream = backend.compute_stream();

        let blk = &self.blocks[block_idx];
        let w_base = weights[0];
        let w_u8 = w_base as *const u8;
        let y_ptr = self.y_vmm.as_ref().unwrap().as_ptr() as *const c_void;
        let x_norm_ptr = s_base.add(off_x_norm) as *mut c_void;
        let y_norm_ptr = s_base.add(off_y_norm) as *mut c_void;
        let mid_ptr = s_base.add(off_mid) as *mut c_void;
        let delta_ptr = s_base.add(off_delta) as *mut c_void;

        dk_rms_norm_bf16(
            img_bf16_ptr,
            w_u8.add(blk.x_rms_off) as *const c_void,
            x_norm_ptr,
            rows as i64,
            dim as i64,
            QWEN_EPS,
            0,
            stream,
        );
        dk_rms_norm_bf16(
            y_ptr,
            w_u8.add(blk.y_rms_off) as *const c_void,
            y_norm_ptr,
            (hint_b * s_img) as i64,
            dim as i64,
            QWEN_EPS,
            0,
            stream,
        );
        for bi in 0..b_lanes {
            let yi = bi % hint_b;
            dk_add_inplace_bf16(
                (x_norm_ptr as *mut u8).add(bi * s_img * dim * 2) as *mut c_void,
                (y_norm_ptr as *const u8).add(yi * s_img * dim * 2) as *const c_void,
                (s_img * dim) as i64,
                stream,
            );
        }

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: s_base.add(off_ci32) as *mut i32,
            act_buf: s_base.add(off_act) as *mut c_void,
        };
        exec_linear(
            backend,
            &blk.input_proj,
            w_base,
            x_norm_ptr,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mid_ptr,
            &lscratch,
        )?;
        dk_gelu_exact_bf16(
            mid_ptr,
            mid_ptr,
            (rows * blk.input_proj.out_features) as i64,
            stream,
        );
        exec_linear(
            backend,
            &blk.output_proj,
            w_base,
            mid_ptr,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            delta_ptr,
            &lscratch,
        )?;

        if !self.schedule_table.is_null() {
            (&*self.schedule_table).accumulate_into_bf16(
                delta_ptr,
                s_img * dim,
                img_bf16_ptr,
                s_img * dim,
                0,
                block_idx,
                b_lanes,
                b_lanes,
                1,
                h_tok,
                w_tok,
                dim,
                true,
            );
        } else if self.strength.abs() > 1e-12 {
            dk_scaled_add_bf16(
                img_bf16_ptr,
                delta_ptr,
                self.strength,
                (rows * dim) as i64,
                stream,
            );
        }
        Ok(())
    }
}

impl ParkableStage for QwenImageDiffSynthBlockWiseEngine {
    fn stage_name(&self) -> &str {
        "qwen_diffsynth_blockwise_controlnet"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked() || (self.hint.is_some() && self.y_vmm.is_none())
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        if let Some(v) = self.scratch_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.scratch_cap = 0;
        if let Some(v) = self.y_vmm.take() {
            freed += v.mapped_bytes();
        }
        freed += self.weights.park_to_pinned_host()?;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut mapped = self.weights.resume_from_pinned_host(headroom_bytes)?;
        if self.y_vmm.is_none() {
            if let Some(hint) = self.hint.clone() {
                let y = self.project_hint(&hint)?;
                mapped += y.mapped_bytes();
                self.y_vmm = Some(y);
            }
        }
        Ok(mapped)
    }
}

// ============================================================================
// 2. `QwenImageFunControlEngine` (`Qwen-Image-2512-Fun-Controlnet-Union*`)
// ============================================================================

#[derive(Clone)]
struct QwenFunBlockEntry {
    base: QwenImageBlockSpec,
    before_proj: Option<LinearSpec>,
    after_proj: LinearSpec,
}

fn pack_qwen_fun_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    sink: &mut impl BlobSink,
) -> Result<QwenFunBlockEntry> {
    let bp = format!("{pfx}control_blocks.{idx}");
    let img_mod = pack_linear(st, &format!("{bp}.img_mod.1"), DType::BF16, None, sink)?;
    let txt_mod = pack_linear(st, &format!("{bp}.txt_mod.1"), DType::BF16, None, sink)?;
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
    let norm_q_off = pack_bf16_vec(st, &format!("{bp}.attn.norm_q.weight"), sink)?;
    let norm_k_off = pack_bf16_vec(st, &format!("{bp}.attn.norm_k.weight"), sink)?;
    let norm_added_q_off = pack_bf16_vec(st, &format!("{bp}.attn.norm_added_q.weight"), sink)?;
    let norm_added_k_off = pack_bf16_vec(st, &format!("{bp}.attn.norm_added_k.weight"), sink)?;
    let img_out = pack_linear(st, &format!("{bp}.attn.to_out.0"), DType::BF16, None, sink)?;
    let txt_add_out = pack_linear(
        st,
        &format!("{bp}.attn.to_add_out"),
        DType::BF16,
        None,
        sink,
    )?;
    let img_mlp_0 = pack_linear(
        st,
        &format!("{bp}.img_mlp.net.0.proj"),
        DType::BF16,
        None,
        sink,
    )?;
    let img_mlp_2 = pack_linear(st, &format!("{bp}.img_mlp.net.2"), DType::BF16, None, sink)?;
    let txt_mlp_0 = pack_linear(
        st,
        &format!("{bp}.txt_mlp.net.0.proj"),
        DType::BF16,
        None,
        sink,
    )?;
    let txt_mlp_2 = pack_linear(st, &format!("{bp}.txt_mlp.net.2"), DType::BF16, None, sink)?;
    let mlp_hidden_dim = img_mlp_2.in_features;
    let before_proj = if st.contains(&format!("{bp}.before_proj.weight")) {
        Some(pack_linear(
            st,
            &format!("{bp}.before_proj"),
            DType::BF16,
            None,
            sink,
        )?)
    } else {
        None
    };
    let after_proj = pack_linear(st, &format!("{bp}.after_proj"), DType::BF16, None, sink)?;

    Ok(QwenFunBlockEntry {
        base: QwenImageBlockSpec {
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
        },
        before_proj,
        after_proj,
    })
}

fn estimate_qwen_fun_block_cap(st: &SafetensorsFile, pfx: &str, idx: usize) -> Result<usize> {
    let bp = format!("{pfx}control_blocks.{idx}");
    let mut sum = estimate_packed_linear_bytes(st, &format!("{bp}.img_mod.1"), DType::BF16)?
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
        + estimate_packed_linear_bytes(st, &format!("{bp}.txt_mlp.net.2"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.after_proj"), DType::BF16)?;
    if st.contains(&format!("{bp}.before_proj.weight")) {
        sum += estimate_packed_linear_bytes(st, &format!("{bp}.before_proj"), DType::BF16)?;
    }
    Ok(sum + (3 << 20))
}

pub struct QwenImageFunControlEngine {
    backend: Arc<CudaBackend>,
    stem: BlockStreamer,
    streamer: BlockStreamer,
    parked: bool,
    dim: usize,
    num_heads: usize,
    head_dim: usize,
    mlp_hidden_dim: usize,
    hint_channels: usize, // 33 (`[control(16), mask(1), inpaint(16)]`)
    num_blocks: usize,
    control_img_in: LinearSpec,
    blocks: Vec<QwenFunBlockEntry>,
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

impl QwenImageFunControlEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open Qwen-Image Fun ControlNet {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = ["model.diffusion_model.", "diffusion_model.", ""]
            .into_iter()
            .find(|p| {
                st.contains(&format!("{p}control_img_in.weight"))
                    && st.contains(&format!("{p}control_blocks.0.after_proj.weight"))
                    && st.contains(&format!("{p}control_blocks.0.img_mlp.net.0.proj.weight"))
            })
            .with_context(|| {
                format!(
                    "Checkpoint {} is not a Qwen-Image Fun ControlNet",
                    st.path().display()
                )
            })?;

        let name = format!("{pfx}control_img_in");
        let cap = estimate_packed_linear_bytes(st, &name, DType::BF16)?;
        let (mut specs, stem) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "qwen_fun.stem",
            &[cap],
            0,
            move |st, _, writer| pack_linear(st, &name, DType::BF16, None, writer),
        )?;
        let control_img_in = specs.pop().context("missing Qwen Fun input projection")?;
        let dim = control_img_in.out_features;
        let hint_channels = control_img_in.in_features / 4;
        let head_dim = st
            .meta(&format!("{pfx}control_blocks.0.attn.norm_q.weight"))?
            .shape[0];
        if !matches!(control_img_in.in_features, 64 | 132) || head_dim == 0 || dim % head_dim != 0 {
            bail!("Unsupported Qwen Fun projection or attention dimensions");
        }
        let num_heads = dim / head_dim;

        let mut num_blocks = 0usize;
        while st.contains(&format!(
            "{pfx}control_blocks.{num_blocks}.after_proj.weight"
        )) {
            num_blocks += 1;
        }
        if num_blocks == 0 {
            bail!("Qwen-Image Fun ControlNet has 0 control_blocks");
        }

        let mut block_caps = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            block_caps.push(estimate_qwen_fun_block_cap(st, pfx, i)?);
        }
        let headroom = (512 << 20).min(backend.vram_budget_bytes() / 4);
        let (blocks, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "qwen_fun.blocks",
            &block_caps,
            headroom,
            move |st, idx, writer| pack_qwen_fun_block(st, pfx, idx, writer),
        )?;
        let mlp_hidden_dim = blocks
            .iter()
            .map(|b| b.base.mlp_hidden_dim)
            .max()
            .unwrap_or(4 * dim);

        Ok(Self {
            backend: Arc::clone(backend),
            stem,
            streamer,
            parked: false,
            dim,
            num_heads,
            head_dim,
            mlp_hidden_dim,
            hint_channels,
            num_blocks,
            control_img_in,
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

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn hint_channels(&self) -> usize {
        self.hint_channels
    }

    pub fn injection_layers(&self, main_model_layers: usize) -> Vec<usize> {
        let step = (main_model_layers / self.num_blocks.max(1)).max(1);
        (0..self.num_blocks).map(|i| i * step).collect()
    }

    fn ensure_pe_table(&mut self, h_len: usize, w_len: usize, s_txt: usize) -> Result<*const f32> {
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
        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &[16, 56, 56], 10000.0);
        let needed = (pe_f32.len() * 4).max(256);
        if self.pe_cap_bytes < needed || self.pe_vmm.is_none() {
            if self.pe_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.pe_vmm = None;
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.pe_cap_bytes = needed;
        }
        self.pe_vmm.as_ref().unwrap().copy_from_host_async(
            0,
            bytemuck::cast_slice(&pe_f32),
            self.backend.compute_stream(),
        )?;
        self.pe_key = key;
        Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned || self.scratch_vmm.is_none() {
            if self.scratch_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.scratch_vmm = None;
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.scratch_cap = aligned;
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    fn ensure_residuals(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.residuals_cap < aligned || self.residuals_vmm.is_none() {
            if self.residuals_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.residuals_vmm = None;
            self.residuals_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.residuals_cap = aligned;
        }
        Ok(self.residuals_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Runs `QwenImageFunControlNetModel::forward` on GPU using `base_model`'s stem projections,
    /// populating `residuals_vmm` for layers `(0, 12, 24, 36, 48)` (`floor`-spread across `base_model.num_layers()`).
    /// `hint_dev` can have either `16` channels (auto-zero-padded to `33` `[control(16), 0(1), 0(16)]`
    /// matching `_process_hint_tokens`) or `33` channels (`[control(16), mask(1), inpaint(16)]`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        base_model: &QwenImageEngine,
        x_dev: *const c_void,
        x_dtype: DType,
        hint_dev: *const c_void,
        hint_dtype: DType,
        hint_in_channels: usize,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        b: usize,
        h_lat: usize,
        w_lat: usize,
        strength: f32,
    ) -> Result<Vec<Option<(*const c_void, f32)>>> {
        if self.parked {
            bail!("QwenImageFunControlEngine is parked");
        }
        if base_model.dim() != self.dim
            || base_model.in_channels() != 16
            || base_model.patch_size() != 2
        {
            bail!("Qwen Fun requires a compatible 16-channel Qwen Image base model");
        }
        if hint_in_channels != 16 && hint_in_channels != self.hint_channels {
            bail!(
                "Qwen Fun expects 16 or {} hint channels, got {hint_in_channels}",
                self.hint_channels
            );
        }
        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let stem = self.stem.hold_all()?;
        let (base_stem, base_img_in, base_txt_norm_off, base_txt_in, base_time_1, base_time_2) =
            base_model.stem_specs()?;
        let base_stem_ptr = base_stem[0];
        let h_len = (h_lat + 1) / 2;
        let w_len = (w_lat + 1) / 2;
        let s_img = h_len * w_len;
        let s_tot = s_txt + s_img;
        let d = self.dim;
        let rot_pairs = self.head_dim / 2;
        let pe_ptr = self.ensure_pe_table(h_len, w_len, s_txt)?;
        let single_res_bytes = b * s_img * d * 2;
        let r_base = self.ensure_residuals(self.num_blocks * single_res_bytes)?;

        let joint_dim = base_txt_in.in_features;
        let max_rows = b * s_tot.max(s_img).max(s_txt);
        let max_k = d.max(joint_dim).max(self.mlp_hidden_dim);
        let align = |v: usize| (v + 255) & !255;

        let mut cur = 0usize;
        let off_x_patch = cur;
        cur += align(b * s_img * base_img_in.in_features * 2);
        let off_hint_patch = cur;
        cur += align(b * s_img * self.control_img_in.in_features * 2);
        let off_base_img = cur;
        cur += align(b * s_img * d * 2);
        let off_c = cur;
        cur += align(b * s_img * d * 2);
        let off_txt = cur;
        cur += align(b * s_txt * d * 2);
        let off_temb_sin = cur;
        cur += align(b * 256 * 2);
        let off_temb = cur;
        cur += align(b * d * 2);
        let off_silu_temb = cur;
        cur += align(b * d * 2);
        let off_mod_img = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_txt = cur;
        cur += align(b * 6 * d * 2);
        let off_norm = cur;
        cur += align(max_rows * d.max(joint_dim) * 2);
        let off_qkv = cur;
        cur += align(max_rows * 3 * d * 2);
        let off_joint_q = cur;
        cur += align(b * s_tot * d * 2);
        let off_joint_k = cur;
        cur += align(b * s_tot * d * 2);
        let off_joint_v = cur;
        cur += align(b * s_tot * d * 2);
        let off_attn_cat = cur;
        cur += align(b * s_tot * d * 2);
        let off_proj_out = cur;
        cur += align(max_rows * d * 2);
        let off_mlp_mid = cur;
        cur += align(max_rows * self.mlp_hidden_dim * 2);
        let off_q_i8 = cur;
        cur += align(max_rows * max_k);
        let off_rsc = cur;
        cur += align(max_rows * 4);
        let off_ci32 = cur;
        cur += align(max_rows * max_k * 4);
        let off_act = cur;
        cur += align(2 * max_rows * max_k * 2);
        let s_base = self.ensure_scratch(cur)?;
        let stream = self.backend.compute_stream();

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: s_base.add(off_ci32) as *mut i32,
            act_buf: s_base.add(off_act) as *mut c_void,
        };

        // 1. Base `img_in(patchify(x))` -> `off_base_img`
        let x_code = match x_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            x_dev,
            s_base.add(off_x_patch) as *mut c_void,
            b as i32,
            base_model.in_channels() as i32,
            1,
            h_lat as i32,
            w_lat as i32,
            1,
            2,
            2,
            x_code,
            stream,
        );
        exec_linear(
            &self.backend,
            base_img_in,
            base_stem_ptr,
            s_base.add(off_x_patch) as *const c_void,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_base_img) as *mut c_void,
            &lscratch,
        )?;

        // 2. Patchify `hint` (auto-zero-padding `16 -> 33` channels when needed) -> `control_img_in` -> `off_c`
        let hint_code = match hint_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        // Pack before padding so the same kernel converts FP16, BF16 and FP32 hints.
        let pad = hint_in_channels != self.hint_channels;
        let packed = s_base.add(if pad { off_x_patch } else { off_hint_patch });
        dk_patchify_3d_to_bf16(
            hint_dev,
            packed as *mut c_void,
            b as i32,
            hint_in_channels as i32,
            1,
            h_lat as i32,
            w_lat as i32,
            1,
            2,
            2,
            hint_code,
            stream,
        );
        if pad {
            let cols = hint_in_channels * 4;
            let width = self.control_img_in.in_features;
            let dst = s_base.add(off_hint_patch) as *mut c_void;
            dinkster_hal::memset_async(dst, 0, b * s_img * width * 2, stream)?;
            dk_copy_2d_strided_bf16(
                packed as *const c_void,
                (s_img * cols) as i64,
                cols as i64,
                dst,
                (s_img * width) as i64,
                width as i64,
                b as i32,
                s_img as i32,
                cols as i32,
                stream,
            );
        }
        exec_linear(
            &self.backend,
            &self.control_img_in,
            stem[0],
            s_base.add(off_hint_patch) as *const c_void,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            s_base.add(off_c) as *mut c_void,
            &lscratch,
        )?;

        // 3. Base `txt_norm` + `txt_in` -> `off_txt`
        dk_rms_norm_bf16(
            context_bf16_dev,
            (base_stem_ptr as *const u8).add(base_txt_norm_off) as *const c_void,
            s_base.add(off_norm) as *mut c_void,
            (b * s_txt) as i64,
            joint_dim as i64,
            QWEN_EPS,
            0,
            stream,
        );
        exec_linear(
            &self.backend,
            base_txt_in,
            base_stem_ptr,
            s_base.add(off_norm) as *const c_void,
            b * s_txt,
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

        // 4. Base `time_text_embed` -> `silu(temb)` -> `off_silu_temb`
        let mut t_vec = Vec::with_capacity(b);
        for bi in 0..b {
            t_vec.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
        }
        let t_sin = build_flux_timestep_embedding_bf16(&t_vec, 256, 1000.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_temb_sin,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        exec_linear(
            &self.backend,
            base_time_1,
            base_stem_ptr,
            s_base.add(off_temb_sin) as *const c_void,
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
            s_base.add(off_temb) as *mut c_void,
            (b * d) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            base_time_2,
            base_stem_ptr,
            s_base.add(off_temb) as *const c_void,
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

        // 5. Stream `control_blocks[0..num_blocks]`.
        let blocks_ref = &self.blocks;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let pe_txt_ptr = pe_ptr;
        let pe_img_ptr = pe_ptr.add(s_txt * rot_pairs * 4);
        let c_buf = s_base.add(off_c) as *mut c_void;
        let base_img_buf = s_base.add(off_base_img) as *mut c_void;
        let txt_buf = s_base.add(off_txt) as *mut c_void;
        let silu_temb_ptr = s_base.add(off_silu_temb) as *const c_void;
        let mod_img_ptr = s_base.add(off_mod_img);
        let mod_txt_ptr = s_base.add(off_mod_txt);
        let norm_buf_ptr = s_base.add(off_norm) as *mut c_void;
        let qkv_out_ptr = s_base.add(off_qkv);
        let joint_q_ptr = s_base.add(off_joint_q);
        let joint_k_ptr = s_base.add(off_joint_k);
        let joint_v_ptr = s_base.add(off_joint_v);
        let attn_cat_ptr = s_base.add(off_attn_cat);
        let proj_out_ptr = s_base.add(off_proj_out) as *mut c_void;
        let mlp_mid_ptr = s_base.add(off_mlp_mid) as *mut c_void;

        self.streamer.run_all(None, |block_idx, blk_gpu_ptr, be| {
            let b_stream = be.compute_stream();
            let entry = &blocks_ref[block_idx];
            let blk = &entry.base;
            let blk_u8 = blk_gpu_ptr as *const u8;

            // `if i == 0: c = block.before_proj(c) + hidden_states` (write into `norm_buf_ptr` so input `c_buf` never aliases output)
            if let Some(ref bp_spec) = entry.before_proj {
                exec_linear(
                    be,
                    bp_spec,
                    blk_gpu_ptr,
                    c_buf,
                    b * s_img,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::AddResidual,
                    base_img_buf,
                    std::ptr::null(),
                    std::ptr::null(),
                    norm_buf_ptr,
                    &lscratch,
                )?;
                dinkster_hal::d2d_copy_async(c_buf, norm_buf_ptr, b * s_img * d * 2, b_stream)?;
            }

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

            dk_layernorm_adaln_bf16(
                c_buf,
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

            let qkv_s_stride = (3 * d) as i64;
            let img_qkv_b_stride = (s_img * 3 * d) as i64;
            let joint_b_stride = (s_tot * d) as i64;
            let img_joint_byte_off = s_txt * d * 2;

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
                c_buf,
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

            // `img_mlp` (GELU-tanh)
            dk_layernorm_adaln_bf16(
                c_buf,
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
                mlp_mid_ptr,
                &lscratch,
            )?;
            dk_flux_mlp_act_strided_bf16(
                mlp_mid_ptr,
                blk.mlp_hidden_dim as i64,
                mlp_mid_ptr,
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
            dk_gated_residual_adaln_bf16(
                c_buf,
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

            // `txt_mlp` (GELU-tanh)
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
                mlp_mid_ptr,
                &lscratch,
            )?;
            dk_flux_mlp_act_strided_bf16(
                mlp_mid_ptr,
                blk.mlp_hidden_dim as i64,
                mlp_mid_ptr,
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

            // `c_skip = block.after_proj(c_out)` -> `residuals_vmm[block_idx]`
            let res_dst = r_base.add(block_idx * single_res_bytes) as *mut c_void;
            exec_linear(
                be,
                &entry.after_proj,
                blk_gpu_ptr,
                c_buf,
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

        self.last_b = b;
        self.last_s_img = s_img;
        let main_layers = base_model.num_layers();
        let inj = self.injection_layers(main_layers);
        let mut slots = vec![None; main_layers];
        for (local_i, &base_i) in inj.iter().enumerate() {
            if base_i < main_layers {
                let ptr = r_base.add(local_i * single_res_bytes) as *const c_void;
                slots[base_i] = Some((ptr, strength));
            }
        }
        Ok(slots)
    }

    pub fn modulated_ops(
        &self,
        main_model_layers: usize,
        table_ptr: *const ControlScheduleDeviceTable,
    ) -> Vec<(usize, UnetModulatedResidualOp)> {
        let mut ops = Vec::new();
        let Some(ref vmm) = self.residuals_vmm else {
            return ops;
        };
        if self.last_b == 0 || self.last_s_img == 0 || table_ptr.is_null() {
            return ops;
        }
        let single_res_bytes = self.last_b * self.last_s_img * self.dim * 2;
        let r_base = vmm.as_ptr() as *const u8;
        for (local_i, base_i) in self
            .injection_layers(main_model_layers)
            .into_iter()
            .enumerate()
        {
            if base_i < main_model_layers {
                let addr = unsafe { r_base.add(local_i * single_res_bytes) } as usize;
                ops.push((
                    base_i,
                    UnetModulatedResidualOp {
                        src_bf16_addr: addr,
                        src_b: self.last_b,
                        block_idx: local_i,
                        table_ptr,
                    },
                ));
            }
        }
        ops
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem.mapped_vmm_bytes()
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

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "qwen_fun_controlnet",
            self.stem.block_caps_bytes()[0],
            scratch_estimate_bytes.max(self.scratch_cap + self.residuals_cap),
            self.streamer.block_caps_bytes().to_vec(),
        )
    }
}

impl ParkableStage for QwenImageFunControlEngine {
    fn stage_name(&self) -> &str {
        "qwen_fun_controlnet"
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
        freed += self.stem.park_to_pinned_host()?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = self.stem.resume_from_pinned_host(0)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 3. `NextDiTFunControlEngine` (`Z-Image-Turbo-Fun-Controlnet-Union-2.1*` & `lite`)
// ============================================================================

struct NextDiTFunBlock {
    spec: NextDiTFunBlockEntry,
    weights: BlockStreamer,
}

#[derive(Clone)]
struct NextDiTFunBlockEntry {
    inner: NextDiTBlockSpec,
    before_proj: Option<LinearSpec>,
    after_proj: Option<LinearSpec>,
}

fn pack_zimage_fun_block(
    st: &SafetensorsFile,
    bp: &str,
    stage: NextDiTStageKind,
    sink: &mut impl BlobSink,
) -> Result<NextDiTFunBlockEntry> {
    let adaln = if st.contains(&format!("{bp}.adaLN_modulation.0.weight")) {
        Some(pack_linear(
            st,
            &format!("{bp}.adaLN_modulation.0"),
            DType::BF16,
            None,
            sink,
        )?)
    } else if st.contains(&format!("{bp}.adaLN_modulation.1.weight")) {
        Some(pack_linear(
            st,
            &format!("{bp}.adaLN_modulation.1"),
            DType::BF16,
            None,
            sink,
        )?)
    } else {
        None
    };
    let adaln_pre_silu = st.contains(&format!("{bp}.adaLN_modulation.1.weight"));
    let attn_norm1_off = pack_bf16_vec(st, &format!("{bp}.attention_norm1.weight"), sink)?;
    let attn_norm2_off = pack_bf16_vec(st, &format!("{bp}.attention_norm2.weight"), sink)?;
    let ffn_norm1_off = pack_bf16_vec(st, &format!("{bp}.ffn_norm1.weight"), sink)?;
    let ffn_norm2_off = pack_bf16_vec(st, &format!("{bp}.ffn_norm2.weight"), sink)?;

    let qkv = if st.contains(&format!("{bp}.attention.qkv.weight")) {
        pack_linear(st, &format!("{bp}.attention.qkv"), DType::BF16, None, sink)?
    } else {
        pack_combined_linears(
            st,
            &[
                &format!("{bp}.attention.to_q"),
                &format!("{bp}.attention.to_k"),
                &format!("{bp}.attention.to_v"),
            ],
            DType::BF16,
            sink,
        )?
    };
    let q_norm_key = if st.contains(&format!("{bp}.attention.q_norm.weight")) {
        format!("{bp}.attention.q_norm.weight")
    } else {
        format!("{bp}.attention.norm_q.weight")
    };
    let k_norm_key = if st.contains(&format!("{bp}.attention.k_norm.weight")) {
        format!("{bp}.attention.k_norm.weight")
    } else {
        format!("{bp}.attention.norm_k.weight")
    };
    let q_norm_off = pack_bf16_vec(st, &q_norm_key, sink)?;
    let k_norm_off = pack_bf16_vec(st, &k_norm_key, sink)?;

    let out_pfx = if st.contains(&format!("{bp}.attention.out.weight")) {
        format!("{bp}.attention.out")
    } else {
        format!("{bp}.attention.to_out.0")
    };
    let attn_out = pack_linear(st, &out_pfx, DType::BF16, None, sink)?;
    let ffn_w13 = pack_combined_linears(
        st,
        &[
            &format!("{bp}.feed_forward.w1"),
            &format!("{bp}.feed_forward.w3"),
        ],
        DType::BF16,
        sink,
    )?;
    let ffn_w2 = pack_linear(
        st,
        &format!("{bp}.feed_forward.w2"),
        DType::BF16,
        None,
        sink,
    )?;

    let before_proj = if st.contains(&format!("{bp}.before_proj.weight")) {
        Some(pack_linear(
            st,
            &format!("{bp}.before_proj"),
            DType::BF16,
            None,
            sink,
        )?)
    } else {
        None
    };
    let after_proj = if st.contains(&format!("{bp}.after_proj.weight")) {
        Some(pack_linear(
            st,
            &format!("{bp}.after_proj"),
            DType::BF16,
            None,
            sink,
        )?)
    } else {
        None
    };

    Ok(NextDiTFunBlockEntry {
        inner: NextDiTBlockSpec {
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
        },
        before_proj,
        after_proj,
    })
}

pub struct NextDiTFunControlEngine {
    backend: Arc<CudaBackend>,
    stem: BlockStreamer,
    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    ffn_dim: usize,
    adaln_dim: usize,
    hint_channels: usize, // 33 (`2.1` / `lite`) or 16 (`v1`)
    refiner_control: bool,
    broken: bool,
    x_embedder: LinearSpec,
    noise_refiners: Vec<NextDiTFunBlock>,
    control_layers: Vec<NextDiTFunBlock>,

    cond_embed_vmm: Option<VmmAllocation>, // `[B_cond, S_img_raw, dim]` BF16 (`control_all_x_embedder(patchify(cond))`)
    hint: Option<ControlLatent>,

    state_vmm: Option<VmmAllocation>,
    state_cap: usize,
    temp_layer_idx: i32,
    strength: f32,
    schedule_table: *const ControlScheduleDeviceTable,
}

unsafe impl Send for NextDiTFunControlEngine {}

impl NextDiTFunControlEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open Z-Image / NextDiT Fun ControlNet {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = ["model.diffusion_model.", "diffusion_model.", ""]
            .into_iter()
            .find(|p| st.contains(&format!("{p}control_all_x_embedder.2-1.weight")))
            .with_context(|| {
                format!(
                    "Checkpoint {} is not a Z-Image Fun ControlNet (missing control_all_x_embedder.2-1.weight)",
                    st.path().display()
                )
            })?;

        let name = format!("{pfx}control_all_x_embedder.2-1");
        let cap = estimate_packed_linear_bytes(st, &name, DType::BF16)?;
        let (mut specs, stem) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "zimage_fun.stem",
            &[cap],
            0,
            move |st, _, writer| pack_linear(st, &name, DType::BF16, None, writer),
        )?;
        let x_embedder = specs.pop().context("missing Z-Image input projection")?;
        if !matches!(x_embedder.in_features, 64 | 132) {
            bail!("Z-Image control expects 16 or 33 channels");
        }
        let dim = x_embedder.out_features;
        let hint_channels = x_embedder.in_features / 4;

        let q_norm_key = if st.contains(&format!("{pfx}control_layers.0.attention.q_norm.weight")) {
            format!("{pfx}control_layers.0.attention.q_norm.weight")
        } else {
            format!("{pfx}control_layers.0.attention.norm_q.weight")
        };
        let head_dim = st.meta(&q_norm_key)?.shape[0];

        let mut n_control_layers = 0usize;
        while st.contains(&format!(
            "{pfx}control_layers.{n_control_layers}.after_proj.weight"
        )) {
            n_control_layers += 1;
        }
        if n_control_layers == 0 {
            bail!("Z-Image Fun ControlNet has 0 control_layers");
        }

        let mut n_refiner = 0usize;
        while st.contains(&format!(
            "{pfx}control_noise_refiner.{n_refiner}.attention_norm1.weight"
        )) {
            n_refiner += 1;
        }
        let refiner_control =
            st.contains(&format!("{pfx}control_noise_refiner.0.after_proj.weight"));
        let mut broken = false;
        if refiner_control && n_control_layers == 15 {
            let ref_w =
                st.read_f32_vec(&format!("{pfx}control_noise_refiner.0.after_proj.weight"))?;
            if ref_w.iter().all(|&v| v == 0.0) {
                broken = true;
            }
        }

        // Refiner and joint hooks read individual layers between base-model blocks.
        let load_blocks = |prefix: &str, count: usize, stage| -> Result<Vec<NextDiTFunBlock>> {
            (0..count)
                .map(|i| {
                    let bp = format!("{pfx}{prefix}.{i}");
                    let cap = crate::stem_capacity(st, &bp, &["."])?;
                    let role = format!("zimage_fun.{prefix}.{i}");
                    let (mut specs, weights) = BlockStreamer::build_streaming_from_checkpoint(
                        backend,
                        st.path(),
                        &role,
                        &[cap],
                        0,
                        move |st, _, writer| pack_zimage_fun_block(st, &bp, stage, writer),
                    )?;
                    Ok(NextDiTFunBlock {
                        spec: specs.pop().context("missing Z-Image control block")?,
                        weights,
                    })
                })
                .collect()
        };
        let noise_refiners = load_blocks(
            "control_noise_refiner",
            n_refiner,
            NextDiTStageKind::NoiseRefiner,
        )?;
        let control_layers = load_blocks(
            "control_layers",
            n_control_layers,
            NextDiTStageKind::JointLayer,
        )?;

        let qkv_out = control_layers[0].spec.inner.qkv.out_features;
        let attn_in = control_layers[0].spec.inner.attn_out.in_features;
        let n_heads = attn_in / head_dim;
        let kv_dim = (qkv_out - attn_in) / 2;
        let n_kv_heads = kv_dim / head_dim;
        let ffn_dim = control_layers[0].spec.inner.ffn_w2.in_features;
        let adaln_dim = control_layers[0]
            .spec
            .inner
            .adaln
            .as_ref()
            .map(|a| a.in_features)
            .unwrap_or(256);

        Ok(Self {
            backend: Arc::clone(backend),
            stem,
            dim,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            adaln_dim,
            hint_channels,
            refiner_control,
            broken,
            x_embedder,
            noise_refiners,
            control_layers,
            cond_embed_vmm: None,
            hint: None,
            state_vmm: None,
            state_cap: 0,
            temp_layer_idx: -1,
            strength: 1.0,
            schedule_table: std::ptr::null(),
        })
    }

    pub fn n_control_layers(&self) -> usize {
        self.control_layers.len()
    }

    pub fn hint_channels(&self) -> usize {
        self.hint_channels
    }

    pub fn is_broken_refiner(&self) -> bool {
        self.broken
    }

    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength;
    }

    pub unsafe fn set_schedule_table(&mut self, table: *const ControlScheduleDeviceTable) {
        self.schedule_table = table;
    }

    fn ensure_state(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.state_cap < aligned || self.state_vmm.is_none() {
            if self.state_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.state_vmm = None;
            self.state_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.state_cap = aligned;
        }
        Ok(self.state_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Encodes `Flux`-normalized latent conditioning `[B, C_in, H_lat, W_lat]` (`16` or `33` channels;
    /// when `apply_flux_process_in == true`, applies `Flux().process_in(z) = (z - 0.1159) * 0.3611` to
    /// the 16 control channels and optional 16 inpaint channels) into cached `control_all_x_embedder` tokens!
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_latent_cond_host_f32(
        &mut self,
        control_latent_f32: Option<&[f32]>,
        mask_nchw_f32: Option<&[f32]>,
        inpaint_latent_f32: Option<&[f32]>,
        inpaint_mask_is_regen: bool,
        apply_flux_process_in: bool,
        b: usize,
        c_ctrl: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        let full_c = self.hint_channels;
        if h_lat % 2 != 0 || w_lat % 2 != 0 {
            bail!("Z-Image control requires even latent dimensions");
        }
        if control_latent_f32.is_none() && inpaint_latent_f32.is_none() {
            bail!("Z-Image control requires a control or inpaint latent");
        }
        if let Some(control) = control_latent_f32 {
            crate::controlnet::check_input(
                "Z-Image control",
                control.len(),
                &[b, c_ctrl, h_lat, w_lat],
            )?;
            if c_ctrl != 16 && c_ctrl != full_c {
                bail!("Incompatible Z-Image control channel count {c_ctrl}");
            }
        }
        if (full_c == 16 || c_ctrl == 33)
            && (mask_nchw_f32.is_some() || inpaint_latent_f32.is_some())
        {
            bail!(
                "Separate mask and inpaint inputs require a 33-channel model without a packed hint"
            );
        }
        if let Some(inp) = inpaint_latent_f32 {
            crate::controlnet::check_input("Z-Image inpaint", inp.len(), &[b, 16, h_lat, w_lat])?;
        }
        let hw = h_lat * w_lat;
        if let Some(mask) = mask_nchw_f32 {
            if mask.len() != hw && mask.len() != b * hw {
                bail!("Expected one Z-Image mask or one per batch item");
            }
        }
        let normalize = |values: &mut [f32]| {
            if apply_flux_process_in {
                for value in values {
                    *value = (*value - 0.1159) * 0.3611;
                }
            }
        };
        let mut cond = vec![0.; b * full_c * hw];
        for (bi, item) in cond.chunks_exact_mut(full_c * hw).enumerate() {
            if let Some(control) = control_latent_f32 {
                let stride = c_ctrl * hw;
                item[..stride].copy_from_slice(&control[bi * stride..(bi + 1) * stride]);
                normalize(&mut item[..16 * hw]);
                if c_ctrl == 33 {
                    normalize(&mut item[17 * hw..]);
                }
            }
            if let Some(mask) = mask_nchw_f32 {
                let start = if mask.len() == hw { 0 } else { bi * hw };
                let keep = &mut item[16 * hw..17 * hw];
                keep.copy_from_slice(&mask[start..start + hw]);
                if inpaint_mask_is_regen {
                    for v in keep {
                        *v = 1.0 - *v;
                    }
                }
            }
            if let Some(inp) = inpaint_latent_f32 {
                let dst = &mut item[17 * hw..];
                dst.copy_from_slice(&inp[bi * 16 * hw..(bi + 1) * 16 * hw]);
                normalize(dst);
            }
        }
        let hint = ControlLatent {
            values: crate::unified::ConditioningBuffer::shared(cond),
            b,
            h: h_lat,
            w: w_lat,
        };
        let embedding = self.project_hint(&hint)?;
        self.hint = Some(hint);
        self.cond_embed_vmm = Some(embedding);
        Ok(())
    }

    fn project_hint(&mut self, hint: &ControlLatent) -> Result<VmmAllocation> {
        let weights = self.stem.hold_all()?;
        let (b, h_lat, w_lat) = (hint.b, hint.h, hint.w);
        let full_c = self.hint_channels;
        let s_img = (h_lat / 2) * (w_lat / 2);
        let embedding = VmmAllocation::alloc(&self.backend, hint.projected_bytes(self.dim))?;
        let align = |v: usize| (v + 255) & !255;
        let mut cur = 0usize;
        let off_in_f32 = cur;
        cur += align(hint.values.len() * 4);
        let off_patch = cur;
        cur += align(b * s_img * self.x_embedder.in_features * 2);
        let max_emb_k = self.dim.max(self.x_embedder.in_features);
        let off_q = cur;
        cur += align(b * s_img * max_emb_k);
        let off_rsc = cur;
        cur += align(b * s_img * 4);
        let off_ci32 = cur;
        cur += align(b * s_img * max_emb_k * 4);
        let off_act = cur;
        cur += align(2 * b * s_img * max_emb_k * 2);
        let s_base = self.ensure_state(cur)?;
        let stream = self.backend.compute_stream();
        self.state_vmm.as_ref().unwrap().copy_from_host_async(
            off_in_f32,
            bytemuck::cast_slice(hint.values.as_slice()),
            stream,
        )?;

        unsafe {
            // Z-Image packs channels inside each 2x2 patch position.
            dk_patchify_3d_ex_to_bf16(
                s_base.add(off_in_f32) as *const c_void,
                s_base.add(off_patch) as *mut c_void,
                b as i32,
                full_c as i32,
                1,
                h_lat as i32,
                w_lat as i32,
                1,
                2,
                2,
                1,
                0,
                stream,
            );
            let lscratch = LinearScratch {
                q_act_i8: s_base.add(off_q) as *mut i8,
                row_scales: s_base.add(off_rsc) as *mut f32,
                c_i32: s_base.add(off_ci32) as *mut i32,
                act_buf: s_base.add(off_act) as *mut c_void,
            };
            exec_linear(
                &self.backend,
                &self.x_embedder,
                weights[0],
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
                embedding.as_ptr() as *mut c_void,
                &lscratch,
            )?;
        }
        self.backend.sync_compute()?;
        Ok(embedding)
    }

    /// Layout of `state_vmm` during a step (`b_lanes * s_img_raw` tokens):
    /// `[c_ctx | x_pre_stage | skip_out | cur_mod | next_mod | norm | qkv | q_rot | k_rot | attn_out | w13 | ffn_mid | q_i8 | rsc | ci32 | act]`
    fn step_offsets(
        &self,
        b_lanes: usize,
        s_img_raw: usize,
    ) -> (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ) {
        let align = |v: usize| (v + 255) & !255;
        let rows = (b_lanes * s_img_raw).max(1);
        let d = self.dim;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let qkv_total = q_dim + 2 * kv_dim;
        let max_k = d.max(2 * self.ffn_dim).max(qkv_total).max(4 * d);

        let mut cur = 0usize;
        let off_c = cur;
        cur += align(rows * d * 2);
        let off_x_pre = cur;
        cur += align(rows * d * 2);
        let off_skip = cur;
        cur += align(rows * d * 2);
        let off_cur_mod = cur;
        cur += align(b_lanes * 4 * d * 2);
        let off_next_mod = cur;
        cur += align(b_lanes * 4 * d * 2);
        let off_norm = cur;
        cur += align(rows * d * 2);
        let off_qkv = cur;
        cur += align(rows * qkv_total * 2);
        let off_q_rot = cur;
        cur += align(rows * q_dim * 2);
        let off_k_rot = cur;
        cur += align(rows * kv_dim * 2);
        let off_attn_out = cur;
        cur += align(rows * q_dim * 2);
        let off_w13 = cur;
        cur += align(rows * 2 * self.ffn_dim * 2);
        let off_ffn_mid = cur;
        cur += align(rows * self.ffn_dim * 2);
        let off_q_i8 = cur;
        cur += align(rows * max_k);
        let off_rsc = cur;
        cur += align(rows * 4);
        let off_ci32 = cur;
        cur += align(rows * max_k * 4);
        let off_act = cur;
        cur += align(2 * rows * max_k * 2);
        (
            off_c,
            off_x_pre,
            off_skip,
            off_cur_mod,
            off_next_mod,
            off_norm,
            off_qkv,
            off_q_rot,
            off_k_rot,
            off_attn_out,
            off_w13,
            off_ffn_mid,
            off_q_i8,
            off_rsc,
            off_ci32,
            off_act,
            cur,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn reset_c_and_run_model_forward(
        &mut self,
        backend: &CudaBackend,
        noise_pe_f32: *const f32,
        adaln_raw_bf16: *const c_void,
        adaln_silu_bf16: *const c_void,
        b_lanes: usize,
        s_img_raw: usize,
    ) -> Result<()> {
        let (
            off_c,
            _,
            _,
            off_cur_mod,
            off_next_mod,
            off_norm,
            off_qkv,
            off_q_rot,
            off_k_rot,
            off_attn_out,
            off_w13,
            off_ffn_mid,
            off_q_i8,
            off_rsc,
            off_ci32,
            off_act,
            total,
        ) = self.step_offsets(b_lanes, s_img_raw);
        let s_base = self.ensure_state(total)?;
        let stream = backend.compute_stream();
        let cond_ptr = self.cond_embed_vmm.as_ref().unwrap().as_ptr() as *const u8;
        let single_bytes = s_img_raw * self.dim * 2;
        for bi in 0..b_lanes {
            let src_bi = bi % self.hint.as_ref().unwrap().b;
            dinkster_hal::d2d_copy_async(
                s_base.add(off_c + bi * single_bytes) as *mut c_void,
                cond_ptr.add(src_bi * single_bytes) as *const c_void,
                single_bytes,
                stream,
            )?;
        }

        if !self.refiner_control && !self.noise_refiners.is_empty() {
            let dummy_hooks = NextDiTBlockHookIds {
                adaln: None,
                qkv: 0,
                attn_out: 0,
                ffn_w13: 0,
                ffn_w2: 0,
            };
            let lscratch = LinearScratch {
                q_act_i8: s_base.add(off_q_i8) as *mut i8,
                row_scales: s_base.add(off_rsc) as *mut f32,
                c_i32: s_base.add(off_ci32) as *mut i32,
                act_buf: s_base.add(off_act) as *mut c_void,
            };
            for refiner in &self.noise_refiners {
                let weights = refiner.weights.hold_all()?;
                NextDiTEngine::exec_block(
                    backend,
                    &refiner.spec.inner,
                    &dummy_hooks,
                    None,
                    std::ptr::null_mut(),
                    weights[0],
                    s_base.add(off_c) as *mut c_void,
                    s_img_raw,
                    b_lanes,
                    self.dim,
                    self.n_heads,
                    self.n_kv_heads,
                    self.head_dim,
                    self.ffn_dim,
                    self.adaln_dim,
                    1e-5,
                    1e-5,
                    noise_pe_f32,
                    adaln_raw_bf16,
                    adaln_silu_bf16,
                    s_base.add(off_cur_mod) as *mut c_void,
                    s_base.add(off_next_mod) as *mut c_void,
                    false,
                    None,
                    s_base.add(off_norm) as *mut c_void,
                    s_base.add(off_qkv) as *mut c_void,
                    s_base.add(off_q_rot) as *mut c_void,
                    s_base.add(off_k_rot) as *mut c_void,
                    s_base.add(off_attn_out) as *mut c_void,
                    s_base.add(off_w13) as *mut c_void,
                    s_base.add(off_ffn_mid) as *mut c_void,
                    &lscratch,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_one_control_entry(
        &self,
        backend: &CudaBackend,
        is_refiner_list: bool,
        idx: usize,
        s_base: *mut u8,
        write_skip: bool,
        noise_pe_f32: *const f32,
        adaln_raw_bf16: *const c_void,
        adaln_silu_bf16: *const c_void,
        b_lanes: usize,
        s_img_raw: usize,
    ) -> Result<()> {
        let (
            off_c,
            off_x_pre,
            off_skip,
            off_cur_mod,
            off_next_mod,
            off_norm,
            off_qkv,
            off_q_rot,
            off_k_rot,
            off_attn_out,
            off_w13,
            off_ffn_mid,
            off_q_i8,
            off_rsc,
            off_ci32,
            off_act,
            _,
        ) = self.step_offsets(b_lanes, s_img_raw);
        let entry = if is_refiner_list {
            &self.noise_refiners[idx]
        } else {
            &self.control_layers[idx]
        };
        let weights = entry.weights.hold_all()?;
        let w_base = weights[0];
        let entry = &entry.spec;
        let c_ptr = s_base.add(off_c) as *mut c_void;
        let x_pre_ptr = s_base.add(off_x_pre) as *mut c_void;
        let skip_ptr = s_base.add(off_skip) as *mut c_void;
        let norm_tmp_ptr = s_base.add(off_norm) as *mut c_void;
        let rows = b_lanes * s_img_raw;
        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: s_base.add(off_ci32) as *mut i32,
            act_buf: s_base.add(off_act) as *mut c_void,
        };

        if let Some(ref bp_spec) = entry.before_proj {
            exec_linear(
                backend,
                bp_spec,
                w_base,
                c_ptr,
                rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::AddResidual,
                x_pre_ptr,
                std::ptr::null(),
                std::ptr::null(),
                norm_tmp_ptr,
                &lscratch,
            )?;
            dinkster_hal::d2d_copy_async(
                c_ptr,
                norm_tmp_ptr,
                rows * self.dim * 2,
                backend.compute_stream(),
            )?;
        }

        let dummy_hooks = NextDiTBlockHookIds {
            adaln: None,
            qkv: 0,
            attn_out: 0,
            ffn_w13: 0,
            ffn_w2: 0,
        };
        NextDiTEngine::exec_block(
            backend,
            &entry.inner,
            &dummy_hooks,
            None,
            std::ptr::null_mut(),
            w_base,
            c_ptr,
            s_img_raw,
            b_lanes,
            self.dim,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.ffn_dim,
            self.adaln_dim,
            1e-5,
            1e-5,
            noise_pe_f32,
            adaln_raw_bf16,
            adaln_silu_bf16,
            s_base.add(off_cur_mod) as *mut c_void,
            s_base.add(off_next_mod) as *mut c_void,
            false,
            None,
            s_base.add(off_norm) as *mut c_void,
            s_base.add(off_qkv) as *mut c_void,
            s_base.add(off_q_rot) as *mut c_void,
            s_base.add(off_k_rot) as *mut c_void,
            s_base.add(off_attn_out) as *mut c_void,
            s_base.add(off_w13) as *mut c_void,
            s_base.add(off_ffn_mid) as *mut c_void,
            &lscratch,
        )?;

        if write_skip {
            if let Some(ref ap_spec) = entry.after_proj {
                exec_linear(
                    backend,
                    ap_spec,
                    w_base,
                    c_ptr,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    skip_ptr,
                    &lscratch,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn inject_skip_into_padded_dst(
        &self,
        backend: &CudaBackend,
        s_base: *mut u8,
        dst_bf16: *mut c_void,
        dst_s_stride_tokens: usize,
        dst_tok_offset: usize,
        slot_idx: usize,
        b_lanes: usize,
        s_img_raw: usize,
        h_tok: usize,
        w_tok: usize,
    ) -> Result<()> {
        let (_, _, off_skip, ..) = self.step_offsets(b_lanes, s_img_raw);
        let skip_ptr = s_base.add(off_skip) as *const c_void;
        let stream = backend.compute_stream();
        let d = self.dim;

        if !self.schedule_table.is_null() {
            (&*self.schedule_table).accumulate_into_bf16(
                skip_ptr,
                s_img_raw * d,
                dst_bf16,
                dst_s_stride_tokens * d,
                dst_tok_offset,
                slot_idx,
                b_lanes,
                b_lanes,
                1,
                h_tok,
                w_tok,
                d,
                true,
            );
        } else if self.strength.abs() > 1e-12 {
            if dst_s_stride_tokens == s_img_raw && dst_tok_offset == 0 {
                dk_scaled_add_bf16(
                    dst_bf16,
                    skip_ptr,
                    self.strength,
                    (b_lanes * s_img_raw * d) as i64,
                    stream,
                );
            } else {
                for bi in 0..b_lanes {
                    let dst_lane = (dst_bf16 as *mut u8)
                        .add((bi * dst_s_stride_tokens + dst_tok_offset) * d * 2)
                        as *mut c_void;
                    let src_lane =
                        (skip_ptr as *const u8).add(bi * s_img_raw * d * 2) as *const c_void;
                    dk_scaled_add_bf16(
                        dst_lane,
                        src_lane,
                        self.strength,
                        (s_img_raw * d) as i64,
                        stream,
                    );
                }
            }
        }
        Ok(())
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem.mapped_vmm_bytes()
            + self
                .noise_refiners
                .iter()
                .chain(&self.control_layers)
                .map(|block| block.weights.mapped_vmm_bytes())
                .sum::<usize>()
            + self
                .cond_embed_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
            + self
                .state_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "nextdit_fun_controlnet",
            self.stem.block_caps_bytes()[0],
            scratch_estimate_bytes.max(
                self.state_cap
                    + self
                        .hint
                        .as_ref()
                        .map_or(0, |hint| hint.projected_bytes(self.dim)),
            ),
            self.noise_refiners
                .iter()
                .chain(&self.control_layers)
                .map(|block| block.weights.block_caps_bytes()[0])
                .collect(),
        )
    }
}

impl NextDiTControlHook for NextDiTFunControlEngine {
    fn prepare_step(
        &mut self,
        batch: usize,
        h_tok: usize,
        w_tok: usize,
        dim: usize,
        head_dim: usize,
    ) -> Result<usize> {
        if dim != self.dim || head_dim != self.head_dim {
            bail!("Z-Image control dimensions do not match the base model");
        }
        let hint = self
            .hint
            .as_ref()
            .context("Z-Image control requires a prepared hint")?;
        if batch == 0 || batch % hint.b != 0 || (h_tok, w_tok) != (hint.h / 2, hint.w / 2) {
            bail!("Z-Image control hint does not match the latent batch or token grid");
        }
        if self.is_parked() {
            self.resume_on_gpu(0)?;
        }
        let (.., total) = self.step_offsets(batch, h_tok * w_tok);
        self.ensure_state(total)?;
        Ok(self
            .noise_refiners
            .iter()
            .chain(&self.control_layers)
            .map(|block| block.weights.block_caps_bytes()[0])
            .max()
            .unwrap())
    }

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
        _h_tok: usize,
        _w_tok: usize,
    ) -> Result<()> {
        self.reset_c_and_run_model_forward(
            backend,
            noise_pe_f32,
            adaln_raw_bf16,
            adaln_silu_bf16,
            b_lanes,
            s_img_raw,
        )?;
        let (_, off_x_pre, .., total) = self.step_offsets(b_lanes, s_img_raw);
        let s_base = self.ensure_state(total)?;
        let stream = backend.compute_stream();
        // Stash `img_input[:, :s_img_raw]` (`img_pre_refiner_bf16`) matching `ZImageControlPatch`.
        dk_copy_2d_strided_bf16(
            img_pre_refiner_bf16,
            (s_img_pad * self.dim) as i64,
            self.dim as i64,
            s_base.add(off_x_pre) as *mut c_void,
            (s_img_raw * self.dim) as i64,
            self.dim as i64,
            b_lanes as i32,
            s_img_raw as i32,
            self.dim as i32,
            stream,
        );
        self.temp_layer_idx = -3;
        Ok(())
    }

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
    ) -> Result<()> {
        if !self.refiner_control {
            self.temp_layer_idx += 1;
            return Ok(());
        }
        let (.., total) = self.step_offsets(b_lanes, s_img_raw);
        let s_base = self.ensure_state(total)?;

        if self.broken {
            // `ZImage_Control.forward_noise_refiner_block` (`comfy/ldm/lumina/controlnet.py:143-154`):
            // - `refiner_idx == 0`: runs `control_layers[0](c, x_pre)` -> injects `skip_0`.
            // - `refiner_idx > 0`: runs `control_layers[1..N](c, x_pre)` -> keeps `skip` from `i == 1`, updates `c` through `N-1`.
            if refiner_idx == 0 {
                self.run_one_control_entry(
                    backend,
                    false,
                    0,
                    s_base,
                    true,
                    noise_pe_f32,
                    adaln_raw_bf16,
                    adaln_silu_bf16,
                    b_lanes,
                    s_img_raw,
                )?;
            } else {
                for i in 1..self.control_layers.len() {
                    self.run_one_control_entry(
                        backend,
                        false,
                        i,
                        s_base,
                        i == 1,
                        noise_pe_f32,
                        adaln_raw_bf16,
                        adaln_silu_bf16,
                        b_lanes,
                        s_img_raw,
                    )?;
                }
            }
        } else if refiner_idx < self.noise_refiners.len() {
            self.run_one_control_entry(
                backend,
                true,
                refiner_idx,
                s_base,
                true,
                noise_pe_f32,
                adaln_raw_bf16,
                adaln_silu_bf16,
                b_lanes,
                s_img_raw,
            )?;
        }
        self.temp_layer_idx += 1;

        self.inject_skip_into_padded_dst(
            backend,
            s_base,
            img_stage_bf16,
            s_img_pad,
            0,
            0,
            b_lanes,
            s_img_raw,
            h_tok,
            w_tok,
        )?;
        Ok(())
    }

    unsafe fn on_pre_joint_layers(
        &mut self,
        backend: &CudaBackend,
        joint_bf16: *const c_void,
        s_cap_pad: usize,
        b_lanes: usize,
        s_img_raw: usize,
        s_img_pad: usize,
    ) -> Result<()> {
        let (_, off_x_pre, .., total) = self.step_offsets(b_lanes, s_img_raw);
        let s_base = self.ensure_state(total)?;
        let stream = backend.compute_stream();
        let s_tot = s_cap_pad + s_img_pad;
        // Stash post-refiner `img_input[:, :s_img_raw]` (`joint_bf16[:, s_cap_pad .. s_cap_pad + s_img_raw]`)
        dk_copy_2d_strided_bf16(
            (joint_bf16 as *const u8).add(s_cap_pad * self.dim * 2) as *const c_void,
            (s_tot * self.dim) as i64,
            self.dim as i64,
            s_base.add(off_x_pre) as *mut c_void,
            (s_img_raw * self.dim) as i64,
            self.dim as i64,
            b_lanes as i32,
            s_img_raw as i32,
            self.dim as i32,
            stream,
        );
        // Joint control starts at layer zero with the state produced by the refiners.
        self.temp_layer_idx = -1;
        Ok(())
    }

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
    ) -> Result<()> {
        let cnet_blocks = self.control_layers.len();
        let div = ((total_joint_layers as f32) / (cnet_blocks as f32))
            .round()
            .max(1.0) as usize;
        let cnet_index = (joint_layer_idx / div) as i32;
        if joint_layer_idx > (cnet_blocks - 1) * div {
            return Ok(());
        }
        if self.temp_layer_idx > cnet_index {
            self.reset_c_and_run_model_forward(
                backend,
                noise_pe_f32,
                adaln_raw_bf16,
                adaln_silu_bf16,
                b_lanes,
                s_img_raw,
            )?;
            self.temp_layer_idx = -1;
        }
        let (.., total) = self.step_offsets(b_lanes, s_img_raw);
        let s_base = self.ensure_state(total)?;

        while self.temp_layer_idx < cnet_index && ((self.temp_layer_idx + 1) as usize) < cnet_blocks
        {
            let next_layer = (self.temp_layer_idx + 1) as usize;
            self.run_one_control_entry(
                backend,
                false,
                next_layer,
                s_base,
                true,
                noise_pe_f32,
                adaln_raw_bf16,
                adaln_silu_bf16,
                b_lanes,
                s_img_raw,
            )?;
            self.temp_layer_idx = next_layer as i32;
        }

        if joint_layer_idx % div == 0 && self.temp_layer_idx == cnet_index {
            let s_tot = s_cap_pad + s_img_pad;
            self.inject_skip_into_padded_dst(
                backend,
                s_base,
                joint_bf16,
                s_tot,
                s_cap_pad,
                cnet_index as usize,
                b_lanes,
                s_img_raw,
                h_tok,
                w_tok,
            )?;
        }
        Ok(())
    }
}

impl ParkableStage for NextDiTFunControlEngine {
    fn stage_name(&self) -> &str {
        "nextdit_fun_controlnet"
    }

    fn is_parked(&self) -> bool {
        self.stem.is_parked() || (self.hint.is_some() && self.cond_embed_vmm.is_none())
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        if let Some(v) = self.state_vmm.take() {
            freed += v.mapped_bytes();
        }
        self.state_cap = 0;
        if let Some(v) = self.cond_embed_vmm.take() {
            freed += v.mapped_bytes();
        }
        freed += self.stem.park_to_pinned_host()?;
        for block in self
            .noise_refiners
            .iter_mut()
            .chain(&mut self.control_layers)
        {
            freed += block.weights.park_to_pinned_host()?;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        let mut mapped = self.stem.resume_from_pinned_host(0)?;
        for block in self
            .noise_refiners
            .iter_mut()
            .chain(&mut self.control_layers)
        {
            if !block.weights.in_weight_arena() {
                mapped += block.weights.resume_from_pinned_host(0)?;
            }
        }
        if self.cond_embed_vmm.is_none() {
            if let Some(hint) = self.hint.clone() {
                let embedding = self.project_hint(&hint)?;
                mapped += embedding.mapped_bytes();
                self.cond_embed_vmm = Some(embedding);
            }
        }
        Ok(mapped)
    }
}

// ============================================================================
// 4. `MiniMaxH3FunControlEngine` (`minimax_h3_fun_controlnet_union_pruned_int8_convrot`)
// ============================================================================

const H3_HIDDEN: usize = 5376;
/// Channels of a control latent, and of the largest hint: `[control, visibility, masked]`.
pub(crate) const H3_CONTROL_CHANNELS: usize = 24;
const H3_HINT_CHANNELS: usize = 2 * H3_CONTROL_CHANNELS + 1;
const H3_PATCH_DIM: usize = H3_HINT_CHANNELS * 4; // 196

struct H3ControlCurves(Vec<(Vec<f32>, Vec<f32>)>);

impl H3ControlCurves {
    fn layout(st: &SafetensorsFile) -> (usize, usize) {
        let count = (0..)
            .take_while(|i| st.contains(&format!("control_blocks.{i}.after_proj.weight")))
            .count();
        (count, count * 18 * H3_HIDDEN * 9 * size_of::<f32>())
    }
}

impl HostSpec for H3ControlCurves {
    fn load_host(st: &SafetensorsFile, _: usize) -> Result<(Self, usize, usize)> {
        let (count, bytes) = Self::layout(st);
        let outputs = 18 * H3_HIDDEN;
        let curves = (0..count)
            .into_par_iter()
            .map(|i| {
                let prefix = format!("control_blocks.{i}.adaln_proj.linear");
                let weight = format!("{prefix}.weight");
                let bias = format!("{prefix}.bias");
                if st.meta(&weight)?.shape != [outputs, 8] || st.meta(&bias)?.shape != [outputs] {
                    bail!("Invalid MiniMax H3 control curve dimensions in {prefix}");
                }
                Ok((st.read_f32_vec(&weight)?, st.read_f32_vec(&bias)?))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((Self(curves), bytes, 0))
    }
}

#[derive(Clone)]
struct H3FunBlockAuxSpec {
    before_proj: Option<LinearSpec>,
    after_proj: LinearSpec,
}

fn pack_h3_fun_block(
    st: &SafetensorsFile,
    idx: usize,
    sink: &mut impl BlobSink,
) -> Result<(DitBlockSpec, H3FunBlockAuxSpec)> {
    let pfx = format!("control_blocks.{idx}");
    let norm1_off = sink.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
    let norm2_off = sink.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
    let q_norm_off = sink.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.q_norm.weight"))?);
    let k_norm_off = sink.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.k_norm.weight"))?);

    let qkv_proj = pack_linear(st, &format!("{pfx}.attn.qkv_proj"), DType::BF16, None, sink)?;
    let out_proj = pack_linear(st, &format!("{pfx}.attn.out_proj"), DType::BF16, None, sink)?;
    let fc1 = pack_linear(st, &format!("{pfx}.mlp.fc1"), DType::BF16, None, sink)?;
    let fc2 = pack_linear(st, &format!("{pfx}.mlp.fc2"), DType::BF16, None, sink)?;

    let before_proj = if st.contains(&format!("{pfx}.before_proj.weight")) {
        Some(pack_linear(
            st,
            &format!("{pfx}.before_proj"),
            DType::BF16,
            None,
            sink,
        )?)
    } else {
        None
    };
    let after_proj = pack_linear(st, &format!("{pfx}.after_proj"), DType::BF16, None, sink)?;

    Ok((
        DitBlockSpec {
            norm1_off,
            norm2_off,
            q_norm_off,
            k_norm_off,
            qkv_proj,
            out_proj,
            fc1,
            fc2,
        },
        H3FunBlockAuxSpec {
            before_proj,
            after_proj,
        },
    ))
}

pub struct MiniMaxH3FunControlEngine {
    backend: Arc<CudaBackend>,
    stem: BlockStreamer,
    streamer: BlockStreamer,
    parked: bool,
    control_proj_in: LinearSpec, // F32 `[5376, 196]`
    specs: Vec<DitBlockSpec>,
    aux_specs: Vec<H3FunBlockAuxSpec>,
    injection_layers: Vec<usize>,
    inpaint_post_norm: bool,
    adaln_weights: Arc<CheckpointHost<H3ControlCurves>>,

    ws: ManagedWorkspace,
    wsl: WorkspaceLayout,

    /// Pre-patchified `[target_video_rows, 196]` F32 control rows (`(T, H/2, W/2, 49, 1, 2, 2)`).
    prepared_target_rows_f32: Option<Arc<crate::unified::ConditioningBuffer>>,
    prepared_shape: (usize, usize, usize), // `(vid_t, h_tok, w_tok)`

    // These outputs remain active after the control scratch goes idle, until
    // the base model has consumed them at its injection layers.
    skips: ManagedWorkspace,

    strength: f32,
    lane_idx: usize,
    schedule_table: *const ControlScheduleDeviceTable,
}

unsafe impl Send for MiniMaxH3FunControlEngine {}

impl MiniMaxH3FunControlEngine {
    /// Patch rows of a hint for a video of `vid_t` latent frames, `lat_h` high and
    /// `lat_w` wide: one for each 2x2 patch of each frame.
    fn patch_rows(vid_t: usize, lat_h: usize, lat_w: usize) -> usize {
        vid_t * lat_h.div_ceil(2) * lat_w.div_ceil(2)
    }

    /// Values of the hint a sampler takes for a video of `latent` frames, height and
    /// width: `channels` values for each latent position, where a hint carries the control
    /// latent alone, in 24 channels, or with its visibility mask and the masked video, in
    /// 49. An error for any other channel count, an empty video, or a hint no buffer holds.
    pub fn hint_values(channels: usize, latent: [usize; 3]) -> Result<usize> {
        anyhow::ensure!(
            matches!(channels, H3_CONTROL_CHANNELS | H3_HINT_CHANNELS),
            "A MiniMax control hint has {H3_CONTROL_CHANNELS} or {H3_HINT_CHANNELS} channels, not {channels}"
        );
        anyhow::ensure!(latent.iter().all(|&side| side > 0), "Invalid control latent shape");
        latent
            .iter()
            .try_fold(channels, |values, &side| values.checked_mul(side))
            .filter(|&values| values <= isize::MAX as usize / size_of::<f32>())
            .context("Invalid control hint size")
    }

    /// The host layout of the control checkpoint at `path`, applied to a sampled video of
    /// `latent` frames, height and width from a hint of `channels` channels (the control
    /// latent's when the caller names none), and the bytes of the one buffer a rank needs
    /// for it: the modulation, or the hint crop of a call sampled in context windows.
    ///
    /// The layout's `hints` are the bytes of the hint as the sampler copies it from the
    /// caller, once for every rank. They are no part of the patch's weights, and neither
    /// are the patch rows each rank makes of the hint, which are its `per_rank` bytes.
    pub fn host_demand(
        path: &Path,
        [frames, height, width]: [usize; 3],
        channels: Option<usize>,
        windowed: bool,
    ) -> Result<(crate::host_demand::HostDemand, usize)> {
        let channels = channels.unwrap_or(H3_CONTROL_CHANNELS);
        let hint = Self::hint_values(channels, [frames, height, width])? * size_of::<f32>();
        let st = SafetensorsFile::open(path)?;
        let (count, curves) = H3ControlCurves::layout(&st);
        let caps = Self::block_capacities(&st, count)?;
        let largest = caps.iter().max().context("Missing MiniMax control blocks")?;
        let stem = estimate_packed_linear_bytes(&st, "control_proj_in", DType::F32)?;
        let blocks = crate::host_layout::mapped_blocks(&caps);
        let fixed = curves + crate::host_layout::mapped_blocks(&[stem]);
        // Native AV uses video/audio timesteps and their two conditioning
        // floors. Each parallel block also has one raw projection row.
        let modulation = (count * 18 * H3_HIDDEN * (4 + 1) + 4 * 8) * size_of::<f32>();
        // Each rank keeps its patch rows of the hint: no more of them than the hint has
        // latent positions, which is a size.
        let rows = Self::patch_rows(frames, height, width)
            .checked_mul(H3_PATCH_DIM * size_of::<f32>())
            .context("Invalid control hint size")?;
        let demand = crate::host_demand::HostDemand {
            total: fixed + blocks,
            streamed: blocks,
            largest: crate::host_layout::mapped_blocks(&[*largest]),
            per_rank: rows,
            hints: hint,
            ..Default::default()
        };
        Ok((demand, modulation.max(if windowed { hint } else { 0 })))
    }

    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open MiniMax H3 Fun ControlNet {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        if !st.contains("control_proj_in.weight")
            || !st.contains("control_blocks.0.after_proj.weight")
        {
            bail!(
                "Checkpoint {} is not a MiniMax H3 Fun ControlNet",
                st.path().display()
            );
        }
        static HOSTS: crate::HostRegistry<CheckpointHost<H3ControlCurves>> =
            std::sync::OnceLock::new();
        let adaln_weights = CheckpointHost::shared(&HOSTS, st.path())?;
        let num_blocks = adaln_weights.acquire()?.spec.0.len();

        let mut injection_layers: Vec<usize> =
            (0..num_blocks).map(|i| i * (50 / num_blocks)).collect();
        if let Some(places_json) = st.metadata_str("control_blocks_places") {
            if let Ok(parsed) = serde_json::from_str::<Vec<usize>>(places_json) {
                if parsed.len() == num_blocks {
                    injection_layers = parsed;
                }
            }
        }
        let inpaint_post_norm = st.metadata_str("inpaint_masked_pixel_mode") == Some("post_norm");
        let cap = estimate_packed_linear_bytes(st, "control_proj_in", DType::F32)?;
        let (mut projections, stem) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "minimax_h3_fun.stem",
            &[cap],
            0,
            |st, _, writer| pack_linear(st, "control_proj_in", DType::F32, None, writer),
        )?;
        let control_proj_in = projections
            .pop()
            .context("missing MiniMax H3 control projection")?;
        if control_proj_in.in_features != H3_PATCH_DIM || control_proj_in.out_features != H3_HIDDEN
        {
            bail!("MiniMax H3 Fun expects a 196 to 5376 input projection");
        }

        let block_caps = Self::block_capacities(st, num_blocks)?;
        let (paired, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "minimax_h3_fun.blocks",
            &block_caps,
            0,
            |st, idx, writer| pack_h3_fun_block(st, idx, writer),
        )?;
        let mut specs = Vec::with_capacity(num_blocks);
        let mut aux_specs = Vec::with_capacity(num_blocks);
        for (d, a) in paired {
            specs.push(d);
            aux_specs.push(a);
        }

        let default_attn = AttentionConfig {
            dense: DenseAttentionKind::FlashBf16,
            ..AttentionConfig::default()
        };
        let wsl = WorkspaceLayout::plan(
            backend,
            1024,
            1024,
            4,
            64,
            H3_PATCH_DIM,
            &default_attn,
            true,
        );
        let ws = ManagedWorkspace::new(backend);
        backend.sync_compute()?;

        Ok(Self {
            backend: Arc::clone(backend),
            stem,
            streamer,
            parked: false,
            control_proj_in,
            specs,
            aux_specs,
            injection_layers,
            inpaint_post_norm,
            adaln_weights,
            ws,
            wsl,
            prepared_target_rows_f32: None,
            prepared_shape: (0, 0, 0),
            skips: ManagedWorkspace::new(backend),
            strength: 1.0,
            lane_idx: 0,
            schedule_table: std::ptr::null(),
        })
    }

    fn block_capacities(st: &SafetensorsFile, count: usize) -> Result<Vec<usize>> {
        let mut caps = Vec::with_capacity(count);
        for i in 0..count {
            let prefix = format!("control_blocks.{i}");
            let mut bytes = 0;
            for name in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "after_proj", "before_proj"] {
                let key = format!("{prefix}.{name}");
                if name == "before_proj" && !st.contains(&format!("{key}.weight")) {
                    continue;
                }
                bytes += estimate_packed_linear_bytes(st, &key, DType::BF16)?;
            }
            caps.push((bytes + (4 << 20)).next_multiple_of(2 << 20));
        }
        Ok(caps)
    }

    pub fn num_blocks(&self) -> usize {
        self.specs.len()
    }

    pub fn injection_layers(&self) -> &[usize] {
        &self.injection_layers
    }

    pub fn inpaint_post_norm(&self) -> bool {
        self.inpaint_post_norm
    }

    pub fn set_strength(&mut self, strength: f32) {
        self.strength = strength;
    }

    pub fn set_active_lane_idx(&mut self, lane_idx: usize) {
        self.lane_idx = lane_idx;
    }

    pub unsafe fn set_schedule_table(&mut self, table: *const ControlScheduleDeviceTable) {
        self.schedule_table = table;
    }

    pub(crate) fn check_hint(len: usize, shape: [usize; 4]) -> Result<()> {
        crate::controlnet::check_input("MiniMax H3 Fun hint", len, &shape)?;
        if shape[0] > H3_HINT_CHANNELS {
            bail!("MiniMax H3 Fun accepts at most {H3_HINT_CHANNELS} channels");
        }
        Ok(())
    }

    /// Patchifies `[C_in, T, H, W]` (`C_in <= 49`, e.g. `24` control-only or `49` `[control(24), visibility(1), masked(24)]`)
    /// into `[T * (H/2) * (W/2), 196]` F32 rows matching `MiniMaxH3FunControl.init_stream` (`patchify_video(1, 2, 2)`).
    pub fn prepare_control_latent_host_f32(
        &mut self,
        control_cthw_f32: &[f32],
        c_in: usize,
        vid_t: usize,
        lat_h: usize,
        lat_w: usize,
    ) -> Result<()> {
        Self::check_hint(control_cthw_f32.len(), [c_in, vid_t, lat_h, lat_w])?;
        let h_tok = lat_h.div_ceil(2);
        let w_tok = lat_w.div_ceil(2);
        let target_rows = Self::patch_rows(vid_t, lat_h, lat_w);
        self.prepared_target_rows_f32 = None;
        let mut rows = vec![0.0f32; target_rows * H3_PATCH_DIM];

        for t in 0..vid_t {
            for ht in 0..h_tok {
                for wt in 0..w_tok {
                    let row_idx = (t * h_tok + ht) * w_tok + wt;
                    let dst = &mut rows[row_idx * H3_PATCH_DIM..(row_idx + 1) * H3_PATCH_DIM];
                    for c in 0..c_in {
                        for dh in 0..2 {
                            for dw in 0..2 {
                                let y = (ht * 2 + dh).min(lat_h - 1);
                                let x = (wt * 2 + dw).min(lat_w - 1);
                                let feat_idx = c * 4 + dh * 2 + dw;
                                dst[feat_idx] =
                                    control_cthw_f32[((c * vid_t + t) * lat_h + y) * lat_w + x];
                            }
                        }
                    }
                }
            }
        }
        self.prepared_target_rows_f32 = Some(crate::unified::ConditioningBuffer::shared(rows));
        self.prepared_shape = (vid_t, h_tok, w_tok);
        Ok(())
    }

    fn eval_control_step_mods(
        &self,
        table: &[f32],
        grid_n: usize,
        t_dim: usize,
        unique_t: &[f32],
    ) -> Result<Vec<f32>> {
        if grid_n < 2
            || t_dim != 8
            || grid_n.checked_mul(t_dim) != Some(table.len())
            || unique_t.is_empty()
        {
            bail!("MiniMax H3 Fun requires an 8-column timestep table with at least two rows and a nonempty timestep list");
        }
        let m = unique_t.len();
        let num_segs = 3 * m;
        let block_mod_stride = 6 * num_segs * H3_HIDDEN;
        let mut block_mods = vec![0.0f32; self.specs.len() * block_mod_stride];
        let mut t_emb = vec![0.0f32; m * t_dim];
        for (r, &tv) in unique_t.iter().enumerate() {
            let pos = tv.clamp(0.0, 1.0) * (grid_n - 1) as f32;
            let i0 = (pos.floor() as usize).min(grid_n - 2);
            let frac = pos - i0 as f32;
            for d in 0..t_dim {
                let v0 = table[i0 * t_dim + d];
                let v1 = table[(i0 + 1) * t_dim + d];
                t_emb[r * t_dim + d] = v0 + frac * (v1 - v0);
            }
        }
        let adaln = self.adaln_weights.acquire()?;
        block_mods
            .par_chunks_mut(block_mod_stride)
            .enumerate()
            .for_each(|(bi, dst_blk)| {
                let (w, b) = &adaln.spec.0[bi];
                let out_dim = b.len();
                let mut raw_row = vec![0.0f32; out_dim];
                for t_slot in 0..m {
                    let te = &t_emb[t_slot * t_dim..(t_slot + 1) * t_dim];
                    for o in 0..out_dim {
                        let mut acc = b[o];
                        let wr = &w[o * t_dim..(o + 1) * t_dim];
                        for d in 0..t_dim {
                            acc += te[d] * wr[d];
                        }
                        raw_row[o] = acc;
                    }
                    for mod_tag in 0..3 {
                        let seg = t_slot * 3 + mod_tag;
                        for param_idx in 0..6 {
                            let src_off = (mod_tag * 6 + param_idx) * H3_HIDDEN;
                            let dst_off = (param_idx * num_segs + seg) * H3_HIDDEN;
                            dst_blk[dst_off..dst_off + H3_HIDDEN]
                                .copy_from_slice(&raw_row[src_off..src_off + H3_HIDDEN]);
                        }
                    }
                }
            });
        Ok(block_mods)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem.mapped_vmm_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.ws.mapped_bytes()
            + self.skips.mapped_bytes()
    }

    pub fn exact_footprint(&self, scratch_override_bytes: Option<usize>) -> ExactFootprint {
        ExactFootprint::new(
            "minimax_h3_fun_controlnet",
            self.stem.block_caps_bytes()[0],
            scratch_override_bytes.unwrap_or(self.wsl.total_ws + self.skips.mapped_bytes()),
            self.streamer.block_caps_bytes().to_vec(),
        )
    }
}

impl MiniMaxH3ControlHook for MiniMaxH3FunControlEngine {
    unsafe fn on_precompute_step(
        &mut self,
        backend: &CudaBackend,
        adaln_curve: Option<(&[f32], usize, usize)>,
        unique_t: &[f32],
        h_init_bf16: *const c_void,
        seg_ids_dev: *const i32,
        cos_dev: *const f32,
        sin_dev: *const f32,
        seq_len: usize,
        cond_img_spans: &[(usize, usize)],
        _audio_spans: &[(usize, usize)],
        target_video_start: usize,
        target_video_rows: usize,
        vid_t: usize,
        h_tok: usize,
        w_tok: usize,
        seq_layout: &SequenceLayout,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let rows = self
            .prepared_target_rows_f32
            .clone()
            .context("MiniMax H3 Fun requires a prepared hint")?;
        let stem = self.stem.hold_all()?;
        let (curve_tbl, grid_n, t_dim) = adaln_curve.context(
            "MiniMaxH3FunControlEngine requires a curve-pruned MiniMax H3 base checkpoint (`adaln_t_table`)",
        )?;
        if self.prepared_shape != (vid_t, h_tok, w_tok)
            || rows.len() != target_video_rows * H3_PATCH_DIM
        {
            bail!(
                "MiniMax H3 Fun prepared control shape {:?} does not match target ({}, {}, {})",
                self.prepared_shape,
                vid_t,
                h_tok,
                w_tok
            );
        }

        let cond_img_rows: usize = cond_img_spans.iter().map(|&(a, b)| b - a).sum();
        let total_img_rows = cond_img_rows + target_video_rows;
        let layout = WorkspaceLayout::plan(
            backend,
            seq_len,
            total_img_rows,
            unique_t.len(),
            64,
            H3_PATCH_DIM,
            attn_cfg,
            true,
        );
        self.ws.fit(layout.total_ws)?;
        self.wsl = layout;

        let num_blocks = self.specs.len();
        let single_seq_bytes = seq_len * H3_HIDDEN * 2;
        self.skips.fit(num_blocks * single_seq_bytes)?;

        let stream = backend.compute_stream();
        let c_ptr = self.ws.ptr_offset(self.wsl.off_h);

        // 1. `c = h_init.clone()`, then `c[img_pos] = control_proj_in([zeros(cond_img_rows); target_rows])`.
        dinkster_hal::d2d_copy_async(c_ptr, h_init_bf16, single_seq_bytes, stream)?;

        let off_patch_in = self.wsl.off_io_f32 + self.wsl.max_embed_rows * H3_HIDDEN * 4;
        let prefix_bytes = cond_img_rows * H3_PATCH_DIM * size_of::<f32>();
        if prefix_bytes != 0 {
            dinkster_hal::memset_async(self.ws.ptr_offset(off_patch_in), 0, prefix_bytes, stream)?;
        }
        self.ws
            .upload_slice(off_patch_in + prefix_bytes, rows.as_slice(), stream)?;

        let lscratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        };
        exec_linear(
            backend,
            &self.control_proj_in,
            stem[0],
            self.ws.ptr_offset(off_patch_in),
            total_img_rows,
            DType::F32,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            self.ws.ptr_offset(self.wsl.off_io_f32),
            &lscratch,
        )?;

        let proj_f32 = self.ws.ptr_offset(self.wsl.off_io_f32) as *const f32;
        let mut voff = 0usize;
        for &(a, b_end) in cond_img_spans {
            let n = b_end - a;
            if n > 0 {
                dk_cast_f32_to_bf16(
                    proj_f32.add(voff * H3_HIDDEN),
                    (c_ptr as *mut u8).add(a * H3_HIDDEN * 2) as *mut c_void,
                    (n * H3_HIDDEN) as i64,
                    stream,
                );
                voff += n;
            }
        }
        if target_video_rows > 0 {
            dk_cast_f32_to_bf16(
                proj_f32.add(voff * H3_HIDDEN),
                (c_ptr as *mut u8).add(target_video_start * H3_HIDDEN * 2) as *mut c_void,
                (target_video_rows * H3_HIDDEN) as i64,
                stream,
            );
        }

        // 2. Evaluate and upload 5-block AdaLN modulations into `self.ws[off_step_mods]`.
        let step_mods = self.eval_control_step_mods(curve_tbl, grid_n, t_dim, unique_t)?;
        self.ws
            .upload_slice(self.wsl.off_step_mods, &step_mods, stream)?;

        // 3. Store each control block's projection for its base-model injection.
        let specs_ref = &self.specs;
        let aux_ref = &self.aux_specs;
        let wsl_ref = &self.wsl;
        let ws_ref = &self.ws;
        let skips_base = self.skips.ptr_offset(0) as *mut u8;
        let step_mods_ptr = ws_ref.ptr_offset(wsl_ref.off_step_mods) as *const f32;
        let num_mod_segs = 3 * unique_t.len();
        let sigma0 = unique_t.first().copied().unwrap_or(1.0);

        self.streamer.run_all(None, |bi, blk_ptr, be| {
            let aux = &aux_ref[bi];
            let blk_scratch = LinearScratch {
                q_act_i8: ws_ref.ptr_offset(wsl_ref.off_qi8) as *mut i8,
                row_scales: ws_ref.ptr_offset(wsl_ref.off_rsc) as *mut f32,
                c_i32: ws_ref.ptr_offset(wsl_ref.off_ci32) as *mut i32,
                act_buf: ws_ref.ptr_offset(wsl_ref.off_act),
            };
            if let Some(ref bp_spec) = aux.before_proj {
                // `c = before_proj(c) + h_init` (using `off_norm` as temporary destination before copying back to `c_ptr`)
                let tmp_ptr = ws_ref.ptr_offset(wsl_ref.off_norm);
                exec_linear(
                    be,
                    bp_spec,
                    blk_ptr,
                    c_ptr,
                    seq_len,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::AddResidual,
                    h_init_bf16 as *mut c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    tmp_ptr,
                    &blk_scratch,
                )?;
                dinkster_hal::d2d_copy_async(
                    c_ptr,
                    tmp_ptr,
                    single_seq_bytes,
                    be.compute_stream(),
                )?;
            }

            MiniMaxH3Model::exec_one_block_on_state(
                specs_ref,
                wsl_ref,
                ws_ref,
                None,
                bi,
                blk_ptr,
                be,
                c_ptr,
                seg_ids_dev,
                cos_dev,
                sin_dev,
                step_mods_ptr,
                num_mod_segs,
                seq_len,
                sigma0,
                1.0,
                0.0,
                seq_layout,
                attn_cfg,
            )?;

            let skip_dst = skips_base.add(bi * single_seq_bytes) as *mut c_void;
            exec_linear(
                be,
                &aux.after_proj,
                blk_ptr,
                c_ptr,
                seq_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                skip_dst,
                &blk_scratch,
            )?;
            Ok(())
        })?;
        self.ws.leave_idle();
        Ok(())
    }

    unsafe fn on_inject_after_block(
        &mut self,
        backend: &CudaBackend,
        base_block_idx: usize,
        h_bf16: *mut c_void,
        seq_len: usize,
        audio_spans: &[(usize, usize)],
        target_video_start: usize,
        vid_t: usize,
        h_tok: usize,
        w_tok: usize,
    ) -> Result<()> {
        let Some(ctrl_idx) = self
            .injection_layers
            .iter()
            .position(|&li| li == base_block_idx)
        else {
            return Ok(());
        };
        if self.skips.is_unmapped() {
            return Ok(());
        }

        let stream = backend.compute_stream();
        let single_seq_bytes = seq_len * H3_HIDDEN * 2;
        let skip_base = self.skips.ptr_offset(ctrl_idx * single_seq_bytes) as *const u8;
        let h_u8 = h_bf16 as *mut u8;

        // 1. Non-audio prefix rows (`0..target_video_start` excluding `audio_spans`, i.e. text + keyframe/ref rows):
        let prefix_scale = if !self.schedule_table.is_null() {
            (&*self.schedule_table).read_slot_lane_scale_host(ctrl_idx, self.lane_idx)
        } else {
            self.strength
        };
        if prefix_scale.abs() > 1e-12 && target_video_start > 0 {
            let mut cur = 0usize;
            for &(a_start, a_end) in audio_spans {
                let s = cur.min(target_video_start);
                let e = a_start.min(target_video_start);
                if e > s {
                    dk_scaled_add_bf16(
                        h_u8.add(s * H3_HIDDEN * 2) as *mut c_void,
                        skip_base.add(s * H3_HIDDEN * 2) as *const c_void,
                        prefix_scale,
                        ((e - s) * H3_HIDDEN) as i64,
                        stream,
                    );
                }
                cur = cur.max(a_end);
            }
            if cur < target_video_start {
                dk_scaled_add_bf16(
                    h_u8.add(cur * H3_HIDDEN * 2) as *mut c_void,
                    skip_base.add(cur * H3_HIDDEN * 2) as *const c_void,
                    prefix_scale,
                    ((target_video_start - cur) * H3_HIDDEN) as i64,
                    stream,
                );
            }
        }

        // 2. Target video rows (`target_video_start .. target_video_start + vid_t * h_tok * w_tok`):
        //    Full 2D `(LatentFrame x SpatialMask)` modulation via `ControlScheduleDeviceTable`.
        let target_rows = vid_t * h_tok * w_tok;
        if target_rows > 0 && target_video_start + target_rows <= seq_len {
            let dst_vid = h_u8.add(target_video_start * H3_HIDDEN * 2) as *mut c_void;
            let src_vid = skip_base.add(target_video_start * H3_HIDDEN * 2) as *const c_void;
            if !self.schedule_table.is_null() {
                (&*self.schedule_table).accumulate_into_bf16(
                    src_vid,
                    target_rows * H3_HIDDEN,
                    dst_vid,
                    target_rows * H3_HIDDEN,
                    0,
                    ctrl_idx,
                    1,
                    1,
                    vid_t,
                    h_tok,
                    w_tok,
                    H3_HIDDEN,
                    true,
                );
            } else if self.strength.abs() > 1e-12 {
                dk_scaled_add_bf16(
                    dst_vid,
                    src_vid,
                    self.strength,
                    (target_rows * H3_HIDDEN) as i64,
                    stream,
                );
            }
        }
        Ok(())
    }
}

impl ParkableStage for MiniMaxH3FunControlEngine {
    fn stage_name(&self) -> &str {
        "minimax_h3_fun_controlnet"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        self.backend.sync_compute()?;
        let mut freed = self.skips.release()?;
        freed += self.ws.release()?;
        freed += self.stem.park_to_pinned_host()?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = self.stem.resume_from_pinned_host(0)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

// ============================================================================
// 5. `WanUni3CControlEngine` (`WanUni3CControlnet` in `comfy/ldm/wan/uni3c.py`)
// ============================================================================

#[derive(Clone)]
struct Uni3CBlockSpec {
    norm1_linear: LinearSpec, // `[3 * dim, time_embed_dim]`
    norm1_w_off: usize,
    norm1_b_off: usize,
    self_qkv: LinearSpec, // `[3 * dim, dim]`
    norm_q_off: usize,
    norm_k_off: usize,
    self_o: LinearSpec,
    norm2_linear: LinearSpec, // `[3 * dim, time_embed_dim]`
    norm2_w_off: usize,
    norm2_b_off: usize,
    ffn_0: LinearSpec,
    ffn_2: LinearSpec,
    proj_out: LinearSpec, // `[out_proj_dim, dim]`
}

pub struct WanUni3CControlEngine {
    backend: Arc<CudaBackend>,
    stem: BlockStreamer,
    streamer: BlockStreamer,
    in_channels: usize, // typically 36 (`20` x-prefix + `16` render_latent)
    conv_out_dim: usize,
    dim: usize,
    ffn_dim: usize,
    out_proj_dim: usize,
    num_heads: usize,
    head_dim: usize,
    num_layers: usize,
    patch_embedding: LinearSpec, // `[conv_out_dim, in_channels * 1 * 2 * 2]`
    proj_in: Option<LinearSpec>, // `[dim, conv_out_dim]` when `dim != conv_out_dim`
    blocks: Vec<Uni3CBlockSpec>,

    pe_vmm: Option<VmmAllocation>,
    pe_cap_bytes: usize,
    pe_key: (usize, usize, usize),
    residuals_vmm: Option<VmmAllocation>,
    residuals_cap: usize,
    last_b: usize,
    last_f: usize,
    last_h_tok: usize,
    last_w_tok: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl WanUni3CControlEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open Wan Uni3C ControlNet {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = ["model.diffusion_model.", "diffusion_model.", ""]
            .into_iter()
            .find(|p| {
                st.contains(&format!("{p}controlnet_patch_embedding.weight"))
                    && st.contains(&format!("{p}proj_out.0.weight"))
            })
            .with_context(|| {
                format!(
                    "Checkpoint {} is not a Wan Uni3C ControlNet",
                    st.path().display()
                )
            })?;

        let pe_meta = st.meta(&format!("{pfx}controlnet_patch_embedding.weight"))?;
        if pe_meta.shape.len() != 5 {
            bail!(
                "Expected 5D Uni3C controlnet_patch_embedding.weight, got {:?}",
                pe_meta.shape
            );
        }
        let conv_out_dim = pe_meta.shape[0];
        let in_channels = pe_meta.shape[1];
        let in_features = in_channels * pe_meta.shape[2] * pe_meta.shape[3] * pe_meta.shape[4];

        let mut num_layers = 0usize;
        while st.contains(&format!("{pfx}proj_out.{num_layers}.weight")) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("Wan Uni3C ControlNet has 0 layers");
        }

        let mut layout = WindowBlobSink::measure();
        Self::pack_stem(st, pfx, conv_out_dim, in_features, &mut layout)?;
        let ((patch_embedding, proj_in), stem, _) = BlockStreamer::build_checkpoint_block(
            backend,
            st,
            "wan_uni3c.stem",
            layout,
            move |st, writer| Self::pack_stem(st, pfx, conv_out_dim, in_features, writer),
        )?;
        let dim = proj_in
            .as_ref()
            .map(|p| p.out_features)
            .unwrap_or(conv_out_dim);
        let norm_q_dim = st
            .meta(&format!("{pfx}controlnet_blocks.0.self_attn.norm_q.weight"))?
            .shape[0];
        // WanSelfAttention normalizes across all 16 heads when the norm spans dim.
        let num_heads = if norm_q_dim == dim {
            16
        } else {
            dim / norm_q_dim
        };
        let head_dim = dim / num_heads;
        let mut caps = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let bp = format!("{pfx}controlnet_blocks.{i}");
            let mut cap =
                estimate_packed_linear_bytes(st, &format!("{pfx}proj_out.{i}"), DType::BF16)?;
            for name in ["norm1.linear", "norm2.linear", "ffn.0", "ffn.2"] {
                cap += estimate_packed_linear_bytes(st, &format!("{bp}.{name}"), DType::BF16)?;
            }
            for name in Self::attention_names(st, &bp) {
                let (n, _) = st.linear_logical_shape(&name)?;
                // Combined QKV fills missing biases when any sibling has one.
                cap += estimate_packed_linear_bytes(st, &name, DType::BF16)? + n * 6 + 512;
            }
            for name in [
                "norm1.norm.weight",
                "norm1.norm.bias",
                "norm2.norm.weight",
                "norm2.norm.bias",
                "self_attn.norm_q.weight",
                "self_attn.norm_k.weight",
            ] {
                cap += (st.bf16_byte_len(&format!("{bp}.{name}"))? + 255) & !255;
            }
            caps.push(cap);
        }
        let (blocks, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "wan_uni3c.blocks",
            &caps,
            0,
            move |st, i, writer| Self::pack_block(st, pfx, i, writer),
        )?;
        let ffn_dim = blocks.iter().map(|b| b.ffn_0.out_features).max().unwrap();
        let out_proj_dim = blocks[0].proj_out.out_features;
        if blocks
            .iter()
            .any(|b| b.proj_out.out_features != out_proj_dim)
        {
            bail!("Wan Uni3C residuals require a common output width");
        }
        Ok(Self {
            backend: Arc::clone(backend),
            stem,
            streamer,
            in_channels,
            conv_out_dim,
            dim,
            ffn_dim,
            out_proj_dim,
            num_heads,
            head_dim,
            num_layers,
            patch_embedding,
            proj_in,
            blocks,
            pe_vmm: None,
            pe_cap_bytes: 0,
            pe_key: (0, 0, 0),
            residuals_vmm: None,
            residuals_cap: 0,
            last_b: 0,
            last_f: 0,
            last_h_tok: 0,
            last_w_tok: 0,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    fn pack_stem(
        st: &SafetensorsFile,
        pfx: &str,
        conv_out_dim: usize,
        in_features: usize,
        builder: &mut impl BlobSink,
    ) -> Result<(LinearSpec, Option<LinearSpec>)> {
        let pe_w_off = pack_bf16_vec(
            st,
            &format!("{pfx}controlnet_patch_embedding.weight"),
            builder,
        )?;
        let pe_b_off = if st.contains(&format!("{pfx}controlnet_patch_embedding.bias")) {
            Some(pack_bf16_vec(
                st,
                &format!("{pfx}controlnet_patch_embedding.bias"),
                builder,
            )?)
        } else {
            None
        };
        let patch_embedding = LinearSpec {
            out_features: conv_out_dim,
            in_features,
            encoding: LinearEncoding::Dense {
                dtype: DType::BF16,
                w_off: pe_w_off,
                bias_off: pe_b_off,
            },
        };

        let proj_in = if st.contains(&format!("{pfx}proj_in.weight")) {
            Some(pack_linear(
                st,
                &format!("{pfx}proj_in"),
                DType::BF16,
                None,
                builder,
            )?)
        } else {
            None
        };
        Ok((patch_embedding, proj_in))
    }

    fn attention_names(st: &SafetensorsFile, bp: &str) -> [String; 4] {
        let names = if st.contains(&format!("{bp}.self_attn.to_q.weight")) {
            ["to_q", "to_k", "to_v", "to_out.0"]
        } else {
            ["q", "k", "v", "o"]
        };
        names.map(|name| format!("{bp}.self_attn.{name}"))
    }

    fn pack_block(
        st: &SafetensorsFile,
        pfx: &str,
        i: usize,
        builder: &mut impl BlobSink,
    ) -> Result<Uni3CBlockSpec> {
        let bp = format!("{pfx}controlnet_blocks.{i}");
        let norm1_linear = pack_linear(
            st,
            &format!("{bp}.norm1.linear"),
            DType::BF16,
            None,
            builder,
        )?;
        let norm1_w_off = pack_bf16_vec(st, &format!("{bp}.norm1.norm.weight"), builder)?;
        let norm1_b_off = pack_bf16_vec(st, &format!("{bp}.norm1.norm.bias"), builder)?;
        let [q_k, k_k, v_k, o_k] = Self::attention_names(st, &bp);
        let self_qkv = pack_combined_linears(st, &[&q_k, &k_k, &v_k], DType::BF16, builder)?;
        let norm_q_off = pack_bf16_vec(st, &format!("{bp}.self_attn.norm_q.weight"), builder)?;
        let norm_k_off = pack_bf16_vec(st, &format!("{bp}.self_attn.norm_k.weight"), builder)?;
        let self_o = pack_linear(st, &o_k, DType::BF16, None, builder)?;

        let norm2_linear = pack_linear(
            st,
            &format!("{bp}.norm2.linear"),
            DType::BF16,
            None,
            builder,
        )?;
        let norm2_w_off = pack_bf16_vec(st, &format!("{bp}.norm2.norm.weight"), builder)?;
        let norm2_b_off = pack_bf16_vec(st, &format!("{bp}.norm2.norm.bias"), builder)?;
        let ffn_0 = pack_linear(st, &format!("{bp}.ffn.0"), DType::BF16, None, builder)?;
        let ffn_2 = pack_linear(st, &format!("{bp}.ffn.2"), DType::BF16, None, builder)?;
        let proj_out = pack_linear(
            st,
            &format!("{pfx}proj_out.{i}"),
            DType::BF16,
            None,
            builder,
        )?;
        Ok(Uni3CBlockSpec {
            norm1_linear,
            norm1_w_off,
            norm1_b_off,
            self_qkv,
            norm_q_off,
            norm_k_off,
            self_o,
            norm2_linear,
            norm2_w_off,
            norm2_b_off,
            ffn_0,
            ffn_2,
            proj_out,
        })
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    fn ensure_pe_table(&mut self, t_len: usize, h_len: usize, w_len: usize) -> Result<*const f32> {
        let key = (t_len, h_len, w_len);
        if self.pe_key == key && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }
        let s_tok = t_len * h_len * w_len;
        let mut ids = vec![0.0f32; s_tok * 3];
        for t in 0..t_len {
            for h in 0..h_len {
                for w in 0..w_len {
                    let row = (t * h_len + h) * w_len + w;
                    ids[row * 3] = t as f32;
                    ids[row * 3 + 1] = h as f32;
                    ids[row * 3 + 2] = w as f32;
                }
            }
        }
        let d6 = self.head_dim / 6;
        let axes = [self.head_dim - 4 * d6, 2 * d6, 2 * d6];
        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tok, &axes, 10000.0);
        let needed = (pe_f32.len() * 4).max(256);
        if self.pe_cap_bytes < needed || self.pe_vmm.is_none() {
            if self.pe_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.pe_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.pe_cap_bytes = needed;
        }
        self.pe_vmm.as_ref().unwrap().copy_from_host_async(
            0,
            bytemuck::cast_slice(&pe_f32),
            self.backend.compute_stream(),
        )?;
        self.pe_key = key;
        Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32)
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

    fn ensure_residuals(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.residuals_cap < aligned || self.residuals_vmm.is_none() {
            if self.residuals_vmm.is_some() {
                self.backend.sync_compute()?;
            }
            self.residuals_vmm = Some(VmmAllocation::alloc(&self.backend, aligned)?);
            self.residuals_cap = aligned;
        }
        Ok(self.residuals_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    /// Runs `WanUni3CControlnet` on `control_input_dev` (`[B_ctrl, 36, F, H, W]` = `[x[:, :20], render_latent[:, :16]]`)
    /// using `base_wan`'s `time_embedding` (`vec = time_2(SiLU(time_0(sinusoidal(t))))`), populating
    /// `residuals_vmm[0..num_layers]` (`[B_ctrl, F * (H/2) * (W/2), out_proj_dim]` BF16).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        base_wan: &WanEngine,
        control_input_dev: *const c_void,
        control_dtype: DType,
        timesteps_host: &[f32],
        b_ctrl: usize,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        let (wan_stem, wan_time_0, wan_time_2) = base_wan.stem_time_specs()?;
        let wan_stem_ptr = wan_stem[0];
        let h_tok = h_lat / 2;
        let w_tok = w_lat / 2;
        let s_tok = f_lat * h_tok * w_tok;
        let rows = b_ctrl * s_tok;
        let pe_ptr = self.ensure_pe_table(f_lat, h_tok, w_tok)?;
        let single_res_bytes = rows * self.out_proj_dim * 2;
        let r_base = self.ensure_residuals(self.num_layers * single_res_bytes)?;

        let time_dim = wan_time_2.out_features;
        let max_k = self
            .conv_out_dim
            .max(self.dim)
            .max(self.ffn_dim)
            .max(time_dim);
        let align = |v: usize| (v + 255) & !255;

        let mut cur = 0usize;
        let off_patch = cur;
        cur += align(rows * self.patch_embedding.in_features * 2);
        let off_conv_out = cur;
        cur += align(rows * self.conv_out_dim * 2);
        let off_hidden = cur;
        cur += align(rows * self.dim * 2);
        let off_t_sin = cur;
        cur += align(b_ctrl * wan_time_0.in_features * 2);
        let off_temb = cur;
        cur += align(b_ctrl * time_dim * 2);
        let off_silu_temb = cur;
        cur += align(b_ctrl * time_dim * 2);
        let off_mod3 = cur;
        cur += align(b_ctrl * 3 * self.dim * 2);
        let off_norm = cur;
        cur += align(rows * self.dim * 2);
        let off_qkv = cur;
        cur += align(rows * 3 * self.dim * 2);
        let off_q_rot = cur;
        cur += align(rows * self.dim * 2);
        let off_k_rot = cur;
        cur += align(rows * self.dim * 2);
        let off_attn = cur;
        cur += align(rows * self.dim * 2);
        let off_proj = cur;
        cur += align(rows * self.dim * 2);
        let off_ffn = cur;
        cur += align(rows * self.ffn_dim * 2);
        let off_act = cur;
        cur += align(rows * max_k * 2);
        let off_q_i8 = cur;
        cur += align(rows * max_k);
        let off_rsc = cur;
        cur += align(rows * 4);
        let s_base = self.ensure_scratch(cur)?;
        let stream = self.backend.compute_stream();

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_rsc) as *mut f32,
            c_i32: std::ptr::null_mut(),
            act_buf: s_base.add(off_act) as *mut c_void,
        };

        // 1. Patchify `control_input_dev` `(1, 2, 2)` -> `controlnet_patch_embedding` -> optional `proj_in` -> `off_hidden`
        let in_code = match control_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            control_input_dev,
            s_base.add(off_patch) as *mut c_void,
            b_ctrl as i32,
            self.in_channels as i32,
            f_lat as i32,
            h_lat as i32,
            w_lat as i32,
            1,
            2,
            2,
            in_code,
            stream,
        );
        let weights = self.stem.hold_all()?;
        let w_base = weights[0];
        let pe_dst = if self.proj_in.is_some() {
            s_base.add(off_conv_out) as *mut c_void
        } else {
            s_base.add(off_hidden) as *mut c_void
        };
        exec_linear(
            &self.backend,
            &self.patch_embedding,
            w_base,
            s_base.add(off_patch) as *const c_void,
            rows,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            pe_dst,
            &lscratch,
        )?;
        if let Some(ref pi) = self.proj_in {
            exec_linear(
                &self.backend,
                pi,
                w_base,
                pe_dst,
                rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                s_base.add(off_hidden) as *mut c_void,
                &lscratch,
            )?;
        }

        // 2. `temb = wan_time_2(SiLU(wan_time_0(sinusoidal(t))))` -> `silu_temb = SiLU(temb)`
        let mut t_vec = Vec::with_capacity(b_ctrl);
        for bi in 0..b_ctrl {
            t_vec.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
        }
        let t_sin = build_wan_sinusoidal_bf16(&t_vec, wan_time_0.in_features);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin),
            stream,
        )?;
        exec_linear(
            &self.backend,
            wan_time_0,
            wan_stem_ptr,
            s_base.add(off_t_sin) as *const c_void,
            b_ctrl,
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
            s_base.add(off_temb) as *mut c_void,
            (b_ctrl * time_dim) as i64,
            stream,
        );
        exec_linear(
            &self.backend,
            wan_time_2,
            wan_stem_ptr,
            s_base.add(off_temb) as *const c_void,
            b_ctrl,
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
            (b_ctrl * time_dim) as i64,
            stream,
        );

        // 3. Run all `num_layers` `Uni3CAttentionBlock`s!
        let hidden_ptr = s_base.add(off_hidden) as *mut c_void;
        let silu_temb_ptr = s_base.add(off_silu_temb) as *const c_void;
        let mod3_ptr = s_base.add(off_mod3);
        let norm_ptr = s_base.add(off_norm) as *mut c_void;
        let qkv_ptr = s_base.add(off_qkv);
        let q_rot_ptr = s_base.add(off_q_rot) as *mut c_void;
        let k_rot_ptr = s_base.add(off_k_rot) as *mut c_void;
        let attn_ptr = s_base.add(off_attn) as *mut c_void;
        let proj_ptr = s_base.add(off_proj) as *mut c_void;
        let ffn_ptr = s_base.add(off_ffn) as *mut c_void;
        let d = self.dim;
        let rot_pairs = self.head_dim / 2;
        let mod3_b_stride = (3 * d) as i64;

        self.streamer.run_all(None, |bi, w_base, _| {
            let blk = &self.blocks[bi];
            let w_u8 = w_base as *const u8;
            // `norm1`: `shift, scale, gate = linear(silu(temb)).chunk(3)` -> `norm(x) * (1 + scale) + shift`
            exec_linear(
                &self.backend,
                &blk.norm1_linear,
                w_base,
                silu_temb_ptr,
                b_ctrl,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod3_ptr as *mut c_void,
                &lscratch,
            )?;
            let sh = mod3_ptr as *const c_void;
            let sc = mod3_ptr.add(d * 2) as *const c_void;
            let gt = mod3_ptr.add(2 * d * 2) as *const c_void;
            dk_layernorm_adaln_bf16(
                hidden_ptr,
                w_u8.add(blk.norm1_w_off) as *const c_void,
                w_u8.add(blk.norm1_b_off) as *const c_void,
                sh,
                mod3_b_stride,
                0,
                sc,
                mod3_b_stride,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm_ptr,
                b_ctrl as i32,
                s_tok as i32,
                d as i32,
                UNI3C_LN_EPS,
                stream,
            );

            // `WanSelfAttention`: `qkv -> full-dim RMSNorm(norm_q, norm_k, eps=1e-6) + 3D RoPE -> FA2 -> self_o -> gated residual`
            exec_linear(
                &self.backend,
                &blk.self_qkv,
                w_base,
                norm_ptr,
                rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_rms_rope_2x2_strided_bf16(
                qkv_ptr as *const c_void,
                (s_tok * 3 * d) as i64,
                (3 * d) as i64,
                w_u8.add(blk.norm_q_off) as *const c_void,
                pe_ptr,
                1,
                rot_pairs as i32,
                q_rot_ptr,
                (s_tok * d) as i64,
                d as i64,
                b_ctrl as i32,
                s_tok as i32,
                self.num_heads as i32,
                self.head_dim as i32,
                2, // `WanSelfAttention` full-dim `RMSNorm(dim)` (`norm_mode = 2`)
                UNI3C_QK_EPS,
                stream,
            );
            dk_rms_rope_2x2_strided_bf16(
                qkv_ptr.add(d * 2) as *const c_void,
                (s_tok * 3 * d) as i64,
                (3 * d) as i64,
                w_u8.add(blk.norm_k_off) as *const c_void,
                pe_ptr,
                1,
                rot_pairs as i32,
                k_rot_ptr,
                (s_tok * d) as i64,
                d as i64,
                b_ctrl as i32,
                s_tok as i32,
                self.num_heads as i32,
                self.head_dim as i32,
                2,
                UNI3C_QK_EPS,
                stream,
            );
            flash_attn_bf16_checked(
                q_rot_ptr,
                s_tok * d,
                d,
                k_rot_ptr,
                s_tok * d,
                d,
                qkv_ptr.add(2 * d * 2) as *const c_void,
                s_tok * 3 * d,
                3 * d,
                attn_ptr,
                b_ctrl,
                s_tok,
                s_tok,
                self.num_heads,
                self.num_heads,
                self.head_dim,
                false,
                stream,
            )?;
            exec_linear(
                &self.backend,
                &blk.self_o,
                w_base,
                attn_ptr,
                rows,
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
                hidden_ptr,
                proj_ptr,
                (s_tok * d) as i64,
                d as i64,
                gt,
                mod3_b_stride,
                0,
                std::ptr::null(),
                1,
                b_ctrl as i32,
                s_tok as i32,
                d as i32,
                stream,
            );

            // `norm2` + `ffn` (`GELU_tanh`) + gated residual
            exec_linear(
                &self.backend,
                &blk.norm2_linear,
                w_base,
                silu_temb_ptr,
                b_ctrl,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                mod3_ptr as *mut c_void,
                &lscratch,
            )?;
            dk_layernorm_adaln_bf16(
                hidden_ptr,
                w_u8.add(blk.norm2_w_off) as *const c_void,
                w_u8.add(blk.norm2_b_off) as *const c_void,
                sh,
                mod3_b_stride,
                0,
                sc,
                mod3_b_stride,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                norm_ptr,
                b_ctrl as i32,
                s_tok as i32,
                d as i32,
                UNI3C_LN_EPS,
                stream,
            );
            exec_linear(
                &self.backend,
                &blk.ffn_0,
                w_base,
                norm_ptr,
                rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ffn_ptr,
                &lscratch,
            )?;
            exec_linear(
                &self.backend,
                &blk.ffn_2,
                w_base,
                ffn_ptr,
                rows,
                DType::BF16,
                InputAct::GeluTanh,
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
                hidden_ptr,
                proj_ptr,
                (s_tok * d) as i64,
                d as i64,
                gt,
                mod3_b_stride,
                0,
                std::ptr::null(),
                1,
                b_ctrl as i32,
                s_tok as i32,
                d as i32,
                stream,
            );

            // `residual = proj_out[bi](hidden)` -> `residuals_vmm[bi]`
            exec_linear(
                &self.backend,
                &blk.proj_out,
                w_base,
                hidden_ptr,
                rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                r_base.add(bi * single_res_bytes) as *mut c_void,
                &lscratch,
            )?;
            Ok(())
        })?;

        self.last_b = b_ctrl;
        self.last_f = f_lat;
        self.last_h_tok = h_tok;
        self.last_w_tok = w_tok;
        Ok(())
    }

    pub fn modulated_ops(
        &self,
        table_ptr: *const ControlScheduleDeviceTable,
    ) -> Vec<(usize, UnetModulatedResidualOp)> {
        let mut ops = Vec::new();
        let Some(ref vmm) = self.residuals_vmm else {
            return ops;
        };
        if self.last_b == 0 || self.last_f == 0 || table_ptr.is_null() {
            return ops;
        }
        let s_tok = self.last_f * self.last_h_tok * self.last_w_tok;
        let single_res_bytes = self.last_b * s_tok * self.out_proj_dim * 2;
        let r_base = vmm.as_ptr() as *const u8;
        for bi in 0..self.num_layers {
            let addr = unsafe { r_base.add(bi * single_res_bytes) } as usize;
            ops.push((
                bi,
                UnetModulatedResidualOp {
                    src_bf16_addr: addr,
                    src_b: self.last_b,
                    block_idx: bi,
                    table_ptr,
                },
            ));
        }
        ops
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.stem.mapped_vmm_bytes()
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

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "wan_uni3c_controlnet",
            self.stem.block_caps_bytes()[0],
            scratch_estimate_bytes.max(self.scratch_cap + self.residuals_cap),
            self.streamer.block_caps_bytes(),
        )
    }
}

impl ParkableStage for WanUni3CControlEngine {
    fn stage_name(&self) -> &str {
        "wan_uni3c_controlnet"
    }

    fn is_parked(&self) -> bool {
        self.stem.is_parked() || self.streamer.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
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
        freed += self.stem.park_to_pinned_host()?;
        freed += self.streamer.park_to_pinned_host()?;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        Ok(self.stem.resume_from_pinned_host(0)?
            + self.streamer.resume_from_pinned_host(headroom_bytes)?)
    }
}
