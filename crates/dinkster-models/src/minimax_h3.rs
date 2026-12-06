//! MiniMax H3 Joint Audio-Video DiT (`MiniMaxH3Model`) + Compiler Passes (`ScheduleHoister`, `SequenceTiler`).
//!
//! Supports BOTH:
//! - Curve-pruned INT8 ConvRot checkpoints (`minimax_h3_fl2va_pruned_int8_convrot.safetensors`, ~20 GB)
//! - Unpruned INT8 ConvRot checkpoints (`minimax_h3_fl2va_int8_convrot.safetensors`, ~32 GB -> `18.6 GB` active after `ScheduleHoister`!)
//! - Load-time GPU LoRA fusion (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`, 0 per-step overhead across all VRAM budgets!)

use anyhow::{Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, GpuEvent, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    ck_int8_sdpa_scratch_bytes, ck_int8_sdpa_strided, dk_cast_f32_to_bf16,
    dk_qk_rms_rope_split_half_bf16, dk_rms_adaln_segmented_bf16, dk_rms_norm_bf16, dk_silu_f32,
    flash_attn_bf16_checked, has_cutlass_int8, launch_sol_attn, sol_attn_workspace_bytes,
    EpilogueMode, InputAct,
};
use dinkster_nn::{
    exec_linear, pack_linear, pack_linear_to_vmm_at, prewarm_linear, prewarm_linear_exec,
    runtime_ext::{
        percent_to_sigma_shifted, AttentionConfig, DenseAttentionKind, SegmentKind, SequenceLayout,
        SequenceSegment, StepCacheConfig, StepCacheKind, StepCacheRuntime, StepCacheStats,
    },
    BlobBuilder, BlobSink, BlockStreamer, GpuLoraMerger, LinearScratch, LinearSpec, SliceBlobWriter,
};
use dinkster_safetensors::{LoraArchive, SafetensorsFile};
use half::bf16;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const HIDDEN_SIZE: usize = 5376;
const NUM_LAYERS: usize = 50;
const REFINER_LAYERS: usize = 2;
const NUM_HEADS: usize = 56;
const HEAD_DIM: usize = 128;
const ATTN_INNER: usize = NUM_HEADS * HEAD_DIM; // 7168
const QKV_DIM: usize = ATTN_INNER * 3; // 21504
const FFN_HIDDEN: usize = 14336;
const FFN_FC1_OUT: usize = FFN_HIDDEN * 2; // 28672
const VIDEO_CHANNELS: usize = 24;
const VIDEO_PATCH_DIM: usize = 96; // 24 * 1 * 2 * 2
const AUDIO_CHANNELS: usize = 32;
const TEXT_DIM: usize = 5120;
const NORM_EPS: f32 = 1e-5;
const ROT_DIM: usize = 96; // 3 axes * 16 * 2
const ROT_PAIRS: usize = 48;
const MLP_TILE_M: usize = 2048;

const SHIFT_VIDEO: f32 = 12.0;
const SHIFT_AUDIO: f32 = 3.0;
const AUDIO_SCALE: f32 = SHIFT_VIDEO / SHIFT_AUDIO; // 4.0

const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;

#[inline]
pub fn time_shift_sigma(sigma: f32, from_shift: f32, to_shift: f32) -> f32 {
    let s = sigma as f64;
    let fs = from_shift as f64;
    let ts = to_shift as f64;
    let base = s / (fs + s * (1.0 - fs));
    ((ts * base) / (1.0 + (ts - 1.0) * base)) as f32
}

/// Exact `samplers.simple_scheduler(ModelSamplingAV(shift=12.0), steps)`.
pub fn simple_scheduler_sigmas(steps: usize) -> Vec<f32> {
    let timesteps = 1000usize;
    let mut table = Vec::with_capacity(timesteps);
    for i in 1..=timesteps {
        let t = i as f32 / timesteps as f32;
        let s = (SHIFT_VIDEO * t) / (1.0 + (SHIFT_VIDEO - 1.0) * t);
        table.push(s);
    }
    let ss = timesteps as f64 / steps as f64;
    let mut sigs = Vec::with_capacity(steps + 1);
    for x in 0..steps {
        let idx = timesteps - (1 + (x as f64 * ss) as usize);
        sigs.push(table[idx]);
    }
    sigs.push(0.0);
    sigs
}

struct DitBlockSpec {
    norm1_off: usize,
    norm2_off: usize,
    q_norm_off: usize,
    k_norm_off: usize,
    qkv_proj: LinearSpec,
    out_proj: LinearSpec,
    fc1: LinearSpec,
    fc2: LinearSpec,
}

struct PackedGeometry {
    seq_len: usize,
    text_len: usize,
    audio_rows: usize,
    video_rows: usize,
    audio_start: usize,
    video_start: usize,
    seg_ids: Vec<i32>,   // [seq_len]: text -> 0*3 + tag, audio -> 1*3 + 2 = 5, video -> 0*3 + 0 = 0
    cos_tab: Vec<f32>,   // [seq_len * 48]
    sin_tab: Vec<f32>,   // [seq_len * 48]
}

fn build_packed_geometry(
    text_len: usize,
    token_tags: &[i64],
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    inv_freq: &[f32],
) -> PackedGeometry {
    let area = ((lat_h * lat_w) as f64).sqrt();
    let axis_fn = |dim: usize| -> Vec<f64> {
        let ratio = dim as f64 / area;
        let n = dim / 2;
        (0..n)
            .map(|i| ((i as f64) * (ratio / n as f64) + (1.0 - ratio) * 0.5) * 32.0)
            .collect()
    };
    let hh = axis_fn(lat_h);
    let ww = axis_fn(lat_w);
    let frame_rows = hh.len() * ww.len();
    let mut frame = Vec::with_capacity(frame_rows);
    for &h_c in &hh {
        for &w_c in &ww {
            frame.push((h_c, w_c));
        }
    }
    let w_low = ww[0];
    let w_high = *ww.last().unwrap();

    let audio_rows = aud_t * 2;
    let video_rows = vid_t * frame_rows;
    let seq_len = text_len + audio_rows + video_rows;

    let mut pos = Vec::with_capacity(seq_len);
    for i in 0..text_len {
        pos.push([i as f64, 0.0, 0.0]);
    }

    let cursor = text_len as f64;
    // Channel-major stereo audio rows
    for ch in 0..2 {
        let w_val = if ch == 0 { w_low } else { w_high };
        for t in 0..aud_t {
            pos.push([cursor + t as f64, 0.0, w_val]);
        }
    }

    // Video rows: exclusive cumsum of spans
    let mut t_cur = cursor;
    for vt in 0..vid_t {
        for &(fh, fw) in &frame {
            pos.push([t_cur, fh, fw]);
        }
        t_cur += FRAME_RESCALE * FRAME_PER_TOKEN[vt % 5];
    }

    // Constant segment IDs across all denoising steps:
    // t_slot 0 = t_v (rows 0, 1, 2), t_slot 1 = t_a (rows 3, 4, 5)
    let mut seg_ids = Vec::with_capacity(seq_len);
    for i in 0..text_len {
        let tag = token_tags.get(i).copied().unwrap_or(1) as i32;
        seg_ids.push(tag); // 0 * 3 + tag
    }
    for _ in 0..audio_rows {
        seg_ids.push(3 + 2); // 1 * 3 + 2 = 5
    }
    for _ in 0..video_rows {
        seg_ids.push(0); // 0 * 3 + 0 = 0
    }

    let mut cos_tab = vec![0.0f32; seq_len * ROT_PAIRS];
    let mut sin_tab = vec![0.0f32; seq_len * ROT_PAIRS];
    for s in 0..seq_len {
        let p_f32 = [pos[s][0] as f32, pos[s][1] as f32, pos[s][2] as f32];
        for ax in 0..3 {
            for f in 0..16 {
                let ang = p_f32[ax] * inv_freq[f];
                // Match `rope_rotation_table(..., h.dtype=bf16)` rounding
                let c = bf16::from_f32(ang.cos()).to_f32();
                let sn = bf16::from_f32(ang.sin()).to_f32();
                let idx = ax * 16 + f;
                cos_tab[s * ROT_PAIRS + idx] = c;
                sin_tab[s * ROT_PAIRS + idx] = sn;
            }
        }
    }

    PackedGeometry {
        seq_len,
        text_len,
        audio_rows,
        video_rows,
        audio_start: text_len,
        video_start: text_len + audio_rows,
        seg_ids,
        cos_tab,
        sin_tab,
    }
}

fn patchify_video(v: &[f32], vid_t: usize, lat_h: usize, lat_w: usize) -> Vec<f32> {
    let hp = lat_h / 2;
    let wp = lat_w / 2;
    let rows = vid_t * hp * wp;
    let mut out = vec![0.0f32; rows * VIDEO_PATCH_DIM];
    for t in 0..vid_t {
        for h in 0..hp {
            for w in 0..wp {
                let r = (t * hp + h) * wp + w;
                let dst = &mut out[r * VIDEO_PATCH_DIM..(r + 1) * VIDEO_PATCH_DIM];
                for c in 0..VIDEO_CHANNELS {
                    for p in 0..2 {
                        for q in 0..2 {
                            let col = (c * 2 + p) * 2 + q;
                            let src_idx = ((c * vid_t + t) * lat_h + (2 * h + p)) * lat_w + (2 * w + q);
                            dst[col] = v[src_idx];
                        }
                    }
                }
            }
        }
    }
    out
}

fn unpatchify_video(rows: &[f32], vid_t: usize, lat_h: usize, lat_w: usize) -> Vec<f32> {
    let hp = lat_h / 2;
    let wp = lat_w / 2;
    let mut out = vec![0.0f32; VIDEO_CHANNELS * vid_t * lat_h * lat_w];
    for t in 0..vid_t {
        for h in 0..hp {
            for w in 0..wp {
                let r = (t * hp + h) * wp + w;
                let src = &rows[r * VIDEO_PATCH_DIM..(r + 1) * VIDEO_PATCH_DIM];
                for c in 0..VIDEO_CHANNELS {
                    for p in 0..2 {
                        for q in 0..2 {
                            let col = (c * 2 + p) * 2 + q;
                            let dst_idx = ((c * vid_t + t) * lat_h + (2 * h + p)) * lat_w + (2 * w + q);
                            out[dst_idx] = src[col];
                        }
                    }
                }
            }
        }
    }
    out
}

fn pack_audio(a: &[f32], aud_t: usize) -> Vec<f32> {
    // [1, 32, 2, T] -> [2*T, 32] channel-major
    let mut out = vec![0.0f32; 2 * aud_t * AUDIO_CHANNELS];
    for ch in 0..2 {
        for t in 0..aud_t {
            let r = ch * aud_t + t;
            for c in 0..AUDIO_CHANNELS {
                out[r * AUDIO_CHANNELS + c] = a[(c * 2 + ch) * aud_t + t];
            }
        }
    }
    out
}

fn unpack_audio(rows: &[f32], aud_t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; AUDIO_CHANNELS * 2 * aud_t];
    for ch in 0..2 {
        for t in 0..aud_t {
            let r = ch * aud_t + t;
            for c in 0..AUDIO_CHANNELS {
                out[(c * 2 + ch) * aud_t + t] = rows[r * AUDIO_CHANNELS + c];
            }
        }
    }
    out
}

/// Runs `condition_proj` + 2-layer `TokenRefiner` once on GPU and immediately drops all refiner VRAM!
fn run_hoisted_token_refiner(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
    lora: Option<(&LoraArchive, &GpuLoraMerger)>,
    qwen_hidden: &[f32],
    text_len: usize,
) -> Result<Vec<u8>> {
    let ref_is_int8 = matches!(
        st.module_quant_spec("token_refiner.blocks.0.mlp.fc1")?,
        dinkster_safetensors::QuantSpec::Int8Tensorwise { .. }
    );
    let ref_cap = if ref_is_int8 { 860 << 20 } else { 1640 << 20 };
    let blob_gpu = VmmAllocation::alloc(backend, ref_cap)?;
    let stream = backend.compute_stream();

    let (cond_proj, ref_blocks, final_norm_off) = if let Some((la, mg)) = lora {
        let mut pos = 0usize;
        let cond_proj = pack_linear_to_vmm_at(st, "condition_proj", DType::BF16, (la, mg), &blob_gpu, 0, &mut pos)?;
        let mut ref_blocks = Vec::with_capacity(REFINER_LAYERS);
        for i in 0..REFINER_LAYERS {
            let pfx = format!("token_refiner.blocks.{i}");
            let mut nb = BlobBuilder::with_capacity(64 << 10);
            let n1_rel = nb.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
            let n2_rel = nb.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
            let qn_rel = nb.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.q_norm.weight"))?);
            let kn_rel = nb.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.k_norm.weight"))?);
            let nvec = nb.finish_vec();
            let nbase = (pos + 255) & !255;
            pos = nbase + nvec.len();
            mg.upload_small_to_vmm(&blob_gpu, nbase, &nvec)?;

            let qkv = pack_linear_to_vmm_at(st, &format!("{pfx}.attn.qkv_proj"), DType::BF16, (la, mg), &blob_gpu, 0, &mut pos)?;
            let out_p = pack_linear_to_vmm_at(st, &format!("{pfx}.attn.out_proj"), DType::BF16, (la, mg), &blob_gpu, 0, &mut pos)?;
            let fc1 = pack_linear_to_vmm_at(st, &format!("{pfx}.mlp.fc1"), DType::BF16, (la, mg), &blob_gpu, 0, &mut pos)?;
            let fc2 = pack_linear_to_vmm_at(st, &format!("{pfx}.mlp.fc2"), DType::BF16, (la, mg), &blob_gpu, 0, &mut pos)?;
            ref_blocks.push((nbase + n1_rel, nbase + n2_rel, nbase + qn_rel, nbase + kn_rel, qkv, out_p, fc1, fc2));
        }
        let fn_bytes = st.read_bf16_bytes("token_refiner.final_norm.weight")?;
        let final_norm_off = (pos + 255) & !255;
        mg.upload_small_to_vmm(&blob_gpu, final_norm_off, &fn_bytes)?;
        (cond_proj, ref_blocks, final_norm_off)
    } else {
        let mut pinned = dinkster_hal::PinnedHostBuffer::alloc(ref_cap)?;
        let mut sw = dinkster_nn::SliceBlobWriter::new(pinned.as_mut_slice());
        let cond_proj = pack_linear(st, "condition_proj", DType::BF16, None, &mut sw)?;
        let mut ref_blocks = Vec::with_capacity(REFINER_LAYERS);
        for i in 0..REFINER_LAYERS {
            let pfx = format!("token_refiner.blocks.{i}");
            let n1 = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
            let n2 = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
            let qn = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.q_norm.weight"))?);
            let kn = sw.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.k_norm.weight"))?);
            let qkv = pack_linear(st, &format!("{pfx}.attn.qkv_proj"), DType::BF16, None, &mut sw)?;
            let out_p = pack_linear(st, &format!("{pfx}.attn.out_proj"), DType::BF16, None, &mut sw)?;
            let fc1 = pack_linear(st, &format!("{pfx}.mlp.fc1"), DType::BF16, None, &mut sw)?;
            let fc2 = pack_linear(st, &format!("{pfx}.mlp.fc2"), DType::BF16, None, &mut sw)?;
            ref_blocks.push((n1, n2, qn, kn, qkv, out_p, fc1, fc2));
        }
        let final_norm_off = sw.push_aligned(&st.read_bf16_bytes("token_refiner.final_norm.weight")?);
        let len = sw.len();
        blob_gpu.copy_from_host_async(0, &pinned.as_slice()[..len], stream)?;
        backend.sync_compute()?;
        (cond_proj, ref_blocks, final_norm_off)
    };

    let align = |x: usize| (x + 255) & !255;
    let off_in_f32 = 0usize;
    let off_in_bf16 = align(off_in_f32 + text_len * TEXT_DIM * 4);
    let off_h = align(off_in_bf16 + text_len * TEXT_DIM * 2);
    let off_qkv = align(off_h + text_len * HIDDEN_SIZE * 2);
    let off_attn = align(off_qkv + text_len * FFN_FC1_OUT * 2);
    let off_qi8 = align(off_attn + text_len * ATTN_INNER * 2);
    let off_rsc = align(off_qi8 + text_len * FFN_HIDDEN);
    let off_ci32 = align(off_rsc + text_len * 4);
    let off_act = align(off_ci32 + text_len * FFN_FC1_OUT * 4);
    let total_ws = align(off_act + text_len * (FFN_HIDDEN + HIDDEN_SIZE) * 2 + 4096);

    let ws = VmmAllocation::alloc(backend, total_ws)?;
    ws.upload_slice(off_in_f32, qwen_hidden, stream)?;

    let scratch = LinearScratch {
        q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
        row_scales: ws.ptr_offset(off_rsc) as *mut f32,
        c_i32: ws.ptr_offset(off_ci32) as *mut i32,
        act_buf: ws.ptr_offset(off_act),
    };

    unsafe {
        dk_cast_f32_to_bf16(
            ws.ptr_offset(off_in_f32) as *const f32,
            ws.ptr_offset(off_in_bf16),
            (text_len * TEXT_DIM) as i64,
            stream,
        );
        exec_linear(
            backend,
            &cond_proj,
            blob_gpu.as_ptr(),
            ws.ptr_offset(off_in_bf16),
            text_len,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            ws.ptr_offset(off_h),
            &scratch,
        )?;

        let base_u8 = blob_gpu.as_ptr() as *const u8;
        for (n1, n2, qn, kn, qkv, out_p, fc1, fc2) in &ref_blocks {
            // norm1 + qkv
            exec_linear(
                backend,
                qkv,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_h),
                text_len,
                DType::BF16,
                InputAct::RmsNorm,
                base_u8.add(*n1) as *const c_void,
                NORM_EPS,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_qkv),
                &scratch,
            )?;

            let q_ptr = ws.ptr_offset(off_qkv);
            let k_ptr = (q_ptr as *mut u8).add(ATTN_INNER * 2) as *mut c_void;
            let v_ptr = (q_ptr as *const u8).add(2 * ATTN_INNER * 2) as *const c_void;

            // QK RMSNorm without RoPE (`cos_table = null`)
            dk_qk_rms_rope_split_half_bf16(
                q_ptr,
                QKV_DIM as i64,
                k_ptr,
                QKV_DIM as i64,
                base_u8.add(*qn) as *const c_void,
                base_u8.add(*kn) as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                text_len as i64,
                NUM_HEADS as i32,
                NUM_HEADS as i32,
                HEAD_DIM as i32,
                0,
                NORM_EPS,
                0,
                stream,
            );

            flash_attn_bf16_checked(
                q_ptr,
                text_len * QKV_DIM,
                QKV_DIM,
                k_ptr,
                text_len * QKV_DIM,
                QKV_DIM,
                v_ptr,
                text_len * QKV_DIM,
                QKV_DIM,
                ws.ptr_offset(off_attn),
                1,
                text_len,
                text_len,
                NUM_HEADS,
                NUM_HEADS,
                HEAD_DIM,
                false,
                stream,
            )?;

            exec_linear(
                backend,
                out_p,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_attn),
                text_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::AddResidual,
                ws.ptr_offset(off_h),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_h),
                &scratch,
            )?;

            // norm2 + fc1 -> reuse off_qkv (28672 * 2)
            exec_linear(
                backend,
                fc1,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_h),
                text_len,
                DType::BF16,
                InputAct::RmsNorm,
                base_u8.add(*n2) as *const c_void,
                NORM_EPS,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_qkv),
                &scratch,
            )?;

            exec_linear(
                backend,
                fc2,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_qkv),
                text_len,
                DType::BF16,
                InputAct::SwiGlu,
                std::ptr::null(),
                0.0,
                EpilogueMode::AddResidual,
                ws.ptr_offset(off_h),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_h),
                &scratch,
            )?;
        }

        dk_rms_norm_bf16(
            ws.ptr_offset(off_h),
            base_u8.add(final_norm_off) as *const c_void,
            ws.ptr_offset(off_h),
            text_len as i64,
            HIDDEN_SIZE as i64,
            NORM_EPS,
            0,
            stream,
        );
    }

    let out_bf16 = ws.download_vec::<u8>(off_h, text_len * HIDDEN_SIZE * 2)?;
    drop(ws);
    drop(blob_gpu);
    backend.sync_all()?;
    Ok(out_bf16)
}

struct HoistedSchedule {
    /// Per-step `[NUM_LAYERS * 6 * 6 * HIDDEN_SIZE]` `F32` modulation tables:
    /// For block `i`, `param_idx` in `0..6` (`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp`),
    /// `seg` in `0..6` (`0..2` = `t_v * 3 + tag`, `3..5` = `t_a * 3 + tag`).
    per_step_block_mods: Vec<Vec<f32>>,
    /// Per-step `[2 (t_v, t_a), 2 (shift, scale), HIDDEN_SIZE]` `F32` final_layer modulation tables.
    per_step_final_mods: Vec<Vec<f32>>,
}

/// Compiler Pass #1 (`ScheduleHoister`):
/// Evaluates `time_embedder` / `adaln_t_table` + all 50 `blocks.*.adaln_proj` + `final_layer.adaln_proj`
/// across ALL denoising steps BEFORE building `BlockStreamer`, dropping up to `13.0 GiB` of dead per-step weights!
fn hoist_adaln_schedule(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
    sigmas: &[f32],
) -> Result<HoistedSchedule> {
    let steps = sigmas.len().saturating_sub(1);
    let m_rows = steps * 2; // row 2*s = t_v(step s), row 2*s + 1 = t_a(step s)
    let mut t_vals = Vec::with_capacity(m_rows);
    for s in 0..steps {
        let sv = sigmas[s].max(1e-6);
        let sa = time_shift_sigma(sv, SHIFT_VIDEO, SHIFT_AUDIO);
        t_vals.push(1.0 - sv);
        t_vals.push(1.0 - sa);
    }

    let use_curves = st.contains("adaln_t_table");
    let block_mod_stride = 6 * 6 * HIDDEN_SIZE; // 193,536 floats = 774 KB per block
    let mut per_step_block_mods = vec![vec![0.0f32; NUM_LAYERS * block_mod_stride]; steps];
    let mut per_step_final_mods = vec![vec![0.0f32; 4 * HIDDEN_SIZE]; steps];

    if use_curves {
        // Curve-pruned: `adaln_t_table` [1025, 8] -> [m_rows, 8] -> [96768, 8] on CPU in ~3 ms!
        let table = st.read_f32_vec("adaln_t_table")?;
        let grid_n = st.meta("adaln_t_table")?.shape[0];
        let t_dim = st.meta("adaln_t_table")?.shape[1]; // 8
        let mut t_emb = vec![0.0f32; m_rows * t_dim];
        for (r, &tv) in t_vals.iter().enumerate() {
            let pos = tv.clamp(0.0, 1.0) * (grid_n - 1) as f32;
            let i0 = (pos.floor() as usize).min(grid_n - 2);
            let frac = pos - i0 as f32;
            for d in 0..t_dim {
                let v0 = table[i0 * t_dim + d];
                let v1 = table[(i0 + 1) * t_dim + d];
                t_emb[r * t_dim + d] = v0 + frac * (v1 - v0);
            }
        }

        // Evaluate all 50 blocks in parallel on CPU (`[m_rows, 8] @ [8, 96768]`)
        let block_raws: Vec<Vec<f32>> = (0..NUM_LAYERS)
            .into_par_iter()
            .map(|bi| -> Result<Vec<f32>> {
                let w = st.read_f32_vec(&format!("blocks.{bi}.adaln_proj.linear.weight"))?; // [96768, 8]
                let b = st.read_f32_vec(&format!("blocks.{bi}.adaln_proj.linear.bias"))?; // [96768]
                let out_dim = b.len(); // 96768
                let mut out = vec![0.0f32; m_rows * out_dim];
                for r in 0..m_rows {
                    let te = &t_emb[r * t_dim..(r + 1) * t_dim];
                    let dst = &mut out[r * out_dim..(r + 1) * out_dim];
                    for o in 0..out_dim {
                        let mut acc = b[o];
                        let w_row = &w[o * t_dim..(o + 1) * t_dim];
                        for d in 0..t_dim {
                            acc += te[d] * w_row[d];
                        }
                        dst[o] = acc;
                    }
                }
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;

        for bi in 0..NUM_LAYERS {
            let raw = &block_raws[bi];
            for s in 0..steps {
                let dst_blk = &mut per_step_block_mods[s][bi * block_mod_stride..(bi + 1) * block_mod_stride];
                for t_slot in 0..2 {
                    let src_row = &raw[(2 * s + t_slot) * (18 * HIDDEN_SIZE)..(2 * s + t_slot + 1) * (18 * HIDDEN_SIZE)];
                    for mod_tag in 0..3 {
                        let seg = t_slot * 3 + mod_tag;
                        for param_idx in 0..6 {
                            let src_off = (mod_tag * 6 + param_idx) * HIDDEN_SIZE;
                            let dst_off = (param_idx * 6 + seg) * HIDDEN_SIZE;
                            dst_blk[dst_off..dst_off + HIDDEN_SIZE]
                                .copy_from_slice(&src_row[src_off..src_off + HIDDEN_SIZE]);
                        }
                    }
                }
            }
        }

        // Final layer adaln_proj: [10752, 8]
        let fw = st.read_f32_vec("final_layer.adaln_proj.linear.weight")?;
        let fb = st.read_f32_vec("final_layer.adaln_proj.linear.bias")?;
        let fout_dim = fb.len(); // 10752 = 2 * 5376
        for s in 0..steps {
            for t_slot in 0..2 {
                let te = &t_emb[(2 * s + t_slot) * t_dim..(2 * s + t_slot + 1) * t_dim];
                let dst = &mut per_step_final_mods[s][t_slot * fout_dim..(t_slot + 1) * fout_dim];
                for o in 0..fout_dim {
                    let mut acc = fb[o];
                    let w_row = &fw[o * t_dim..(o + 1) * t_dim];
                    for d in 0..t_dim {
                        acc += te[d] * w_row[d];
                    }
                    dst[o] = acc;
                }
            }
        }
    } else {
        // Unpruned 32 GB checkpoint:
        // 1. Evaluate `time_embedder` in exact FP32 (`freq_dim=256`, `cos` before `sin`, `proj_in -> silu -> proj_out -> silu`)
        let freq_dim = 256usize;
        let half = freq_dim / 2;
        let w_in = st.read_f32_vec("time_embedder.proj_in.weight")?; // [5376, 256]
        let b_in = st.read_f32_vec("time_embedder.proj_in.bias")?;
        let w_out = st.read_f32_vec("time_embedder.proj_out.weight")?; // [2688, 5376]
        let b_out = st.read_f32_vec("time_embedder.proj_out.bias")?;
        let t_dim = b_out.len(); // 2688

        let mut freqs = vec![0.0f32; half];
        for i in 0..half {
            freqs[i] = (-10000.0f32.ln() * (i as f32) / (half as f32)).exp();
        }

        let mut t_emb_silu_bf16 = vec![bf16::ZERO; m_rows * t_dim];
        for (r, &tv) in t_vals.iter().enumerate() {
            let mut emb = vec![0.0f32; freq_dim];
            for i in 0..half {
                let ang = tv * freqs[i];
                emb[i] = ang.cos();
                emb[half + i] = ang.sin();
            }
            let mut hid = vec![0.0f32; b_in.len()];
            for o in 0..b_in.len() {
                let mut acc = b_in[o];
                let wr = &w_in[o * freq_dim..(o + 1) * freq_dim];
                for d in 0..freq_dim {
                    acc += emb[d] * wr[d];
                }
                hid[o] = acc / (1.0 + (-acc).exp()); // silu
            }
            for o in 0..t_dim {
                let mut acc = b_out[o];
                let wr = &w_out[o * hid.len()..(o + 1) * hid.len()];
                for d in 0..hid.len() {
                    acc += hid[d] * wr[d];
                }
                // Matches `t_emb = self.time_embedder(t_vals).to(bf16)` then `silu(t_emb)` inside `AdalnProj`!
                let te_bf = bf16::from_f32(acc).to_f32();
                let silu_te = bf16::from_f32(te_bf / (1.0 + (-te_bf).exp()));
                t_emb_silu_bf16[r * t_dim + o] = silu_te;
            }
        }

        // 2. Stream each `blocks.{i}.adaln_proj.linear` (`[96768, 2688]` INT8 ConvRot ~260 MB) through ONE
        //    reusable temporary VMM buffer (`300 MiB`), evaluate `[m_rows, 2688] @ W^T`, and drop the 13 GB!
        let out_dim = 18 * HIDDEN_SIZE; // 96768
        let align = |x: usize| (x + 255) & !255;
        let off_te = 0usize;
        let off_out_bf16 = align(off_te + m_rows * t_dim * 2);
        let off_out_f32 = align(off_out_bf16 + m_rows * out_dim * 2);
        let off_qi8 = align(off_out_f32 + m_rows * out_dim * 4);
        let off_rsc = align(off_qi8 + m_rows * t_dim);
        let off_ci32 = align(off_rsc + m_rows * 4);
        let off_act = align(off_ci32 + m_rows * out_dim * 4);
        let ws_bytes = align(off_act + m_rows * t_dim * 2);

        let adaln_is_int8 = matches!(
            st.module_quant_spec("blocks.0.adaln_proj.linear")?,
            dinkster_safetensors::QuantSpec::Int8Tensorwise { .. }
        );
        let adaln_slot_bytes = if adaln_is_int8 { 280 << 20 } else { 544 << 20 };

        let ws = VmmAllocation::alloc(backend, ws_bytes)?;
        let weight_slots = [
            VmmAllocation::alloc(backend, adaln_slot_bytes)?,
            VmmAllocation::alloc(backend, adaln_slot_bytes)?,
        ];
        let mut pinned_slots = [
            PinnedHostBuffer::alloc(adaln_slot_bytes)?,
            PinnedHostBuffer::alloc(adaln_slot_bytes)?,
        ];
        let h2d_done = [GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?];
        let stream = backend.compute_stream();
        let dma = backend.dma_stream();
        ws.copy_from_host_async(off_te, bytemuck::cast_slice(&t_emb_silu_bf16), stream)?;

        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(off_act),
        };

        // Double-buffered pinned DMA + compute overlap across all 50 `adaln_proj` matrices!
        let mut specs_50 = Vec::with_capacity(NUM_LAYERS);
        {
            let mut sw0 = SliceBlobWriter::new(pinned_slots[0].as_mut_slice());
            let sp0 = pack_linear(st, "blocks.0.adaln_proj.linear", DType::BF16, None, &mut sw0)?;
            let len0 = sw0.len();
            weight_slots[0].copy_from_host_async(0, &pinned_slots[0].as_slice()[0..len0], dma)?;
            h2d_done[0].record(dma)?;
            specs_50.push(sp0);
        }

        for bi in 0..NUM_LAYERS {
            let cur_p = bi % 2;
            let nxt_p = (bi + 1) % 2;

            if bi + 1 < NUM_LAYERS {
                if bi + 1 >= 2 {
                    h2d_done[nxt_p].synchronize()?;
                    compute_done[nxt_p].wait_on(dma)?;
                }
                let mut sw = SliceBlobWriter::new(pinned_slots[nxt_p].as_mut_slice());
                let sp_nxt = pack_linear(st, &format!("blocks.{}.adaln_proj.linear", bi + 1), DType::BF16, None, &mut sw)?;
                let len_nxt = sw.len();
                weight_slots[nxt_p].copy_from_host_async(0, &pinned_slots[nxt_p].as_slice()[0..len_nxt], dma)?;
                h2d_done[nxt_p].record(dma)?;
                specs_50.push(sp_nxt);
            }

            h2d_done[cur_p].wait_on(stream)?;
            let spec = &specs_50[bi];
            unsafe {
                exec_linear(
                    backend,
                    spec,
                    weight_slots[cur_p].as_ptr(),
                    ws.ptr_offset(off_te),
                    m_rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_out_bf16),
                    &scratch,
                )?;
                dinkster_kernels::dk_cast_bf16_to_f32(
                    ws.ptr_offset(off_out_bf16),
                    ws.ptr_offset(off_out_f32) as *mut f32,
                    (m_rows * out_dim) as i64,
                    stream,
                );
            }
            compute_done[cur_p].record(stream)?;
            let raw = ws.download_vec::<f32>(off_out_f32, m_rows * out_dim)?;
            for s in 0..steps {
                let dst_blk = &mut per_step_block_mods[s][bi * block_mod_stride..(bi + 1) * block_mod_stride];
                for t_slot in 0..2 {
                    let src_row = &raw[(2 * s + t_slot) * out_dim..(2 * s + t_slot + 1) * out_dim];
                    for mod_tag in 0..3 {
                        let seg = t_slot * 3 + mod_tag;
                        for param_idx in 0..6 {
                            let src_off = (mod_tag * 6 + param_idx) * HIDDEN_SIZE;
                            let dst_off = (param_idx * 6 + seg) * HIDDEN_SIZE;
                            dst_blk[dst_off..dst_off + HIDDEN_SIZE]
                                .copy_from_slice(&src_row[src_off..src_off + HIDDEN_SIZE]);
                        }
                    }
                }
            }
        }

        // Final layer adaln_proj (`[10752, 2688]`)
        let mut swf = SliceBlobWriter::new(pinned_slots[0].as_mut_slice());
        let fspec = pack_linear(st, "final_layer.adaln_proj.linear", DType::BF16, None, &mut swf)?;
        let flen = swf.len();
        weight_slots[0].copy_from_host_async(0, &pinned_slots[0].as_slice()[0..flen], stream)?;
        let fout_dim = 2 * HIDDEN_SIZE;
        unsafe {
            exec_linear(
                backend,
                &fspec,
                weight_slots[0].as_ptr(),
                ws.ptr_offset(off_te),
                m_rows,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_out_bf16),
                &scratch,
            )?;
            dinkster_kernels::dk_cast_bf16_to_f32(
                ws.ptr_offset(off_out_bf16),
                ws.ptr_offset(off_out_f32) as *mut f32,
                (m_rows * fout_dim) as i64,
                stream,
            );
        }
        let fraw = ws.download_vec::<f32>(off_out_f32, m_rows * fout_dim)?;
        for s in 0..steps {
            per_step_final_mods[s].copy_from_slice(&fraw[(2 * s) * fout_dim..(2 * s + 2) * fout_dim]);
        }

        drop(weight_slots);
        drop(pinned_slots);
        drop(ws);
        backend.sync_all()?;
    }

    Ok(HoistedSchedule {
        per_step_block_mods,
        per_step_final_mods,
    })
}

#[derive(Debug, Clone, Default)]
pub struct H3SampleOptions {
    pub attn: AttentionConfig,
    pub step_cache: Option<StepCacheConfig>,
}

pub struct DitSampleResult {
    pub sigmas: Vec<f32>,
    pub step0_denoised_video: Vec<f32>,
    pub step0_denoised_audio: Vec<f32>,
    pub final_video_latent: Vec<f32>,
    pub final_audio_latent: Vec<f32>,
    pub load_s: f64,
    pub sample_wall_s: f64,
    pub step_times_s: Vec<f64>,
    pub num_resident_blocks: usize,
    pub cache_stats: Option<StepCacheStats>,
}

#[allow(clippy::too_many_arguments)]
pub fn sample_minimax_h3(
    backend: &Arc<CudaBackend>,
    dit_ckpt: impl AsRef<Path>,
    lora_ckpt: Option<&Path>,
    lora_strength: f32,
    qwen_hidden: &[f32],
    token_tags: &[i64],
    noise_video: &[f32],
    noise_audio: &[f32],
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    steps: usize,
) -> Result<DitSampleResult> {
    sample_minimax_h3_with_options(
        backend,
        dit_ckpt,
        lora_ckpt,
        lora_strength,
        qwen_hidden,
        token_tags,
        noise_video,
        noise_audio,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        steps,
        &H3SampleOptions::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn sample_minimax_h3_with_options(
    backend: &Arc<CudaBackend>,
    dit_ckpt: impl AsRef<Path>,
    lora_ckpt: Option<&Path>,
    lora_strength: f32,
    qwen_hidden: &[f32],
    token_tags: &[i64],
    noise_video: &[f32], // [1, 24, vid_t, lat_h, lat_w]
    noise_audio: &[f32], // [1, 32, 2, aud_t]
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    steps: usize,
    options: &H3SampleOptions,
) -> Result<DitSampleResult> {
    let t_load0 = Instant::now();
    let st = SafetensorsFile::open(dit_ckpt.as_ref())?;
    let lora_archive = if let Some(lp) = lora_ckpt {
        Some(LoraArchive::open(lp, lora_strength)?)
    } else {
        None
    };

    let sigmas = simple_scheduler_sigmas(steps);
    let text_len = token_tags.len();

    // Allocate reusable GPU LoRA merger once (dropped right after block packing before `BlockStreamer`!).
    let shared_merger = if lora_archive.is_some() {
        Some(GpuLoraMerger::new(backend, 1024 << 20)?)
    } else {
        None
    };

    // 1. Run hoisted `condition_proj + token_refiner` (with optional LoRA merge) and free refiner VRAM immediately!
    let refined_text_bf16 = {
        let lora_ref = match (&lora_archive, &shared_merger) {
            (Some(la), Some(mg)) => Some((la, mg)),
            _ => None,
        };
        run_hoisted_token_refiner(backend, &st, lora_ref, qwen_hidden, text_len)?
    };

    // 2. Run `ScheduleHoister`: precompute all 50 blocks' `adaln_proj` across `sigmas` and drop up to 13.0 GiB!
    let hoisted = hoist_adaln_schedule(backend, &st, &sigmas)?;

    // 3. Pack tiny stem & head + allocate persistent DiT workspace FIRST so `BlockStreamer` knows exact remaining VRAM!
    let mut head_builder = BlobBuilder::with_capacity(8 << 20);
    let v_patch_spec = pack_linear(&st, "video_patch_proj", DType::F32, None, &mut head_builder)?;
    let a_patch_spec = pack_linear(&st, "audio_patch_proj", DType::F32, None, &mut head_builder)?;
    let final_norm_off = head_builder.push_aligned(&st.read_bf16_bytes("final_layer.norm.weight")?);
    let v_out_spec = pack_linear(&st, "final_layer.video_out", DType::F32, None, &mut head_builder)?;
    let a_out_spec = pack_linear(&st, "final_layer.audio_out", DType::F32, None, &mut head_builder)?;
    let head_blob = head_builder.finish_vec();
    let head_gpu = VmmAllocation::alloc(backend, head_blob.len())?;
    head_gpu.copy_from_host_async(0, &head_blob, backend.compute_stream())?;

    let inv_freq = st.read_f32_vec("rope.inv_freq")?;
    let geo = build_packed_geometry(text_len, token_tags, vid_t, lat_h, lat_w, aud_t, &inv_freq);
    let s_len = geo.seq_len;
    let block_mod_stride = 6 * 6 * HIDDEN_SIZE;

    let align = |x: usize| (x + 255) & !255;
    let budget_gib = backend.vram_budget_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let mlp_tile_m = if budget_gib >= 11.0 { s_len } else { 3072.max(MLP_TILE_M) };
    let max_k = FFN_HIDDEN; // 14336
    let block_is_int8 = matches!(
        st.module_quant_spec("blocks.0.mlp.fc1")?,
        dinkster_safetensors::QuantSpec::Int8Tensorwise { .. }
    );
    let ck_attn_bytes = if options.attn.dense == DenseAttentionKind::ComfyKitchenInt8 {
        ck_int8_sdpa_scratch_bytes(1, NUM_HEADS, s_len, NUM_HEADS, s_len, HEAD_DIM)
    } else {
        0
    };
    let sol_attn_bytes = if let Some(ref sol) = options.attn.sol_sparse {
        sol_attn_workspace_bytes(1, s_len, s_len, NUM_HEADS, sol.extra_tokens).0
    } else {
        0
    };
    let cutlass_or_cublas_bytes = if has_cutlass_int8() {
        32 << 20
    } else {
        (s_len * QKV_DIM).max(mlp_tile_m * FFN_FC1_OUT) * 4
    };
    let shared_scratch_bytes = cutlass_or_cublas_bytes.max(ck_attn_bytes).max(sol_attn_bytes);
    let max_qkv_or_fc1_bytes = (s_len * QKV_DIM * 2).max(mlp_tile_m * FFN_FC1_OUT * 2);

    let off_h = 0usize;
    let off_norm = align(off_h + s_len * HIDDEN_SIZE * 2);
    let off_qkv = align(off_norm + s_len * HIDDEN_SIZE * 2); // Also reused by `SequenceTiler` `fc1` tile!
    let off_attn = align(off_qkv + max_qkv_or_fc1_bytes);
    let off_seg_ids = align(off_attn + s_len * ATTN_INNER * 2);
    let off_cos = align(off_seg_ids + s_len * 4);
    let off_sin = align(off_cos + s_len * ROT_PAIRS * 4);
    let off_step_mods = align(off_sin + s_len * ROT_PAIRS * 4);
    let off_final_mods = align(off_step_mods + NUM_LAYERS * block_mod_stride * 4);
    let off_final_seg = align(off_final_mods + 4 * HIDDEN_SIZE * 4);
    let off_qi8 = align(off_final_seg + s_len * 4);
    let off_rsc = align(off_qi8 + s_len.max(mlp_tile_m) * max_k);
    let off_ci32 = align(off_rsc + s_len.max(mlp_tile_m) * 4);
    let off_act = align(off_ci32 + shared_scratch_bytes);
    let off_io_f32 = align(off_act + (mlp_tile_m * (max_k + HIDDEN_SIZE) * 2).max(s_len * HIDDEN_SIZE * 2) + 4096);
    let io_f32_bytes = (geo.video_rows.max(geo.audio_rows) * HIDDEN_SIZE * 4)
        .max(geo.video_rows * VIDEO_PATCH_DIM * 4);
    let total_ws = align(off_io_f32 + io_f32_bytes + (geo.video_rows * VIDEO_PATCH_DIM * 4));

    let ws = VmmAllocation::alloc(backend, total_ws)?;
    let stream = backend.compute_stream();
    ws.upload_slice(off_seg_ids, &geo.seg_ids, stream)?;
    ws.upload_slice(off_cos, &geo.cos_tab, stream)?;
    ws.upload_slice(off_sin, &geo.sin_tab, stream)?;

    let mut final_seg_ids = vec![0i32; geo.video_rows + geo.audio_rows];
    for x in &mut final_seg_ids[0..geo.video_rows] {
        *x = 0;
    }
    for x in &mut final_seg_ids[geo.video_rows..] {
        *x = 1;
    }
    ws.upload_slice(off_final_seg, &final_seg_ids, stream)?;

    // 4. Pack & stream the active 50 `DiTBlock`s (WITHOUT `adaln_proj`!) directly into VMM:
    //    - When LoRA is present: resident blocks merge 100% GPU-to-GPU via `d2d_copy_async` (0 D2H, 0 heap Vec<u8>!)
    //    - When LoRA is absent: resident blocks stream directly from `.safetensors` mmap -> pinned DMA -> VMM!
    let dit_block_cap = if block_is_int8 { 388 << 20 } else { 768 << 20 };
    fn pack_dit_sink(
        st: &SafetensorsFile,
        i: usize,
        lora_opt: Option<(&LoraArchive, &GpuLoraMerger)>,
        b: &mut impl BlobSink,
    ) -> Result<DitBlockSpec> {
        let pfx = format!("blocks.{i}");
        let norm1_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
        let norm2_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
        let q_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.q_norm.weight"))?);
        let k_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.k_norm.weight"))?);

        let qkv_proj = pack_linear(st, &format!("{pfx}.attn.qkv_proj"), DType::BF16, lora_opt, b)?;
        let out_proj = pack_linear(st, &format!("{pfx}.attn.out_proj"), DType::BF16, lora_opt, b)?;
        let fc1 = pack_linear(st, &format!("{pfx}.mlp.fc1"), DType::BF16, lora_opt, b)?;
        let fc2 = pack_linear(st, &format!("{pfx}.mlp.fc2"), DType::BF16, lora_opt, b)?;

        Ok(DitBlockSpec {
            norm1_off,
            norm2_off,
            q_norm_off,
            k_norm_off,
            qkv_proj,
            out_proj,
            fc1,
            fc2,
        })
    }

    let (specs, mut streamer) = if let (Some(la), Some(mg)) = (&lora_archive, &shared_merger) {
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let blk_aligned = align_vmm(dit_block_cap);
        let avail_with_merger = backend
            .vram_budget_bytes()
            .saturating_sub(backend.allocated_vram_bytes())
            .saturating_sub(32 << 20);
        let num_gpu_direct = (avail_with_merger / blk_aligned).min(NUM_LAYERS);

        let arena = if num_gpu_direct > 0 {
            Some(VmmAllocation::alloc(backend, num_gpu_direct * blk_aligned)?)
        } else {
            None
        };

        let mut specs = Vec::with_capacity(NUM_LAYERS);
        let mut norms_stage = BlobBuilder::with_capacity(64 << 10);
        for i in 0..num_gpu_direct {
            let arena_ref = arena.as_ref().unwrap();
            let blk_base = i * blk_aligned;
            let pfx = format!("blocks.{i}");

            // Batch all 4 small RMSNorm weights (~22 KB) into 1 upload so double-buffered LoRA H2D never stalls!
            norms_stage = BlobBuilder::from_vec(norms_stage.finish_vec());
            let norm1_off = norms_stage.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm1.weight"))?);
            let norm2_off = norms_stage.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.norm2.weight"))?);
            let q_norm_off = norms_stage.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.q_norm.weight"))?);
            let k_norm_off = norms_stage.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.attn.k_norm.weight"))?);
            let norms_vec = norms_stage.finish_vec();
            mg.upload_small_to_vmm(arena_ref, blk_base, &norms_vec)?;
            let mut pos = norms_vec.len();
            norms_stage = BlobBuilder::from_vec(norms_vec);

            let qkv_proj = pack_linear_to_vmm_at(&st, &format!("{pfx}.attn.qkv_proj"), DType::BF16, (la, mg), arena_ref, blk_base, &mut pos)?;
            let out_proj = pack_linear_to_vmm_at(&st, &format!("{pfx}.attn.out_proj"), DType::BF16, (la, mg), arena_ref, blk_base, &mut pos)?;
            let fc1 = pack_linear_to_vmm_at(&st, &format!("{pfx}.mlp.fc1"), DType::BF16, (la, mg), arena_ref, blk_base, &mut pos)?;
            let fc2 = pack_linear_to_vmm_at(&st, &format!("{pfx}.mlp.fc2"), DType::BF16, (la, mg), arena_ref, blk_base, &mut pos)?;

            specs.push(DitBlockSpec {
                norm1_off,
                norm2_off,
                q_norm_off,
                k_norm_off,
                qkv_proj,
                out_proj,
                fc1,
                fc2,
            });
        }
        mg.sync()?;

        let mut tail_blobs = Vec::with_capacity(NUM_LAYERS - num_gpu_direct);
        if num_gpu_direct < NUM_LAYERS {
            let tail_builders: Vec<BlobBuilder> = (num_gpu_direct..NUM_LAYERS)
                .into_par_iter()
                .map(|_| BlobBuilder::from_vec(vec![0u8; dit_block_cap]))
                .collect();
            for (idx, mut b) in tail_builders.into_iter().enumerate() {
                let bi = num_gpu_direct + idx;
                let sp = pack_dit_sink(&st, bi, Some((la, mg)), &mut b)?;
                specs.push(sp);
                tail_blobs.push(b.finish_vec());
            }
            mg.sync()?;
        }
        drop(shared_merger);

        let streamer = BlockStreamer::from_arena_and_tail(
            backend,
            arena,
            num_gpu_direct,
            blk_aligned,
            tail_blobs,
            dit_block_cap,
            32 << 20,
        )?;
        (specs, streamer)
    } else {
        drop(shared_merger);
        BlockStreamer::build_streaming(
            backend,
            NUM_LAYERS,
            dit_block_cap,
            32 << 20,
            |i, sw| pack_dit_sink(&st, i, None, sw),
            |i| {
                let mut b = BlobBuilder::from_vec(vec![0u8; dit_block_cap]);
                let sp = pack_dit_sink(&st, i, None, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )
        .context("Failed to stream-build MiniMax H3 DiT blocks")?
    };
    let num_resident_blocks = streamer.num_resident();

    let scratch = LinearScratch {
        q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
        row_scales: ws.ptr_offset(off_rsc) as *mut f32,
        c_i32: ws.ptr_offset(off_ci32) as *mut i32,
        act_buf: ws.ptr_offset(off_act),
    };

    // Prewarm cuBLASLt plans AND dynamic SMEM kernel attributes (`convrot64`, CUTLASS, `sage_attn`)
    // outside CUDA Graph capture so step 0 captures 50/50 blocks cleanly!
    if let Some(dummy_blob) = streamer.any_block_or_slot_ptr() {
        unsafe {
            dinkster_hal::memset_async(ws.as_mut_ptr(), 0, off_seg_ids, backend.compute_stream())?;
            prewarm_linear_exec(
                backend,
                &specs[0].qkv_proj,
                dummy_blob,
                ws.ptr_offset(off_norm),
                s_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                ws.ptr_offset(off_qkv),
                &scratch,
            )?;
            prewarm_linear_exec(
                backend,
                &specs[0].out_proj,
                dummy_blob,
                ws.ptr_offset(off_attn),
                s_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                ws.ptr_offset(off_norm),
                &scratch,
            )?;
            let mut m_rem = s_len;
            while m_rem > 0 {
                let tm = m_rem.min(mlp_tile_m);
                prewarm_linear_exec(
                    backend,
                    &specs[0].fc1,
                    dummy_blob,
                    ws.ptr_offset(off_norm),
                    tm,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    ws.ptr_offset(off_qkv),
                    &scratch,
                )?;
                prewarm_linear_exec(
                    backend,
                    &specs[0].fc2,
                    dummy_blob,
                    ws.ptr_offset(off_qkv),
                    tm,
                    DType::BF16,
                    InputAct::SwiGlu,
                    std::ptr::null(),
                    ws.ptr_offset(off_norm),
                    &scratch,
                )?;
                m_rem -= tm;
            }
            if options.attn.dense == DenseAttentionKind::ComfyKitchenInt8 {
                let q_ptr = ws.ptr_offset(off_qkv);
                let k_ptr = (q_ptr as *mut u8).add(ATTN_INNER * 2) as *mut c_void;
                let v_ptr = (q_ptr as *const u8).add(2 * ATTN_INNER * 2) as *const c_void;
                ck_int8_sdpa_strided(
                    q_ptr,
                    s_len * QKV_DIM,
                    QKV_DIM,
                    HEAD_DIM,
                    k_ptr,
                    s_len * QKV_DIM,
                    QKV_DIM,
                    HEAD_DIM,
                    v_ptr,
                    s_len * QKV_DIM,
                    QKV_DIM,
                    HEAD_DIM,
                    ws.ptr_offset(off_attn),
                    s_len * ATTN_INNER,
                    ATTN_INNER,
                    HEAD_DIM,
                    ws.ptr_offset(off_ci32) as *mut u8,
                    1,
                    s_len,
                    s_len,
                    NUM_HEADS,
                    NUM_HEADS,
                    HEAD_DIM,
                    2,
                    backend.compute_stream(),
                );
            }
        }
    }
    prewarm_linear(backend, &v_patch_spec, geo.video_rows)?;
    prewarm_linear(backend, &a_patch_spec, geo.audio_rows)?;
    prewarm_linear(backend, &v_out_spec, geo.video_rows)?;
    prewarm_linear(backend, &a_out_spec, geo.audio_rows)?;

    backend.sync_all()?;
    let load_s = t_load0.elapsed().as_secs_f64();

    // 6. Initialize ODE state (`x_v`, `x_a` at `sigmas[0] * noise`)
    let mut x_v: Vec<f32> = noise_video.iter().map(|&n| sigmas[0] * n).collect();
    let mut x_a: Vec<f32> = noise_audio.iter().map(|&n| sigmas[0] * n).collect();
    let mut old_denoised_v: Option<Vec<f32>> = None;
    let mut old_denoised_a: Option<Vec<f32>> = None;
    let mut old_sigma_down: f32 = 0.0;
    let mut step0_denoised_video = Vec::new();
    let mut step0_denoised_audio = Vec::new();
    let mut step_times_s = Vec::with_capacity(steps);

    let t_samp0 = Instant::now();
    let dbg_st = std::env::var("DINKSTER_DEBUG_SEAMS")
        .ok()
        .and_then(|p| SafetensorsFile::open(p).ok());
    let dbg_cos = |name: &str, a: &[f32], b: &[f32]| {
        let n = a.len().min(b.len());
        let (mut dot, mut na, mut nb, mut err) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let (fa, fb) = (a[i] as f64, b[i] as f64);
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
            err += (fa - fb) * (fa - fb);
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
        let sqnr = 10.0 * (nb / (err + 1e-30)).log10();
        println!("  [DBG {name}] len={n} cos={cos:.6} sqnr={sqnr:.2} dB");
    };
    if let Some(ref dst) = dbg_st {
        // Check step1 hoisted adaln mod rows vs Python!
        if steps > 1 && dst.contains("step1_b0_shift_msa") {
            let bm1 = &hoisted.per_step_block_mods[1];
            let p_st = 6 * HIDDEN_SIZE;
            dbg_cos("step1_b0_shift_msa", &bm1[0..p_st], &dst.read_f32_vec("step1_b0_shift_msa")?);
            dbg_cos("step1_b0_scale_msa", &bm1[p_st..2 * p_st], &dst.read_f32_vec("step1_b0_scale_msa")?);
            dbg_cos("step1_b0_gate_msa", &bm1[2 * p_st..3 * p_st], &dst.read_f32_vec("step1_b0_gate_msa")?);
        }
    }

    let mut step_cache_rt = options
        .step_cache
        .as_ref()
        .map(|cfg| StepCacheRuntime::new(cfg.clone(), SHIFT_VIDEO as f64, steps));
    let seq_layout = SequenceLayout {
        seq_len: s_len,
        segments: vec![
            SequenceSegment {
                start: 0,
                end: text_len,
                mod_id: 2,
                kind: SegmentKind::TextSink,
            },
            SequenceSegment {
                start: geo.audio_start,
                end: geo.video_start,
                mod_id: 1,
                kind: SegmentKind::Audio1D { frames: geo.audio_rows },
            },
            SequenceSegment {
                start: geo.video_start,
                end: s_len,
                mod_id: 0,
                kind: SegmentKind::Video3D {
                    t: vid_t,
                    h: (lat_h + 1) / 2,
                    w: (lat_w + 1) / 2,
                },
            },
        ],
    };
    let (sol_sigma_start, sol_sigma_end) = if let Some(ref sol) = options.attn.sol_sparse {
        (
            percent_to_sigma_shifted(SHIFT_VIDEO as f64, sol.start_percent as f64),
            percent_to_sigma_shifted(SHIFT_VIDEO as f64, sol.end_percent as f64),
        )
    } else {
        (0.0, 1.0)
    };

    for step_idx in 0..steps {
        let t_step0 = Instant::now();
        let sigma = sigmas[step_idx];
        let sigma_next = sigmas[step_idx + 1];

        let sigma_v = sigma.max(1e-6);
        let sigma_a = time_shift_sigma(sigma_v, SHIFT_VIDEO, SHIFT_AUDIO);
        let carry = sigma_a / sigma_v;
        let c_mul = 1.0 + (AUDIO_SCALE - 1.0) * sigma_a;

        // 1. Check `LazyCache` (`PREDICT_NOISE` level -- skips full 50-block forward + PCIe streaming!)
        let mut lazy_pending: Option<(Option<f64>, Vec<f32>)> = None;
        let mut cached_denoised: Option<(Vec<f32>, Vec<f32>)> = None;
        if let Some(ref mut crt) = step_cache_rt {
            if crt.kind() == StepCacheKind::LazyCache {
                let sub_f = options.step_cache.as_ref().unwrap().subsample_factor;
                let x_sub = StepCacheRuntime::subsample_packed_flat(&x_v, &x_a, sub_f);
                match crt.check_skip_or_prepare(step_idx, sigma, &x_v, &x_a, &x_sub) {
                    Ok(den_pair) => cached_denoised = Some(den_pair),
                    Err(pend_ic) => lazy_pending = Some((pend_ic, x_sub)),
                }
            }
        }

        let (denoised_v, denoised_a) = if let Some(pair) = cached_denoised {
            pair
        } else {
            // Undo sampler audio carry before `_forward`
            let audio_carried: Vec<f32> = x_a.iter().map(|&v| v * carry).collect();

            // 2. Check `EasyCache` (`DIFFUSION_MODEL` level -- skips full 50-block forward + PCIe streaming!)
            let mut easy_pending: Option<(Option<f64>, Vec<f32>)> = None;
            let mut cached_vel: Option<(Vec<f32>, Vec<f32>)> = None;
            if let Some(ref mut crt) = step_cache_rt {
                if crt.kind() == StepCacheKind::EasyCache {
                    let sub_f = options.step_cache.as_ref().unwrap().subsample_factor;
                    let x_sub = StepCacheRuntime::subsample_spatial_5d(&x_v, VIDEO_CHANNELS, vid_t, lat_h, lat_w, sub_f);
                    match crt.check_skip_or_prepare(step_idx, sigma, &x_v, &audio_carried, &x_sub) {
                        Ok(vel_pair) => cached_vel = Some(vel_pair),
                        Err(pend_ic) => easy_pending = Some((pend_ic, x_sub)),
                    }
                }
            }

            let (vel_v, vel_a_raw) = if let Some(vpair) = cached_vel {
                vpair
            } else {
                // Pack & embed `[text | audio | video]` into `off_h` (`[s_len, 5376]` BF16)
                let stream = backend.compute_stream();
                ws.copy_from_host_async(off_h, &refined_text_bf16, stream)?;

                // Audio patch embed (`FP32` -> `BF16`)
                let a_rows = pack_audio(&audio_carried, aud_t);
                let off_patch_in = off_io_f32 + geo.video_rows.max(geo.audio_rows) * HIDDEN_SIZE * 4;
                ws.upload_slice(off_patch_in, &a_rows, stream)?;
                unsafe {
                    exec_linear(
                        backend,
                        &a_patch_spec,
                        head_gpu.as_ptr(),
                        ws.ptr_offset(off_patch_in),
                        geo.audio_rows,
                        DType::F32,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_io_f32),
                        &scratch,
                    )?;
                    dk_cast_f32_to_bf16(
                        ws.ptr_offset(off_io_f32) as *const f32,
                        ws.ptr_offset(off_h + geo.audio_start * HIDDEN_SIZE * 2),
                        (geo.audio_rows * HIDDEN_SIZE) as i64,
                        stream,
                    );
                }

                // Video patch embed (`FP32` -> `BF16`)
                let v_rows = patchify_video(&x_v, vid_t, lat_h, lat_w);
                ws.upload_slice(off_patch_in, &v_rows, stream)?;
                unsafe {
                    exec_linear(
                        backend,
                        &v_patch_spec,
                        head_gpu.as_ptr(),
                        ws.ptr_offset(off_patch_in),
                        geo.video_rows,
                        DType::F32,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_io_f32),
                        &scratch,
                    )?;
                    dk_cast_f32_to_bf16(
                        ws.ptr_offset(off_io_f32) as *const f32,
                        ws.ptr_offset(off_h + geo.video_start * HIDDEN_SIZE * 2),
                        (geo.video_rows * HIDDEN_SIZE) as i64,
                        stream,
                    );
                }

                // Upload this step's pre-hoisted adaLN tables into the CONSTANT GPU buffer `off_step_mods`!
                ws.upload_slice(off_step_mods, &hoisted.per_step_block_mods[step_idx], stream)?;
                ws.upload_slice(off_final_mods, &hoisted.per_step_final_mods[step_idx], stream)?;

                if let Some(ref dst) = dbg_st {
                    if step_idx <= 1 {
                        let h_bf16 = ws.download_vec::<bf16>(off_h, s_len * HIDDEN_SIZE)?;
                        let h_emb: Vec<f32> = h_bf16.iter().map(|x| x.to_f32()).collect();
                        let g_emb = dst.read_f32_vec(&format!("step{step_idx}_h_embed"))?;
                        dbg_cos(&format!("step{step_idx}_h_embed[text]"), &h_emb[0..text_len * HIDDEN_SIZE], &g_emb[0..text_len * HIDDEN_SIZE]);
                        dbg_cos(&format!("step{step_idx}_h_embed[audio]"), &h_emb[geo.audio_start * HIDDEN_SIZE..geo.video_start * HIDDEN_SIZE], &g_emb[geo.audio_start * HIDDEN_SIZE..geo.video_start * HIDDEN_SIZE]);
                        dbg_cos(&format!("step{step_idx}_h_embed[video]"), &h_emb[geo.video_start * HIDDEN_SIZE..], &g_emb[geo.video_start * HIDDEN_SIZE..]);
                    }
                }

                let step_in_sol_window = options
                    .attn
                    .sol_sparse
                    .as_ref()
                    .map(|sol| sigma <= sol_sigma_start + 1e-6 && sigma >= sol_sigma_end - 1e-6 && s_len >= sol.min_tokens)
                    .unwrap_or(false);
                let graph_sig = if dbg_st.is_some() {
                    None
                } else {
                    Some(((s_len as u64) << 1) | u64::from(step_in_sol_window))
                };

                streamer.run_all(graph_sig, |bi, blob_ptr, be| unsafe {
                    let sp = &specs[bi];
                    let s_ptr = be.compute_stream();
                    let base_u8 = blob_ptr as *const u8;
                    let h_ptr = ws.ptr_offset(off_h);
                    let norm_ptr = ws.ptr_offset(off_norm);
                    let qkv_ptr = ws.ptr_offset(off_qkv);
                    let attn_ptr = ws.ptr_offset(off_attn);
                    let seg_ptr = ws.ptr_offset(off_seg_ids) as *const i32;

                    let blk_mods = (ws.ptr_offset(off_step_mods) as *const f32).add(bi * block_mod_stride);
                    let p_stride = 6 * HIDDEN_SIZE;
                    let shift_msa = blk_mods;
                    let scale_msa = blk_mods.add(p_stride);
                    let gate_msa = blk_mods.add(2 * p_stride);
                    let shift_mlp = blk_mods.add(3 * p_stride);
                    let scale_mlp = blk_mods.add(4 * p_stride);
                    let gate_mlp = blk_mods.add(5 * p_stride);

                    // 1. Fused Segmented RMS-AdaLN (`norm1` + `scale_msa` + `shift_msa`) -> `norm_ptr`
                    dk_rms_adaln_segmented_bf16(
                        h_ptr,
                        base_u8.add(sp.norm1_off) as *const c_void,
                        shift_msa,
                        scale_msa,
                        seg_ptr,
                        norm_ptr,
                        s_len as i64,
                        HIDDEN_SIZE as i64,
                        NORM_EPS,
                        0,
                        s_ptr,
                    );

                    // 2. QKV projection (`Int8ConvRot` or `Dense`) -> `qkv_ptr` [s_len, 21504]
                    exec_linear(
                        be,
                        &sp.qkv_proj,
                        blob_ptr,
                        norm_ptr,
                        s_len,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        qkv_ptr,
                        &scratch,
                    )?;

                    // 3. Strided in-place QK RMSNorm + 3D Split-Half Partial RoPE (`rot_dim=96`, `head_dim=128`)
                    let q_ptr = qkv_ptr;
                    let k_ptr = (q_ptr as *mut u8).add(ATTN_INNER * 2) as *mut c_void;
                    let v_ptr = (q_ptr as *const u8).add(2 * ATTN_INNER * 2) as *const c_void;
                    dk_qk_rms_rope_split_half_bf16(
                        q_ptr,
                        QKV_DIM as i64,
                        k_ptr,
                        QKV_DIM as i64,
                        base_u8.add(sp.q_norm_off) as *const c_void,
                        base_u8.add(sp.k_norm_off) as *const c_void,
                        ws.ptr_offset(off_cos) as *const f32,
                        ws.ptr_offset(off_sin) as *const f32,
                        s_len as i64,
                        NUM_HEADS as i32,
                        NUM_HEADS as i32,
                        HEAD_DIM as i32,
                        ROT_DIM as i32,
                        NORM_EPS,
                        0,
                        s_ptr,
                    );

                    // 4. Stacked Attention: `sol_attn` (when eligible) -> falls back to `comfy_kitchen_int8` or `FlashBf16`!
                    let run_sol = if let Some(ref sol) = options.attn.sol_sparse {
                        sol.is_sparse_eligible(sigma, sol_sigma_start, sol_sigma_end, s_len, bi, HEAD_DIM)
                    } else {
                        false
                    };

                    if run_sol {
                        let sol = options.attn.sol_sparse.as_ref().unwrap();
                        let (kv_sinks, q_sinks) = seq_layout.sol_sinks(sol.sink_conditioning);
                        let ntb = (s_len + 63) / 64;
                        let topk_count = if sol.topk_ratio > 0.0 {
                            let rem = ntb.saturating_sub(kv_sinks.1.saturating_sub(kv_sinks.0));
                            ((rem as f32) * sol.topk_ratio).round() as i32
                        } else {
                            -1
                        };
                        launch_sol_attn(
                            q_ptr,
                            k_ptr,
                            v_ptr,
                            attn_ptr,
                            ws.ptr_offset(off_ci32),
                            1,
                            s_len as i32,
                            s_len as i32,
                            NUM_HEADS as i32,
                            HEAD_DIM as i32,
                            2, // SOL_BF16
                            sol.tau,
                            1.0f32 / (HEAD_DIM as f32).sqrt(),
                            std::ptr::null(),
                            std::ptr::null(),
                            sol.tail_mode,
                            kv_sinks.0 as i32,
                            kv_sinks.1 as i32,
                            q_sinks.0 as i32,
                            q_sinks.1 as i32,
                            0,
                            (s_len * QKV_DIM) as i64,
                            QKV_DIM as i64,
                            HEAD_DIM as i64,
                            (s_len * QKV_DIM) as i64,
                            QKV_DIM as i64,
                            HEAD_DIM as i64,
                            (s_len * QKV_DIM) as i64,
                            QKV_DIM as i64,
                            HEAD_DIM as i64,
                            sol.extra_tokens as i32,
                            s_ptr,
                            std::ptr::null(),
                            topk_count,
                        );
                    } else {
                        match options.attn.dense {
                            DenseAttentionKind::ComfyKitchenInt8 => {
                                ck_int8_sdpa_strided(
                                    q_ptr,
                                    s_len * QKV_DIM,
                                    QKV_DIM,
                                    HEAD_DIM,
                                    k_ptr,
                                    s_len * QKV_DIM,
                                    QKV_DIM,
                                    HEAD_DIM,
                                    v_ptr,
                                    s_len * QKV_DIM,
                                    QKV_DIM,
                                    HEAD_DIM,
                                    attn_ptr,
                                    s_len * ATTN_INNER,
                                    ATTN_INNER,
                                    HEAD_DIM,
                                    ws.ptr_offset(off_ci32) as *mut u8,
                                    1,
                                    s_len,
                                    s_len,
                                    NUM_HEADS,
                                    NUM_HEADS,
                                    HEAD_DIM,
                                    2, // BF16
                                    s_ptr,
                                );
                            }
                            DenseAttentionKind::FlashBf16 => {
                                flash_attn_bf16_checked(
                                    q_ptr,
                                    s_len * QKV_DIM,
                                    QKV_DIM,
                                    k_ptr,
                                    s_len * QKV_DIM,
                                    QKV_DIM,
                                    v_ptr,
                                    s_len * QKV_DIM,
                                    QKV_DIM,
                                    attn_ptr,
                                    1,
                                    s_len,
                                    s_len,
                                    NUM_HEADS,
                                    NUM_HEADS,
                                    HEAD_DIM,
                                    false,
                                    s_ptr,
                                )?;
                            }
                        }
                    }

                    // 5. `out_proj` + fused segmented gate residual (`h += gate_msa[seg] * out`)
                    exec_linear(
                        be,
                        &sp.out_proj,
                        blob_ptr,
                        attn_ptr,
                        s_len,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::SegmentedGate,
                        h_ptr,
                        gate_msa,
                        seg_ptr,
                        h_ptr,
                        &scratch,
                    )?;

                    // 6. Fused Segmented RMS-AdaLN (`norm2` + `scale_mlp` + `shift_mlp`) -> `norm_ptr`
                    dk_rms_adaln_segmented_bf16(
                        h_ptr,
                        base_u8.add(sp.norm2_off) as *const c_void,
                        shift_mlp,
                        scale_mlp,
                        seg_ptr,
                        norm_ptr,
                        s_len as i64,
                        HIDDEN_SIZE as i64,
                        NORM_EPS,
                        0,
                        s_ptr,
                    );

                    // 7. Compiler Pass #2 (`SequenceTiler`): Tile `fc1 -> swiglu -> fc2 -> segmented_gate`
                    let mut row0 = 0usize;
                    while row0 < s_len {
                        let tm = (s_len - row0).min(mlp_tile_m);
                        let norm_tile = (norm_ptr as *const u8).add(row0 * HIDDEN_SIZE * 2) as *const c_void;
                        let h_tile = (h_ptr as *mut u8).add(row0 * HIDDEN_SIZE * 2) as *mut c_void;
                        let seg_tile = seg_ptr.add(row0);

                        exec_linear(
                            be,
                            &sp.fc1,
                            blob_ptr,
                            norm_tile,
                            tm,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            qkv_ptr,
                            &scratch,
                        )?;

                        exec_linear(
                            be,
                            &sp.fc2,
                            blob_ptr,
                            qkv_ptr,
                            tm,
                            DType::BF16,
                            InputAct::SwiGlu,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::SegmentedGate,
                            h_tile,
                            gate_mlp,
                            seg_tile,
                            h_tile,
                            &scratch,
                        )?;

                        row0 += tm;
                    }

                    if let Some(ref dst) = dbg_st {
                        if step_idx <= 1 && (bi == 0 || bi == 49) {
                            let h_bf16 = ws.download_vec::<bf16>(off_h, s_len * HIDDEN_SIZE)?;
                            let h_cur: Vec<f32> = h_bf16.iter().map(|x| x.to_f32()).collect();
                            let g_cur = dst.read_f32_vec(&format!("step{step_idx}_h_b{bi}"))?;
                            dbg_cos(&format!("step{step_idx}_h_b{bi}"), &h_cur, &g_cur);
                        }
                    }

                    Ok(())
                })?;

                // FinalLayer: unpack `final_mods` (`[2 (t_v, t_a), 2 (shift, scale), 5376]`)
                let fm = &hoisted.per_step_final_mods[step_idx];
                let mut f_shift_scale = vec![0.0f32; 4 * HIDDEN_SIZE];
                f_shift_scale[0..HIDDEN_SIZE].copy_from_slice(&fm[0..HIDDEN_SIZE]);
                f_shift_scale[HIDDEN_SIZE..2 * HIDDEN_SIZE].copy_from_slice(&fm[2 * HIDDEN_SIZE..3 * HIDDEN_SIZE]);
                f_shift_scale[2 * HIDDEN_SIZE..3 * HIDDEN_SIZE].copy_from_slice(&fm[HIDDEN_SIZE..2 * HIDDEN_SIZE]);
                f_shift_scale[3 * HIDDEN_SIZE..4 * HIDDEN_SIZE].copy_from_slice(&fm[3 * HIDDEN_SIZE..4 * HIDDEN_SIZE]);
                ws.upload_slice(off_final_mods, &f_shift_scale, backend.compute_stream())?;

                let (v_pred_rows, a_pred_rows) = unsafe {
                    let s_ptr = backend.compute_stream();
                    let head_base_u8 = head_gpu.as_ptr() as *const u8;
                    let f_shift = ws.ptr_offset(off_final_mods) as *const f32;
                    let f_scale = f_shift.add(2 * HIDDEN_SIZE);
                    let v_seg_ptr = ws.ptr_offset(off_final_seg) as *const i32;
                    let a_seg_ptr = v_seg_ptr.add(geo.video_rows);
                    let out_proj_buf = off_io_f32 + geo.video_rows.max(geo.audio_rows) * HIDDEN_SIZE * 4;

                    dk_rms_adaln_segmented_bf16(
                        ws.ptr_offset(off_h + geo.video_start * HIDDEN_SIZE * 2),
                        head_base_u8.add(final_norm_off) as *const c_void,
                        f_shift,
                        f_scale,
                        v_seg_ptr,
                        ws.ptr_offset(off_io_f32),
                        geo.video_rows as i64,
                        HIDDEN_SIZE as i64,
                        NORM_EPS,
                        1,
                        s_ptr,
                    );
                    exec_linear(
                        backend,
                        &v_out_spec,
                        head_gpu.as_ptr(),
                        ws.ptr_offset(off_io_f32),
                        geo.video_rows,
                        DType::F32,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(out_proj_buf),
                        &scratch,
                    )?;
                    let vr = ws.download_vec::<f32>(out_proj_buf, geo.video_rows * VIDEO_PATCH_DIM)?;

                    dk_rms_adaln_segmented_bf16(
                        ws.ptr_offset(off_h + geo.audio_start * HIDDEN_SIZE * 2),
                        head_base_u8.add(final_norm_off) as *const c_void,
                        f_shift,
                        f_scale,
                        a_seg_ptr,
                        ws.ptr_offset(off_io_f32),
                        geo.audio_rows as i64,
                        HIDDEN_SIZE as i64,
                        NORM_EPS,
                        1,
                        s_ptr,
                    );
                    exec_linear(
                        backend,
                        &a_out_spec,
                        head_gpu.as_ptr(),
                        ws.ptr_offset(off_io_f32),
                        geo.audio_rows,
                        DType::F32,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(out_proj_buf),
                        &scratch,
                    )?;
                    let ar = ws.download_vec::<f32>(out_proj_buf, geo.audio_rows * AUDIO_CHANNELS)?;
                    (vr, ar)
                };

                let mut vv = unpatchify_video(&v_pred_rows, vid_t, lat_h, lat_w);
                for v in &mut vv {
                    *v = -*v;
                }
                let mut va = unpack_audio(&a_pred_rows, aud_t);
                for a in &mut va {
                    *a = -*a;
                }

                if let (Some(ref mut crt), Some((pend_ic, x_sub))) = (&mut step_cache_rt, easy_pending) {
                    let sub_f = options.step_cache.as_ref().unwrap().subsample_factor;
                    let out_sub = StepCacheRuntime::subsample_spatial_5d(&vv, VIDEO_CHANNELS, vid_t, lat_h, lat_w, sub_f);
                    crt.observe_step_output(sigma, pend_ic, &x_v, &audio_carried, x_sub, &vv, &va, out_sub);
                }

                (vv, va)
            };

            let mut dv = vec![0.0f32; x_v.len()];
            for i in 0..x_v.len() {
                dv[i] = x_v[i] - sigma * vel_v[i];
            }
            let mut da = vec![0.0f32; x_a.len()];
            for i in 0..x_a.len() {
                let vel_a = (1.0 - AUDIO_SCALE) * audio_carried[i] + c_mul * vel_a_raw[i];
                da[i] = x_a[i] - sigma * vel_a;
            }
            (dv, da)
        };

        if let (Some(ref mut crt), Some((pend_ic, x_sub))) = (&mut step_cache_rt, lazy_pending) {
            let sub_f = options.step_cache.as_ref().unwrap().subsample_factor;
            let out_sub = StepCacheRuntime::subsample_packed_flat(&denoised_v, &denoised_a, sub_f);
            crt.observe_step_output(sigma, pend_ic, &x_v, &x_a, x_sub, &denoised_v, &denoised_a, out_sub);
        }

        if step_idx == 0 {
            step0_denoised_video = denoised_v.clone();
            step0_denoised_audio = denoised_a.clone();
        }

        // Exact `res_multistep` (`eta = 0.0`, `cfg_pp = false`) ODE step
        let sigma_down = sigma_next;
        if sigma_down == 0.0 || old_denoised_v.is_none() {
            let dt = sigma_down - sigma;
            let inv_s = 1.0 / sigma;
            for i in 0..x_v.len() {
                x_v[i] += (x_v[i] - denoised_v[i]) * inv_s * dt;
            }
            for i in 0..x_a.len() {
                x_a[i] += (x_a[i] - denoised_a[i]) * inv_s * dt;
            }
        } else {
            let t = -(sigma as f64).ln();
            let t_old = -(old_sigma_down as f64).ln();
            let t_next = -(sigma_down as f64).ln();
            let t_prev = -(sigmas[step_idx - 1] as f64).ln();
            let h = t_next - t;
            let c2 = (t_prev - t_old) / h;
            let neg_h = -h;
            let phi1 = neg_h.exp_m1() / neg_h;
            let phi2 = (phi1 - 1.0) / neg_h;
            let b1_raw = phi1 - phi2 / c2;
            let b2_raw = phi2 / c2;
            let b1 = if b1_raw.is_nan() { 0.0 } else { b1_raw } as f32;
            let b2 = if b2_raw.is_nan() { 0.0 } else { b2_raw } as f32;
            let sigma_h = (-h).exp() as f32;
            let h_f = h as f32;

            let odv = old_denoised_v.as_ref().unwrap();
            let oda = old_denoised_a.as_ref().unwrap();
            for i in 0..x_v.len() {
                x_v[i] = sigma_h * x_v[i] + h_f * (b1 * denoised_v[i] + b2 * odv[i]);
            }
            for i in 0..x_a.len() {
                x_a[i] = sigma_h * x_a[i] + h_f * (b1 * denoised_a[i] + b2 * oda[i]);
            }
        }

        old_denoised_v = Some(denoised_v);
        old_denoised_a = Some(denoised_a);
        old_sigma_down = sigma_down;
        step_times_s.push(t_step0.elapsed().as_secs_f64());
    }

    let sample_wall_s = t_samp0.elapsed().as_secs_f64();

    // `process_latent_out`: divide audio stream by `AUDIO_SCALE = 4.0`
    for a in &mut x_a {
        *a /= AUDIO_SCALE;
    }

    drop(streamer);
    drop(ws);
    drop(head_gpu);
    let _ = dk_silu_f32;
    backend.sync_all()?;

    Ok(DitSampleResult {
        sigmas,
        step0_denoised_video,
        step0_denoised_audio,
        final_video_latent: x_v,
        final_audio_latent: x_a,
        load_s,
        sample_wall_s,
        step_times_s,
        num_resident_blocks,
        cache_stats: step_cache_rt.map(|c| c.stats),
    })
}
