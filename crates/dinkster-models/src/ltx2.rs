//! LTX-2.5 22B Joint Audio-Video DiT (`Ltx2AvModel` & `sample_ltx2_av_with_options`)
//! Built on the shared `dinkster-nn` engine (`BlockStreamer`, `CUTLASS int8_dequant` + `convrot64`
//! `InputAct::GeluTanh`, `ck_int8_sdpa_strided` / `FlashBf16`, `ScheduleHoister`, `EasyCache`/`LazyCache`,
//! and Multimodal `ContextWindowScheduler` with Window-Fused `BlockStreamer::run_windows`).

use anyhow::{Context, Result};
use dinkster_hal::{
    ComputeBackend, CudaBackend, DType, GpuEvent, HostRamPool, HostRamReclaimer, PinnedHostBuffer,
    VmmAllocation,
};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_apply_head_sigmoid_gate_bf16, dk_cast_f32_to_bf16,
    dk_gated_residual_segmented_bf16, dk_gelu_tanh_bf16, dk_layer_norm_bf16,
    dk_ltx_audio_patchify_to_bf16, dk_ltx_audio_unpatchify_from_bf16, dk_rms_adaln_segmented_bf16,
    dk_rms_norm_bf16, dk_scale_shift_segmented_bf16, dk_silu_bf16, dk_strided_rms_split_rope_bf16,
    dk_transpose_from_bf16, dk_transpose_to_bf16, flash_attn_bf16_checked, has_cutlass_int8,
    EpilogueMode, InputAct,
};
use dinkster_nn::{
    adapter_hooks::{AdapterHookRuntime, AdapterHookSpec, LayerTargetDesc},
    estimate_packed_linear_bytes, exec_linear,
    orchestrator::{ExactFootprint, ParkableStage},
    pack_combined_linears, pack_linear, prewarm_linear, prewarm_linear_exec,
    runtime_ext::{AttentionConfig, ContextWindowConfig, StepCacheConfig, StepCacheStats},
    shared_host::DiskSourceStamp,
    BlobBuilder, BlobSink, BlockStreamer, LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    CFGGuider, DiffusionVelocityModel, LatentGeometry, SamplerKind, SecondaryStreamMapping,
};
use half::bf16;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

pub const LTX2_NUM_LAYERS: usize = 48;
pub const LTX2_V_IN_CH: usize = 128;
pub const LTX2_V_DIM: usize = 4096;
pub const LTX2_V_HEADS: usize = 32;
pub const LTX2_VD_HEAD: usize = 128;
pub const LTX2_V_FF: usize = 16384;

pub const LTX2_A_CH: usize = 8;
pub const LTX2_A_FREQ: usize = 16;
pub const LTX2_A_IN_CH: usize = LTX2_A_CH * LTX2_A_FREQ; // 128
pub const LTX2_A_DIM: usize = 2048;
pub const LTX2_A_HEADS: usize = 32;
pub const LTX2_AD_HEAD: usize = 64;
pub const LTX2_A_FF: usize = 8192;

const CONN_LAYERS: usize = 8;
const CONN_REGISTERS: usize = 128;
const STD_NORM_EPS: f32 = 1e-6;
const QK_NORM_EPS: f32 = 1e-5;
const ROPE_THETA: f64 = 10000.0;

/// Official LTX-2.5 8-step distilled flow-matching schedule (`[1.0 .. 0.0]`).
pub fn ltx2_distilled_sigmas_8step() -> Vec<f32> {
    vec![
        1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
    ]
}

/// Shifted uniform schedule (`LTXAV` `ModelSamplingFlux` shift = `2.05`) for arbitrary `steps`.
pub fn ltx2_shifted_sigmas(steps: usize, shift: f32) -> Vec<f32> {
    if steps == 8 && (shift - 1.0).abs() < 1e-6 {
        return ltx2_distilled_sigmas_8step();
    }
    let mut out = Vec::with_capacity(steps + 1);
    let mu = shift as f64;
    for i in 0..steps {
        let t = 1.0 - (i as f64) / (steps as f64);
        let e = mu.exp();
        let s = (e / (e + (1.0 / t - 1.0))) as f32;
        out.push(s);
    }
    out.push(0.0);
    out
}

fn detect_key_prefix(st: &SafetensorsFile) -> &'static str {
    if st.contains("model.diffusion_model.patchify_proj.weight") {
        "model.diffusion_model."
    } else if st.contains("diffusion_model.patchify_proj.weight") {
        "diffusion_model."
    } else {
        ""
    }
}

// ============================================================================
// Exact Float64 Split-Half RoPE Tables (`generate_freq_grid_np` + `freqs_cis_matrix`)
// ============================================================================

fn generate_freq_grid_f64(theta: f64, n_pos_dims: usize, inner_dim: usize) -> Vec<f32> {
    let count = inner_dim / (2 * n_pos_dims);
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let frac = if count > 1 {
            (k as f64) / ((count - 1) as f64)
        } else {
            0.0
        };
        let val = theta.powf(frac) * (std::f64::consts::PI * 0.5);
        out.push(val as f32);
    }
    out
}

/// Builds `(cos_table, sin_table)` of shape `[num_tokens * half_dim]` (`[T, H, D_head/2]`)
/// with BF16 rounding matching `freqs_cis_matrix(..., split_mode=True, out_dtype=bf16)` (`model.py:684-700`).
fn build_split_rope_cos_sin(
    fractional_positions: &[f32], // [num_tokens * n_pos_dims]
    num_tokens: usize,
    n_pos_dims: usize,
    inner_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let freq_grid = generate_freq_grid_f64(ROPE_THETA, n_pos_dims, inner_dim);
    let count = freq_grid.len();
    let current_freqs = count * n_pos_dims;
    let half_dim = inner_dim / 2;
    let pad_size = half_dim.saturating_sub(current_freqs);

    let mut cos_tab = vec![1.0f32; num_tokens * half_dim];
    let mut sin_tab = vec![0.0f32; num_tokens * half_dim];

    for t in 0..num_tokens {
        let fp = &fractional_positions[t * n_pos_dims..(t + 1) * n_pos_dims];
        let row_c = &mut cos_tab[t * half_dim..(t + 1) * half_dim];
        let row_s = &mut sin_tab[t * half_dim..(t + 1) * half_dim];
        // Note: `.transpose(-1, -2).flatten(2)` in `generate_freqs` orders `(k in 0..count, d in 0..n_pos_dims)`.
        let mut idx = pad_size;
        for &fg in &freq_grid {
            for &pos_d in fp {
                let ang = fg * (pos_d * 2.0 - 1.0);
                row_c[idx] = bf16::from_f32(ang.cos()).to_f32();
                row_s[idx] = bf16::from_f32(ang.sin()).to_f32();
                idx += 1;
            }
        }
    }
    (cos_tab, sin_tab)
}

fn build_video_3d_and_cross_rope_offset(
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    frame_rate: f32,
    t_frame_off: usize,
    y_patch_off: usize,
    x_patch_off: usize,
) -> ((Vec<f32>, Vec<f32>), (Vec<f32>, Vec<f32>)) {
    let n_tok = vid_f * vid_h * vid_w;
    let mut frac_3d = Vec::with_capacity(n_tok * 3);
    let mut frac_cross_1d = Vec::with_capacity(n_tok);
    for f_loc in 0..vid_f {
        let f = t_frame_off + f_loc;
        let t0 = ((f as isize * 8 + 1 - 8).max(0) as f32) / frame_rate;
        let t1 = (((f + 1) as isize * 8 + 1 - 8).max(0) as f32) / frame_rate;
        let t_mid = 0.5 * (t0 + t1);
        for h_loc in 0..vid_h {
            let h = y_patch_off + h_loc;
            let h_mid = 0.5 * ((h * 32) as f32 + ((h + 1) * 32) as f32);
            for w_loc in 0..vid_w {
                let w = x_patch_off + w_loc;
                let w_mid = 0.5 * ((w * 32) as f32 + ((w + 1) * 32) as f32);
                frac_3d.push(t_mid / 20.0);
                frac_3d.push(h_mid / 2048.0);
                frac_3d.push(w_mid / 2048.0);
                frac_cross_1d.push(t_mid / 20.0);
            }
        }
    }
    let v_pe = build_split_rope_cos_sin(&frac_3d, n_tok, 3, LTX2_V_DIM);
    let v_cross_pe = build_split_rope_cos_sin(&frac_cross_1d, n_tok, 1, LTX2_A_DIM);
    (v_pe, v_cross_pe)
}

#[cfg(test)]
fn build_video_3d_and_cross_rope(
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    frame_rate: f32,
) -> ((Vec<f32>, Vec<f32>), (Vec<f32>, Vec<f32>)) {
    build_video_3d_and_cross_rope_offset(vid_f, vid_h, vid_w, frame_rate, 0, 0, 0)
}

fn build_audio_1d_and_cross_rope_offset(
    aud_t: usize,
    aud_t_off: usize,
) -> ((Vec<f32>, Vec<f32>), (Vec<f32>, Vec<f32>)) {
    let mut frac = Vec::with_capacity(aud_t);
    for t_loc in 0..aud_t {
        let t = aud_t_off + t_loc;
        let s0 = ((t as isize * 4 + 1 - 4).max(0) as f32) * 160.0 / 16000.0;
        let s1 = (((t + 1) as isize * 4 + 1 - 4).max(0) as f32) * 160.0 / 16000.0;
        let mid = 0.5 * (s0 + s1);
        frac.push(mid / 20.0);
    }
    let a_pe = build_split_rope_cos_sin(&frac, aud_t, 1, LTX2_A_DIM);
    let a_cross_pe = a_pe.clone();
    (a_pe, a_cross_pe)
}

// ============================================================================
// Patchify / Unpatchify (`SymmetricPatchifier(1)` & `AudioPatchifier(1)`)
// ============================================================================

/// `[1, C=128, F, H, W]` -> `[F*H*W, 128]`
#[cfg(test)]
fn patchify_ltx_video(vx: &[f32], f: usize, h: usize, w: usize) -> Vec<f32> {
    let fhw = f * h * w;
    let mut out = vec![0.0f32; fhw * LTX2_V_IN_CH];
    for c in 0..LTX2_V_IN_CH {
        let src_c = &vx[c * fhw..(c + 1) * fhw];
        for tok in 0..fhw {
            out[tok * LTX2_V_IN_CH + c] = src_c[tok];
        }
    }
    out
}

/// `[F*H*W, 128]` -> `[1, C=128, F, H, W]`
#[cfg(test)]
fn unpatchify_ltx_video(rows: &[f32], f: usize, h: usize, w: usize) -> Vec<f32> {
    let fhw = f * h * w;
    let mut out = vec![0.0f32; LTX2_V_IN_CH * fhw];
    for tok in 0..fhw {
        let src = &rows[tok * LTX2_V_IN_CH..(tok + 1) * LTX2_V_IN_CH];
        for c in 0..LTX2_V_IN_CH {
            out[c * fhw + tok] = src[c];
        }
    }
    out
}

/// `[1, C=8, T_a, Freq=16]` -> `[T_a, 128]` (`b c t f -> b t (c f)`)
#[cfg(test)]
fn patchify_ltx_audio(ax: &[f32], aud_t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; aud_t * LTX2_A_IN_CH];
    for c in 0..LTX2_A_CH {
        for t in 0..aud_t {
            for fq in 0..LTX2_A_FREQ {
                let src_idx = (c * aud_t + t) * LTX2_A_FREQ + fq;
                out[t * LTX2_A_IN_CH + c * LTX2_A_FREQ + fq] = ax[src_idx];
            }
        }
    }
    out
}

/// `[T_a, 128]` -> `[1, C=8, T_a, Freq=16]`
#[cfg(test)]
fn unpatchify_ltx_audio(rows: &[f32], aud_t: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; LTX2_A_CH * aud_t * LTX2_A_FREQ];
    for t in 0..aud_t {
        let src = &rows[t * LTX2_A_IN_CH..(t + 1) * LTX2_A_IN_CH];
        for c in 0..LTX2_A_CH {
            for fq in 0..LTX2_A_FREQ {
                out[(c * aud_t + t) * LTX2_A_FREQ + fq] = src[c * LTX2_A_FREQ + fq];
            }
        }
    }
    out
}

// ============================================================================
// Hoisted 8-Layer Video & Audio `Embeddings1DConnector` (`preprocess_text_embeds`)
// ============================================================================

fn run_single_connector(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
    conn_pfx: &str,
    in_tokens_bf16: &[bf16], // [t_in, dim]
    t_in: usize,
    dim: usize,
    heads: usize,
    d_head: usize,
) -> Result<(Vec<u8>, usize)> {
    let ff_dim = dim * 4;
    let reg_bytes = st.read_bf16_bytes(&format!("{conn_pfx}.learnable_registers"))?;
    let regs: &[bf16] = bytemuck::cast_slice(&reg_bytes);

    let num_dups = t_in.max(1024).div_ceil(CONN_REGISTERS);
    let s_conn = num_dups * CONN_REGISTERS;
    let mut init_h = Vec::with_capacity(s_conn * dim);
    init_h.extend_from_slice(in_tokens_bf16);
    for pos in t_in..s_conn {
        let r_idx = pos % CONN_REGISTERS;
        init_h.extend_from_slice(&regs[r_idx * dim..(r_idx + 1) * dim]);
    }

    let frac: Vec<f32> = (0..s_conn).map(|i| (i as f32) / 4096.0).collect();
    let (cos_tab, sin_tab) = build_split_rope_cos_sin(&frac, s_conn, 1, dim);

    let mut est_cap = 16 << 20;
    for i in 0..CONN_LAYERS {
        let bp = format!("{conn_pfx}.transformer_1d_blocks.{i}");
        est_cap += estimate_self_attn_bytes(st, &format!("{bp}.attn1"))?
            + estimate_packed_linear_bytes(st, &format!("{bp}.ff.net.0.proj"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{bp}.ff.net.2"), DType::BF16)?;
    }
    let mut b = BlobBuilder::with_capacity(est_cap);
    let mut layers = Vec::with_capacity(CONN_LAYERS);
    for i in 0..CONN_LAYERS {
        let bp = format!("{conn_pfx}.transformer_1d_blocks.{i}");
        let qn = b.push_aligned(&st.read_bf16_bytes(&format!("{bp}.attn1.q_norm.weight"))?);
        let kn = b.push_aligned(&st.read_bf16_bytes(&format!("{bp}.attn1.k_norm.weight"))?);
        let qkv = pack_combined_linears(
            st,
            &[
                &format!("{bp}.attn1.to_q"),
                &format!("{bp}.attn1.to_k"),
                &format!("{bp}.attn1.to_v"),
            ],
            DType::BF16,
            &mut b,
        )?;
        let gate = pack_linear(
            st,
            &format!("{bp}.attn1.to_gate_logits"),
            DType::BF16,
            None,
            &mut b,
        )?;
        let out_p = pack_linear(
            st,
            &format!("{bp}.attn1.to_out.0"),
            DType::BF16,
            None,
            &mut b,
        )?;
        let ff0 = pack_linear(
            st,
            &format!("{bp}.ff.net.0.proj"),
            DType::BF16,
            None,
            &mut b,
        )?;
        let ff2 = pack_linear(st, &format!("{bp}.ff.net.2"), DType::BF16, None, &mut b)?;
        layers.push((qn, kn, qkv, gate, out_p, ff0, ff2));
    }
    let blob_vec = b.finish_vec();
    let blob_len = blob_vec.len();
    let blob_gpu = VmmAllocation::alloc(backend, blob_len)?;
    let stream = backend.compute_stream();
    // Double-buffered 64 MiB pinned DMA upload avoids 2+ GiB `cudaHostAlloc` kernel page-pinning latency!
    const DMA_CHUNK: usize = 64 << 20;
    let mut pin_slots = [
        PinnedHostBuffer::alloc(DMA_CHUNK.min(blob_len.max(256)))?,
        PinnedHostBuffer::alloc(DMA_CHUNK.min(blob_len.max(256)))?,
    ];
    let evs = [GpuEvent::new()?, GpuEvent::new()?];
    let mut in_flight = [false, false];
    for (ci, chunk) in blob_vec.chunks(DMA_CHUNK).enumerate() {
        let p = ci & 1;
        if in_flight[p] {
            evs[p].synchronize()?;
        }
        dinkster_nn::par_copy_bytes(&mut pin_slots[p].as_mut_slice()[..chunk.len()], chunk);
        blob_gpu.copy_from_host_async(
            ci * DMA_CHUNK,
            &pin_slots[p].as_slice()[..chunk.len()],
            stream,
        )?;
        evs[p].record(stream)?;
        in_flight[p] = true;
    }
    backend.sync_compute()?;
    drop(pin_slots);
    drop(blob_vec);

    let align = |x: usize| (x + 255) & !255;
    let off_h = 0usize;
    let off_norm = align(off_h + s_conn * dim * 2);
    let off_qkv = align(off_norm + s_conn * dim * 2); // [s_conn, max(3*dim, ff_dim)]
    let off_attn = align(off_qkv + s_conn * ff_dim * 2);
    let off_gate = align(off_attn + s_conn * dim * 2);
    let off_cos = align(off_gate + s_conn * heads * 2);
    let off_sin = align(off_cos + s_conn * (dim / 2) * 4);
    let off_qi8 = align(off_sin + s_conn * (dim / 2) * 4);
    let off_rsc = align(off_qi8 + s_conn * ff_dim);
    let off_ci32 = align(off_rsc + s_conn * 4);
    let off_act = align(off_ci32 + (s_conn * ff_dim * 4).max(32 << 20));
    let total_ws = align(off_act + s_conn * ff_dim * 2 + 4096);

    let ws = VmmAllocation::alloc(backend, total_ws)?;
    ws.copy_from_host_async(off_h, bytemuck::cast_slice(&init_h), stream)?;
    ws.upload_slice(off_cos, &cos_tab, stream)?;
    ws.upload_slice(off_sin, &sin_tab, stream)?;

    let scratch = LinearScratch {
        q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
        row_scales: ws.ptr_offset(off_rsc) as *mut f32,
        c_i32: ws.ptr_offset(off_ci32) as *mut i32,
        act_buf: ws.ptr_offset(off_act),
    };

    unsafe {
        let base_u8 = blob_gpu.as_ptr() as *const u8;
        for (qn, kn, qkv, gate, out_p, ff0, ff2) in &layers {
            dk_rms_norm_bf16(
                ws.ptr_offset(off_h),
                std::ptr::null(),
                ws.ptr_offset(off_norm),
                s_conn as i64,
                dim as i64,
                STD_NORM_EPS,
                0,
                stream,
            );
            exec_linear(
                backend,
                qkv,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_norm),
                s_conn,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_qkv),
                &scratch,
            )?;

            let q_contig = ws.ptr_offset(off_act);
            let k_contig = (q_contig as *mut u8).add(s_conn * dim * 2) as *mut c_void;
            let v_contig = (k_contig as *mut u8).add(s_conn * dim * 2) as *mut c_void;
            let qkv_u8 = ws.ptr_offset(off_qkv) as *const u8;
            dk_strided_rms_split_rope_bf16(
                qkv_u8 as *const c_void,
                (3 * dim) as i64,
                base_u8.add(*qn) as *const c_void,
                ws.ptr_offset(off_cos) as *const f32,
                ws.ptr_offset(off_sin) as *const f32,
                q_contig,
                s_conn as i64,
                dim as i64,
                heads as i32,
                d_head as i32,
                QK_NORM_EPS,
                stream,
            );
            dk_strided_rms_split_rope_bf16(
                qkv_u8.add(dim * 2) as *const c_void,
                (3 * dim) as i64,
                base_u8.add(*kn) as *const c_void,
                ws.ptr_offset(off_cos) as *const f32,
                ws.ptr_offset(off_sin) as *const f32,
                k_contig,
                s_conn as i64,
                dim as i64,
                heads as i32,
                d_head as i32,
                QK_NORM_EPS,
                stream,
            );
            dinkster_hal::d2d_copy_2d_async(
                v_contig,
                dim * 2,
                qkv_u8.add(2 * dim * 2) as *const c_void,
                3 * dim * 2,
                dim * 2,
                s_conn,
                stream,
            )?;

            {
                let _exact_attn = dinkster_kernels::AttentionStepGuard::new(
                    dinkster_kernels::AttentionPrecisionPolicy::AutoExact,
                    0,
                    1,
                );
                flash_attn_bf16_checked(
                    q_contig,
                    s_conn * dim,
                    dim,
                    k_contig,
                    s_conn * dim,
                    dim,
                    v_contig,
                    s_conn * dim,
                    dim,
                    ws.ptr_offset(off_attn),
                    1,
                    s_conn,
                    s_conn,
                    heads,
                    heads,
                    d_head,
                    false,
                    stream,
                )?;
            }

            exec_linear(
                backend,
                gate,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_norm),
                s_conn,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_gate),
                &scratch,
            )?;
            dk_apply_head_sigmoid_gate_bf16(
                ws.ptr_offset(off_attn),
                ws.ptr_offset(off_gate),
                s_conn as i64,
                heads as i32,
                d_head as i32,
                stream,
            );

            exec_linear(
                backend,
                out_p,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_attn),
                s_conn,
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

            dk_rms_norm_bf16(
                ws.ptr_offset(off_h),
                std::ptr::null(),
                ws.ptr_offset(off_norm),
                s_conn as i64,
                dim as i64,
                STD_NORM_EPS,
                0,
                stream,
            );
            exec_linear(
                backend,
                ff0,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_norm),
                s_conn,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ws.ptr_offset(off_qkv),
                &scratch,
            )?;
            exec_linear(
                backend,
                ff2,
                blob_gpu.as_ptr(),
                ws.ptr_offset(off_qkv),
                s_conn,
                DType::BF16,
                InputAct::GeluTanh,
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
            std::ptr::null(),
            ws.ptr_offset(off_h),
            s_conn as i64,
            dim as i64,
            STD_NORM_EPS,
            0,
            stream,
        );
    }

    let out_bytes = ws.download_vec::<u8>(off_h, s_conn * dim * 2)?;
    drop(ws);
    drop(blob_gpu);
    backend.sync_all()?;
    Ok((out_bytes, s_conn))
}

pub fn preprocess_ltx2_text_embeds_from_st(
    backend: &Arc<CudaBackend>,
    st: &SafetensorsFile,
    raw_context_f32: &[f32], // [t_in, 6144] (`4096` video + `2048` audio)
    t_in: usize,
) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let pfx = detect_key_prefix(st);

    let mut v_in = Vec::with_capacity(t_in * LTX2_V_DIM);
    let mut a_in = Vec::with_capacity(t_in * LTX2_A_DIM);
    let stride = LTX2_V_DIM + LTX2_A_DIM;
    if t_in > 0 && raw_context_f32.len() == t_in * LTX2_V_DIM {
        // Video-only `[t_in, 4096]` conditioning -> zero-pad the `2048` audio cols cleanly:
        for t in 0..t_in {
            let row = &raw_context_f32[t * LTX2_V_DIM..(t + 1) * LTX2_V_DIM];
            for &x in row {
                v_in.push(bf16::from_f32(x));
            }
            a_in.resize(a_in.len() + LTX2_A_DIM, bf16::ZERO);
        }
    } else if raw_context_f32.len() >= t_in * stride {
        for t in 0..t_in {
            let row = &raw_context_f32[t * stride..(t + 1) * stride];
            for &x in &row[0..LTX2_V_DIM] {
                v_in.push(bf16::from_f32(x));
            }
            for &x in &row[LTX2_V_DIM..stride] {
                a_in.push(bf16::from_f32(x));
            }
        }
    } else {
        anyhow::bail!(
            "LTX-2.5 text connector expected [t_in={}, {}] (or video-only [t_in, {}]) float embeddings, got {} elements",
            t_in,
            stride,
            LTX2_V_DIM,
            raw_context_f32.len()
        );
    }

    let (v_bytes, s_v) = run_single_connector(
        backend,
        st,
        &format!("{pfx}video_embeddings_connector"),
        &v_in,
        t_in,
        LTX2_V_DIM,
        32,
        128,
    )?;
    let (a_bytes, s_a) = run_single_connector(
        backend,
        st,
        &format!("{pfx}audio_embeddings_connector"),
        &a_in,
        t_in,
        LTX2_A_DIM,
        32,
        64,
    )?;
    debug_assert_eq!(s_v, s_a);
    Ok((v_bytes, a_bytes, s_v))
}

/// Runs `video_embeddings_connector` and `audio_embeddings_connector` once on GPU and frees all connector VRAM!
pub fn preprocess_ltx2_text_embeds(
    backend: &Arc<CudaBackend>,
    ckpt_path: impl AsRef<Path>,
    raw_context_f32: &[f32], // [t_in, 6144] (`4096` video + `2048` audio)
    t_in: usize,
) -> Result<(Vec<u8>, Vec<u8>, usize)> {
    let st = SafetensorsFile::open(ckpt_path.as_ref())?;
    preprocess_ltx2_text_embeds_from_st(backend, &st, raw_context_f32, t_in)
}

// ============================================================================
// AdaLayerNormSingle Evaluator & ScheduleHoister Cache
// ============================================================================

struct AdaSingleWeights {
    dim: usize,
    out_dim: usize,
    w1: Vec<f32>, // [dim, 256]
    b1: Vec<f32>, // [dim]
    w2: Vec<f32>, // [dim, dim]
    b2: Vec<f32>, // [dim]
    wl: Vec<f32>, // [out_dim, dim]
    bl: Vec<f32>, // [out_dim]
}

impl AdaSingleWeights {
    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let w1 = st.read_f32_vec(&format!("{pfx}.emb.timestep_embedder.linear_1.weight"))?;
        let b1 = st.read_f32_vec(&format!("{pfx}.emb.timestep_embedder.linear_1.bias"))?;
        let w2 = st.read_f32_vec(&format!("{pfx}.emb.timestep_embedder.linear_2.weight"))?;
        let b2 = st.read_f32_vec(&format!("{pfx}.emb.timestep_embedder.linear_2.bias"))?;
        let wl = st.read_f32_vec(&format!("{pfx}.linear.weight"))?;
        let bl = st.read_f32_vec(&format!("{pfx}.linear.bias"))?;
        let dim = b1.len();
        let out_dim = bl.len();
        Ok(Self {
            dim,
            out_dim,
            w1,
            b1,
            w2,
            b2,
            wl,
            bl,
        })
    }

    /// Evaluates `(linear(silu(embedded_ts)), embedded_ts)` with exact BF16 intermediate rounding!
    fn eval_scalar(&self, ts_scaled: f32) -> (Vec<f32>, Vec<f32>) {
        let mut emb256 = [0.0f32; 256];
        for i in 0..128 {
            let freq = (-10000.0f32.ln() * (i as f32) / 128.0f32).exp();
            let ang = ts_scaled * freq;
            // `flip_sin_to_cos = True` + `.to(dtype=bf16)` (`model.py:96-97, 204`)
            emb256[i] = bf16::from_f32(ang.cos()).to_f32();
            emb256[128 + i] = bf16::from_f32(ang.sin()).to_f32();
        }

        let mut h1 = vec![0.0f32; self.dim];
        h1.par_iter_mut().enumerate().for_each(|(o, dst)| {
            let mut acc = self.b1[o];
            let wr = &self.w1[o * 256..(o + 1) * 256];
            for d in 0..256 {
                acc += emb256[d] * wr[d];
            }
            let b = bf16::from_f32(acc).to_f32();
            *dst = bf16::from_f32(b / (1.0 + (-b).exp())).to_f32();
        });

        let mut emb_ts = vec![0.0f32; self.dim];
        emb_ts.par_iter_mut().enumerate().for_each(|(o, dst)| {
            let mut acc = self.b2[o];
            let wr = &self.w2[o * self.dim..(o + 1) * self.dim];
            for d in 0..self.dim {
                acc += h1[d] * wr[d];
            }
            *dst = bf16::from_f32(acc).to_f32();
        });

        let silu_emb: Vec<f32> = emb_ts
            .iter()
            .map(|&v| bf16::from_f32(v / (1.0 + (-v).exp())).to_f32())
            .collect();

        let mut out = vec![0.0f32; self.out_dim];
        out.par_iter_mut().enumerate().for_each(|(o, dst)| {
            let mut acc = self.bl[o];
            let wr = &self.wl[o * self.dim..(o + 1) * self.dim];
            for d in 0..self.dim {
                acc += silu_emb[d] * wr[d];
            }
            *dst = bf16::from_f32(acc).to_f32();
        });

        (out, emb_ts)
    }
}

struct BlockAdaTables {
    v_ss: Vec<f32>,        // [9 * 4096]
    a_ss: Vec<f32>,        // [9 * 2048]
    v_prompt_ss: Vec<f32>, // [2 * 4096]
    a_prompt_ss: Vec<f32>, // [2 * 2048]
    ca_v_ss: Vec<f32>,     // [5 * 4096]
    ca_a_ss: Vec<f32>,     // [5 * 2048]
}

/// Pre-combined per-step modulation vector uploaded in ONE slice to GPU:
/// Per block `bi`:
/// - `v_ada` (`[14, 4096]`: `0..9` = `v_ss + v_ts`, `9..11` = `v_prompt_ss + v_pts`, `11..15` = `ca_v_ss[:4] + ca_v_ts`, `15` = `ca_v_ss[4] + ca_a2v_gate` -> 16 * 4096)
/// - `a_ada` (`[16, 2048]`: `0..9` = `a_ss + a_ts`, `9..11` = `a_prompt_ss + a_pts`, `11..15` = `ca_a_ss[:4] + ca_a_ts`, `15` = `ca_a_ss[4] + ca_v2a_gate`)
/// Plus output final `[2, 4096]` (`v_out_ss`) and `[2, 2048]` (`a_out_ss`)
const BLK_V_MOD_FLOATS: usize = 16 * LTX2_V_DIM; // 65,536
const BLK_A_MOD_FLOATS: usize = 16 * LTX2_A_DIM; // 32,768
const BLK_TOTAL_MOD_FLOATS: usize = BLK_V_MOD_FLOATS + BLK_A_MOD_FLOATS; // 98,304

struct AdaWeights {
    v_main: AdaSingleWeights,
    v_prompt: AdaSingleWeights,
    a_main: AdaSingleWeights,
    a_prompt: AdaSingleWeights,
    ca_v_ss: AdaSingleWeights,
    ca_a_ss: AdaSingleWeights,
    ca_a2v_g: AdaSingleWeights,
    ca_v2a_g: AdaSingleWeights,
    blocks: Vec<BlockAdaTables>,
    out_v_ss: Vec<f32>, // [2 * 4096]
    out_a_ss: Vec<f32>, // [2 * 2048]
}

impl AdaWeights {
    fn bytes(&self) -> usize {
        let mut floats = self.out_v_ss.capacity() + self.out_a_ss.capacity();
        for w in [
            &self.v_main,
            &self.v_prompt,
            &self.a_main,
            &self.a_prompt,
            &self.ca_v_ss,
            &self.ca_a_ss,
            &self.ca_a2v_g,
            &self.ca_v2a_g,
        ] {
            floats += w.w1.capacity()
                + w.b1.capacity()
                + w.w2.capacity()
                + w.b2.capacity()
                + w.wl.capacity()
                + w.bl.capacity();
        }
        for b in &self.blocks {
            floats += b.v_ss.capacity()
                + b.a_ss.capacity()
                + b.v_prompt_ss.capacity()
                + b.a_prompt_ss.capacity()
                + b.ca_v_ss.capacity()
                + b.ca_a_ss.capacity();
        }
        floats * size_of::<f32>()
    }

    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let v_main = AdaSingleWeights::load(st, &format!("{pfx}adaln_single"))?;
        let v_prompt = AdaSingleWeights::load(st, &format!("{pfx}prompt_adaln_single"))?;
        let a_main = AdaSingleWeights::load(st, &format!("{pfx}audio_adaln_single"))?;
        let a_prompt = AdaSingleWeights::load(st, &format!("{pfx}audio_prompt_adaln_single"))?;
        let ca_v_ss =
            AdaSingleWeights::load(st, &format!("{pfx}av_ca_video_scale_shift_adaln_single"))?;
        let ca_a_ss =
            AdaSingleWeights::load(st, &format!("{pfx}av_ca_audio_scale_shift_adaln_single"))?;
        let ca_a2v_g = AdaSingleWeights::load(st, &format!("{pfx}av_ca_a2v_gate_adaln_single"))?;
        let ca_v2a_g = AdaSingleWeights::load(st, &format!("{pfx}av_ca_v2a_gate_adaln_single"))?;

        let mut blocks = Vec::with_capacity(LTX2_NUM_LAYERS);
        for bi in 0..LTX2_NUM_LAYERS {
            let bp = format!("{pfx}transformer_blocks.{bi}");
            blocks.push(BlockAdaTables {
                v_ss: st.read_f32_vec(&format!("{bp}.scale_shift_table"))?,
                a_ss: st.read_f32_vec(&format!("{bp}.audio_scale_shift_table"))?,
                v_prompt_ss: st.read_f32_vec(&format!("{bp}.prompt_scale_shift_table"))?,
                a_prompt_ss: st.read_f32_vec(&format!("{bp}.audio_prompt_scale_shift_table"))?,
                ca_v_ss: st.read_f32_vec(&format!("{bp}.scale_shift_table_a2v_ca_video"))?,
                ca_a_ss: st.read_f32_vec(&format!("{bp}.scale_shift_table_a2v_ca_audio"))?,
            });
        }
        let out_v_ss = st.read_f32_vec(&format!("{pfx}scale_shift_table"))?;
        let out_a_ss = st.read_f32_vec(&format!("{pfx}audio_scale_shift_table"))?;

        let weights = Self {
            v_main,
            v_prompt,
            a_main,
            a_prompt,
            ca_v_ss,
            ca_a_ss,
            ca_a2v_g,
            ca_v2a_g,
            blocks,
            out_v_ss,
            out_a_ss,
        };
        HostRamPool::global().note_alloc(weights.bytes());
        Ok(weights)
    }

    #[inline]
    fn add_bf16(dst: &mut [f32], table: &[f32], ts: &[f32]) {
        for ((d, &tb), &t) in dst.iter_mut().zip(table.iter()).zip(ts.iter()) {
            let tb_b = bf16::from_f32(tb).to_f32();
            *d = bf16::from_f32(tb_b + t).to_f32();
        }
    }

    fn eval_pair(&self, v_sigma: f32, a_sigma: f32) -> Arc<AdaStep> {
        let v_ts_in = v_sigma * 1000.0;
        let a_ts_in = a_sigma * 1000.0;

        let (v_ts, v_emb) = self.v_main.eval_scalar(v_ts_in);
        let (v_pts, _) = self.v_prompt.eval_scalar(v_ts_in);
        let (a_ts, a_emb) = self.a_main.eval_scalar(a_ts_in);
        let (a_pts, _) = self.a_prompt.eval_scalar(a_ts_in);
        let (ca_v, _) = self.ca_v_ss.eval_scalar(v_ts_in);
        let (ca_a, _) = self.ca_a_ss.eval_scalar(a_ts_in);
        let (ca_a2v_g, _) = self.ca_a2v_g.eval_scalar(a_ts_in);
        let (ca_v2a_g, _) = self.ca_v2a_g.eval_scalar(v_ts_in);

        let mut all_blk = vec![0.0f32; LTX2_NUM_LAYERS * BLK_TOTAL_MOD_FLOATS];
        for (bi, bt) in self.blocks.iter().enumerate() {
            let dst = &mut all_blk[bi * BLK_TOTAL_MOD_FLOATS..(bi + 1) * BLK_TOTAL_MOD_FLOATS];
            let (dv, da) = dst.split_at_mut(BLK_V_MOD_FLOATS);

            Self::add_bf16(&mut dv[0..9 * LTX2_V_DIM], &bt.v_ss, &v_ts);
            Self::add_bf16(
                &mut dv[9 * LTX2_V_DIM..11 * LTX2_V_DIM],
                &bt.v_prompt_ss,
                &v_pts,
            );
            Self::add_bf16(
                &mut dv[11 * LTX2_V_DIM..15 * LTX2_V_DIM],
                &bt.ca_v_ss[0..4 * LTX2_V_DIM],
                &ca_v,
            );
            Self::add_bf16(
                &mut dv[15 * LTX2_V_DIM..16 * LTX2_V_DIM],
                &bt.ca_v_ss[4 * LTX2_V_DIM..],
                &ca_a2v_g,
            );

            Self::add_bf16(&mut da[0..9 * LTX2_A_DIM], &bt.a_ss, &a_ts);
            Self::add_bf16(
                &mut da[9 * LTX2_A_DIM..11 * LTX2_A_DIM],
                &bt.a_prompt_ss,
                &a_pts,
            );
            Self::add_bf16(
                &mut da[11 * LTX2_A_DIM..15 * LTX2_A_DIM],
                &bt.ca_a_ss[0..4 * LTX2_A_DIM],
                &ca_a,
            );
            Self::add_bf16(
                &mut da[15 * LTX2_A_DIM..16 * LTX2_A_DIM],
                &bt.ca_a_ss[4 * LTX2_A_DIM..],
                &ca_v2a_g,
            );
        }

        let mut v_final = vec![0.0f32; 2 * LTX2_V_DIM];
        Self::add_bf16(
            &mut v_final[0..LTX2_V_DIM],
            &self.out_v_ss[0..LTX2_V_DIM],
            &v_emb,
        );
        Self::add_bf16(
            &mut v_final[LTX2_V_DIM..2 * LTX2_V_DIM],
            &self.out_v_ss[LTX2_V_DIM..],
            &v_emb,
        );

        let mut a_final = vec![0.0f32; 2 * LTX2_A_DIM];
        Self::add_bf16(
            &mut a_final[0..LTX2_A_DIM],
            &self.out_a_ss[0..LTX2_A_DIM],
            &a_emb,
        );
        Self::add_bf16(
            &mut a_final[LTX2_A_DIM..2 * LTX2_A_DIM],
            &self.out_a_ss[LTX2_A_DIM..],
            &a_emb,
        );
        HostRamPool::global().note_alloc(ADA_STEP_BYTES);
        Arc::new(AdaStep {
            all_blk,
            v_final,
            a_final,
        })
    }
}

impl Drop for AdaWeights {
    fn drop(&mut self) {
        HostRamPool::global().note_free(self.bytes());
    }
}

const ADA_STEP_BYTES: usize =
    (LTX2_NUM_LAYERS * BLK_TOTAL_MOD_FLOATS + 2 * (LTX2_V_DIM + LTX2_A_DIM)) * size_of::<f32>();

struct AdaStep {
    all_blk: Vec<f32>,
    v_final: Vec<f32>,
    a_final: Vec<f32>,
}

impl Drop for AdaStep {
    fn drop(&mut self) {
        HostRamPool::global().note_free(ADA_STEP_BYTES);
    }
}

#[derive(Default)]
struct AdaCache {
    schedule: BTreeMap<u32, Arc<AdaStep>>,
    // A custom sampler may request a different pair on every call. Keep only the
    // latest pair for the other guidance lane or a repeated window.
    last: Option<((u32, u32), Arc<AdaStep>)>,
}

struct Ltx2AdaBank {
    source: DiskSourceStamp,
    weights: Mutex<Option<Arc<AdaWeights>>>,
    cache: Mutex<AdaCache>,
    precomputing: Mutex<()>,
    last_use: AtomicU64,
}

impl Ltx2AdaBank {
    fn shared(st: &SafetensorsFile) -> Result<Arc<Self>> {
        static BANKS: OnceLock<Mutex<HashMap<DiskSourceStamp, Weak<Ltx2AdaBank>>>> =
            OnceLock::new();
        let source = DiskSourceStamp::capture(st.path())?;
        let mut banks = BANKS.get_or_init(Default::default).lock().unwrap();
        banks.retain(|_, bank| bank.strong_count() > 0);
        if let Some(bank) = banks.get(&source).and_then(Weak::upgrade) {
            drop(banks);
            bank.weights(Some(st))?;
            return Ok(bank);
        }
        let pool = HostRamPool::global();
        let bank = Arc::new(Self {
            source: source.clone(),
            weights: Mutex::new(None),
            cache: Mutex::default(),
            precomputing: Mutex::new(()),
            last_use: AtomicU64::new(pool.next_tick()),
        });
        let holder: Arc<dyn HostRamReclaimer> = bank.clone();
        pool.register_holder(Arc::downgrade(&holder));
        banks.insert(source, Arc::downgrade(&bank));
        drop(banks);
        bank.weights(Some(st))?;
        Ok(bank)
    }

    fn weights(&self, initial: Option<&SafetensorsFile>) -> Result<Arc<AdaWeights>> {
        let mut slot = self.weights.lock().unwrap();
        if let Some(weights) = slot.as_ref() {
            return Ok(weights.clone());
        }
        self.source.verify()?;
        let reopened;
        let st = match initial {
            Some(st) => st,
            None => {
                reopened = SafetensorsFile::open(&self.source.canonical_path)?;
                &reopened
            }
        };
        let prefix = detect_key_prefix(st);
        let mut bytes = 0;
        for name in st.tensor_names() {
            let Some(key) = name.strip_prefix(prefix) else {
                continue;
            };
            if key.contains("adaln_single.") || key.contains("scale_shift_table") {
                bytes += st.meta(name)?.numel() * size_of::<f32>();
            }
        }
        HostRamPool::global().ensure_host_ram_budget(bytes, self.host_holder_id());
        let weights = Arc::new(AdaWeights::load(st, prefix)?);
        if initial.is_none() {
            HostRamPool::global().note_reload(weights.bytes());
        }
        *slot = Some(weights.clone());
        Ok(weights)
    }

    fn prehoist_sigmas(&self, sigmas: &[f32]) {
        // Ranks often submit the same schedule together. A second caller can
        // evaluate misses on demand rather than wait on a Rayon worker.
        let Ok(_building) = self.precomputing.try_lock() else {
            return;
        };
        let pool = HostRamPool::global();
        let mut keys: Vec<_> = sigmas
            .iter()
            .copied()
            .filter(|s| *s > 0.0)
            .map(f32::to_bits)
            .collect();
        keys.sort_unstable();
        keys.dedup();
        {
            let mut cache = self.cache.lock().unwrap();
            cache.last = None;
            cache.schedule.retain(|k, _| keys.binary_search(k).is_ok());
            keys.retain(|k| !cache.schedule.contains_key(k));
            if keys.is_empty() {
                return;
            }
        }
        // Precomputation is optional. Never reload evicted weights or displace
        // another model to populate a schedule ahead of demand.
        if pool.compute_tier2_shortfall(keys.len().saturating_mul(ADA_STEP_BYTES)) != 0 {
            return;
        }
        let Some(weights) = self.weights.lock().unwrap().clone() else {
            return;
        };
        let steps: Vec<_> = keys
            .into_par_iter()
            .map(|key| {
                let s = f32::from_bits(key);
                (key, weights.eval_pair(s, s))
            })
            .collect();
        if pool.over_budget_bytes() == 0 {
            self.cache.lock().unwrap().schedule.extend(steps);
        }
    }

    fn eval_or_get(&self, video: f32, audio: f32) -> Result<Arc<AdaStep>> {
        let pool = HostRamPool::global();
        self.last_use.store(pool.next_tick(), Ordering::Relaxed);
        let key = (video.to_bits(), audio.to_bits());
        {
            let cache = self.cache.lock().unwrap();
            if key.0 == key.1 {
                if let Some(step) = cache.schedule.get(&key.0) {
                    return Ok(step.clone());
                }
            }
            if let Some((_, step)) = cache.last.as_ref().filter(|(k, _)| *k == key) {
                return Ok(step.clone());
            }
        }
        let step = self.weights(None)?.eval_pair(video, audio);
        if pool.over_budget_bytes() == 0 {
            self.cache.lock().unwrap().last = Some((key, step.clone()));
        }
        Ok(step)
    }
}

impl HostRamReclaimer for Ltx2AdaBank {
    fn host_holder_id(&self) -> usize {
        self as *const Self as usize
    }
    fn last_used_tick(&self) -> u64 {
        self.last_use.load(Ordering::Relaxed)
    }
    fn registered_pinned_bytes(&self) -> usize {
        0
    }
    fn unregister_pinned_bytes(&self, _: usize) -> usize {
        0
    }
    fn is_active_in_dma(&self) -> bool {
        false
    }
    fn can_evict_to_disk(&self) -> bool {
        true
    }
    fn held_host_bytes(&self) -> usize {
        let weights = self
            .weights
            .try_lock()
            .ok()
            .and_then(|w| w.as_ref().map(|w| w.bytes()))
            .unwrap_or(0);
        let steps = self
            .cache
            .try_lock()
            .map(|c| c.schedule.len() + usize::from(c.last.is_some()))
            .unwrap_or(0);
        weights + steps * ADA_STEP_BYTES
    }
    fn discard_cached_results(&self, target: usize) -> usize {
        let Ok(mut cache) = self.cache.try_lock() else {
            return 0;
        };
        let mut freed = 0;
        if target > 0
            && cache
                .last
                .as_ref()
                .is_some_and(|(_, s)| Arc::strong_count(s) == 1)
        {
            cache.last = None;
            freed += ADA_STEP_BYTES;
        }
        cache.schedule.retain(|_, step| {
            if freed >= target || Arc::strong_count(step) > 1 {
                return true;
            }
            freed += ADA_STEP_BYTES;
            false
        });
        freed
    }
    fn evict_host_to_disk(&self, target: usize) -> usize {
        let Ok(mut slot) = self.weights.try_lock() else {
            return 0;
        };
        let Some(weights) = slot.as_ref() else {
            return 0;
        };
        if target == 0 || Arc::strong_count(weights) > 1 {
            return 0;
        }
        let bytes = weights.bytes();
        *slot = None;
        bytes
    }
}

// ============================================================================
// 48-Block `BasicAVTransformerBlock` Spec & Persistent `Ltx2AvEngine`
// ============================================================================

#[derive(Clone)]
struct SelfAttnSpec {
    qn_off: usize,
    kn_off: usize,
    qkv: LinearSpec,  // [3 * inner, dim]
    gate: LinearSpec, // [heads, dim]
    out: LinearSpec,  // [dim, inner]
}

#[derive(Clone)]
struct CrossAttnSpec {
    qn_off: usize,
    kn_off: usize,
    to_q: LinearSpec,  // [inner, q_dim]
    to_kv: LinearSpec, // [2 * inner, kv_dim]
    gate: LinearSpec,  // [heads, q_dim]
    out: LinearSpec,   // [q_dim, inner]
}

#[derive(Clone)]
struct Ltx2BlockSpec {
    v_attn1: SelfAttnSpec,
    v_attn2: CrossAttnSpec,
    a_attn1: SelfAttnSpec,
    a_attn2: CrossAttnSpec,
    a2v_attn: CrossAttnSpec,
    v2a_attn: CrossAttnSpec,
    v_ff0: LinearSpec,
    v_ff2: LinearSpec,
    a_ff0: LinearSpec,
    a_ff2: LinearSpec,
}

fn pack_self_attn(st: &SafetensorsFile, pfx: &str, b: &mut impl BlobSink) -> Result<SelfAttnSpec> {
    let qn_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.q_norm.weight"))?);
    let kn_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.k_norm.weight"))?);
    let qkv = pack_combined_linears(
        st,
        &[
            &format!("{pfx}.to_q"),
            &format!("{pfx}.to_k"),
            &format!("{pfx}.to_v"),
        ],
        DType::BF16,
        b,
    )?;
    let gate = pack_linear(st, &format!("{pfx}.to_gate_logits"), DType::BF16, None, b)?;
    let out = pack_linear(st, &format!("{pfx}.to_out.0"), DType::BF16, None, b)?;
    Ok(SelfAttnSpec {
        qn_off,
        kn_off,
        qkv,
        gate,
        out,
    })
}

fn pack_cross_attn(
    st: &SafetensorsFile,
    pfx: &str,
    b: &mut impl BlobSink,
) -> Result<CrossAttnSpec> {
    let qn_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.q_norm.weight"))?);
    let kn_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.k_norm.weight"))?);
    let to_q = pack_linear(st, &format!("{pfx}.to_q"), DType::BF16, None, b)?;
    let to_kv = pack_combined_linears(
        st,
        &[&format!("{pfx}.to_k"), &format!("{pfx}.to_v")],
        DType::BF16,
        b,
    )?;
    let gate = pack_linear(st, &format!("{pfx}.to_gate_logits"), DType::BF16, None, b)?;
    let out = pack_linear(st, &format!("{pfx}.to_out.0"), DType::BF16, None, b)?;
    Ok(CrossAttnSpec {
        qn_off,
        kn_off,
        to_q,
        to_kv,
        gate,
        out,
    })
}

fn estimate_self_attn_bytes(st: &SafetensorsFile, pfx: &str) -> Result<usize> {
    Ok(
        estimate_packed_linear_bytes(st, &format!("{pfx}.to_q"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_k"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_v"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_gate_logits"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_out.0"), DType::BF16)?
            + 65536,
    )
}

fn estimate_cross_attn_bytes(st: &SafetensorsFile, pfx: &str) -> Result<usize> {
    Ok(
        estimate_packed_linear_bytes(st, &format!("{pfx}.to_q"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_k"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_v"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_gate_logits"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.to_out.0"), DType::BF16)?
            + 65536,
    )
}

fn estimate_ltx2_block_bytes(st: &SafetensorsFile, key_pfx: &str, bi: usize) -> Result<usize> {
    let bp = format!("{key_pfx}transformer_blocks.{bi}");
    Ok(estimate_self_attn_bytes(st, &format!("{bp}.attn1"))?
        + estimate_cross_attn_bytes(st, &format!("{bp}.attn2"))?
        + estimate_self_attn_bytes(st, &format!("{bp}.audio_attn1"))?
        + estimate_cross_attn_bytes(st, &format!("{bp}.audio_attn2"))?
        + estimate_cross_attn_bytes(st, &format!("{bp}.audio_to_video_attn"))?
        + estimate_cross_attn_bytes(st, &format!("{bp}.video_to_audio_attn"))?
        + estimate_packed_linear_bytes(st, &format!("{bp}.ff.net.0.proj"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.ff.net.2"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.audio_ff.net.0.proj"), DType::BF16)?
        + estimate_packed_linear_bytes(st, &format!("{bp}.audio_ff.net.2"), DType::BF16)?
        + (4 << 20))
}

fn pack_ltx2_block(
    st: &SafetensorsFile,
    key_pfx: &str,
    bi: usize,
    b: &mut impl BlobSink,
) -> Result<Ltx2BlockSpec> {
    let bp = format!("{key_pfx}transformer_blocks.{bi}");
    Ok(Ltx2BlockSpec {
        v_attn1: pack_self_attn(st, &format!("{bp}.attn1"), b)?,
        v_attn2: pack_cross_attn(st, &format!("{bp}.attn2"), b)?,
        a_attn1: pack_self_attn(st, &format!("{bp}.audio_attn1"), b)?,
        a_attn2: pack_cross_attn(st, &format!("{bp}.audio_attn2"), b)?,
        a2v_attn: pack_cross_attn(st, &format!("{bp}.audio_to_video_attn"), b)?,
        v2a_attn: pack_cross_attn(st, &format!("{bp}.video_to_audio_attn"), b)?,
        v_ff0: pack_linear(st, &format!("{bp}.ff.net.0.proj"), DType::BF16, None, b)?,
        v_ff2: pack_linear(st, &format!("{bp}.ff.net.2"), DType::BF16, None, b)?,
        a_ff0: pack_linear(
            st,
            &format!("{bp}.audio_ff.net.0.proj"),
            DType::BF16,
            None,
            b,
        )?,
        a_ff2: pack_linear(st, &format!("{bp}.audio_ff.net.2"), DType::BF16, None, b)?,
    })
}

/// The part of one velocity evaluation `run_core_phase` runs.
#[derive(Clone, Copy)]
enum CorePhase {
    /// Projects one lane's patches into its token streams.
    Enter(usize),
    /// Runs every block for every lane.
    Blocks,
    /// Applies the output layers to one lane's token streams.
    Exit(usize),
}

/// One sample of a batched velocity evaluation: its text context and device buffers.
pub struct Ltx2Lane<'a> {
    pub v_ctx_bf16: &'a [u8],
    pub a_ctx_bf16: &'a [u8],
    pub vx_dev: *const c_void,
    pub ax_dev: *const c_void,
    pub out_vx_dev: *mut c_void,
    pub out_ax_dev: *mut c_void,
}

#[derive(Clone)]
struct Ltx2Workspace {
    /// Batch lanes the layout has room for.
    lanes: usize,
    /// Start of the per-sample state of lane 1; lane `w` follows at `(w - 1) * lane_stride`.
    lane_base: usize,
    lane_stride: usize,
    cap_v: usize,
    cap_a: usize,
    cap_ctx: usize,
    max_hook_rank: usize,
    off_vx: usize,
    off_ax: usize,
    off_v_ctx: usize,
    off_a_ctx: usize,
    off_norm_v: usize,
    off_norm_a: usize,
    off_ax_norm3: usize,
    off_ctx_mod: usize,
    off_q: usize,
    off_k: usize,
    off_v: usize,
    off_qkv_or_ff: usize,
    off_attn_out: usize,
    off_gate: usize,
    off_zero_seg: usize,
    off_v_pe_cos: usize,
    off_v_pe_sin: usize,
    off_a_pe_cos: usize,
    off_a_pe_sin: usize,
    off_vc_pe_cos: usize,
    off_vc_pe_sin: usize,
    off_ac_pe_cos: usize,
    off_ac_pe_sin: usize,
    off_step_mods: usize,
    off_step_mods_bf16: usize,
    off_qi8: usize,
    off_rsc: usize,
    off_ci32: usize,
    off_act: usize,
    off_io_f32: usize,
    off_hook_mid: usize,
    total_bytes: usize,
}

impl Ltx2Workspace {
    /// The layout batch lane `lane` runs with: shared scratch and tables, its own token
    /// streams and contexts.
    fn for_lane(&self, lane: usize) -> Self {
        let mut l = self.clone();
        if lane > 0 {
            let shift = self.lane_base + (lane - 1) * self.lane_stride;
            l.off_vx += shift;
            l.off_ax += shift;
            l.off_v_ctx += shift;
            l.off_a_ctx += shift;
        }
        l
    }

    fn plan(
        cap_v: usize,
        cap_a: usize,
        cap_ctx: usize,
        max_hook_rank: usize,
        lanes: usize,
        attn_cfg: &AttentionConfig,
    ) -> Self {
        let align = |x: usize| (x + 255) & !255;
        let lanes = lanes.max(1);
        let max_tok = cap_v.max(cap_a).max(cap_ctx);
        let hook_rank = max_hook_rank.max(64);
        let _ = attn_cfg;
        let cutlass_or_i32 = if has_cutlass_int8() {
            48 << 20
        } else {
            (max_tok * LTX2_V_FF * 4).max(48 << 20)
        };
        let shared_scratch = cutlass_or_i32;

        let off_vx = 0usize;
        let off_ax = align(off_vx + cap_v * LTX2_V_DIM * 2);
        let off_v_ctx = align(off_ax + cap_a * LTX2_A_DIM * 2);
        let off_a_ctx = align(off_v_ctx + cap_ctx * LTX2_V_DIM * 2);
        let off_norm_v = align(off_a_ctx + cap_ctx * LTX2_A_DIM * 2);
        let off_norm_a = align(off_norm_v + cap_v * LTX2_V_DIM * 2);
        let off_ax_norm3 = align(off_norm_a + cap_a * LTX2_A_DIM * 2);
        let off_ctx_mod = align(off_ax_norm3 + cap_a * LTX2_A_DIM * 2);
        let off_q = align(off_ctx_mod + cap_ctx * LTX2_V_DIM * 2);
        let off_k = align(off_q + max_tok * LTX2_V_DIM * 2);
        let off_v = align(off_k + max_tok * LTX2_V_DIM * 2);
        let off_qkv_or_ff = align(off_v + max_tok * LTX2_V_DIM * 2); // [max_tok, 16384] BF16
        let off_attn_out = align(off_qkv_or_ff + max_tok * LTX2_V_FF * 2);
        let off_gate = align(off_attn_out + max_tok * LTX2_V_DIM * 2);
        let off_zero_seg = align(off_gate + max_tok * 32 * 2);
        let off_v_pe_cos = align(off_zero_seg + max_tok * 4);
        let off_v_pe_sin = align(off_v_pe_cos + cap_v * (LTX2_V_DIM / 2) * 4);
        let off_a_pe_cos = align(off_v_pe_sin + cap_v * (LTX2_V_DIM / 2) * 4);
        let off_a_pe_sin = align(off_a_pe_cos + cap_a * (LTX2_A_DIM / 2) * 4);
        let off_vc_pe_cos = align(off_a_pe_sin + cap_a * (LTX2_A_DIM / 2) * 4);
        let off_vc_pe_sin = align(off_vc_pe_cos + cap_v * (LTX2_A_DIM / 2) * 4);
        let off_ac_pe_cos = align(off_vc_pe_sin + cap_v * (LTX2_A_DIM / 2) * 4);
        let off_ac_pe_sin = align(off_ac_pe_cos + cap_a * (LTX2_A_DIM / 2) * 4);
        let off_step_mods = align(off_ac_pe_sin + cap_a * (LTX2_A_DIM / 2) * 4);
        let off_step_mods_bf16 =
            align(off_step_mods + (LTX2_NUM_LAYERS * BLK_TOTAL_MOD_FLOATS + 8 * LTX2_V_DIM) * 4);
        let off_qi8 = align(off_step_mods_bf16 + LTX2_NUM_LAYERS * BLK_TOTAL_MOD_FLOATS * 2);
        let off_rsc = align(off_qi8 + max_tok * LTX2_V_FF);
        let off_ci32 = align(off_rsc + max_tok * 4);
        let off_act = align(off_ci32 + shared_scratch);
        let off_io_f32 = align(off_act + max_tok * (3 * LTX2_V_FF + LTX2_V_FF) * 2 + 4096);
        let off_hook_mid = align(off_io_f32 + max_tok * LTX2_V_IN_CH * 4 * 2);
        // The token streams and contexts are the only state a sample keeps between blocks, so
        // each lane after the first gets its own copy of `[off_vx, off_norm_v)` past the shared
        // scratch.
        let lane_base = align(off_hook_mid + max_tok * hook_rank * 2);
        let lane_stride = off_norm_v;
        let total_bytes = lane_base + (lanes - 1) * lane_stride;

        Self {
            lanes,
            lane_base,
            lane_stride,
            cap_v,
            cap_a,
            cap_ctx,
            max_hook_rank: hook_rank,
            off_vx,
            off_ax,
            off_v_ctx,
            off_a_ctx,
            off_norm_v,
            off_norm_a,
            off_ax_norm3,
            off_ctx_mod,
            off_q,
            off_k,
            off_v,
            off_qkv_or_ff,
            off_attn_out,
            off_gate,
            off_zero_seg,
            off_v_pe_cos,
            off_v_pe_sin,
            off_a_pe_cos,
            off_a_pe_sin,
            off_vc_pe_cos,
            off_vc_pe_sin,
            off_ac_pe_cos,
            off_ac_pe_sin,
            off_step_mods,
            off_step_mods_bf16,
            off_qi8,
            off_rsc,
            off_ci32,
            off_act,
            off_io_f32,
            off_hook_mid,
            total_bytes,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Ltx2SampleOptions {
    pub attn: AttentionConfig,
    pub step_cache: Option<StepCacheConfig>,
    pub context_windows: Option<ContextWindowConfig>,
    pub frame_rate: f32,
    pub custom_sigmas: Option<Vec<f32>>,
}

pub struct Ltx2SampleResult {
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

/// Pure single-step conditioning payload passed into `Ltx2AvModel` via `DiffusionVelocityModel` / `CFGGuider`.
pub struct Ltx2Cond<'a> {
    pub v_ctx_bf16: &'a [u8],
    pub a_ctx_bf16: &'a [u8],
    pub ctx_tok: usize,
    pub vid_f: usize,
    pub vid_h: usize,
    pub vid_w: usize,
    pub aud_t: usize,
    pub frame_rate: f32,
    pub attn: AttentionConfig,
}

/// Pure 48-layer `LTXAVModel` diffusion velocity operator, cleanly separated from `CFGGuider` & samplers.
pub struct Ltx2AvModel {
    backend: Arc<CudaBackend>,
    ckpt_path: PathBuf,
    ada_bank: Arc<Ltx2AdaBank>,
    head: BlockStreamer,
    parked: bool,
    v_patch_proj: LinearSpec,
    a_patch_proj: LinearSpec,
    v_proj_out: LinearSpec,
    a_proj_out: LinearSpec,
    kf_abs_pos_off: Option<usize>,
    specs: Vec<Ltx2BlockSpec>,
    streamer: BlockStreamer,
    hook_targets: Vec<LayerTargetDesc>,
    hook_rt: Option<AdapterHookRuntime>,
    ws: VmmAllocation,
    wsl: Ltx2Workspace,
    prewarmed_shapes: Vec<(usize, usize, usize)>,
    warmed_graph_sigs: Vec<u64>,
    cached_rope_key: Option<(usize, usize, usize, usize, u32, usize, usize, usize, usize)>,
    cached_ctx_key: Option<(u64, u64, usize)>,
    /// Most batch lanes one call has asked for; the workspace keeps room for that many.
    want_lanes: usize,
    ext_in_ev: GpuEvent,
    ext_out_ev: GpuEvent,
    load_s: f64,
}

unsafe impl Send for Ltx2AvModel {}

/// Backwards-compatible alias preserving `Ltx2AvEngine` callers.
pub type Ltx2AvEngine = Ltx2AvModel;

impl Ltx2AvModel {
    pub fn load(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        init_v_tok: usize,
        init_a_tok: usize,
        init_ctx_tok: usize,
        attn_cfg: &AttentionConfig,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let path_buf = ckpt_path.as_ref().to_path_buf();
        let st = SafetensorsFile::open(&path_buf)?;
        Self::load_from_st(
            backend,
            &st,
            path_buf,
            init_v_tok,
            init_a_tok,
            init_ctx_tok,
            attn_cfg,
            t0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_from_st(
        backend: &Arc<CudaBackend>,
        st: &SafetensorsFile,
        path_buf: PathBuf,
        init_v_tok: usize,
        init_a_tok: usize,
        init_ctx_tok: usize,
        attn_cfg: &AttentionConfig,
        t0: Instant,
    ) -> Result<Self> {
        let key_pfx = detect_key_prefix(st);

        let ada_bank = Ltx2AdaBank::shared(st)?;

        let projections = [
            "patchify_proj",
            "audio_patchify_proj",
            "proj_out",
            "audio_proj_out",
        ]
        .map(|name| format!("{key_pfx}{name}"));
        let mut head_bytes = 0;
        for name in &projections {
            head_bytes += estimate_packed_linear_bytes(st, name, DType::BF16)?;
        }
        let kf_key = format!("{key_pfx}keyframes_abs_pos_embedding");
        if st.contains(&kf_key) {
            head_bytes += (st.meta(&kf_key)?.numel() * 2).next_multiple_of(256);
        }
        let (mut heads, head) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "ltx2.head",
            &[head_bytes],
            0,
            move |st, _, writer| {
                let [v_in, a_in, v_out, a_out] = projections
                    .each_ref()
                    .map(|name| pack_linear(st, name, DType::BF16, None, writer));
                let kf = if st.contains(&kf_key) {
                    Some(writer.push_aligned(&st.read_bf16_bytes(&kf_key)?))
                } else {
                    None
                };
                Ok((v_in?, a_in?, v_out?, a_out?, kf))
            },
        )?;
        let (v_patch_proj, a_patch_proj, v_proj_out, a_proj_out, kf_abs_pos_off) =
            heads.pop().unwrap();

        let wsl = Ltx2Workspace::plan(
            init_v_tok.max(1024),
            init_a_tok.max(128),
            init_ctx_tok.max(1024),
            64,
            1,
            attn_cfg,
        );
        let ws = VmmAllocation::alloc(backend, wsl.total_bytes)?;
        unsafe {
            dinkster_hal::memset_async(
                ws.ptr_offset(wsl.off_zero_seg),
                0,
                wsl.off_v_pe_cos - wsl.off_zero_seg,
                backend.compute_stream(),
            )?;
        }

        let mut block_caps = Vec::with_capacity(LTX2_NUM_LAYERS);
        for bi in 0..LTX2_NUM_LAYERS {
            block_caps.push(estimate_ltx2_block_bytes(st, key_pfx, bi)?);
        }

        let (specs, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            st.path(),
            "ltx2.blocks",
            &block_caps,
            32 << 20,
            move |st, bi, writer| pack_ltx2_block(st, key_pfx, bi, writer),
        )
        .context("Failed to stream-build LTX-2.5 22B AV blocks")?;

        let mut hook_targets = Vec::with_capacity(LTX2_NUM_LAYERS * 26);
        for bi in 0..LTX2_NUM_LAYERS {
            let bp = format!("{key_pfx}transformer_blocks.{bi}");
            let push_self =
                |v: &mut Vec<LayerTargetDesc>, tag: &str, pfx: &str, dim: usize, heads: usize| {
                    v.push(LayerTargetDesc::fused_siblings(
                        format!("blk.{bi}.{tag}.qkv"),
                        vec![
                            (format!("{pfx}.to_q"), dim),
                            (format!("{pfx}.to_k"), dim),
                            (format!("{pfx}.to_v"), dim),
                        ],
                        dim,
                    ));
                    v.push(LayerTargetDesc::single(
                        format!("blk.{bi}.{tag}.gate"),
                        format!("{pfx}.to_gate_logits"),
                        dim,
                        heads,
                        false,
                    ));
                    v.push(LayerTargetDesc::single(
                        format!("blk.{bi}.{tag}.out"),
                        format!("{pfx}.to_out.0"),
                        dim,
                        dim,
                        false,
                    ));
                };
            let push_cross = |v: &mut Vec<LayerTargetDesc>,
                              tag: &str,
                              pfx: &str,
                              q_dim: usize,
                              kv_dim: usize,
                              inner: usize,
                              heads: usize| {
                v.push(LayerTargetDesc::single(
                    format!("blk.{bi}.{tag}.to_q"),
                    format!("{pfx}.to_q"),
                    q_dim,
                    inner,
                    false,
                ));
                v.push(LayerTargetDesc::fused_siblings(
                    format!("blk.{bi}.{tag}.to_kv"),
                    vec![
                        (format!("{pfx}.to_k"), inner),
                        (format!("{pfx}.to_v"), inner),
                    ],
                    kv_dim,
                ));
                v.push(LayerTargetDesc::single(
                    format!("blk.{bi}.{tag}.gate"),
                    format!("{pfx}.to_gate_logits"),
                    q_dim,
                    heads,
                    false,
                ));
                v.push(LayerTargetDesc::single(
                    format!("blk.{bi}.{tag}.out"),
                    format!("{pfx}.to_out.0"),
                    inner,
                    q_dim,
                    false,
                ));
            };
            push_self(
                &mut hook_targets,
                "v_attn1",
                &format!("{bp}.attn1"),
                LTX2_V_DIM,
                LTX2_V_HEADS,
            );
            push_cross(
                &mut hook_targets,
                "v_attn2",
                &format!("{bp}.attn2"),
                LTX2_V_DIM,
                LTX2_V_DIM,
                LTX2_V_DIM,
                LTX2_V_HEADS,
            );
            push_self(
                &mut hook_targets,
                "a_attn1",
                &format!("{bp}.audio_attn1"),
                LTX2_A_DIM,
                LTX2_A_HEADS,
            );
            push_cross(
                &mut hook_targets,
                "a_attn2",
                &format!("{bp}.audio_attn2"),
                LTX2_A_DIM,
                LTX2_A_DIM,
                LTX2_A_DIM,
                LTX2_A_HEADS,
            );
            push_cross(
                &mut hook_targets,
                "a2v_attn",
                &format!("{bp}.audio_to_video_attn"),
                LTX2_V_DIM,
                LTX2_A_DIM,
                LTX2_A_DIM,
                LTX2_A_HEADS,
            );
            push_cross(
                &mut hook_targets,
                "v2a_attn",
                &format!("{bp}.video_to_audio_attn"),
                LTX2_A_DIM,
                LTX2_V_DIM,
                LTX2_A_DIM,
                LTX2_A_HEADS,
            );
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.v_ff0"),
                format!("{bp}.ff.net.0.proj"),
                LTX2_V_DIM,
                LTX2_V_FF,
                false,
            ));
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.v_ff2"),
                format!("{bp}.ff.net.2"),
                LTX2_V_FF,
                LTX2_V_DIM,
                false,
            ));
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.a_ff0"),
                format!("{bp}.audio_ff.net.0.proj"),
                LTX2_A_DIM,
                LTX2_A_FF,
                false,
            ));
            hook_targets.push(LayerTargetDesc::single(
                format!("blk.{bi}.a_ff2"),
                format!("{bp}.audio_ff.net.2"),
                LTX2_A_FF,
                LTX2_A_DIM,
                false,
            ));
        }

        let ext_in_ev = GpuEvent::new()?;
        let ext_out_ev = GpuEvent::new()?;

        backend.sync_all()?;
        let load_s = t0.elapsed().as_secs_f64();

        Ok(Self {
            backend: Arc::clone(backend),
            ckpt_path: path_buf,
            ada_bank,
            head,
            parked: false,
            v_patch_proj,
            a_patch_proj,
            v_proj_out,
            a_proj_out,
            kf_abs_pos_off,
            specs,
            streamer,
            hook_targets,
            hook_rt: None,
            ws,
            wsl,
            prewarmed_shapes: Vec::new(),
            warmed_graph_sigs: Vec::new(),
            cached_rope_key: None,
            cached_ctx_key: None,
            want_lanes: 1,
            ext_in_ev,
            ext_out_ev,
            load_s,
        })
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    pub fn ckpt_path(&self) -> &Path {
        &self.ckpt_path
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        let hook_bytes = self
            .hook_rt
            .as_ref()
            .map(|h| h.exact_footprint(0).fixed_resident_bytes)
            .unwrap_or(0);
        self.head.mapped_vmm_bytes()
            + self.streamer.mapped_vmm_bytes()
            + self.ws.mapped_bytes()
            + hook_bytes
    }

    pub fn exact_footprint(&self, scratch_override_bytes: Option<usize>) -> ExactFootprint {
        let hook_bytes = self
            .hook_rt
            .as_ref()
            .map(|h| h.exact_footprint(0).fixed_resident_bytes)
            .unwrap_or(0);
        ExactFootprint::new(
            "ltx2_av_engine",
            self.head.block_caps_bytes()[0] + hook_bytes,
            scratch_override_bytes.unwrap_or(self.wsl.total_bytes),
            self.streamer.block_caps_bytes().to_vec(),
        )
    }

    pub fn attach_adapter_hooks(&mut self, hooks: Vec<AdapterHookSpec>) -> Result<usize> {
        self.warmed_graph_sigs.clear();
        self.cached_ctx_key = None;
        self.cached_rope_key = None;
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
            self.hook_rt = None;
            self.warmed_graph_sigs.clear();
            self.cached_ctx_key = None;
            self.cached_rope_key = None;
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
        let Some(ref mut rt) = self.hook_rt else {
            return Ok(0);
        };
        rt.update_step_scales(curr_sigma, max_sigma, b_lanes, lane_mult_overrides)
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    pub fn prehoist_sigmas(&mut self, sigmas: &[f32]) {
        self.ada_bank.prehoist_sigmas(sigmas);
    }

    pub fn preprocess_text(
        &self,
        raw_context_f32: &[f32],
        t_in: usize,
    ) -> Result<(Vec<u8>, Vec<u8>, usize)> {
        preprocess_ltx2_text_embeds(&self.backend, &self.ckpt_path, raw_context_f32, t_in)
    }

    /// Park-aware 8-layer LTX-2.5 text connector preprocessing: temporarily parks the 48-layer DiT
    /// if free VMM headroom is below `2.5 GiB`, runs the text connector on GPU, drops all connector
    /// VMM, and resumes `BlockStreamer` cleanly under tight 16-24 GiB budgets!
    pub fn preprocess_text_park_aware(
        &mut self,
        raw_context_f32: &[f32],
        t_in: usize,
    ) -> Result<(Vec<u8>, Vec<u8>, usize)> {
        let avail = self
            .backend
            .vram_budget_bytes()
            .saturating_sub(self.backend.allocated_vram_bytes())
            .min(self.backend.free_hardware_vram_bytes());
        let temp_park = !self.parked && avail < (2560 << 20);
        if temp_park {
            self.park_to_host()?;
        }
        let res = self.preprocess_text(raw_context_f32, t_in);
        if temp_park {
            let ws_headroom = self.wsl.total_bytes.max(256 << 20);
            self.resume_on_gpu(ws_headroom)?;
        }
        res
    }

    fn ensure_capacity(
        &mut self,
        v_tok: usize,
        a_tok: usize,
        ctx_tok: usize,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        let req_hook_rank = self
            .hook_rt
            .as_ref()
            .map(|h| h.max_rank_sum())
            .unwrap_or(64);
        let fits = !self.ws.is_unmapped()
            && v_tok <= self.wsl.cap_v
            && a_tok <= self.wsl.cap_a
            && ctx_tok <= self.wsl.cap_ctx
            && req_hook_rank <= self.wsl.max_hook_rank
            && self.want_lanes <= self.wsl.lanes;
        // While weights stream the workspace follows the shape in hand.
        let streaming = self.streamer.streams_weights();
        let exact = Ltx2Workspace::plan(
            v_tok,
            a_tok,
            ctx_tok,
            req_hook_rank.max(self.wsl.max_hook_rank).max(256),
            self.want_lanes.max(self.wsl.lanes),
            attn_cfg,
        );
        let oversized = self
            .streamer
            .workspace_is_oversized(exact.total_bytes, self.wsl.total_bytes);
        if fits && !oversized {
            return Ok(());
        }
        self.backend.sync_all()?;
        self.streamer.invalidate_graphs();
        self.prewarmed_shapes.clear();
        self.warmed_graph_sigs.clear();
        self.cached_rope_key = None;
        self.cached_ctx_key = None;
        let new_wsl = if streaming {
            exact
        } else {
            Ltx2Workspace::plan(
                v_tok.max(self.wsl.cap_v),
                a_tok.max(self.wsl.cap_a),
                ctx_tok.max(self.wsl.cap_ctx),
                req_hook_rank.max(self.wsl.max_hook_rank).max(256),
                self.want_lanes.max(self.wsl.lanes),
                attn_cfg,
            )
        };
        self.streamer
            .remap_workspace(&mut self.ws, new_wsl.total_bytes)?;
        unsafe {
            dinkster_hal::memset_async(
                self.ws.ptr_offset(new_wsl.off_zero_seg),
                0,
                new_wsl.off_v_pe_cos - new_wsl.off_zero_seg,
                self.backend.compute_stream(),
            )?;
        }
        self.wsl = new_wsl;
        Ok(())
    }

    fn ensure_prewarmed(
        &mut self,
        v_tok: usize,
        a_tok: usize,
        ctx_tok: usize,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        let key = (v_tok, a_tok, ctx_tok);
        if self.prewarmed_shapes.contains(&key) {
            return Ok(());
        }
        let scratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        };
        if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
            let sp = &self.specs[0];
            let max_tok = self.wsl.cap_v.max(self.wsl.cap_a).max(self.wsl.cap_ctx);
            unsafe {
                // Disjoint `[max_tok, LTX2_V_FF]` BF16 region inside `off_act` (`4 * max_tok * LTX2_V_FF * 2` bytes)
                // so wide projections (`qkv` 12288, `to_kv` 8192, `v_ff0` 16384) never overflow `off_attn_out` into `off_zero_seg`.
                let dummy_out_wide = (self.ws.ptr_offset(self.wsl.off_act) as *mut u8)
                    .add(2 * max_tok * LTX2_V_FF * 2)
                    as *mut c_void;
                dinkster_hal::memset_async(
                    self.ws.as_mut_ptr(),
                    0,
                    self.wsl.off_zero_seg,
                    self.backend.compute_stream(),
                )?;
                dinkster_hal::memset_async(
                    self.ws.ptr_offset(self.wsl.off_step_mods_bf16),
                    0,
                    LTX2_NUM_LAYERS * BLK_TOTAL_MOD_FLOATS * 2,
                    self.backend.compute_stream(),
                )?;
                // Prewarm 100% of `EpilogueMode::None` AND `EpilogueMode::UniformGateBf16` CUTLASS/cuBLASLt kernels
                // AND exact `(lq, lk, hd)` FlashAttention-2 (including small-`lq` Split-KV) outside CUgraph capture!
                for (lin, m, act) in [
                    (&sp.v_attn1.qkv, v_tok, InputAct::None),
                    (&sp.v_attn1.gate, v_tok, InputAct::None),
                    (&sp.v_attn1.out, v_tok, InputAct::None),
                    (&sp.v_attn2.to_q, v_tok, InputAct::None),
                    (&sp.v_attn2.to_kv, ctx_tok, InputAct::None),
                    (&sp.v_attn2.gate, v_tok, InputAct::None),
                    (&sp.v_attn2.out, v_tok, InputAct::None),
                    (&sp.v_ff0, v_tok, InputAct::None),
                    (&sp.v_ff2, v_tok, InputAct::GeluTanh),
                    (&sp.a_attn1.qkv, a_tok.max(1), InputAct::None),
                    (&sp.a_attn1.gate, a_tok.max(1), InputAct::None),
                    (&sp.a_attn1.out, a_tok.max(1), InputAct::None),
                    (&sp.a_attn2.to_q, a_tok.max(1), InputAct::None),
                    (&sp.a_attn2.to_kv, ctx_tok, InputAct::None),
                    (&sp.a_attn2.gate, a_tok.max(1), InputAct::None),
                    (&sp.a_attn2.out, a_tok.max(1), InputAct::None),
                    (&sp.a_ff0, a_tok.max(1), InputAct::None),
                    (&sp.a_ff2, a_tok.max(1), InputAct::GeluTanh),
                    (&sp.a2v_attn.to_q, v_tok, InputAct::None),
                    (&sp.a2v_attn.to_kv, a_tok.max(1), InputAct::None),
                    (&sp.a2v_attn.gate, v_tok, InputAct::None),
                    (&sp.a2v_attn.out, v_tok, InputAct::None),
                    (&sp.v2a_attn.to_q, a_tok.max(1), InputAct::None),
                    (&sp.v2a_attn.to_kv, v_tok, InputAct::None),
                    (&sp.v2a_attn.gate, a_tok.max(1), InputAct::None),
                    (&sp.v2a_attn.out, a_tok.max(1), InputAct::None),
                ] {
                    prewarm_linear_exec(
                        &self.backend,
                        lin,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_qkv_or_ff),
                        m,
                        DType::BF16,
                        act,
                        std::ptr::null(),
                        dummy_out_wide,
                        &scratch,
                    )?;
                }
                let dummy_gate_bf16 = self.ws.ptr_offset(self.wsl.off_step_mods_bf16) as *const f32;
                for (lin, m, act) in [
                    (&sp.v_attn1.out, v_tok, InputAct::None),
                    (&sp.v_attn2.out, v_tok, InputAct::None),
                    (&sp.a2v_attn.out, v_tok, InputAct::None),
                    (&sp.v_ff2, v_tok, InputAct::GeluTanh),
                    (&sp.a_attn1.out, a_tok.max(1), InputAct::None),
                    (&sp.a_attn2.out, a_tok.max(1), InputAct::None),
                    (&sp.v2a_attn.out, a_tok.max(1), InputAct::None),
                    (&sp.a_ff2, a_tok.max(1), InputAct::GeluTanh),
                ] {
                    exec_linear(
                        &self.backend,
                        lin,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_qkv_or_ff),
                        m,
                        DType::BF16,
                        act,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::UniformGateBf16,
                        dummy_out_wide,
                        dummy_gate_bf16,
                        std::ptr::null(),
                        dummy_out_wide,
                        &scratch,
                    )?;
                }
                let attn_shapes = [
                    (v_tok.max(1), v_tok.max(1), 128usize),
                    (v_tok.max(1), ctx_tok.max(1), 128),
                    (a_tok.max(1), a_tok.max(1), 64),
                    (a_tok.max(1), ctx_tok.max(1), 64),
                    (v_tok.max(1), a_tok.max(1), 64),
                    (a_tok.max(1), v_tok.max(1), 64),
                ];
                let _ = attn_cfg;
                for (lq, lk, hd) in attn_shapes {
                    let _ = flash_attn_bf16_checked(
                        self.ws.ptr_offset(self.wsl.off_q),
                        lq * 32 * hd,
                        32 * hd,
                        self.ws.ptr_offset(self.wsl.off_k),
                        lk * 32 * hd,
                        32 * hd,
                        self.ws.ptr_offset(self.wsl.off_v),
                        lk * 32 * hd,
                        32 * hd,
                        self.ws.ptr_offset(self.wsl.off_attn_out),
                        1,
                        lq,
                        lk,
                        32,
                        32,
                        hd,
                        false,
                        self.backend.compute_stream(),
                    );
                }
            }
        }
        prewarm_linear(&self.backend, &self.v_patch_proj, v_tok)?;
        prewarm_linear(&self.backend, &self.v_proj_out, v_tok)?;
        if a_tok > 0 {
            prewarm_linear(&self.backend, &self.a_patch_proj, a_tok)?;
            prewarm_linear(&self.backend, &self.a_proj_out, a_tok)?;
        }
        unsafe {
            dinkster_hal::memset_async(
                self.ws.ptr_offset(self.wsl.off_zero_seg),
                0,
                self.wsl.off_v_pe_cos - self.wsl.off_zero_seg,
                self.backend.compute_stream(),
            )?;
        }
        self.backend.sync_compute()?;
        self.cached_ctx_key = None;
        self.cached_rope_key = None;
        self.prewarmed_shapes.push(key);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn run_sdpa_or_ck(
        q_ptr: *const c_void,
        k_ptr: *const c_void,
        v_ptr: *const c_void,
        v_stride_s: usize,
        out_ptr: *mut c_void,
        _scratch_ptr: *mut u8,
        lq: usize,
        lk: usize,
        heads: usize,
        d_head: usize,
        _attn_cfg: &AttentionConfig,
        stream: *mut c_void,
    ) -> Result<()> {
        let inner = heads * d_head;
        flash_attn_bf16_checked(
            q_ptr,
            lq * inner,
            inner,
            k_ptr,
            lk * inner,
            inner,
            v_ptr,
            lk * v_stride_s,
            v_stride_s,
            out_ptr,
            1,
            lq,
            lk,
            heads,
            heads,
            d_head,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_self_attn(
        be: &CudaBackend,
        blob_ptr: *const c_void,
        sa: &SelfAttnSpec,
        hook_rt: Option<&AdapterHookRuntime>,
        site_base: usize,
        x_norm: *const c_void,
        m_tok: usize,
        heads: usize,
        d_head: usize,
        cos_ptr: *const f32,
        sin_ptr: *const f32,
        residual_dst: *mut c_void,
        gate_ada_bf16_ptr: *const u16,
        gate_ada_f32_ptr: *const f32,
        ws: &VmmAllocation,
        wsl: &Ltx2Workspace,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        let stream = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let inner = heads * d_head;
        let hook_mid = ws.ptr_offset(wsl.off_hook_mid);
        let zero_seg = ws.ptr_offset(wsl.off_zero_seg) as *const i32;
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(wsl.off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(wsl.off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(wsl.off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(wsl.off_act),
        };

        exec_linear(
            be,
            &sa.qkv,
            blob_ptr,
            x_norm,
            m_tok,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            ws.ptr_offset(wsl.off_qkv_or_ff),
            &scratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                site_base,
                x_norm,
                ws.ptr_offset(wsl.off_qkv_or_ff),
                hook_mid,
                1,
                m_tok,
                std::ptr::null(),
                false,
            )?;
        }

        let attn_out = ws.ptr_offset(wsl.off_attn_out);
        let qkv_u8 = ws.ptr_offset(wsl.off_qkv_or_ff) as *const u8;
        let v_strided_ptr = qkv_u8.add(2 * inner * 2) as *const c_void;
        if dinkster_nn::runtime_ext::is_current_block_identity_self_attn() {
            dinkster_kernels::dk_copy_2d_strided_bf16(
                v_strided_ptr,
                (m_tok * 3 * inner) as i64,
                (3 * inner) as i64,
                attn_out,
                (m_tok * inner) as i64,
                inner as i64,
                1,
                m_tok as i32,
                inner as i32,
                stream,
            );
        } else {
            let q_ptr = ws.ptr_offset(wsl.off_q);
            let k_ptr = ws.ptr_offset(wsl.off_k);
            dk_strided_rms_split_rope_bf16(
                qkv_u8 as *const c_void,
                (3 * inner) as i64,
                base_u8.add(sa.qn_off) as *const c_void,
                cos_ptr,
                sin_ptr,
                q_ptr,
                m_tok as i64,
                inner as i64,
                heads as i32,
                d_head as i32,
                QK_NORM_EPS,
                stream,
            );
            dk_strided_rms_split_rope_bf16(
                qkv_u8.add(inner * 2) as *const c_void,
                (3 * inner) as i64,
                base_u8.add(sa.kn_off) as *const c_void,
                cos_ptr,
                sin_ptr,
                k_ptr,
                m_tok as i64,
                inner as i64,
                heads as i32,
                d_head as i32,
                QK_NORM_EPS,
                stream,
            );
            Self::run_sdpa_or_ck(
                q_ptr,
                k_ptr,
                v_strided_ptr,
                3 * inner,
                attn_out,
                ws.ptr_offset(wsl.off_ci32) as *mut u8,
                m_tok,
                m_tok,
                heads,
                d_head,
                attn_cfg,
                stream,
            )?;
        }

        let gate_ptr = ws.ptr_offset(wsl.off_gate);
        exec_linear(
            be,
            &sa.gate,
            blob_ptr,
            x_norm,
            m_tok,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            gate_ptr,
            &scratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                site_base + 1,
                x_norm,
                gate_ptr,
                hook_mid,
                1,
                m_tok,
                std::ptr::null(),
                false,
            )?;
        }
        dk_apply_head_sigmoid_gate_bf16(
            attn_out,
            gate_ptr,
            m_tok as i64,
            heads as i32,
            d_head as i32,
            stream,
        );

        let out_hooked = hook_rt
            .map(|rt| rt.has_active_site_idx(site_base + 2))
            .unwrap_or(false);
        if out_hooked {
            let tmp_out = ws.ptr_offset(wsl.off_qkv_or_ff);
            exec_linear(
                be,
                &sa.out,
                blob_ptr,
                attn_out,
                m_tok,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                tmp_out,
                &scratch,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    site_base + 2,
                    attn_out,
                    tmp_out,
                    hook_mid,
                    1,
                    m_tok,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_gated_residual_segmented_bf16(
                residual_dst,
                tmp_out,
                gate_ada_f32_ptr,
                zero_seg,
                m_tok as i64,
                inner as i64,
                stream,
            );
            Ok(())
        } else {
            exec_linear(
                be,
                &sa.out,
                blob_ptr,
                attn_out,
                m_tok,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::UniformGateBf16,
                residual_dst,
                gate_ada_bf16_ptr as *const f32,
                std::ptr::null(),
                residual_dst,
                &scratch,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_cross_attn(
        be: &CudaBackend,
        blob_ptr: *const c_void,
        ca: &CrossAttnSpec,
        hook_rt: Option<&AdapterHookRuntime>,
        site_base: usize,
        q_in: *const c_void,
        kv_in: *const c_void,
        lq: usize,
        lk: usize,
        heads: usize,
        d_head: usize,
        q_dim: usize,
        q_cos_sin: Option<(*const f32, *const f32)>,
        k_cos_sin: Option<(*const f32, *const f32)>,
        residual_dst: *mut c_void,
        gate_ada_bf16_ptr: *const u16,
        gate_ada_f32_ptr: *const f32,
        ws: &VmmAllocation,
        wsl: &Ltx2Workspace,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        let stream = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let inner = heads * d_head;
        let hook_mid = ws.ptr_offset(wsl.off_hook_mid);
        let zero_seg = ws.ptr_offset(wsl.off_zero_seg) as *const i32;
        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(wsl.off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(wsl.off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(wsl.off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(wsl.off_act),
        };

        let q_ptr = ws.ptr_offset(wsl.off_q);
        let k_ptr = ws.ptr_offset(wsl.off_k);

        exec_linear(
            be,
            &ca.to_q,
            blob_ptr,
            q_in,
            lq,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            q_ptr,
            &scratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                site_base,
                q_in,
                q_ptr,
                hook_mid,
                1,
                lq,
                std::ptr::null(),
                false,
            )?;
        }
        exec_linear(
            be,
            &ca.to_kv,
            blob_ptr,
            kv_in,
            lk,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            ws.ptr_offset(wsl.off_qkv_or_ff),
            &scratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                site_base + 1,
                kv_in,
                ws.ptr_offset(wsl.off_qkv_or_ff),
                hook_mid,
                1,
                lk,
                std::ptr::null(),
                false,
            )?;
        }

        let kv_u8 = ws.ptr_offset(wsl.off_qkv_or_ff) as *const u8;
        let (qc, qs) = q_cos_sin.unwrap_or((std::ptr::null(), std::ptr::null()));
        let (kc, ks) = k_cos_sin.unwrap_or((std::ptr::null(), std::ptr::null()));
        dk_strided_rms_split_rope_bf16(
            q_ptr,
            inner as i64,
            base_u8.add(ca.qn_off) as *const c_void,
            qc,
            qs,
            q_ptr,
            lq as i64,
            inner as i64,
            heads as i32,
            d_head as i32,
            QK_NORM_EPS,
            stream,
        );
        dk_strided_rms_split_rope_bf16(
            kv_u8 as *const c_void,
            (2 * inner) as i64,
            base_u8.add(ca.kn_off) as *const c_void,
            kc,
            ks,
            k_ptr,
            lk as i64,
            inner as i64,
            heads as i32,
            d_head as i32,
            QK_NORM_EPS,
            stream,
        );
        let v_strided_ptr = kv_u8.add(inner * 2) as *const c_void;
        let attn_out = ws.ptr_offset(wsl.off_attn_out);
        Self::run_sdpa_or_ck(
            q_ptr,
            k_ptr,
            v_strided_ptr,
            2 * inner,
            attn_out,
            ws.ptr_offset(wsl.off_ci32) as *mut u8,
            lq,
            lk,
            heads,
            d_head,
            attn_cfg,
            stream,
        )?;

        let gate_ptr = ws.ptr_offset(wsl.off_gate);
        exec_linear(
            be,
            &ca.gate,
            blob_ptr,
            q_in,
            lq,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            0.0,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            gate_ptr,
            &scratch,
        )?;
        if let Some(rt) = hook_rt {
            rt.exec_site_idx_bf16(
                site_base + 2,
                q_in,
                gate_ptr,
                hook_mid,
                1,
                lq,
                std::ptr::null(),
                false,
            )?;
        }
        dk_apply_head_sigmoid_gate_bf16(
            attn_out,
            gate_ptr,
            lq as i64,
            heads as i32,
            d_head as i32,
            stream,
        );

        let out_hooked = hook_rt
            .map(|rt| rt.has_active_site_idx(site_base + 3))
            .unwrap_or(false);
        if out_hooked {
            let tmp_out = ws.ptr_offset(wsl.off_qkv_or_ff);
            exec_linear(
                be,
                &ca.out,
                blob_ptr,
                attn_out,
                lq,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                tmp_out,
                &scratch,
            )?;
            if let Some(rt) = hook_rt {
                rt.exec_site_idx_bf16(
                    site_base + 3,
                    attn_out,
                    tmp_out,
                    hook_mid,
                    1,
                    lq,
                    std::ptr::null(),
                    false,
                )?;
            }
            dk_gated_residual_segmented_bf16(
                residual_dst,
                tmp_out,
                gate_ada_f32_ptr,
                zero_seg,
                lq as i64,
                q_dim as i64,
                stream,
            );
            Ok(())
        } else {
            exec_linear(
                be,
                &ca.out,
                blob_ptr,
                attn_out,
                lq,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::UniformGateBf16,
                residual_dst,
                gate_ada_bf16_ptr as *const f32,
                std::ptr::null(),
                residual_dst,
                &scratch,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_step_tables(
        &mut self,
        v_ctx_bf16: &[u8],
        a_ctx_bf16: &[u8],
        ctx_tok: usize,
        vid_f: usize,
        vid_h: usize,
        vid_w: usize,
        aud_t: usize,
        v_sigma: f32,
        a_sigma: f32,
        fps: f32,
        win_offsets: (usize, usize, usize, usize),
    ) -> Result<(usize, usize)> {
        let stream = self.backend.compute_stream();
        let a_tok = aud_t;
        let (t_off, y_off, x_off, a_off) = win_offsets;

        let rope_key = (
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            fps.to_bits(),
            t_off,
            y_off,
            x_off,
            a_off,
        );
        if self.cached_rope_key != Some(rope_key) {
            let ((vc, vs), (vcc, vcs)) =
                build_video_3d_and_cross_rope_offset(vid_f, vid_h, vid_w, fps, t_off, y_off, x_off);
            self.ws.upload_slice(self.wsl.off_v_pe_cos, &vc, stream)?;
            self.ws.upload_slice(self.wsl.off_v_pe_sin, &vs, stream)?;
            self.ws.upload_slice(self.wsl.off_vc_pe_cos, &vcc, stream)?;
            self.ws.upload_slice(self.wsl.off_vc_pe_sin, &vcs, stream)?;
            if a_tok > 0 {
                let ((ac, as_), (acc, acs)) = build_audio_1d_and_cross_rope_offset(a_tok, a_off);
                self.ws.upload_slice(self.wsl.off_a_pe_cos, &ac, stream)?;
                self.ws.upload_slice(self.wsl.off_a_pe_sin, &as_, stream)?;
                self.ws.upload_slice(self.wsl.off_ac_pe_cos, &acc, stream)?;
                self.ws.upload_slice(self.wsl.off_ac_pe_sin, &acs, stream)?;
            }
            self.cached_rope_key = Some(rope_key);
        }

        let ctx_key = (
            crate::conditioning_key(v_ctx_bf16),
            crate::conditioning_key(a_ctx_bf16),
            ctx_tok,
        );
        if self.cached_ctx_key != Some(ctx_key) {
            self.ws
                .copy_from_host_async(self.wsl.off_v_ctx, v_ctx_bf16, stream)?;
            self.ws
                .copy_from_host_async(self.wsl.off_a_ctx, a_ctx_bf16, stream)?;
            self.cached_ctx_key = Some(ctx_key);
        }

        let step = self.ada_bank.eval_or_get(v_sigma, a_sigma)?;
        let off_v_fin = self.wsl.off_step_mods + LTX2_NUM_LAYERS * BLK_TOTAL_MOD_FLOATS * 4;
        let off_a_fin = off_v_fin + 2 * LTX2_V_DIM * 4;
        self.ws
            .upload_slice(self.wsl.off_step_mods, &step.all_blk, stream)?;
        self.ws.upload_slice(off_v_fin, &step.v_final, stream)?;
        self.ws.upload_slice(off_a_fin, &step.a_final, stream)?;
        unsafe {
            dk_cast_f32_to_bf16(
                self.ws.ptr_offset(self.wsl.off_step_mods) as *const f32,
                self.ws.ptr_offset(self.wsl.off_step_mods_bf16),
                (LTX2_NUM_LAYERS * BLK_TOTAL_MOD_FLOATS) as i64,
                stream,
            );
        }
        Ok((off_v_fin, off_a_fin))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_core_phase(
        &mut self,
        lane_wsls: &[Ltx2Workspace],
        phase: CorePhase,
        v_tok: usize,
        vid_h: usize,
        vid_w: usize,
        a_tok: usize,
        ctx_tok: usize,
        off_v_fin: usize,
        off_a_fin: usize,
        has_global_frame0: bool,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        let head = self.head.hold_all()?;
        let stream = self.backend.compute_stream();
        let wsl: &Ltx2Workspace = match phase {
            CorePhase::Enter(lane) | CorePhase::Exit(lane) => &lane_wsls[lane],
            CorePhase::Blocks => &lane_wsls[0],
        };
        let scratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(wsl.off_act),
        };

        if let CorePhase::Enter(_) = phase {
            // `off_act` holds `[v_tok, 128]` BF16 video patches and `off_norm_a` holds `[a_tok, 128]` BF16 audio patches
            unsafe {
                exec_linear(
                    &self.backend,
                    &self.v_patch_proj,
                    head[0],
                    self.ws.ptr_offset(wsl.off_act),
                    v_tok,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.ws.ptr_offset(wsl.off_vx),
                    &scratch,
                )?;
                if has_global_frame0 {
                    if let Some(kf_off) = self.kf_abs_pos_off {
                        let kf_ptr = (head[0] as *const u8).add(kf_off) as *const c_void;
                        let frame0_toks = vid_h * vid_w;
                        for r in 0..frame0_toks {
                            dk_add_inplace_bf16(
                                (self.ws.ptr_offset(wsl.off_vx) as *mut u8).add(r * LTX2_V_DIM * 2)
                                    as *mut c_void,
                                kf_ptr,
                                LTX2_V_DIM as i64,
                                stream,
                            );
                        }
                    }
                }
                if a_tok > 0 {
                    exec_linear(
                        &self.backend,
                        &self.a_patch_proj,
                        head[0],
                        self.ws.ptr_offset(wsl.off_norm_a),
                        a_tok,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        self.ws.ptr_offset(wsl.off_ax),
                        &scratch,
                    )?;
                }
            }

            return Ok(());
        }

        if let CorePhase::Blocks = phase {
            let hook_mask = self
                .hook_rt
                .as_ref()
                .map(|rt| rt.active_hook_bitmask())
                .unwrap_or(0);
            let raw_sig = (((v_tok as u64) << 32) | ((a_tok as u64) << 16) | (ctx_tok as u64))
                ^ hook_mask.wrapping_mul(0x517C_C1B7_2722_0A95);
            let is_warmed = self.warmed_graph_sigs.contains(&raw_sig);
            let graph_sig = if is_warmed { Some(raw_sig) } else { None };
            let specs = &self.specs;
            let ws = &self.ws;
            let hook_rt_ref = self.hook_rt.as_ref();

            // Every lane runs a block before the streamer moves on, so a streamed block crosses to
            // the device once a step however many lanes there are. Each lane reads its own token
            // streams, so it needs its own captured graphs.
            let lane_sigs: Vec<Option<u64>> = (0..lane_wsls.len())
                .map(|lane| {
                    graph_sig.map(|sig| sig ^ (lane as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                })
                .collect();
            self.streamer
                .run_windows(&lane_sigs, |lane, bi, blob_ptr, be| unsafe {
                    let wsl = &lane_wsls[lane];
                    let sp = &specs[bi];
                    let sb = bi * 26;
                    let s_ptr = be.compute_stream();
                    let zero_seg = ws.ptr_offset(wsl.off_zero_seg) as *const i32;
                    let hook_mid = ws.ptr_offset(wsl.off_hook_mid);
                    let vx_ptr = ws.ptr_offset(wsl.off_vx);
                    let ax_ptr = ws.ptr_offset(wsl.off_ax);
                    let norm_v = ws.ptr_offset(wsl.off_norm_v);
                    let norm_a = ws.ptr_offset(wsl.off_norm_a);
                    let ax_norm3 = ws.ptr_offset(wsl.off_ax_norm3);
                    let ctx_mod = ws.ptr_offset(wsl.off_ctx_mod);
                    let blk_sc = LinearScratch {
                        q_act_i8: ws.ptr_offset(wsl.off_qi8) as *mut i8,
                        row_scales: ws.ptr_offset(wsl.off_rsc) as *mut f32,
                        c_i32: ws.ptr_offset(wsl.off_ci32) as *mut i32,
                        act_buf: ws.ptr_offset(wsl.off_act),
                    };

                    let v_mods = (ws.ptr_offset(wsl.off_step_mods) as *const f32)
                        .add(bi * BLK_TOTAL_MOD_FLOATS);
                    let a_mods = v_mods.add(BLK_V_MOD_FLOATS);
                    let v_mods_bf16 = (ws.ptr_offset(wsl.off_step_mods_bf16) as *const u16)
                        .add(bi * BLK_TOTAL_MOD_FLOATS);
                    let a_mods_bf16 = v_mods_bf16.add(BLK_V_MOD_FLOATS);

                    // 1. Video Self-Attention + Text Cross-Attention
                    dk_rms_adaln_segmented_bf16(
                        vx_ptr,
                        std::ptr::null(),
                        v_mods,
                        v_mods.add(LTX2_V_DIM),
                        zero_seg,
                        norm_v,
                        v_tok as i64,
                        LTX2_V_DIM as i64,
                        STD_NORM_EPS,
                        0,
                        s_ptr,
                    );
                    Self::exec_self_attn(
                        be,
                        blob_ptr,
                        &sp.v_attn1,
                        hook_rt_ref,
                        sb,
                        norm_v,
                        v_tok,
                        LTX2_V_HEADS,
                        LTX2_VD_HEAD,
                        ws.ptr_offset(wsl.off_v_pe_cos) as *const f32,
                        ws.ptr_offset(wsl.off_v_pe_sin) as *const f32,
                        vx_ptr,
                        v_mods_bf16.add(2 * LTX2_V_DIM),
                        v_mods.add(2 * LTX2_V_DIM),
                        ws,
                        wsl,
                        attn_cfg,
                    )?;

                    dk_rms_adaln_segmented_bf16(
                        vx_ptr,
                        std::ptr::null(),
                        v_mods.add(6 * LTX2_V_DIM),
                        v_mods.add(7 * LTX2_V_DIM),
                        zero_seg,
                        norm_v,
                        v_tok as i64,
                        LTX2_V_DIM as i64,
                        STD_NORM_EPS,
                        0,
                        s_ptr,
                    );
                    dk_scale_shift_segmented_bf16(
                        ws.ptr_offset(wsl.off_v_ctx),
                        v_mods.add(9 * LTX2_V_DIM),
                        v_mods.add(10 * LTX2_V_DIM),
                        zero_seg,
                        ctx_mod,
                        ctx_tok as i64,
                        LTX2_V_DIM as i64,
                        s_ptr,
                    );
                    Self::exec_cross_attn(
                        be,
                        blob_ptr,
                        &sp.v_attn2,
                        hook_rt_ref,
                        sb + 3,
                        norm_v,
                        ctx_mod,
                        v_tok,
                        ctx_tok,
                        LTX2_V_HEADS,
                        LTX2_VD_HEAD,
                        LTX2_V_DIM,
                        None,
                        None,
                        vx_ptr,
                        v_mods_bf16.add(8 * LTX2_V_DIM),
                        v_mods.add(8 * LTX2_V_DIM),
                        ws,
                        wsl,
                        attn_cfg,
                    )?;

                    // 2. Audio Self-Attention & Audio Text Cross-Attention
                    if a_tok > 0 {
                        dk_rms_adaln_segmented_bf16(
                            ax_ptr,
                            std::ptr::null(),
                            a_mods,
                            a_mods.add(LTX2_A_DIM),
                            zero_seg,
                            norm_a,
                            a_tok as i64,
                            LTX2_A_DIM as i64,
                            STD_NORM_EPS,
                            0,
                            s_ptr,
                        );
                        Self::exec_self_attn(
                            be,
                            blob_ptr,
                            &sp.a_attn1,
                            hook_rt_ref,
                            sb + 7,
                            norm_a,
                            a_tok,
                            LTX2_A_HEADS,
                            LTX2_AD_HEAD,
                            ws.ptr_offset(wsl.off_a_pe_cos) as *const f32,
                            ws.ptr_offset(wsl.off_a_pe_sin) as *const f32,
                            ax_ptr,
                            a_mods_bf16.add(2 * LTX2_A_DIM),
                            a_mods.add(2 * LTX2_A_DIM),
                            ws,
                            wsl,
                            attn_cfg,
                        )?;

                        dk_rms_adaln_segmented_bf16(
                            ax_ptr,
                            std::ptr::null(),
                            a_mods.add(6 * LTX2_A_DIM),
                            a_mods.add(7 * LTX2_A_DIM),
                            zero_seg,
                            norm_a,
                            a_tok as i64,
                            LTX2_A_DIM as i64,
                            STD_NORM_EPS,
                            0,
                            s_ptr,
                        );
                        dk_scale_shift_segmented_bf16(
                            ws.ptr_offset(wsl.off_a_ctx),
                            a_mods.add(9 * LTX2_A_DIM),
                            a_mods.add(10 * LTX2_A_DIM),
                            zero_seg,
                            ctx_mod,
                            ctx_tok as i64,
                            LTX2_A_DIM as i64,
                            s_ptr,
                        );
                        Self::exec_cross_attn(
                            be,
                            blob_ptr,
                            &sp.a_attn2,
                            hook_rt_ref,
                            sb + 10,
                            norm_a,
                            ctx_mod,
                            a_tok,
                            ctx_tok,
                            LTX2_A_HEADS,
                            LTX2_AD_HEAD,
                            LTX2_A_DIM,
                            None,
                            None,
                            ax_ptr,
                            a_mods_bf16.add(8 * LTX2_A_DIM),
                            a_mods.add(8 * LTX2_A_DIM),
                            ws,
                            wsl,
                            attn_cfg,
                        )?;

                        // 3. Bidirectional Audio <-> Video Cross-Attention (skipped under LTX Modality Guidance)
                        if !dinkster_nn::runtime_ext::is_cross_modality_attn_skipped() {
                            dk_rms_norm_bf16(
                                ax_ptr,
                                std::ptr::null(),
                                ax_norm3,
                                a_tok as i64,
                                LTX2_A_DIM as i64,
                                STD_NORM_EPS,
                                0,
                                s_ptr,
                            );

                            // 3a. Audio -> Video
                            dk_rms_adaln_segmented_bf16(
                                vx_ptr,
                                std::ptr::null(),
                                v_mods.add(12 * LTX2_V_DIM),
                                v_mods.add(11 * LTX2_V_DIM),
                                zero_seg,
                                norm_v,
                                v_tok as i64,
                                LTX2_V_DIM as i64,
                                STD_NORM_EPS,
                                0,
                                s_ptr,
                            );
                            dk_scale_shift_segmented_bf16(
                                ax_norm3,
                                a_mods.add(12 * LTX2_A_DIM),
                                a_mods.add(11 * LTX2_A_DIM),
                                zero_seg,
                                norm_a,
                                a_tok as i64,
                                LTX2_A_DIM as i64,
                                s_ptr,
                            );
                            Self::exec_cross_attn(
                                be,
                                blob_ptr,
                                &sp.a2v_attn,
                                hook_rt_ref,
                                sb + 14,
                                norm_v,
                                norm_a,
                                v_tok,
                                a_tok,
                                LTX2_A_HEADS,
                                LTX2_AD_HEAD,
                                LTX2_V_DIM,
                                Some((
                                    ws.ptr_offset(wsl.off_vc_pe_cos) as *const f32,
                                    ws.ptr_offset(wsl.off_vc_pe_sin) as *const f32,
                                )),
                                Some((
                                    ws.ptr_offset(wsl.off_ac_pe_cos) as *const f32,
                                    ws.ptr_offset(wsl.off_ac_pe_sin) as *const f32,
                                )),
                                vx_ptr,
                                v_mods_bf16.add(15 * LTX2_V_DIM),
                                v_mods.add(15 * LTX2_V_DIM),
                                ws,
                                wsl,
                                attn_cfg,
                            )?;

                            // 3b. Video -> Audio
                            dk_scale_shift_segmented_bf16(
                                ax_norm3,
                                a_mods.add(14 * LTX2_A_DIM),
                                a_mods.add(13 * LTX2_A_DIM),
                                zero_seg,
                                norm_a,
                                a_tok as i64,
                                LTX2_A_DIM as i64,
                                s_ptr,
                            );
                            dk_rms_adaln_segmented_bf16(
                                vx_ptr,
                                std::ptr::null(),
                                v_mods.add(14 * LTX2_V_DIM),
                                v_mods.add(13 * LTX2_V_DIM),
                                zero_seg,
                                norm_v,
                                v_tok as i64,
                                LTX2_V_DIM as i64,
                                STD_NORM_EPS,
                                0,
                                s_ptr,
                            );
                            Self::exec_cross_attn(
                                be,
                                blob_ptr,
                                &sp.v2a_attn,
                                hook_rt_ref,
                                sb + 18,
                                norm_a,
                                norm_v,
                                a_tok,
                                v_tok,
                                LTX2_A_HEADS,
                                LTX2_AD_HEAD,
                                LTX2_A_DIM,
                                Some((
                                    ws.ptr_offset(wsl.off_ac_pe_cos) as *const f32,
                                    ws.ptr_offset(wsl.off_ac_pe_sin) as *const f32,
                                )),
                                Some((
                                    ws.ptr_offset(wsl.off_vc_pe_cos) as *const f32,
                                    ws.ptr_offset(wsl.off_vc_pe_sin) as *const f32,
                                )),
                                ax_ptr,
                                a_mods_bf16.add(15 * LTX2_A_DIM),
                                a_mods.add(15 * LTX2_A_DIM),
                                ws,
                                wsl,
                                attn_cfg,
                            )?;
                        }
                    }

                    // 4. Video FeedForward (`InputAct::GeluTanh` + `EpilogueMode::UniformGateBf16`)
                    dk_rms_adaln_segmented_bf16(
                        vx_ptr,
                        std::ptr::null(),
                        v_mods.add(3 * LTX2_V_DIM),
                        v_mods.add(4 * LTX2_V_DIM),
                        zero_seg,
                        norm_v,
                        v_tok as i64,
                        LTX2_V_DIM as i64,
                        STD_NORM_EPS,
                        0,
                        s_ptr,
                    );
                    exec_linear(
                        be,
                        &sp.v_ff0,
                        blob_ptr,
                        norm_v,
                        v_tok,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(wsl.off_qkv_or_ff),
                        &blk_sc,
                    )?;
                    if let Some(rt) = hook_rt_ref {
                        rt.exec_site_idx_bf16(
                            sb + 22,
                            norm_v,
                            ws.ptr_offset(wsl.off_qkv_or_ff),
                            hook_mid,
                            1,
                            v_tok,
                            std::ptr::null(),
                            false,
                        )?;
                    }
                    let v_ff2_hooked = hook_rt_ref
                        .map(|rt| rt.has_active_site_idx(sb + 23))
                        .unwrap_or(false);
                    if v_ff2_hooked {
                        dk_gelu_tanh_bf16(
                            ws.ptr_offset(wsl.off_qkv_or_ff),
                            blk_sc.act_buf,
                            (v_tok * LTX2_V_FF) as i64,
                            s_ptr,
                        );
                        exec_linear(
                            be,
                            &sp.v_ff2,
                            blob_ptr,
                            blk_sc.act_buf,
                            v_tok,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            norm_v,
                            &blk_sc,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                sb + 23,
                                blk_sc.act_buf,
                                norm_v,
                                hook_mid,
                                1,
                                v_tok,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        dk_gated_residual_segmented_bf16(
                            vx_ptr,
                            norm_v,
                            v_mods.add(5 * LTX2_V_DIM),
                            zero_seg,
                            v_tok as i64,
                            LTX2_V_DIM as i64,
                            s_ptr,
                        );
                    } else {
                        exec_linear(
                            be,
                            &sp.v_ff2,
                            blob_ptr,
                            ws.ptr_offset(wsl.off_qkv_or_ff),
                            v_tok,
                            DType::BF16,
                            InputAct::GeluTanh,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::UniformGateBf16,
                            vx_ptr,
                            v_mods_bf16.add(5 * LTX2_V_DIM) as *const f32,
                            std::ptr::null(),
                            vx_ptr,
                            &blk_sc,
                        )?;
                    }

                    // 5. Audio FeedForward
                    if a_tok > 0 {
                        dk_rms_adaln_segmented_bf16(
                            ax_ptr,
                            std::ptr::null(),
                            a_mods.add(3 * LTX2_A_DIM),
                            a_mods.add(4 * LTX2_A_DIM),
                            zero_seg,
                            norm_a,
                            a_tok as i64,
                            LTX2_A_DIM as i64,
                            STD_NORM_EPS,
                            0,
                            s_ptr,
                        );
                        exec_linear(
                            be,
                            &sp.a_ff0,
                            blob_ptr,
                            norm_a,
                            a_tok,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ws.ptr_offset(wsl.off_qkv_or_ff),
                            &blk_sc,
                        )?;
                        if let Some(rt) = hook_rt_ref {
                            rt.exec_site_idx_bf16(
                                sb + 24,
                                norm_a,
                                ws.ptr_offset(wsl.off_qkv_or_ff),
                                hook_mid,
                                1,
                                a_tok,
                                std::ptr::null(),
                                false,
                            )?;
                        }
                        let a_ff2_hooked = hook_rt_ref
                            .map(|rt| rt.has_active_site_idx(sb + 25))
                            .unwrap_or(false);
                        if a_ff2_hooked {
                            dk_gelu_tanh_bf16(
                                ws.ptr_offset(wsl.off_qkv_or_ff),
                                blk_sc.act_buf,
                                (a_tok * LTX2_A_FF) as i64,
                                s_ptr,
                            );
                            exec_linear(
                                be,
                                &sp.a_ff2,
                                blob_ptr,
                                blk_sc.act_buf,
                                a_tok,
                                DType::BF16,
                                InputAct::None,
                                std::ptr::null(),
                                0.0,
                                EpilogueMode::None,
                                std::ptr::null_mut(),
                                std::ptr::null(),
                                std::ptr::null(),
                                norm_a,
                                &blk_sc,
                            )?;
                            if let Some(rt) = hook_rt_ref {
                                rt.exec_site_idx_bf16(
                                    sb + 25,
                                    blk_sc.act_buf,
                                    norm_a,
                                    hook_mid,
                                    1,
                                    a_tok,
                                    std::ptr::null(),
                                    false,
                                )?;
                            }
                            dk_gated_residual_segmented_bf16(
                                ax_ptr,
                                norm_a,
                                a_mods.add(5 * LTX2_A_DIM),
                                zero_seg,
                                a_tok as i64,
                                LTX2_A_DIM as i64,
                                s_ptr,
                            );
                        } else {
                            exec_linear(
                                be,
                                &sp.a_ff2,
                                blob_ptr,
                                ws.ptr_offset(wsl.off_qkv_or_ff),
                                a_tok,
                                DType::BF16,
                                InputAct::GeluTanh,
                                std::ptr::null(),
                                0.0,
                                EpilogueMode::UniformGateBf16,
                                ax_ptr,
                                a_mods_bf16.add(5 * LTX2_A_DIM) as *const f32,
                                std::ptr::null(),
                                ax_ptr,
                                &blk_sc,
                            )?;
                        }
                    }

                    Ok(())
                })?;
            if !is_warmed {
                self.backend.sync_compute()?;
                self.warmed_graph_sigs.push(raw_sig);
            }
            return Ok(());
        }

        // Final Output LayerNorm + Scale-Shift + `proj_out` -> `off_act` (`[v_tok, 128]` BF16) and `audio_proj_out` -> `off_norm_a` (`[a_tok, 128]` BF16)
        unsafe {
            let zero_seg = self.ws.ptr_offset(wsl.off_zero_seg) as *const i32;
            let vf_ptr = self.ws.ptr_offset(off_v_fin) as *const f32;
            dk_layer_norm_bf16(
                self.ws.ptr_offset(wsl.off_vx),
                std::ptr::null(),
                std::ptr::null(),
                self.ws.ptr_offset(wsl.off_norm_v),
                v_tok as i64,
                LTX2_V_DIM as i64,
                STD_NORM_EPS,
                stream,
            );
            dk_scale_shift_segmented_bf16(
                self.ws.ptr_offset(wsl.off_norm_v),
                vf_ptr,
                vf_ptr.add(LTX2_V_DIM),
                zero_seg,
                self.ws.ptr_offset(wsl.off_norm_v),
                v_tok as i64,
                LTX2_V_DIM as i64,
                stream,
            );
            exec_linear(
                &self.backend,
                &self.v_proj_out,
                head[0],
                self.ws.ptr_offset(wsl.off_norm_v),
                v_tok,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                self.ws.ptr_offset(wsl.off_act),
                &scratch,
            )?;

            if a_tok > 0 {
                let af_ptr = self.ws.ptr_offset(off_a_fin) as *const f32;
                dk_layer_norm_bf16(
                    self.ws.ptr_offset(wsl.off_ax),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.ws.ptr_offset(wsl.off_ax_norm3),
                    a_tok as i64,
                    LTX2_A_DIM as i64,
                    STD_NORM_EPS,
                    stream,
                );
                dk_scale_shift_segmented_bf16(
                    self.ws.ptr_offset(wsl.off_ax_norm3),
                    af_ptr,
                    af_ptr.add(LTX2_A_DIM),
                    zero_seg,
                    self.ws.ptr_offset(wsl.off_ax_norm3),
                    a_tok as i64,
                    LTX2_A_DIM as i64,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &self.a_proj_out,
                    head[0],
                    self.ws.ptr_offset(wsl.off_ax_norm3),
                    a_tok,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    self.ws.ptr_offset(wsl.off_norm_a),
                    &scratch,
                )?;
            }
        }
        let _ = dk_silu_bf16;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_core_from_patched_act(
        &mut self,
        v_tok: usize,
        vid_h: usize,
        vid_w: usize,
        a_tok: usize,
        ctx_tok: usize,
        off_v_fin: usize,
        off_a_fin: usize,
        has_global_frame0: bool,
        attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        let lanes = [self.wsl.clone()];
        for phase in [CorePhase::Enter(0), CorePhase::Blocks, CorePhase::Exit(0)] {
            self.run_core_phase(
                &lanes,
                phase,
                v_tok,
                vid_h,
                vid_w,
                a_tok,
                ctx_tok,
                off_v_fin,
                off_a_fin,
                has_global_frame0,
                attn_cfg,
            )?;
        }
        Ok(())
    }

    /// One velocity evaluation for several samples that share geometry and sigmas, such as the
    /// conditional and unconditional lanes of classifier-free guidance. The lanes go through
    /// each block together, so weights that are streamed cross to the device once.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_velocity_device_lanes(
        &mut self,
        lanes: &[Ltx2Lane<'_>],
        ctx_tok: usize,
        in_dtype: DType,
        out_dtype: DType,
        vid_f: usize,
        vid_h: usize,
        vid_w: usize,
        aud_t: usize,
        v_sigma: f32,
        a_sigma: f32,
        frame_rate: f32,
        attn_cfg: &AttentionConfig,
        caller_stream: *mut c_void,
    ) -> Result<()> {
        if lanes.is_empty() {
            return Ok(());
        }
        let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
        let v_tok = vid_f * vid_h * vid_w;
        let a_tok = aud_t;
        let fps = if frame_rate > 0.0 { frame_rate } else { 25.0 };

        self.want_lanes = self.want_lanes.max(lanes.len());
        self.ensure_capacity(v_tok, a_tok, ctx_tok, attn_cfg)?;
        self.ensure_prewarmed(v_tok, a_tok, ctx_tok, attn_cfg)?;

        let stream = self.backend.compute_stream();
        if !caller_stream.is_null() && caller_stream != stream {
            self.ext_in_ev.record(caller_stream)?;
            self.ext_in_ev.wait_on(stream)?;
        }

        let (off_v_fin, off_a_fin) = self.prepare_step_tables(
            lanes[0].v_ctx_bf16,
            lanes[0].a_ctx_bf16,
            ctx_tok,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            fps,
            (0, 0, 0, 0),
        )?;
        let lane_wsls: Vec<Ltx2Workspace> = (0..lanes.len())
            .map(|lane| self.wsl.for_lane(lane))
            .collect();

        for (lane, io) in lanes.iter().enumerate() {
            if lane > 0 {
                self.ws
                    .copy_from_host_async(lane_wsls[lane].off_v_ctx, io.v_ctx_bf16, stream)?;
                self.ws
                    .copy_from_host_async(lane_wsls[lane].off_a_ctx, io.a_ctx_bf16, stream)?;
            }
            dk_transpose_to_bf16(
                io.vx_dev,
                self.ws.ptr_offset(self.wsl.off_act),
                LTX2_V_IN_CH as i64,
                v_tok as i64,
                in_dtype.gemm_code(),
                stream,
            );
            if a_tok > 0 && !io.ax_dev.is_null() {
                dk_ltx_audio_patchify_to_bf16(
                    io.ax_dev,
                    self.ws.ptr_offset(self.wsl.off_norm_a),
                    a_tok as i64,
                    in_dtype.gemm_code(),
                    stream,
                );
            }
            self.run_core_phase(
                &lane_wsls,
                CorePhase::Enter(lane),
                v_tok,
                vid_h,
                vid_w,
                a_tok,
                ctx_tok,
                off_v_fin,
                off_a_fin,
                true,
                attn_cfg,
            )?;
        }

        self.run_core_phase(
            &lane_wsls,
            CorePhase::Blocks,
            v_tok,
            vid_h,
            vid_w,
            a_tok,
            ctx_tok,
            off_v_fin,
            off_a_fin,
            true,
            attn_cfg,
        )?;

        for (lane, io) in lanes.iter().enumerate() {
            self.run_core_phase(
                &lane_wsls,
                CorePhase::Exit(lane),
                v_tok,
                vid_h,
                vid_w,
                a_tok,
                ctx_tok,
                off_v_fin,
                off_a_fin,
                true,
                attn_cfg,
            )?;
            dk_transpose_from_bf16(
                self.ws.ptr_offset(self.wsl.off_act),
                io.out_vx_dev,
                v_tok as i64,
                LTX2_V_IN_CH as i64,
                out_dtype.gemm_code(),
                stream,
            );
            if a_tok > 0 && !io.out_ax_dev.is_null() {
                dk_ltx_audio_unpatchify_from_bf16(
                    self.ws.ptr_offset(self.wsl.off_norm_a),
                    io.out_ax_dev,
                    a_tok as i64,
                    out_dtype.gemm_code(),
                    stream,
                );
            }
        }

        if !caller_stream.is_null() && caller_stream != stream {
            self.ext_out_ev.record(stream)?;
            self.ext_out_ev.wait_on(caller_stream)?;
        } else if caller_stream.is_null() {
            self.backend.sync_compute()?;
        }
        Ok(())
    }

    /// Zero-copy GPU-to-GPU velocity evaluation directly from/to external CUDA device pointers
    /// (e.g. PyTorch `tensor.data_ptr()` on `torch.cuda.current_stream()`), eliminating all PCIe bounces!
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_velocity_device(
        &mut self,
        v_ctx_bf16: &[u8],
        a_ctx_bf16: &[u8],
        ctx_tok: usize,
        vx_dev: *const c_void, // [1, 128, vid_f, vid_h, vid_w] on GPU
        ax_dev: *const c_void, // [1, 8, aud_t, 16] on GPU (may be null when aud_t == 0)
        in_dtype: DType,
        out_vx_dev: *mut c_void,
        out_ax_dev: *mut c_void,
        out_dtype: DType,
        vid_f: usize,
        vid_h: usize,
        vid_w: usize,
        aud_t: usize,
        v_sigma: f32,
        a_sigma: f32,
        frame_rate: f32,
        attn_cfg: &AttentionConfig,
        caller_stream: *mut c_void,
    ) -> Result<()> {
        let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
        let v_tok = vid_f * vid_h * vid_w;
        let a_tok = aud_t;
        let fps = if frame_rate > 0.0 { frame_rate } else { 25.0 };

        self.ensure_capacity(v_tok, a_tok, ctx_tok, attn_cfg)?;
        self.ensure_prewarmed(v_tok, a_tok, ctx_tok, attn_cfg)?;

        let stream = self.backend.compute_stream();
        if !caller_stream.is_null() && caller_stream != stream {
            self.ext_in_ev.record(caller_stream)?;
            self.ext_in_ev.wait_on(stream)?;
        }

        let (off_v_fin, off_a_fin) = self.prepare_step_tables(
            v_ctx_bf16,
            a_ctx_bf16,
            ctx_tok,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            fps,
            (0, 0, 0, 0),
        )?;

        dk_transpose_to_bf16(
            vx_dev,
            self.ws.ptr_offset(self.wsl.off_act),
            LTX2_V_IN_CH as i64,
            v_tok as i64,
            in_dtype.gemm_code(),
            stream,
        );
        if a_tok > 0 && !ax_dev.is_null() {
            dk_ltx_audio_patchify_to_bf16(
                ax_dev,
                self.ws.ptr_offset(self.wsl.off_norm_a),
                a_tok as i64,
                in_dtype.gemm_code(),
                stream,
            );
        }

        self.run_core_from_patched_act(
            v_tok, vid_h, vid_w, a_tok, ctx_tok, off_v_fin, off_a_fin, true, attn_cfg,
        )?;

        dk_transpose_from_bf16(
            self.ws.ptr_offset(self.wsl.off_act),
            out_vx_dev,
            v_tok as i64,
            LTX2_V_IN_CH as i64,
            out_dtype.gemm_code(),
            stream,
        );
        if a_tok > 0 && !out_ax_dev.is_null() {
            dk_ltx_audio_unpatchify_from_bf16(
                self.ws.ptr_offset(self.wsl.off_norm_a),
                out_ax_dev,
                a_tok as i64,
                out_dtype.gemm_code(),
                stream,
            );
        }

        if !caller_stream.is_null() && caller_stream != stream {
            self.ext_out_ev.record(stream)?;
            self.ext_out_ev.wait_on(caller_stream)?;
        } else if caller_stream.is_null() {
            self.backend.sync_compute()?;
        }
        Ok(())
    }

    /// Evaluates one full 48-layer `LTXAVModel._forward` step (`(vx, ax) -> (vel_v, vel_a)`),
    /// performing video/audio patchify & unpatchify 100% on GPU!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &mut self,
        v_ctx_bf16: &[u8],
        a_ctx_bf16: &[u8],
        ctx_tok: usize,
        vx_f32: &[f32], // [1, 128, vid_f, vid_h, vid_w]
        ax_f32: &[f32], // [1, 8, aud_t, 16]
        vid_f: usize,
        vid_h: usize,
        vid_w: usize,
        aud_t: usize,
        v_sigma: f32,
        a_sigma: f32,
        frame_rate: f32,
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_velocity_windowed(
            v_ctx_bf16,
            a_ctx_bf16,
            ctx_tok,
            vx_f32,
            ax_f32,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            frame_rate,
            (0, 0, 0, 0),
            attn_cfg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity_windowed(
        &mut self,
        v_ctx_bf16: &[u8],
        a_ctx_bf16: &[u8],
        ctx_tok: usize,
        vx_f32: &[f32],
        ax_f32: &[f32],
        vid_f: usize,
        vid_h: usize,
        vid_w: usize,
        aud_t: usize,
        v_sigma: f32,
        a_sigma: f32,
        frame_rate: f32,
        win_offsets: (usize, usize, usize, usize),
        attn_cfg: &AttentionConfig,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let _legacy_attn_guard = attn_cfg.install_fallback_guard_if_unset();
        let v_tok = vid_f * vid_h * vid_w;
        let a_tok = aud_t;
        let fps = if frame_rate > 0.0 { frame_rate } else { 25.0 };

        self.ensure_capacity(v_tok, a_tok, ctx_tok, attn_cfg)?;
        self.ensure_prewarmed(v_tok, a_tok, ctx_tok, attn_cfg)?;

        let stream = self.backend.compute_stream();
        let (off_v_fin, off_a_fin) = self.prepare_step_tables(
            v_ctx_bf16,
            a_ctx_bf16,
            ctx_tok,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            fps,
            win_offsets,
        )?;

        self.ws.upload_slice(self.wsl.off_io_f32, vx_f32, stream)?;
        unsafe {
            dk_transpose_to_bf16(
                self.ws.ptr_offset(self.wsl.off_io_f32),
                self.ws.ptr_offset(self.wsl.off_act),
                LTX2_V_IN_CH as i64,
                v_tok as i64,
                DType::F32.gemm_code(),
                stream,
            );
        }
        if a_tok > 0 {
            self.ws.upload_slice(self.wsl.off_io_f32, ax_f32, stream)?;
            unsafe {
                dk_ltx_audio_patchify_to_bf16(
                    self.ws.ptr_offset(self.wsl.off_io_f32),
                    self.ws.ptr_offset(self.wsl.off_norm_a),
                    a_tok as i64,
                    DType::F32.gemm_code(),
                    stream,
                );
            }
        }

        let has_frame0 = win_offsets.0 == 0;
        self.run_core_from_patched_act(
            v_tok, vid_h, vid_w, a_tok, ctx_tok, off_v_fin, off_a_fin, has_frame0, attn_cfg,
        )?;

        unsafe {
            dk_transpose_from_bf16(
                self.ws.ptr_offset(self.wsl.off_act),
                self.ws.ptr_offset(self.wsl.off_io_f32),
                v_tok as i64,
                LTX2_V_IN_CH as i64,
                DType::F32.gemm_code(),
                stream,
            );
        }
        let vel_v = self
            .ws
            .download_vec::<f32>(self.wsl.off_io_f32, v_tok * LTX2_V_IN_CH)?;

        let vel_a = if a_tok > 0 {
            unsafe {
                dk_ltx_audio_unpatchify_from_bf16(
                    self.ws.ptr_offset(self.wsl.off_norm_a),
                    self.ws.ptr_offset(self.wsl.off_io_f32),
                    a_tok as i64,
                    DType::F32.gemm_code(),
                    stream,
                );
            }
            self.ws
                .download_vec::<f32>(self.wsl.off_io_f32, a_tok * LTX2_A_IN_CH)?
        } else {
            Vec::new()
        };
        Ok((vel_v, vel_a))
    }

    /// Runs Euler flow-matching sampling over `sigmas` via the model-agnostic `dinkster_samplers::CFGGuider`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_euler(
        &mut self,
        v_ctx_bf16: &[u8],
        a_ctx_bf16: &[u8],
        ctx_tok: usize,
        noise_video: &[f32],
        noise_audio: &[f32],
        vid_f: usize,
        vid_h: usize,
        vid_w: usize,
        aud_t: usize,
        sigmas: &[f32],
        options: &Ltx2SampleOptions,
    ) -> Result<Ltx2SampleResult> {
        let cond = Ltx2Cond {
            v_ctx_bf16,
            a_ctx_bf16,
            ctx_tok,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            frame_rate: options.frame_rate,
            attn: options.attn.clone(),
        };
        let geo = LatentGeometry {
            primary_channels: LTX2_V_IN_CH,
            vid_f,
            vid_h,
            vid_w,
            secondary_channels: LTX2_A_CH,
            secondary_spatial_per_t: LTX2_A_FREQ,
            aud_t,
        };
        let legacy_attn_opts = options.attn.to_attention_options();
        let guider = CFGGuider {
            cfg_scale: 1.0,
            sampler: SamplerKind::Euler,
            attention_policy: legacy_attn_opts
                .map(|o| o.policy)
                .unwrap_or(dinkster_kernels::AttentionPrecisionPolicy::AutoExact),
            attention_options: legacy_attn_opts,
            secondary_mapping: SecondaryStreamMapping::Identity,
            step_cache: options.step_cache.clone(),
            cache_shift_hint: 2.05,
            denoise_mask: None,
            secondary_denoise_mask: None,
            ..Default::default()
        };
        let gres = guider.sample(self, &cond, None, noise_video, noise_audio, sigmas, &geo)?;
        self.backend.sync_all()?;
        Ok(Ltx2SampleResult {
            sigmas: gres.sigmas,
            step0_denoised_video: gres.step0_denoised_video,
            step0_denoised_audio: gres.step0_denoised_audio,
            final_video_latent: gres.final_video_latent,
            final_audio_latent: gres.final_audio_latent,
            load_s: gres.load_s,
            sample_wall_s: gres.sample_wall_s,
            step_times_s: gres.step_times_s,
            num_resident_blocks: gres.num_resident_blocks,
            cache_stats: gres.cache_stats,
        })
    }
}

impl ParkableStage for Ltx2AvModel {
    fn stage_name(&self) -> &str {
        "ltx2_av_engine"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        self.prewarmed_shapes.clear();
        self.warmed_graph_sigs.clear();
        self.cached_rope_key = None;
        self.cached_ctx_key = None;
        freed += self.ws.unmap();
        freed += self.head.park_to_pinned_host()?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        mapped += self.head.resume_from_pinned_host(0)?;
        mapped += self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

impl DiffusionVelocityModel for Ltx2AvModel {
    type Cond<'a> = Ltx2Cond<'a>;

    fn num_resident_blocks(&self) -> usize {
        Ltx2AvModel::num_resident_blocks(self)
    }

    fn load_seconds(&self) -> f64 {
        Ltx2AvModel::load_seconds(self)
    }

    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        _step_idx: usize,
        cond: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_velocity(
            cond.v_ctx_bf16,
            cond.a_ctx_bf16,
            cond.ctx_tok,
            x_primary,
            x_secondary,
            cond.vid_f,
            cond.vid_h,
            cond.vid_w,
            cond.aud_t,
            sigma,
            sigma,
            cond.frame_rate,
            &cond.attn,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn sample_ltx2_av_with_options(
    backend: &Arc<CudaBackend>,
    ckpt_path: impl AsRef<Path>,
    raw_or_processed_ctx_f32: &[f32],
    ctx_in_tokens: usize,
    ctx_is_already_processed: bool,
    noise_video: &[f32],
    noise_audio: &[f32],
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    aud_t: usize,
    steps: usize,
    options: &Ltx2SampleOptions,
) -> Result<Ltx2SampleResult> {
    let t_total0 = Instant::now();
    let sigmas = options.custom_sigmas.clone().unwrap_or_else(|| {
        if steps == 8 {
            ltx2_distilled_sigmas_8step()
        } else {
            ltx2_shifted_sigmas(steps, 1.0)
        }
    });

    let path_buf = ckpt_path.as_ref().to_path_buf();
    let st = SafetensorsFile::open(&path_buf)?;

    let (v_ctx_bf16, a_ctx_bf16, ctx_tok) = if ctx_is_already_processed {
        let mut vb = Vec::with_capacity(ctx_in_tokens * LTX2_V_DIM);
        let mut ab = Vec::with_capacity(ctx_in_tokens * LTX2_A_DIM);
        let stride = LTX2_V_DIM + LTX2_A_DIM;
        for t in 0..ctx_in_tokens {
            let row = &raw_or_processed_ctx_f32[t * stride..(t + 1) * stride];
            for &x in &row[0..LTX2_V_DIM] {
                vb.push(bf16::from_f32(x));
            }
            for &x in &row[LTX2_V_DIM..stride] {
                ab.push(bf16::from_f32(x));
            }
        }
        (
            bytemuck::cast_slice(&vb).to_vec(),
            bytemuck::cast_slice(&ab).to_vec(),
            ctx_in_tokens,
        )
    } else {
        preprocess_ltx2_text_embeds_from_st(backend, &st, raw_or_processed_ctx_f32, ctx_in_tokens)?
    };

    let v_tok = vid_f * vid_h * vid_w;
    let mut model = Ltx2AvModel::load_from_st(
        backend,
        &st,
        path_buf,
        v_tok,
        aud_t,
        ctx_tok,
        &options.attn,
        t_total0,
    )?;
    drop(st);
    model.prehoist_sigmas(&sigmas);
    model.ensure_prewarmed(v_tok, aud_t, ctx_tok, &options.attn)?;
    let total_load_s = t_total0.elapsed().as_secs_f64();

    let mut res = model.sample_euler(
        &v_ctx_bf16,
        &a_ctx_bf16,
        ctx_tok,
        noise_video,
        noise_audio,
        vid_f,
        vid_h,
        vid_w,
        aud_t,
        &sigmas,
        options,
    )?;
    res.load_s = total_load_s;
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ltx2_patchify_roundtrip() {
        let v: Vec<f32> = (0..(128 * 3 * 4 * 5)).map(|i| (i as f32) * 0.01).collect();
        let pv = patchify_ltx_video(&v, 3, 4, 5);
        let uv = unpatchify_ltx_video(&pv, 3, 4, 5);
        assert_eq!(v, uv);

        let a: Vec<f32> = (0..(8 * 7 * 16)).map(|i| (i as f32) * 0.02).collect();
        let pa = patchify_ltx_audio(&a, 7);
        let ua = unpatchify_ltx_audio(&pa, 7);
        assert_eq!(a, ua);
    }

    #[test]
    fn test_ltx2_split_rope_shapes_and_padding() {
        let ((vc, vs), (vcc, vcs)) = build_video_3d_and_cross_rope(2, 4, 4, 25.0);
        assert_eq!(vc.len(), 32 * 2048);
        assert_eq!(vs.len(), 32 * 2048);
        // First 2 freqs of each token are padded (`cos = 1.0`, `sin = 0.0`) because `4096/2 - 3*682 = 2`.
        assert_eq!(vc[0], 1.0);
        assert_eq!(vc[1], 1.0);
        assert_eq!(vs[0], 0.0);
        assert_eq!(vs[1], 0.0);
        assert_eq!(vcc.len(), 32 * 1024);
        assert_eq!(vcs.len(), 32 * 1024);
    }
}
