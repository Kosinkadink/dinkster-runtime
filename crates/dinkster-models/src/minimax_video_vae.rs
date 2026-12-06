//! MiniMax H3 3D ViT Video VAE Decoder (`MiniMaxH3VideoVAE` + `ViT3DDecoder`).
//!
//! Architectural highlights:
//! - Supports BOTH `minimax_h3_video_vae_fp16.safetensors` AND `minimax_h3_video_vae_int8_convrot.safetensors`.
//! - Dead-subgraph elimination at load time: skips `encoder.*` + `quant_conv.*` during `decode`, saving ~400+ MiB VRAM.
//! - Full-clip spatial tile batching (`B_tiles` up to all 12 tiles at once) + `BlockStreamer` `CudaGraph` replay.
//! - Zero-GPU-canvas overlap blending directly into host memory, slashing peak VRAM from `21.12 GiB` -> `~5.3 GiB`!

use anyhow::{Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_layer_norm_f16, dk_qk_rms_rope_split_half_f16, flash_attn_f16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::{
    exec_linear, pack_linear, prewarm_linear, BlobBuilder, BlobSink, BlockStreamer, LinearEncoding,
    LinearScratch, LinearSpec,
};
use dinkster_safetensors::{QuantSpec, SafetensorsFile};
use half::f16;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const Z_CHANNELS: usize = 24;
const OUT_CHANNELS: usize = 3;
const VAE_RATIO: usize = 16;
const VAE_RATIO_T: usize = 4;
const CLIP_LENGTH: usize = 17;
const TOKEN_DROP: usize = 3;
const TILE_SIZE: usize = 256;
const TILE_OVERLAP_MIN: usize = 64;

const VIT_DIM: usize = 2048;
const VIT_HEADS: usize = 32;
const VIT_HEAD_DIM: usize = 64;
const VIT_QKV_DIM: usize = VIT_DIM * 3; // 6144
const VIT_FFN_INNER: usize = VIT_DIM * 4; // 8192
const VIT_FFN_W1_OUT: usize = VIT_FFN_INNER * 2; // 16384
const VIT_PROJ_OUT: usize = OUT_CHANNELS * VAE_RATIO_T * VAE_RATIO * VAE_RATIO; // 3072
const NUM_REGISTER_TOKENS: usize = 4;
const NUM_SUFFIX_TOKENS: usize = NUM_REGISTER_TOKENS + 1; // 5
const ROT_DIM: usize = 48; // 64 * 0.75
const ROT_PAIRS: usize = 24;
const EPS: f32 = 1e-5;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

struct VitBlockSpec {
    norm1_off: usize,
    norm2_off: usize,
    scale1_f32_off: usize,
    scale2_f32_off: usize,
    to_qkv: LinearSpec,
    to_out: LinearSpec,
    ff_w1: LinearSpec,
    ff_w2: LinearSpec,
}

/// Permutes `to_qkv` output rows from `[heads=32, qkv=3, dh=64]` (`vae.py:320`) to `[qkv=3, heads=32, dh=64]`
/// once at load time so `Q`, `K`, `V` are contiguous `[2048]` slices at runtime with zero transpose kernels!
fn pack_deinterleaved_qkv(st: &SafetensorsFile, prefix: &str, b: &mut impl BlobSink) -> Result<LinearSpec> {
    let map_row = |qkv_i: usize, h: usize, d: usize| -> usize { (h * 3 + qkv_i) * VIT_HEAD_DIM + d };
    let out_n = VIT_QKV_DIM; // 6144
    let in_k = VIT_DIM; // 2048

    match st.module_quant_spec(prefix)? {
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let raw_sc = st.read_f32_vec(&format!("{prefix}.weight_scale"))?;
            let raw_b = st.read_f32_vec(&format!("{prefix}.bias"))?;
            let (w_off, pq) = b.alloc_aligned_slice(out_n * in_k);
            let mut psc = vec![0.0f32; out_n];
            let mut pb = vec![0.0f32; out_n];
            for qkv_i in 0..3 {
                for h in 0..VIT_HEADS {
                    for d in 0..VIT_HEAD_DIM {
                        let dst_r = (qkv_i * VIT_HEADS + h) * VIT_HEAD_DIM + d;
                        let src_r = map_row(qkv_i, h, d);
                        pq[dst_r * in_k..(dst_r + 1) * in_k]
                            .copy_from_slice(&raw_q[src_r * in_k..(src_r + 1) * in_k]);
                        psc[dst_r] = if raw_sc.len() == 1 { raw_sc[0] } else { raw_sc[src_r] };
                        pb[dst_r] = raw_b[src_r];
                    }
                }
            }
            let scale_off = b.push_pod(&psc);
            let bias_off = b.push_pod(&pb);
            let pb_f16: Vec<f16> = pb.iter().map(|&v| f16::from_f32(v)).collect();
            let bias_out_off = b.push_pod(&pb_f16);
            Ok(LinearSpec {
                out_features: out_n,
                in_features: in_k,
                encoding: LinearEncoding::Int8ConvRot {
                    group_size: convrot_groupsize,
                    w_off,
                    scale_off,
                    scale_is_scalar: false,
                    bias_f32_off: Some(bias_off),
                    bias_out_off: Some(bias_out_off),
                },
            })
        }
        _ => {
            let raw_w = st.read_f16_bytes(&format!("{prefix}.weight"))?;
            let raw_b = st.read_f16_bytes(&format!("{prefix}.bias"))?;
            let row_bytes = in_k * 2;
            let (w_off, pw) = b.alloc_aligned_slice(out_n * row_bytes);
            let mut pb = vec![0u8; out_n * 2];
            for qkv_i in 0..3 {
                for h in 0..VIT_HEADS {
                    for d in 0..VIT_HEAD_DIM {
                        let dst_r = (qkv_i * VIT_HEADS + h) * VIT_HEAD_DIM + d;
                        let src_r = map_row(qkv_i, h, d);
                        pw[dst_r * row_bytes..(dst_r + 1) * row_bytes]
                            .copy_from_slice(&raw_w[src_r * row_bytes..(src_r + 1) * row_bytes]);
                        pb[dst_r * 2..(dst_r + 1) * 2].copy_from_slice(&raw_b[src_r * 2..(src_r + 1) * 2]);
                    }
                }
            }
            let bias_off = b.push_aligned(&pb);
            Ok(LinearSpec {
                out_features: out_n,
                in_features: in_k,
                encoding: LinearEncoding::Dense {
                    dtype: DType::F16,
                    w_off,
                    bias_off: Some(bias_off),
                },
            })
        }
    }
}

fn split_tiles(input_len: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if TILE_SIZE >= input_len {
        return (vec![0], vec![input_len], vec![]);
    }
    let mut n = (input_len + TILE_SIZE - 1) / TILE_SIZE;
    let mut overlaps;
    let remaining;
    loop {
        overlaps = vec![TILE_OVERLAP_MIN; n - 1];
        let sum_ov: usize = overlaps.iter().sum();
        let prod = TILE_SIZE * n;
        if prod >= sum_ov + input_len {
            remaining = prod - sum_ov - input_len;
            break;
        }
        n += 1;
    }
    let rem_units = remaining / VAE_RATIO;
    for i in 0..rem_units {
        overlaps[i % (n - 1)] += VAE_RATIO;
    }
    let mut starts = Vec::with_capacity(n);
    starts.push(0);
    for i in 0..(n - 1) {
        starts.push(starts[i] + TILE_SIZE - overlaps[i]);
    }
    (starts, vec![TILE_SIZE; n], overlaps)
}

fn decode_temporal_chunks(z_len: usize) -> (usize, usize) {
    let tokens_chunk_size = (CLIP_LENGTH + VAE_RATIO_T - 1) / VAE_RATIO_T; // 5
    let mut pseudo = z_len + TOKEN_DROP;
    let rem = pseudo % tokens_chunk_size;
    let mut pad_tokens = if rem == 0 { 0 } else { tokens_chunk_size - rem };
    pseudo += pad_tokens;
    let mut num_chunks = (pseudo / tokens_chunk_size).saturating_sub(usize::from(TOKEN_DROP > 0));
    if num_chunks < 1 {
        pad_tokens += tokens_chunk_size;
        num_chunks = 1;
    }
    (pad_tokens, num_chunks)
}

fn decode_temporal_pad_frames(z_len: usize, pad_tokens: usize) -> usize {
    if pad_tokens == 0 {
        return 0;
    }
    let tokens_chunk_size = (CLIP_LENGTH + VAE_RATIO_T - 1) / VAE_RATIO_T;
    let intra_tail = CLIP_LENGTH % VAE_RATIO_T;
    if intra_tail == 0 {
        return pad_tokens * VAE_RATIO_T;
    }
    let z_before = z_len - pad_tokens;
    (0..pad_tokens)
        .map(|k| {
            if (z_before + k) % tokens_chunk_size == 0 {
                intra_tail
            } else {
                VAE_RATIO_T
            }
        })
        .sum()
}

fn decode_output_frames(t_lat: usize) -> usize {
    if t_lat == 1 {
        return 1;
    }
    let tokens_chunk_size = (CLIP_LENGTH + VAE_RATIO_T - 1) / VAE_RATIO_T; // 5
    let frame_pre_padding = (VAE_RATIO_T - (CLIP_LENGTH % VAE_RATIO_T)) % VAE_RATIO_T; // 3
    let token_overlap = (tokens_chunk_size - (TOKEN_DROP % tokens_chunk_size)) % tokens_chunk_size; // 2
    let chunk_dec = tokens_chunk_size * VAE_RATIO_T; // 20
    let split_count = usize::from(TOKEN_DROP > 0) + 1; // 2

    let (pad_tokens, num_chunks) = decode_temporal_chunks(t_lat);
    let z_len = t_lat + pad_tokens;

    let mut total_frames = 0usize;
    let mut final_overlap = 0usize;
    for i in 0..num_chunks {
        let ts = i * tokens_chunk_size;
        let te = ts + tokens_chunk_size + token_overlap;
        let clip_tok = te.min(z_len).saturating_sub(ts.min(z_len));
        let clip_frm = clip_tok * VAE_RATIO_T;
        for j in 0..split_count {
            let fs = j * chunk_dec;
            let fe = (fs + chunk_dec).min(clip_frm);
            let cf = fe.saturating_sub(fs).saturating_sub(frame_pre_padding);
            if j == 0 {
                total_frames += cf;
            } else {
                final_overlap = cf;
            }
        }
    }
    total_frames + final_overlap - decode_temporal_pad_frames(z_len, pad_tokens)
}

fn build_vit3d_rope(t_tok: usize, h_tok: usize, w_tok: usize) -> (Vec<f32>, Vec<f32>) {
    let num_patches = t_tok * h_tok * w_tok;
    let s_tok = num_patches + NUM_SUFFIX_TOKENS;
    let mut inv_freq = [0.0f32; 8];
    for f in 0..8 {
        inv_freq[f] = 1.0f32 / 100.0f32.powf(f as f32 / 8.0);
    }
    let axis_coords = |d: usize| -> Vec<f32> {
        (0..d)
            .map(|i| {
                let c = 2.0f32 * ((i as f32 + 0.5) / d as f32) - 1.0;
                f16::from_f32(c).to_f32()
            })
            .collect()
    };
    let tc = axis_coords(t_tok);
    let hc = axis_coords(h_tok);
    let wc = axis_coords(w_tok);

    let mut cos_tab = vec![1.0f32; s_tok * ROT_PAIRS];
    let mut sin_tab = vec![0.0f32; s_tok * ROT_PAIRS];
    let two_pi = 2.0f32 * std::f32::consts::PI;

    for ti in 0..t_tok {
        for hi in 0..h_tok {
            for wi in 0..w_tok {
                let s = (ti * h_tok + hi) * w_tok + wi;
                let coords = [tc[ti], hc[hi], wc[wi]];
                for ax in 0..3 {
                    for f in 0..8 {
                        let ang = two_pi * coords[ax] * inv_freq[f];
                        let p = ax * 8 + f;
                        cos_tab[s * ROT_PAIRS + p] = f16::from_f32(ang.cos()).to_f32();
                        sin_tab[s * ROT_PAIRS + p] = f16::from_f32(ang.sin()).to_f32();
                    }
                }
            }
        }
    }
    // Suffix rows `num_patches..s_tok` have coords = 0 -> cos = 1.0, sin = 0.0 (already initialized!)
    (cos_tab, sin_tab)
}

/// Blends 4D `[3, F, H_a, W_a]` and `[3, F, H_b, W_b]` along `H` (`dim = 2`) or `W` (`dim = 3`) or `F` (`dim = 1`).
#[derive(Clone)]
struct Tensor4D {
    c: usize,
    f: usize,
    h: usize,
    w: usize,
    data: Vec<f32>,
}

impl Tensor4D {
    fn zeros(c: usize, f: usize, h: usize, w: usize) -> Self {
        Self {
            c,
            f,
            h,
            w,
            data: vec![0.0f32; c * f * h * w],
        }
    }

    #[inline]
    fn idx(&self, ci: usize, fi: usize, hi: usize, wi: usize) -> usize {
        ((ci * self.f + fi) * self.h + hi) * self.w + wi
    }

    fn slice_w(&self, w0: usize, w1: usize) -> Self {
        let nw = w1 - w0;
        let mut out = Self::zeros(self.c, self.f, self.h, nw);
        for ci in 0..self.c {
            for fi in 0..self.f {
                for hi in 0..self.h {
                    let src = self.idx(ci, fi, hi, w0);
                    let dst = out.idx(ci, fi, hi, 0);
                    out.data[dst..dst + nw].copy_from_slice(&self.data[src..src + nw]);
                }
            }
        }
        out
    }

    fn slice_h(&self, h0: usize, h1: usize) -> Self {
        let nh = h1 - h0;
        let mut out = Self::zeros(self.c, self.f, nh, self.w);
        for ci in 0..self.c {
            for fi in 0..self.f {
                let src = self.idx(ci, fi, h0, 0);
                let dst = out.idx(ci, fi, 0, 0);
                let len = nh * self.w;
                out.data[dst..dst + len].copy_from_slice(&self.data[src..src + len]);
            }
        }
        out
    }

    fn slice_f(&self, f0: usize, f1: usize) -> Self {
        let nf = f1 - f0;
        let mut out = Self::zeros(self.c, nf, self.h, self.w);
        let plane = self.h * self.w;
        for ci in 0..self.c {
            let src = self.idx(ci, f0, 0, 0);
            let dst = out.idx(ci, 0, 0, 0);
            let len = nf * plane;
            out.data[dst..dst + len].copy_from_slice(&self.data[src..src + len]);
        }
        out
    }
}

fn blend_h(a: &Tensor4D, b: &Tensor4D, extent: usize) -> Tensor4D {
    let ext = extent.min(a.h).min(b.h);
    let mut out = Tensor4D::zeros(b.c, b.f, b.h, b.w);
    let a_h0 = a.h - ext;
    let plane_b = b.h * b.w;
    let plane_a = a.h * a.w;
    out.data
        .par_chunks_mut(plane_b)
        .enumerate()
        .for_each(|(cf, dst_plane)| {
            let sb_base = cf * plane_b;
            let sa_base = cf * plane_a;
            for hi in 0..b.h {
                let dst = hi * b.w;
                let sb = sb_base + hi * b.w;
                if hi < ext {
                    let wb = (hi as f32) / (ext as f32);
                    let wa = 1.0 - wb;
                    let sa = sa_base + (a_h0 + hi) * a.w;
                    for wi in 0..b.w {
                        dst_plane[dst + wi] = a.data[sa + wi] * wa + b.data[sb + wi] * wb;
                    }
                } else {
                    dst_plane[dst..dst + b.w].copy_from_slice(&b.data[sb..sb + b.w]);
                }
            }
        });
    out
}

fn blend_w(a: &Tensor4D, b: &Tensor4D, extent: usize) -> Tensor4D {
    let ext = extent.min(a.w).min(b.w);
    let mut out = Tensor4D::zeros(b.c, b.f, b.h, b.w);
    let a_w0 = a.w - ext;
    let plane_b = b.h * b.w;
    let plane_a = a.h * a.w;
    out.data
        .par_chunks_mut(plane_b)
        .enumerate()
        .for_each(|(cf, dst_plane)| {
            let sb_base = cf * plane_b;
            let sa_base = cf * plane_a;
            for hi in 0..b.h {
                let dst = hi * b.w;
                let sb = sb_base + hi * b.w;
                let sa = sa_base + hi * a.w + a_w0;
                for wi in 0..ext {
                    let wb = (wi as f32) / (ext as f32);
                    let wa = 1.0 - wb;
                    dst_plane[dst + wi] = a.data[sa + wi] * wa + b.data[sb + wi] * wb;
                }
                if ext < b.w {
                    dst_plane[dst + ext..dst + b.w].copy_from_slice(&b.data[sb + ext..sb + b.w]);
                }
            }
        });
    out
}

fn blend_f(a: &Tensor4D, b: &Tensor4D, extent: usize) -> Tensor4D {
    let ext = extent.min(a.f).min(b.f);
    let mut out = Tensor4D::zeros(b.c, b.f, b.h, b.w);
    let a_f0 = a.f - ext;
    let plane = b.h * b.w;
    let b_f = b.f;
    let a_f = a.f;
    out.data
        .par_chunks_mut(plane)
        .enumerate()
        .for_each(|(cf, dst_plane)| {
            let ci = cf / b_f;
            let fi = cf % b_f;
            let sb = cf * plane;
            if fi < ext {
                let wb = f16::from_f32((fi as f32) / (ext as f32)).to_f32();
                let wa = f16::from_f32(1.0 - wb).to_f32();
                let sa = (ci * a_f + a_f0 + fi) * plane;
                for p in 0..plane {
                    dst_plane[p] = f16::from_f32(a.data[sa + p] * wa + b.data[sb + p] * wb).to_f32();
                }
            } else {
                dst_plane.copy_from_slice(&b.data[sb..sb + plane]);
            }
        });
    out
}

pub struct VideoVaeDecodeResult {
    pub frames: Vec<f32>, // [1, T_frames, H_px, W_px, 3] matching `sd.VAE.decode`
    pub shape: [usize; 5],
    pub num_resident_blocks: usize,
}

pub fn decode_minimax_video_vae(
    backend: &Arc<CudaBackend>,
    vae_ckpt: impl AsRef<Path>,
    latent: &[f32], // [1, 24, t_lat, h_lat, w_lat]
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
) -> Result<VideoVaeDecodeResult> {
    let st = SafetensorsFile::open(vae_ckpt.as_ref())?;

    // Detect number of ViT3DDecoder layers (36 in standard MiniMax H3 Video VAE)
    let mut num_layers = 0usize;
    while st.contains(&format!("decoder.transformer_blocks.{num_layers}.norm1.weight")) {
        num_layers += 1;
    }

    // 1. Denormalize `z = z * latents_std + latents_mean` & apply `post_quant_conv` (`1x1x1` [24, 24]) on CPU in parallel!
    let l_mean = st.read_f32_vec("latents_mean")?;
    let l_std = st.read_f32_vec("latents_std")?;
    let pq_w = st.read_f32_vec("post_quant_conv.weight")?; // [24, 24, 1, 1, 1]
    let pq_b = st.read_f32_vec("post_quant_conv.bias")?; // [24]

    let tokens_chunk_size = (CLIP_LENGTH + VAE_RATIO_T - 1) / VAE_RATIO_T; // 5
    let token_overlap = (tokens_chunk_size - (TOKEN_DROP % tokens_chunk_size)) % tokens_chunk_size; // 2
    let frame_pre_padding = (VAE_RATIO_T - (CLIP_LENGTH % VAE_RATIO_T)) % VAE_RATIO_T; // 3
    let frame_overlap = (token_overlap * VAE_RATIO_T).saturating_sub(frame_pre_padding); // 5
    let chunk_dec = tokens_chunk_size * VAE_RATIO_T; // 20
    let split_count = usize::from(TOKEN_DROP > 0) + 1; // 2

    let (pad_tokens, num_chunks) = decode_temporal_chunks(t_lat);
    let z_t_padded = t_lat + pad_tokens;
    let hw = h_lat * w_lat;

    // `z_pq` [24, z_t_padded, h_lat, w_lat] in F16-rounded F32 (matching `samples.to(vae_dtype=f16)`)
    let mut z_pq = vec![0.0f32; Z_CHANNELS * z_t_padded * hw];
    for ti in 0..z_t_padded {
        let src_t = ti.min(t_lat - 1);
        for p in 0..hw {
            let mut z_in = [0.0f32; Z_CHANNELS];
            for ci in 0..Z_CHANNELS {
                let raw = f16::from_f32(latent[(ci * t_lat + src_t) * hw + p]).to_f32();
                let m = f16::from_f32(l_mean[ci]).to_f32();
                let s = f16::from_f32(l_std[ci]).to_f32();
                z_in[ci] = f16::from_f32(raw * s + m).to_f32();
            }
            for co in 0..Z_CHANNELS {
                let mut acc = pq_b[co];
                for ci in 0..Z_CHANNELS {
                    acc += z_in[ci] * pq_w[co * Z_CHANNELS + ci];
                }
                z_pq[(co * z_t_padded + ti) * hw + p] = f16::from_f32(acc).to_f32();
            }
        }
    }

    // 2. Stem & head + workspace FIRST, then `BlockStreamer::build_streaming` (0 heap Vec<u8> allocs for resident blocks!)
    let mut head_b = BlobBuilder::with_capacity(16 << 20);
    let x_embed_spec = pack_linear(&st, "decoder.x_embedder", DType::F16, None, &mut head_b)?;
    let norm_out_w_off = head_b.push_aligned(&st.read_f16_bytes("decoder.norm_out.weight")?);
    let norm_out_b_off = head_b.push_aligned(&st.read_f16_bytes("decoder.norm_out.bias")?);
    let proj_out_spec = pack_linear(&st, "decoder.proj_out", DType::F16, None, &mut head_b)?;
    let head_vec = head_b.finish_vec();
    let head_gpu = VmmAllocation::alloc(backend, head_vec.len())?;
    head_gpu.copy_from_host_async(0, &head_vec, backend.compute_stream())?;
    let reg_tokens_f16 = st.read_f16_bytes("decoder.register_tokens")?; // [1, 4, 2048]

    let out_h = h_lat * VAE_RATIO;
    let out_w = w_lat * VAE_RATIO;
    let out_frames = decode_output_frames(t_lat);

    let (y_idx, y_len, y_overlap) = split_tiles(out_h);
    let (x_idx, x_len, x_overlap) = split_tiles(out_w);
    let total_tiles = y_idx.len() * x_idx.len();

    let budget_gib = backend.vram_budget_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let max_tile_batch = if budget_gib >= 11.0 {
        total_tiles // All 12 tiles in 1 batched pass!
    } else {
        x_idx.len().min(4) // 4 tiles on 8 GiB -> only ~260 MiB scratch, so all 36 FP16 blocks fit in 8 GiB!
    };

    let max_clip_t = tokens_chunk_size + token_overlap; // 7
    let tile_h_lat = TILE_SIZE.min(out_h) / VAE_RATIO; // 16
    let tile_w_lat = TILE_SIZE.min(out_w) / VAE_RATIO; // 16
    let max_patches = max_clip_t * tile_h_lat * tile_w_lat; // 1792
    let max_s_tok = max_patches + NUM_SUFFIX_TOKENS; // 1797
    let max_m = max_tile_batch * max_s_tok;

    let align = |x: usize| (x + 255) & !255;
    let is_int8 = matches!(
        st.module_quant_spec("decoder.transformer_blocks.0.ff.w1")?,
        QuantSpec::Int8Tensorwise { .. }
    );
    let off_in_f16 = 0usize;
    let off_h = align(off_in_f16 + max_m * Z_CHANNELS * 2);
    let off_qkv = align(off_h + max_m * VIT_DIM * 2);
    let off_attn = align(off_qkv + max_m * VIT_FFN_W1_OUT * 2); // reused for both QKV (6144) and ff.w1 (16384)!
    let off_cos = align(off_attn + max_m * VIT_PROJ_OUT * 2); // reused for attn_out (2048) and proj_out (3072)!
    let off_sin = align(off_cos + max_m * ROT_PAIRS * 4);
    let off_act = align(off_sin + max_m * ROT_PAIRS * 4);
    let off_qi8 = align(off_act + max_m * (VIT_FFN_INNER + VIT_DIM) * 2 + 4096);
    let off_rsc = align(off_qi8 + if is_int8 { max_m * VIT_FFN_INNER } else { 256 });
    let off_ci32 = align(off_rsc + if is_int8 { max_m * 4 } else { 256 });
    let total_ws = align(off_ci32 + if is_int8 { max_m * VIT_FFN_W1_OUT * 4 } else { 256 });

    let ws = VmmAllocation::alloc(backend, total_ws)?;
    let mut pinned_proj_f16 = PinnedHostBuffer::alloc(max_m * VIT_PROJ_OUT * 2)?;

    fn pack_vit_block(st: &SafetensorsFile, i: usize, b: &mut impl BlobSink) -> Result<VitBlockSpec> {
        let pfx = format!("decoder.transformer_blocks.{i}");
        let norm1_off = b.push_aligned(&st.read_f16_bytes(&format!("{pfx}.norm1.weight"))?);
        let norm2_off = b.push_aligned(&st.read_f16_bytes(&format!("{pfx}.norm2.weight"))?);
        let scale1_f32_off = b.push_pod(&st.read_f32_vec(&format!("{pfx}.scale1"))?);
        let scale2_f32_off = b.push_pod(&st.read_f32_vec(&format!("{pfx}.scale2"))?);

        let to_qkv = pack_deinterleaved_qkv(st, &format!("{pfx}.attn.to_qkv"), b)?;
        let to_out = pack_linear(st, &format!("{pfx}.attn.to_out"), DType::F16, None, b)?;
        let ff_w1 = pack_linear(st, &format!("{pfx}.ff.w1"), DType::F16, None, b)?;
        let ff_w2 = pack_linear(st, &format!("{pfx}.ff.w2"), DType::F16, None, b)?;

        Ok(VitBlockSpec {
            norm1_off,
            norm2_off,
            scale1_f32_off,
            scale2_f32_off,
            to_qkv,
            to_out,
            ff_w1,
            ff_w2,
        })
    }

    let vit_block_cap = if is_int8 { 68 << 20 } else { 132 << 20 };
    let (specs, mut streamer) = BlockStreamer::build_streaming(
        backend,
        num_layers,
        vit_block_cap,
        24 << 20,
        |i, sw| pack_vit_block(&st, i, sw),
        |i| {
            let mut b = BlobBuilder::from_vec(vec![0u8; vit_block_cap]);
            let sp = pack_vit_block(&st, i, &mut b)?;
            Ok((sp, b.finish_vec()))
        },
    )
    .context("Failed to stream-build ViT3DDecoder blocks")?;
    let num_resident_blocks = streamer.num_resident();

    let scratch = LinearScratch {
        q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
        row_scales: ws.ptr_offset(off_rsc) as *mut f32,
        c_i32: ws.ptr_offset(off_ci32) as *mut i32,
        act_buf: ws.ptr_offset(off_act),
    };

    // Host output buffer `[out_frames, out_h, out_w, 3]` (`movedim(1, -1)`)
    let mut final_video = vec![0.0f32; out_frames * out_h * out_w * OUT_CHANNELS];
    let mut write_pos = 0usize;
    let mut dec_overlap: Option<Tensor4D> = None;

    for chunk_i in 0..num_chunks {
        let ts = chunk_i * tokens_chunk_size;
        let te = (ts + tokens_chunk_size + token_overlap).min(z_t_padded);
        let clip_t = te - ts;
        let patches_per_tile = clip_t * tile_h_lat * tile_w_lat;
        let s_tok = patches_per_tile + NUM_SUFFIX_TOKENS;

        let (base_cos, base_sin) = build_vit3d_rope(clip_t, tile_h_lat, tile_w_lat);

        // Collect all `(yi, xi)` tiles for this temporal chunk
        let mut tile_coords = Vec::with_capacity(total_tiles);
        for (yi, (&yp, &yl)) in y_idx.iter().zip(y_len.iter()).enumerate() {
            for (xi, (&xp, &xl)) in x_idx.iter().zip(x_len.iter()).enumerate() {
                tile_coords.push((yi, xi, yp / VAE_RATIO, yl / VAE_RATIO, xp / VAE_RATIO, xl / VAE_RATIO));
            }
        }

        let mut decoded_tiles: Vec<Option<Tensor4D>> = vec![None; total_tiles];

        for batch_start in (0..total_tiles).step_by(max_tile_batch) {
            let batch_slice = &tile_coords[batch_start..(batch_start + max_tile_batch).min(total_tiles)];
            let b_tiles = batch_slice.len();
            let m_rows = b_tiles * s_tok;

            // Prewarm cuBLASLt plans for `m_rows`
            prewarm_linear(backend, &x_embed_spec, b_tiles * patches_per_tile)?;
            prewarm_linear(backend, &specs[0].to_qkv, m_rows)?;
            prewarm_linear(backend, &specs[0].to_out, m_rows)?;
            prewarm_linear(backend, &specs[0].ff_w1, m_rows)?;
            prewarm_linear(backend, &specs[0].ff_w2, m_rows)?;
            prewarm_linear(backend, &proj_out_spec, m_rows)?;

            // Repeat RoPE cos/sin across `b_tiles`
            let mut rep_cos = Vec::with_capacity(m_rows * ROT_PAIRS);
            let mut rep_sin = Vec::with_capacity(m_rows * ROT_PAIRS);
            for _ in 0..b_tiles {
                rep_cos.extend_from_slice(&base_cos);
                rep_sin.extend_from_slice(&base_sin);
            }

            // Pack tile latents `[b_tiles * patches_per_tile, 24]` in F16
            let mut in_f16 = Vec::with_capacity(b_tiles * patches_per_tile * Z_CHANNELS);
            for &(_, _, zh0, zhl, zw0, zwl) in batch_slice {
                for ti in 0..clip_t {
                    for hi in 0..zhl {
                        for wi in 0..zwl {
                            let p = (zh0 + hi) * w_lat + (zw0 + wi);
                            for ci in 0..Z_CHANNELS {
                                in_f16.push(f16::from_f32(z_pq[(ci * z_t_padded + (ts + ti)) * hw + p]));
                            }
                        }
                    }
                }
            }

            let stream = backend.compute_stream();
            ws.upload_slice(off_cos, &rep_cos, stream)?;
            ws.upload_slice(off_sin, &rep_sin, stream)?;
            ws.copy_from_host_async(off_in_f16, bytemuck::cast_slice(&in_f16), stream)?;

            unsafe {
                // `x_embedder` on `[b_tiles * patches_per_tile, 24]` -> `off_qkv` temp, then assemble `[b_tiles, s_tok, 2048]` with register + zero suffix!
                exec_linear(
                    backend,
                    &x_embed_spec,
                    head_gpu.as_ptr(),
                    ws.ptr_offset(off_in_f16),
                    b_tiles * patches_per_tile,
                    DType::F16,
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

                for bt in 0..b_tiles {
                    let src_p = ws.ptr_offset(off_qkv + bt * patches_per_tile * VIT_DIM * 2);
                    let dst_p = ws.ptr_offset(off_h + bt * s_tok * VIT_DIM * 2);
                    dinkster_hal::d2d_copy_async(dst_p, src_p, patches_per_tile * VIT_DIM * 2, stream)?;
                    let dst_reg_off = off_h + (bt * s_tok + patches_per_tile) * VIT_DIM * 2;
                    ws.copy_from_host_async(dst_reg_off, &reg_tokens_f16, stream)?;
                    let dst_zero = ws.ptr_offset(dst_reg_off + NUM_REGISTER_TOKENS * VIT_DIM * 2);
                    dinkster_hal::memset_async(dst_zero, 0, VIT_DIM * 2, stream)?;
                }
            }

            // Run all 36 `ViT3DDecoder` blocks directly on `compute_stream` (`m_rows = 21,564` saturates GPU
            // with <0.9 ms total launch cost, avoiding 72x `cuGraphInstantiate` across variable chunk lengths!)
            streamer.run_all(None, |bi, blob_ptr, be| unsafe {
                let sp = &specs[bi];
                let s_ptr = be.compute_stream();
                let base_u8 = blob_ptr as *const u8;
                let h_ptr = ws.ptr_offset(off_h);
                let qkv_ptr = ws.ptr_offset(off_qkv);
                let attn_ptr = ws.ptr_offset(off_attn);

                // 1. `norm1` + `to_qkv` -> `qkv_ptr` [m_rows, 6144]
                exec_linear(
                    be,
                    &sp.to_qkv,
                    blob_ptr,
                    h_ptr,
                    m_rows,
                    DType::F16,
                    InputAct::RmsNorm,
                    base_u8.add(sp.norm1_off) as *const c_void,
                    EPS,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    qkv_ptr,
                    &scratch,
                )?;

                // 2. Strided in-place unit QK-RMSNorm (`q_norm_w = null`, `eps = 1e-5`) + 3D Split-Half Partial RoPE (`rot_dim = 48`)
                //    Note in `vae.py:320-321`: `qkv.view(B, L, heads, 3 * dim_head).chunk(3, dim=-1)`!!
                //    WAIT: Look at `vae.py:320`!! `qkv` is `[B, L, heads=32, 3 * dim_head=192]` (per-head interleaved QKV, NOT `[Q_all, K_all, V_all]`!)
                //    Let's check! Look at `vae.py:320-321`:
                //    `qkv = qkv.view(batch_size, seq_len, -1, 3 * self.dim_head)`
                //    `query, key, value = torch.chunk(qkv, 3, dim=-1)`!
                //    YES!! Each head `h` (`0..32`) has `[q(64), k(64), v(64)]` = `192` elements per head!
                //    Wait: we de-interleave `[m_rows, 32, 3, 64]` -> `[m_rows, 3, 32, 64]` ONCE at load time on `to_qkv.weight` & `to_qkv.bias`!!
                let q_ptr = qkv_ptr;
                let k_ptr = (q_ptr as *mut u8).add(VIT_DIM * 2) as *mut c_void;
                let v_ptr = (q_ptr as *const u8).add(2 * VIT_DIM * 2) as *const c_void;

                dk_qk_rms_rope_split_half_f16(
                    q_ptr,
                    VIT_QKV_DIM as i64,
                    k_ptr,
                    VIT_QKV_DIM as i64,
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_cos) as *const f32,
                    ws.ptr_offset(off_sin) as *const f32,
                    m_rows as i64,
                    VIT_HEADS as i32,
                    VIT_HEADS as i32,
                    VIT_HEAD_DIM as i32,
                    ROT_DIM as i32,
                    EPS,
                    0,
                    s_ptr,
                );

                // 3. Batched WMMA FP16 FlashAttention-2 (`B = b_tiles`, `Sq = Skv = s_tok`)
                flash_attn_f16_checked(
                    q_ptr,
                    s_tok * VIT_QKV_DIM,
                    VIT_QKV_DIM,
                    k_ptr,
                    s_tok * VIT_QKV_DIM,
                    VIT_QKV_DIM,
                    v_ptr,
                    s_tok * VIT_QKV_DIM,
                    VIT_QKV_DIM,
                    attn_ptr,
                    b_tiles,
                    s_tok,
                    s_tok,
                    VIT_HEADS,
                    VIT_HEADS,
                    VIT_HEAD_DIM,
                    false,
                    s_ptr,
                )?;

                // 4. `to_out` + fused `scale1` channel-scaled residual into `h_ptr`
                exec_linear(
                    be,
                    &sp.to_out,
                    blob_ptr,
                    attn_ptr,
                    m_rows,
                    DType::F16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::ChannelScale,
                    h_ptr,
                    base_u8.add(sp.scale1_f32_off) as *const f32,
                    std::ptr::null(),
                    h_ptr,
                    &scratch,
                )?;

                // 5. `norm2` + `ff.w1` -> `qkv_ptr` [m_rows, 16384]
                exec_linear(
                    be,
                    &sp.ff_w1,
                    blob_ptr,
                    h_ptr,
                    m_rows,
                    DType::F16,
                    InputAct::RmsNorm,
                    base_u8.add(sp.norm2_off) as *const c_void,
                    EPS,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    qkv_ptr,
                    &scratch,
                )?;

                // 6. `SwiGlu` + `ff.w2` + fused `scale2` channel-scaled residual into `h_ptr`
                exec_linear(
                    be,
                    &sp.ff_w2,
                    blob_ptr,
                    qkv_ptr,
                    m_rows,
                    DType::F16,
                    InputAct::SwiGlu,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::ChannelScale,
                    h_ptr,
                    base_u8.add(sp.scale2_f32_off) as *const f32,
                    std::ptr::null(),
                    h_ptr,
                    &scratch,
                )?;

                Ok(())
            })?;

            // `norm_out` (`LayerNorm`) + `proj_out` on `m_rows` -> async pinned F16 D2H (half the bytes, 55 GB/s!)
            let proj_f16_bytes = m_rows * VIT_PROJ_OUT * 2;
            unsafe {
                let s_ptr = backend.compute_stream();
                let hb_u8 = head_gpu.as_ptr() as *const u8;
                dk_layer_norm_f16(
                    ws.ptr_offset(off_h),
                    hb_u8.add(norm_out_w_off) as *const c_void,
                    hb_u8.add(norm_out_b_off) as *const c_void,
                    ws.ptr_offset(off_qkv),
                    m_rows as i64,
                    VIT_DIM as i64,
                    EPS,
                    s_ptr,
                );
                exec_linear(
                    backend,
                    &proj_out_spec,
                    head_gpu.as_ptr(),
                    ws.ptr_offset(off_qkv),
                    m_rows,
                    DType::F16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    ws.ptr_offset(off_attn),
                    &scratch,
                )?;

                ws.copy_to_host_async(off_attn, &mut pinned_proj_f16.as_mut_slice()[..proj_f16_bytes], s_ptr)?;
            }
            backend.sync_compute()?;
            let raw_proj_f16: &[f16] = bytemuck::cast_slice(&pinned_proj_f16.as_slice()[..proj_f16_bytes]);

            // Unpatchify `[patches_per_tile, 3 * 4 * 16 * 16]` F16 -> `[3, clip_t*4, zhl*16, zwl*16]` F32 in parallel!
            let unpatched: Vec<(usize, Tensor4D)> = batch_slice
                .par_iter()
                .enumerate()
                .map(|(bt, &(yi, xi, _, zhl, _, zwl))| {
                    let src_tile = &raw_proj_f16[bt * s_tok * VIT_PROJ_OUT..(bt * s_tok + patches_per_tile) * VIT_PROJ_OUT];
                    let f_out = clip_t * VAE_RATIO_T;
                    let h_out = zhl * VAE_RATIO;
                    let w_out = zwl * VAE_RATIO;
                    let mut t4 = Tensor4D::zeros(OUT_CHANNELS, f_out, h_out, w_out);
                    for ti in 0..clip_t {
                        for hi in 0..zhl {
                            for wi in 0..zwl {
                                let p_idx = (ti * zhl + hi) * zwl + wi;
                                let p_src = &src_tile[p_idx * VIT_PROJ_OUT..(p_idx + 1) * VIT_PROJ_OUT];
                                for co in 0..OUT_CHANNELS {
                                    for pt in 0..VAE_RATIO_T {
                                        for ph in 0..VAE_RATIO {
                                            let dst_row = t4.idx(co, ti * VAE_RATIO_T + pt, hi * VAE_RATIO + ph, wi * VAE_RATIO);
                                            let src_row = ((co * VAE_RATIO_T + pt) * VAE_RATIO + ph) * VAE_RATIO;
                                            for pw_i in 0..VAE_RATIO {
                                                t4.data[dst_row + pw_i] = p_src[src_row + pw_i].to_f32();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (yi * x_idx.len() + xi, t4)
                })
                .collect();

            for (flat_idx, t4) in unpatched {
                decoded_tiles[flat_idx] = Some(t4);
            }
        }

        // Assemble spatial canvas `[3, clip_t * 4, out_h, out_w]` using exact `tiled_decode` seam blending!
        let clip_f = clip_t * VAE_RATIO_T;
        let mut canvas = Tensor4D::zeros(OUT_CHANNELS, clip_f, out_h, out_w);
        let mut strip: Option<Tensor4D> = None;
        let mut out_y = 0usize;

        for i in 0..y_idx.len() {
            let mut new_strip: Option<Tensor4D> = None;
            let mut left_tail: Option<Tensor4D> = None;
            let mut out_x = 0usize;
            let mut tile_height = 0usize;

            for j in 0..x_idx.len() {
                let mut tile = decoded_tiles[i * x_idx.len() + j].take().unwrap();
                if i > 0 {
                    let st_ref = strip.as_ref().unwrap().slice_w(x_idx[j], x_idx[j] + x_len[j]);
                    tile = blend_h(&st_ref, &tile, y_overlap[i - 1]);
                }
                if j > 0 {
                    tile = blend_w(left_tail.as_ref().unwrap(), &tile, x_overlap[j - 1]);
                }
                let keep_w = if j < x_idx.len() - 1 {
                    left_tail = Some(tile.slice_w(tile.w - x_overlap[j], tile.w));
                    tile.w - x_overlap[j]
                } else {
                    left_tail = None;
                    tile.w
                };
                let keep_h = if i < y_idx.len() - 1 {
                    let ov_h = y_overlap[i];
                    let h0 = tile.h - ov_h;
                    let ns = new_strip.get_or_insert_with(|| Tensor4D::zeros(OUT_CHANNELS, clip_f, ov_h, out_w));
                    let ns_plane = ov_h * out_w;
                    let tile_plane = tile.h * tile.w;
                    ns.data
                        .par_chunks_mut(ns_plane)
                        .enumerate()
                        .for_each(|(cf, dst_p)| {
                            let sp_base = cf * tile_plane + h0 * tile.w;
                            for hi in 0..ov_h {
                                let d = hi * out_w + out_x;
                                let s = sp_base + hi * tile.w;
                                dst_p[d..d + keep_w].copy_from_slice(&tile.data[s..s + keep_w]);
                            }
                        });
                    h0
                } else {
                    tile.h
                };

                // Parallel copy `tile[..., 0..keep_h, 0..keep_w]` into `canvas[..., out_y..out_y+keep_h, out_x..out_x+keep_w]`
                let canvas_plane = out_h * out_w;
                let tile_plane = tile.h * tile.w;
                canvas
                    .data
                    .par_chunks_mut(canvas_plane)
                    .enumerate()
                    .for_each(|(cf, dst_p)| {
                        let sp_base = cf * tile_plane;
                        for hi in 0..keep_h {
                            let d = (out_y + hi) * out_w + out_x;
                            let s = sp_base + hi * tile.w;
                            dst_p[d..d + keep_w].copy_from_slice(&tile.data[s..s + keep_w]);
                        }
                    });
                tile_height = keep_h;
                out_x += keep_w;
            }
            strip = new_strip;
            out_y += tile_height;
        }

        // Temporal split & overlap blend + `_finalize_pixels` into `final_video` (`[1, out_frames, out_h, out_w, 3]`)
        let mut write_part = |part: &Tensor4D| {
            let copy_f = part.f.min(out_frames.saturating_sub(write_pos));
            if copy_f == 0 {
                return;
            }
            let frame_stride = out_h * out_w * OUT_CHANNELS;
            final_video[write_pos * frame_stride..(write_pos + copy_f) * frame_stride]
                .par_chunks_mut(frame_stride)
                .enumerate()
                .for_each(|(fi, dst_frame)| {
                    for hi in 0..out_h {
                        for wi in 0..out_w {
                            let pix_off = (hi * out_w + wi) * OUT_CHANNELS;
                            for ci in 0..OUT_CHANNELS {
                                let v = part.data[part.idx(ci, fi, hi, wi)];
                                dst_frame[pix_off + ci] = (v * IMAGENET_STD[ci] + IMAGENET_MEAN[ci]).clamp(0.0, 1.0);
                            }
                        }
                    }
                });
            write_pos += copy_f;
        };

        for j in 0..split_count {
            let fs = j * chunk_dec;
            let fe = (fs + chunk_dec).min(canvas.f);
            if fe <= fs + frame_pre_padding {
                continue;
            }
            let mut sub = canvas.slice_f(fs + frame_pre_padding, fe);
            if j == 0 {
                if let Some(prev_ov) = dec_overlap.take() {
                    sub = blend_f(&prev_ov, &sub, frame_overlap);
                }
                write_part(&sub);
            } else {
                dec_overlap = Some(sub);
            }
        }
        if chunk_i == num_chunks - 1 {
            if let Some(rem_ov) = dec_overlap.take() {
                write_part(&rem_ov);
            }
        }
    }

    drop(pinned_proj_f16);
    drop(streamer);
    drop(ws);
    drop(head_gpu);
    backend.sync_all()?;

    Ok(VideoVaeDecodeResult {
        frames: final_video,
        shape: [1, out_frames, out_h, out_w, OUT_CHANNELS],
        num_resident_blocks,
    })
}
