//! MiniMax H3 3D Video VAE & 2D Image VAE Decoder (`MiniMaxH3VideoVAE`, `MiniMaxH3ImageVAE`, & `PH3ImageVAE`).
//.
//! Architectural highlights:
//! - Unified ViT decoder auto-detecting all three MiniMax H3 VAE variants directly from `.safetensors` tensors:
//!   1. `MiniMaxH3VideoVAE` (`minimax_h3_video_vae_{fp16,int8_convrot}.safetensors`): 36 layers, 32 heads (`dim=2048`),
//!      `patch_size_t=4`, 3D RoPE (`rot_dim=48`), temporal overlap chunking + spatial `256x256` tile batching.
//!   2. `MiniMaxH3ImageVAE` (`minimax_h3_image_vae_fp16.safetensors`): 24 layers, 16 heads (`dim=1024`),
//!      `patch_size_t=1`, 2D RoPE (`rot_dim=32`, `rope_dim_ratio=0.5`), 2D `post_quant_conv` (`[24, 24, 1, 1]`),
//!      decoding up to `16.82+ MP` (`4096x4096`+) stills in batched `256x256` tiles with tiny VRAM!
//!   3. `PH3ImageVAE` (`p-h3-image_vae_int8_convrot.safetensors`): 36 layers, 32 heads (`dim=2048`),
//!      `patch_size_t=1`, 3D RoPE (`rot_dim=48`) at fixed time coordinate `2.0 * (0.5 / 7.0) - 1.0`.
//! - Dead-subgraph elimination at load time: skips `encoder.*` + `quant_conv.*` during `decode`.
//! - Zero-GPU-canvas overlap blending directly into host memory.

use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, ManagedWorkspace, PinnedHostBuffer};
use dinkster_kernels::{
    dk_layer_norm_f16, dk_qk_rms_rope_split_half_f16, flash_attn_f16_checked, EpilogueMode,
    InputAct,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_linear, prewarm_linear, BlobBuilder, BlobSink,
    BlockStreamer, LinearEncoding, LinearScratch, LinearSpec,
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
const VIDEO_VAE_RATIO_T: usize = 4;
const CLIP_LENGTH: usize = 17;
const TOKEN_DROP: usize = 3;
const TILE_SIZE: usize = 256;
const TILE_OVERLAP_MIN: usize = 64;

const VIT_HEAD_DIM: usize = 64;
const NUM_REGISTER_TOKENS: usize = 4;
const NUM_SUFFIX_TOKENS: usize = NUM_REGISTER_TOKENS + 1; // 5
const EPS: f32 = 1e-5;
const PH3_IMAGE_FRAME_POSITION: f32 = 2.0 * (0.5 / 7.0) - 1.0;

const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MiniMaxVaeKind {
    Video3D,
    MiniMaxH3Image2D,
    PH3ImageFixedT,
}

#[derive(Debug, Clone)]
struct VitVaeArch {
    kind: MiniMaxVaeKind,
    num_layers: usize,
    dim: usize,
    heads: usize,
    qkv_dim: usize,
    ffn_inner: usize,
    ffn_w1_out: usize,
    patch_size_t: usize,
    proj_out_dim: usize,
    rot_dim: usize,
    rot_pairs: usize,
}

impl VitVaeArch {
    fn detect(st: &SafetensorsFile) -> Result<Self> {
        let mut num_layers = 0usize;
        while st.contains(&format!(
            "decoder.transformer_blocks.{num_layers}.norm1.weight"
        )) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("MiniMax VAE checkpoint contains 0 decoder.transformer_blocks.* layers");
        }
        let (dim, _) = st.linear_logical_shape("decoder.x_embedder")?;
        if dim % VIT_HEAD_DIM != 0 {
            bail!("Unexpected ViT decoder dim {dim} (not divisible by {VIT_HEAD_DIM})");
        }
        let heads = dim / VIT_HEAD_DIM;
        let (proj_out_dim, _) = st.linear_logical_shape("decoder.proj_out")?;
        let patch_px = OUT_CHANNELS * VAE_RATIO * VAE_RATIO; // 768
        if proj_out_dim % patch_px != 0 {
            bail!("Unexpected decoder.proj_out out_features={proj_out_dim} (expected multiple of {patch_px})");
        }
        let patch_size_t = proj_out_dim / patch_px;
        let pq_ndim = st.meta("post_quant_conv.weight")?.shape.len();
        let (kind, rot_dim) = if patch_size_t == 1 {
            if pq_ndim == 4 || heads == 16 {
                (MiniMaxVaeKind::MiniMaxH3Image2D, 32)
            } else {
                (MiniMaxVaeKind::PH3ImageFixedT, 48)
            }
        } else {
            (MiniMaxVaeKind::Video3D, 48)
        };
        let (ffn_w1_out, _) = st.linear_logical_shape("decoder.transformer_blocks.0.ff.w1")?;
        let ffn_inner = ffn_w1_out / 2;
        Ok(Self {
            kind,
            num_layers,
            dim,
            heads,
            qkv_dim: dim * 3,
            ffn_inner,
            ffn_w1_out,
            patch_size_t,
            proj_out_dim,
            rot_dim,
            rot_pairs: rot_dim / 2,
        })
    }
}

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

/// Permutes `to_qkv` output rows from `[heads, qkv=3, dh=64]` (`vae.py:320`) to `[qkv=3, heads, dh=64]`
/// once at load time so `Q`, `K`, `V` are contiguous `[dim]` slices at runtime with zero transpose kernels!
fn pack_deinterleaved_qkv(
    st: &SafetensorsFile,
    arch: &VitVaeArch,
    prefix: &str,
    b: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let heads = arch.heads;
    let map_row =
        |qkv_i: usize, h: usize, d: usize| -> usize { (h * 3 + qkv_i) * VIT_HEAD_DIM + d };
    let out_n = arch.qkv_dim;
    let in_k = arch.dim;

    match st.module_quant_spec(prefix)? {
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let raw_sc = st.read_f32_vec(&format!("{prefix}.weight_scale"))?;
            let raw_b = st.read_f32_vec(&format!("{prefix}.bias"))?;
            let (w_off, pq) = b.alloc_aligned_slice(out_n * in_k);
            let mut psc = vec![0.0f32; out_n];
            let mut pb = vec![0.0f32; out_n];
            for qkv_i in 0..3 {
                for h in 0..heads {
                    for d in 0..VIT_HEAD_DIM {
                        let dst_r = (qkv_i * heads + h) * VIT_HEAD_DIM + d;
                        let src_r = map_row(qkv_i, h, d);
                        pq[dst_r * in_k..(dst_r + 1) * in_k]
                            .copy_from_slice(&raw_q[src_r * in_k..(src_r + 1) * in_k]);
                        psc[dst_r] = if raw_sc.len() == 1 {
                            raw_sc[0]
                        } else {
                            raw_sc[src_r]
                        };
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
                for h in 0..heads {
                    for d in 0..VIT_HEAD_DIM {
                        let dst_r = (qkv_i * heads + h) * VIT_HEAD_DIM + d;
                        let src_r = map_row(qkv_i, h, d);
                        pw[dst_r * row_bytes..(dst_r + 1) * row_bytes]
                            .copy_from_slice(&raw_w[src_r * row_bytes..(src_r + 1) * row_bytes]);
                        pb[dst_r * 2..(dst_r + 1) * 2]
                            .copy_from_slice(&raw_b[src_r * 2..(src_r + 1) * 2]);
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
    let tokens_chunk_size = (CLIP_LENGTH + VIDEO_VAE_RATIO_T - 1) / VIDEO_VAE_RATIO_T; // 5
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
    let tokens_chunk_size = (CLIP_LENGTH + VIDEO_VAE_RATIO_T - 1) / VIDEO_VAE_RATIO_T;
    let intra_tail = CLIP_LENGTH % VIDEO_VAE_RATIO_T;
    if intra_tail == 0 {
        return pad_tokens * VIDEO_VAE_RATIO_T;
    }
    let z_before = z_len - pad_tokens;
    (0..pad_tokens)
        .map(|k| {
            if (z_before + k) % tokens_chunk_size == 0 {
                intra_tail
            } else {
                VIDEO_VAE_RATIO_T
            }
        })
        .sum()
}

fn decode_output_frames(t_lat: usize) -> usize {
    if t_lat == 1 {
        return 1;
    }
    let tokens_chunk_size = (CLIP_LENGTH + VIDEO_VAE_RATIO_T - 1) / VIDEO_VAE_RATIO_T; // 5
    let frame_pre_padding =
        (VIDEO_VAE_RATIO_T - (CLIP_LENGTH % VIDEO_VAE_RATIO_T)) % VIDEO_VAE_RATIO_T; // 3
    let token_overlap = (tokens_chunk_size - (TOKEN_DROP % tokens_chunk_size)) % tokens_chunk_size; // 2
    let chunk_dec = tokens_chunk_size * VIDEO_VAE_RATIO_T; // 20
    let split_count = usize::from(TOKEN_DROP > 0) + 1; // 2

    let (pad_tokens, num_chunks) = decode_temporal_chunks(t_lat);
    let z_len = t_lat + pad_tokens;

    let mut total_frames = 0usize;
    let mut final_overlap = 0usize;
    for i in 0..num_chunks {
        let ts = i * tokens_chunk_size;
        let te = ts + tokens_chunk_size + token_overlap;
        let clip_tok = te.min(z_len).saturating_sub(ts.min(z_len));
        let clip_frm = clip_tok * VIDEO_VAE_RATIO_T;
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

fn build_vit_rope(
    arch: &VitVaeArch,
    t_tok: usize,
    h_tok: usize,
    w_tok: usize,
) -> (Vec<f32>, Vec<f32>) {
    let num_patches = t_tok * h_tok * w_tok;
    let s_tok = num_patches + NUM_SUFFIX_TOKENS;
    let rot_pairs = arch.rot_pairs;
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
    let hc = axis_coords(h_tok);
    let wc = axis_coords(w_tok);

    let mut cos_tab = vec![1.0f32; s_tok * rot_pairs];
    let mut sin_tab = vec![0.0f32; s_tok * rot_pairs];
    let two_pi = 2.0f32 * std::f32::consts::PI;

    match arch.kind {
        MiniMaxVaeKind::MiniMaxH3Image2D => {
            // 2D RoPE over `(H, W)` (`rot_pairs = 16`, `8` inv_freq per axis)
            for ti in 0..t_tok {
                for hi in 0..h_tok {
                    for wi in 0..w_tok {
                        let s = (ti * h_tok + hi) * w_tok + wi;
                        let coords = [hc[hi], wc[wi]];
                        for ax in 0..2 {
                            for f in 0..8 {
                                let ang = two_pi * coords[ax] * inv_freq[f];
                                let p = ax * 8 + f;
                                cos_tab[s * rot_pairs + p] = f16::from_f32(ang.cos()).to_f32();
                                sin_tab[s * rot_pairs + p] = f16::from_f32(ang.sin()).to_f32();
                            }
                        }
                    }
                }
            }
        }
        MiniMaxVaeKind::PH3ImageFixedT => {
            let fixed_t = f16::from_f32(PH3_IMAGE_FRAME_POSITION).to_f32();
            for ti in 0..t_tok {
                for hi in 0..h_tok {
                    for wi in 0..w_tok {
                        let s = (ti * h_tok + hi) * w_tok + wi;
                        let coords = [fixed_t, hc[hi], wc[wi]];
                        for ax in 0..3 {
                            for f in 0..8 {
                                let ang = two_pi * coords[ax] * inv_freq[f];
                                let p = ax * 8 + f;
                                cos_tab[s * rot_pairs + p] = f16::from_f32(ang.cos()).to_f32();
                                sin_tab[s * rot_pairs + p] = f16::from_f32(ang.sin()).to_f32();
                            }
                        }
                    }
                }
            }
        }
        MiniMaxVaeKind::Video3D => {
            let tc = axis_coords(t_tok);
            for ti in 0..t_tok {
                for hi in 0..h_tok {
                    for wi in 0..w_tok {
                        let s = (ti * h_tok + hi) * w_tok + wi;
                        let coords = [tc[ti], hc[hi], wc[wi]];
                        for ax in 0..3 {
                            for f in 0..8 {
                                let ang = two_pi * coords[ax] * inv_freq[f];
                                let p = ax * 8 + f;
                                cos_tab[s * rot_pairs + p] = f16::from_f32(ang.cos()).to_f32();
                                sin_tab[s * rot_pairs + p] = f16::from_f32(ang.sin()).to_f32();
                            }
                        }
                    }
                }
            }
        }
    }
    (cos_tab, sin_tab)
}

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
                    dst_plane[p] =
                        f16::from_f32(a.data[sa + p] * wa + b.data[sb + p] * wb).to_f32();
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

/// Decodes a single-frame `[1, 24, 1, h_lat, w_lat]` (or `[1, 24, h_lat, w_lat]`) image latent
/// through `MiniMaxH3ImageVAE` (`minimax_h3_image_vae_fp16`), `PH3ImageVAE` (`p-h3-image_vae_int8_convrot`),
/// or `MiniMaxH3VideoVAE` (still-frame path), returning `[1, 1, h_lat * 16, w_lat * 16, 3]` RGB pixels in `[0, 1]`.
pub fn decode_minimax_image_vae(
    backend: &Arc<CudaBackend>,
    vae_ckpt: impl AsRef<Path>,
    latent: &[f32],
    h_lat: usize,
    w_lat: usize,
) -> Result<VideoVaeDecodeResult> {
    decode_minimax_video_vae(backend, vae_ckpt, latent, 1, h_lat, w_lat)
}

/// Address of the first and last layers' weights while they are held on the device.
struct HeadAddr(*const c_void);

impl HeadAddr {
    fn as_ptr(&self) -> *const c_void {
        self.0
    }
}

/// The decoder with its weights loaded. The transformer blocks and the first and last layers
/// are in weight arenas, which give way to other users of the device between decodes, and
/// the workspace is sized to the latent in hand.
pub struct MiniMaxVideoVaeDecoder {
    backend: Arc<CudaBackend>,
    arch: VitVaeArch,
    l_mean: Vec<f32>,
    l_std: Vec<f32>,
    pq_w: Vec<f32>,
    pq_b: Vec<f32>,
    head: BlockStreamer,
    x_embed_spec: LinearSpec,
    norm_out_w_off: usize,
    norm_out_b_off: usize,
    proj_out_spec: LinearSpec,
    reg_tokens_f16: Vec<u8>,
    needs_q_scratch: bool,
    specs: Vec<VitBlockSpec>,
    streamer: BlockStreamer,
    ws: ManagedWorkspace,
}

impl MiniMaxVideoVaeDecoder {
    pub fn load(backend: &Arc<CudaBackend>, vae_ckpt: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(vae_ckpt.as_ref())?;
        let arch = VitVaeArch::detect(&st)?;

        // What `decode` denormalizes the latent with, and the `post_quant_conv` it applies.
        const DEFAULT_H3_LATENTS_MEAN: [f32; 24] = [
            0.85809034,
            -0.96065915,
            1.0661640,
            -0.50903255,
            -0.2727582,
            -1.3675414,
            -0.2553255,
            -0.26907554,
            -0.5376841,
            -0.04640973,
            0.66573703,
            0.19690128,
            -0.5460608,
            -0.4035342,
            -0.23683025,
            0.25928453,
            -0.30133945,
            0.21134199,
            -1.1206849,
            0.35819334,
            -0.042251438,
            0.260483,
            0.22864093,
            0.7056032,
        ];
        const DEFAULT_H3_LATENTS_STD: [f32; 24] = [
            1.2223774, 1.2767264, 1.6831775, 1.7549455, 1.5636216, 2.1941435, 0.9653138, 1.0569886,
            0.8419489, 0.7729953, 1.8955938, 0.94684184, 0.79968095, 0.449889, 0.71973997, 0.6936293,
            2.961095, 2.7694199, 3.0496185, 2.1088054, 3.2762263, 3.1627357, 2.2816813, 2.6127844,
        ];
        let l_mean = if st.contains("latents_mean") {
            st.read_f32_vec("latents_mean")?
        } else {
            DEFAULT_H3_LATENTS_MEAN.to_vec()
        };
        let l_std = if st.contains("latents_std") {
            st.read_f32_vec("latents_std")?
        } else {
            DEFAULT_H3_LATENTS_STD.to_vec()
        };
        let pq_w = st.read_f32_vec("post_quant_conv.weight")?;
        let pq_b = st.read_f32_vec("post_quant_conv.bias")?;


        // The first and last layers, one block of their own.
        let mut head_b = BlobBuilder::with_capacity(16 << 20);
        let x_embed_spec = pack_linear(&st, "decoder.x_embedder", DType::F16, None, &mut head_b)?;
        let norm_out_w_off = head_b.push_aligned(&st.read_f16_bytes("decoder.norm_out.weight")?);
        let norm_out_b_off = head_b.push_aligned(&st.read_f16_bytes("decoder.norm_out.bias")?);
        let proj_out_spec = pack_linear(&st, "decoder.proj_out", DType::F16, None, &mut head_b)?;
        let head_vec = head_b.finish_vec();
        let reg_tokens_f16 = st.read_f16_bytes("decoder.register_tokens")?;

        let (_, head) = BlockStreamer::build_streaming_with_caps(
            backend,
            &[head_vec.len() + 4096],
            0,
            |_, sw| {
                sw.push_aligned(&head_vec);
                Ok(())
            },
            |_| Ok(((), head_vec.clone())),
        )
        .context("Failed to load the ViT VAE decoder's first and last layers")?;

        let mut needs_q_scratch = false;
        for i in 0..arch.num_layers {
            let pfx = format!("decoder.transformer_blocks.{i}");
            for sub in ["attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"] {
                match st.module_quant_spec(&format!("{pfx}.{sub}"))? {
                    QuantSpec::Unquantized(dt) => {
                        if dt == DType::F32 && st.has_mixed_non_f32_weights() {
                            needs_q_scratch = true;
                        }
                    }
                    _ => needs_q_scratch = true,
                }
            }
        }

        fn pack_vit_block(
            st: &SafetensorsFile,
            arch: &VitVaeArch,
            i: usize,
            b: &mut impl BlobSink,
        ) -> Result<VitBlockSpec> {
            let pfx = format!("decoder.transformer_blocks.{i}");
            let norm1_off = b.push_aligned(&st.read_f16_bytes(&format!("{pfx}.norm1.weight"))?);
            let norm2_off = b.push_aligned(&st.read_f16_bytes(&format!("{pfx}.norm2.weight"))?);
            let scale1_f32_off = b.push_pod(&st.read_f32_vec(&format!("{pfx}.scale1"))?);
            let scale2_f32_off = b.push_pod(&st.read_f32_vec(&format!("{pfx}.scale2"))?);

            let to_qkv = pack_deinterleaved_qkv(st, arch, &format!("{pfx}.attn.to_qkv"), b)?;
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

        let mut block_caps = Vec::with_capacity(arch.num_layers);
        for i in 0..arch.num_layers {
            let pfx = format!("decoder.transformer_blocks.{i}");
            let lb = estimate_packed_linear_bytes(&st, &format!("{pfx}.attn.to_qkv"), DType::F16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.attn.to_out"), DType::F16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.ff.w1"), DType::F16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.ff.w2"), DType::F16)?;
            block_caps.push(lb + (2 << 20));
        }

        let (specs, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            0,
            |i, sw| pack_vit_block(&st, &arch, i, sw),
            |i| {
                let mut b = BlobBuilder::with_capacity(block_caps[i]);
                let sp = pack_vit_block(&st, &arch, i, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )
        .context("Failed to stream-build ViT VAE decoder blocks")?;

        Ok(Self {
            backend: Arc::clone(backend),
            arch,
            l_mean,
            l_std,
            pq_w,
            pq_b,
            head,
            x_embed_spec,
            norm_out_w_off,
            norm_out_b_off,
            proj_out_spec,
            reg_tokens_f16: reg_tokens_f16.into_owned(),
            needs_q_scratch,
            specs,
            streamer,
            ws: ManagedWorkspace::new(backend),
        })
    }

    /// Shape of what `decode` returns for a latent `[1, 24, t_lat, h_lat, w_lat]`:
    /// `[1, frames, height, width, 3]`.
    pub fn output_shape(&self, t_lat: usize, h_lat: usize, w_lat: usize) -> [usize; 5] {
        let frames = if self.arch.patch_size_t == 1 {
            1
        } else {
            decode_output_frames(t_lat)
        };
        [1, frames, h_lat * VAE_RATIO, w_lat * VAE_RATIO, OUT_CHANNELS]
    }

    /// Device memory the decoder holds now.
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.head.mapped_vmm_bytes() + self.streamer.mapped_vmm_bytes() + self.ws.mapped_bytes()
    }

    pub fn is_parked(&self) -> bool {
        self.streamer.is_parked()
    }

    /// Takes the weights and the workspace off the device; returns the bytes freed. The
    /// next decode puts back what it needs.
    pub fn park_to_host(&mut self) -> Result<usize> {
        Ok(self.ws.release()?
            + self.head.park_to_pinned_host()?
            + self.streamer.park_to_pinned_host()?)
    }

    /// Decodes a latent `[1, 24, t_lat, h_lat, w_lat]`.
    pub fn decode(
        &mut self,
        latent: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<VideoVaeDecodeResult> {
        if t_lat == 0 || h_lat == 0 || w_lat == 0 {
            bail!("Invalid latent dimensions [{t_lat}, {h_lat}, {w_lat}]");
        }
        let expected_elems = Z_CHANNELS * t_lat * h_lat * w_lat;
        if latent.len() < expected_elems {
            bail!(
                "Latent buffer len {} < expected {} for [1, 24, {t_lat}, {h_lat}, {w_lat}]",
                latent.len(),
                expected_elems
            );
        }


        if self.head.is_parked() {
            self.head.resume_from_pinned_host(0)?;
        }
        if self.streamer.is_parked() {
            self.streamer.resume_from_pinned_host(0)?;
        }
        let backend = &self.backend;
        let arch = &self.arch;
        let (l_mean, l_std, pq_w, pq_b) = (&self.l_mean, &self.l_std, &self.pq_w, &self.pq_b);
        let (x_embed_spec, proj_out_spec) = (&self.x_embed_spec, &self.proj_out_spec);
        let (norm_out_w_off, norm_out_b_off) = (self.norm_out_w_off, self.norm_out_b_off);
        let reg_tokens_f16 = &self.reg_tokens_f16;
        let needs_q_scratch = self.needs_q_scratch;
        let specs = &self.specs;
        let streamer = &mut self.streamer;
        let is_image_vae = arch.patch_size_t == 1;
        if is_image_vae && t_lat != 1 {
            bail!(
                "MiniMax Image VAE ({:?}) decodes single-frame latents (t_lat=1), got t_lat={t_lat}",
                arch.kind
            );
        }


        // Denormalize `z = z * latents_std + latents_mean` and apply `post_quant_conv` on the host.
        let tokens_chunk_size = (CLIP_LENGTH + VIDEO_VAE_RATIO_T - 1) / VIDEO_VAE_RATIO_T; // 5
        let token_overlap = (tokens_chunk_size - (TOKEN_DROP % tokens_chunk_size)) % tokens_chunk_size; // 2
        let frame_pre_padding =
            (VIDEO_VAE_RATIO_T - (CLIP_LENGTH % VIDEO_VAE_RATIO_T)) % VIDEO_VAE_RATIO_T; // 3
        let frame_overlap = (token_overlap * VIDEO_VAE_RATIO_T).saturating_sub(frame_pre_padding); // 5
        let chunk_dec = tokens_chunk_size * VIDEO_VAE_RATIO_T; // 20
        let split_count = usize::from(TOKEN_DROP > 0) + 1; // 2

        let (z_t_padded, num_chunks, video_still_mode) = if is_image_vae {
            (1usize, 1usize, false)
        } else if t_lat == 1 {
            // `vae.py:1006-1007`: 3D Video VAE decodes a still as 5 repeated frames and keeps `frame_pre_padding` (frame 3)
            (tokens_chunk_size, 1usize, true)
        } else {
            let (pad_t, nc) = decode_temporal_chunks(t_lat);
            (t_lat + pad_t, nc, false)
        };
        let hw = h_lat * w_lat;

        let mut z_pq = vec![0.0f32; Z_CHANNELS * z_t_padded * hw];
        for ti in 0..z_t_padded {
            let src_t = ti.min(t_lat - 1);
            z_pq[0..Z_CHANNELS * z_t_padded * hw]
                .chunks_mut(z_t_padded * hw)
                .for_each(|_| {});
            let z_slice: Vec<[f32; Z_CHANNELS]> = (0..hw)
                .into_par_iter()
                .map(|p| {
                    let mut z_in = [0.0f32; Z_CHANNELS];
                    for ci in 0..Z_CHANNELS {
                        let raw = f16::from_f32(latent[(ci * t_lat + src_t) * hw + p]).to_f32();
                        let m = f16::from_f32(l_mean[ci]).to_f32();
                        let s = f16::from_f32(l_std[ci]).to_f32();
                        z_in[ci] = f16::from_f32(raw * s + m).to_f32();
                    }
                    let mut z_out = [0.0f32; Z_CHANNELS];
                    for co in 0..Z_CHANNELS {
                        let mut acc = pq_b[co];
                        for ci in 0..Z_CHANNELS {
                            acc += z_in[ci] * pq_w[co * Z_CHANNELS + ci];
                        }
                        z_out[co] = f16::from_f32(acc).to_f32();
                    }
                    z_out
                })
                .collect();
            for (p, z_out) in z_slice.iter().enumerate() {
                for co in 0..Z_CHANNELS {
                    z_pq[(co * z_t_padded + ti) * hw + p] = z_out[co];
                }
            }
        }


        let out_h = h_lat * VAE_RATIO;
        let out_w = w_lat * VAE_RATIO;
        let out_frames = if is_image_vae {
            1
        } else {
            decode_output_frames(t_lat)
        };

        let (y_idx, y_len, y_overlap) = split_tiles(out_h);
        let (x_idx, x_len, x_overlap) = split_tiles(out_w);
        let total_tiles = y_idx.len() * x_idx.len();


        let max_clip_t = if is_image_vae {
            1
        } else if video_still_mode {
            tokens_chunk_size
        } else {
            tokens_chunk_size + token_overlap
        };
        let tile_h_lat = TILE_SIZE.min(out_h) / VAE_RATIO;
        let tile_w_lat = TILE_SIZE.min(out_w) / VAE_RATIO;
        let max_patches = max_clip_t * tile_h_lat * tile_w_lat;
        let max_s_tok = max_patches + NUM_SUFFIX_TOKENS;


        let align = |x: usize| (x + 255) & !255;

        // The workspace for `batch` tiles at once: its offsets, then its size.
        let layout = |batch: usize| {
            let max_m = batch * max_s_tok;
            let qkv_or_w1 = arch.ffn_w1_out.max(arch.qkv_dim);
            let attn_or_proj = arch.proj_out_dim.max(arch.dim);
            let off_in_f16 = 0usize;
            let off_h = align(off_in_f16 + max_m * Z_CHANNELS * 2);
            let off_qkv = align(off_h + max_m * arch.dim * 2);
            let off_attn = align(off_qkv + max_m * qkv_or_w1 * 2);
            let off_cos = align(off_attn + max_m * attn_or_proj * 2);
            let off_sin = align(off_cos + max_m * arch.rot_pairs * 4);
            let off_act = align(off_sin + max_m * arch.rot_pairs * 4);
            let off_qi8 = align(off_act + max_m * (3 * arch.ffn_inner + qkv_or_w1) * 2 + 4096);
            let off_rsc = align(
                off_qi8
                    + if needs_q_scratch {
                        max_m * arch.ffn_inner + 4096
                    } else {
                        256
                    },
            );
            let off_ci32 = align(
                off_rsc
                    + if needs_q_scratch {
                        max_m * 4 + 4096
                    } else {
                        256
                    },
            );
            let total_ws = align(
                off_ci32
                    + if needs_q_scratch {
                        (max_m * qkv_or_w1 * 4).max(48 << 20)
                    } else {
                        256
                    },
            );

            (
                max_m, off_in_f16, off_h, off_qkv, off_attn, off_cos, off_sin, off_act, off_qi8,
                off_rsc, off_ci32, total_ws,
            )
        };
        // All tiles at once while that workspace is a small share of the memory in reach;
        // a row of tiles, or sixteen tiles of an image, otherwise.
        let roomy_batch = if is_image_vae {
            total_tiles.min(64).max(1)
        } else {
            total_tiles.max(1)
        };
        let tight_batch = if is_image_vae {
            total_tiles.min(16).max(1)
        } else {
            x_idx.len().min(4).max(1)
        };
        let batches = [roomy_batch, tight_batch];
        let max_tile_batch =
            batches[ManagedWorkspace::pick(backend, &batches.map(|b| layout(b).11))];
        let (
            max_m, off_in_f16, off_h, off_qkv, off_attn, off_cos, off_sin, off_act, off_qi8,
            off_rsc, off_ci32, total_ws,
        ) = layout(max_tile_batch);

        self.ws.fit(total_ws)?;
        let ws = &self.ws;
        let head_held = if self.head.in_weight_arena() {
            self.head.hold_resident()?
        } else {
            self.head
                .all_resident_ptrs()
                .context("the ViT VAE decoder's first and last layers are not on the device")?
        };
        let head_gpu = HeadAddr(head_held[0]);
        let mut pinned_proj_f16 = PinnedHostBuffer::alloc(max_m * arch.proj_out_dim * 2)?;


        let num_resident_blocks = streamer.num_resident();

        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(off_act),
        };

        let mut final_video = vec![0.0f32; out_frames * out_h * out_w * OUT_CHANNELS];
        let mut write_pos = 0usize;
        let mut dec_overlap: Option<Tensor4D> = None;

        for chunk_i in 0..num_chunks {
            let (ts, te) = if is_image_vae {
                (0usize, 1usize)
            } else if video_still_mode {
                (0usize, z_t_padded)
            } else {
                let s = chunk_i * tokens_chunk_size;
                let e = (s + tokens_chunk_size + token_overlap).min(z_t_padded);
                (s, e)
            };
            let clip_t = te - ts;
            let patches_per_tile = clip_t * tile_h_lat * tile_w_lat;
            let s_tok = patches_per_tile + NUM_SUFFIX_TOKENS;

            let (base_cos, base_sin) = build_vit_rope(&arch, clip_t, tile_h_lat, tile_w_lat);

            let mut tile_coords = Vec::with_capacity(total_tiles);
            for (yi, (&yp, &yl)) in y_idx.iter().zip(y_len.iter()).enumerate() {
                for (xi, (&xp, &xl)) in x_idx.iter().zip(x_len.iter()).enumerate() {
                    tile_coords.push((
                        yi,
                        xi,
                        yp / VAE_RATIO,
                        yl / VAE_RATIO,
                        xp / VAE_RATIO,
                        xl / VAE_RATIO,
                    ));
                }
            }

            let mut decoded_tiles: Vec<Option<Tensor4D>> = vec![None; total_tiles];

            for batch_start in (0..total_tiles).step_by(max_tile_batch) {
                let batch_slice =
                    &tile_coords[batch_start..(batch_start + max_tile_batch).min(total_tiles)];
                let b_tiles = batch_slice.len();
                let m_rows = b_tiles * s_tok;

                prewarm_linear(backend, &x_embed_spec, b_tiles * patches_per_tile)?;
                prewarm_linear(backend, &specs[0].to_qkv, m_rows)?;
                prewarm_linear(backend, &specs[0].to_out, m_rows)?;
                prewarm_linear(backend, &specs[0].ff_w1, m_rows)?;
                prewarm_linear(backend, &specs[0].ff_w2, m_rows)?;
                prewarm_linear(backend, &proj_out_spec, m_rows)?;

                let mut rep_cos = Vec::with_capacity(m_rows * arch.rot_pairs);
                let mut rep_sin = Vec::with_capacity(m_rows * arch.rot_pairs);
                for _ in 0..b_tiles {
                    rep_cos.extend_from_slice(&base_cos);
                    rep_sin.extend_from_slice(&base_sin);
                }

                let mut in_f16 = Vec::with_capacity(b_tiles * patches_per_tile * Z_CHANNELS);
                for &(_, _, zh0, zhl, zw0, zwl) in batch_slice {
                    for ti in 0..clip_t {
                        for hi in 0..zhl {
                            for wi in 0..zwl {
                                let p = (zh0 + hi) * w_lat + (zw0 + wi);
                                for ci in 0..Z_CHANNELS {
                                    in_f16.push(f16::from_f32(
                                        z_pq[(ci * z_t_padded + (ts + ti)) * hw + p],
                                    ));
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
                        let src_p = ws.ptr_offset(off_qkv + bt * patches_per_tile * arch.dim * 2);
                        let dst_p = ws.ptr_offset(off_h + bt * s_tok * arch.dim * 2);
                        dinkster_hal::d2d_copy_async(
                            dst_p,
                            src_p,
                            patches_per_tile * arch.dim * 2,
                            stream,
                        )?;
                        let dst_reg_off = off_h + (bt * s_tok + patches_per_tile) * arch.dim * 2;
                        ws.copy_from_host_async(dst_reg_off, &reg_tokens_f16, stream)?;
                        let dst_zero = ws.ptr_offset(dst_reg_off + NUM_REGISTER_TOKENS * arch.dim * 2);
                        dinkster_hal::memset_async(dst_zero, 0, arch.dim * 2, stream)?;
                    }
                }

                let vit_dim = arch.dim;
                let vit_qkv_dim = arch.qkv_dim;
                let vit_heads = arch.heads;
                let rot_dim = arch.rot_dim;

                streamer.run_all(None, |bi, blob_ptr, be| unsafe {
                    let sp = &specs[bi];
                    let s_ptr = be.compute_stream();
                    let base_u8 = blob_ptr as *const u8;
                    let h_ptr = ws.ptr_offset(off_h);
                    let qkv_ptr = ws.ptr_offset(off_qkv);
                    let attn_ptr = ws.ptr_offset(off_attn);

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

                    let q_ptr = qkv_ptr;
                    let k_ptr = (q_ptr as *mut u8).add(vit_dim * 2) as *mut c_void;
                    let v_ptr = (q_ptr as *const u8).add(2 * vit_dim * 2) as *const c_void;

                    dk_qk_rms_rope_split_half_f16(
                        q_ptr,
                        vit_qkv_dim as i64,
                        k_ptr,
                        vit_qkv_dim as i64,
                        std::ptr::null(),
                        std::ptr::null(),
                        ws.ptr_offset(off_cos) as *const f32,
                        ws.ptr_offset(off_sin) as *const f32,
                        m_rows as i64,
                        vit_heads as i32,
                        vit_heads as i32,
                        VIT_HEAD_DIM as i32,
                        rot_dim as i32,
                        EPS,
                        0,
                        s_ptr,
                    );

                    flash_attn_f16_checked(
                        q_ptr,
                        s_tok * vit_qkv_dim,
                        vit_qkv_dim,
                        k_ptr,
                        s_tok * vit_qkv_dim,
                        vit_qkv_dim,
                        v_ptr,
                        s_tok * vit_qkv_dim,
                        vit_qkv_dim,
                        attn_ptr,
                        b_tiles,
                        s_tok,
                        s_tok,
                        vit_heads,
                        vit_heads,
                        VIT_HEAD_DIM,
                        false,
                        s_ptr,
                    )?;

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

                let proj_f16_bytes = m_rows * arch.proj_out_dim * 2;
                unsafe {
                    let s_ptr = backend.compute_stream();
                    let hb_u8 = head_gpu.as_ptr() as *const u8;
                    dk_layer_norm_f16(
                        ws.ptr_offset(off_h),
                        hb_u8.add(norm_out_w_off) as *const c_void,
                        hb_u8.add(norm_out_b_off) as *const c_void,
                        ws.ptr_offset(off_qkv),
                        m_rows as i64,
                        arch.dim as i64,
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

                    ws.copy_to_host_async(
                        off_attn,
                        &mut pinned_proj_f16.as_mut_slice()[..proj_f16_bytes],
                        s_ptr,
                    )?;
                }
                backend.sync_compute()?;
                let raw_proj_f16: &[f16] =
                    bytemuck::cast_slice(&pinned_proj_f16.as_slice()[..proj_f16_bytes]);

                let pt_ratio = arch.patch_size_t;
                let proj_out_d = arch.proj_out_dim;
                let unpatched: Vec<(usize, Tensor4D)> = batch_slice
                    .par_iter()
                    .enumerate()
                    .map(|(bt, &(yi, xi, _, zhl, _, zwl))| {
                        let src_tile = &raw_proj_f16
                            [bt * s_tok * proj_out_d..(bt * s_tok + patches_per_tile) * proj_out_d];
                        let f_out = clip_t * pt_ratio;
                        let h_out = zhl * VAE_RATIO;
                        let w_out = zwl * VAE_RATIO;
                        let mut t4 = Tensor4D::zeros(OUT_CHANNELS, f_out, h_out, w_out);
                        for ti in 0..clip_t {
                            for hi in 0..zhl {
                                for wi in 0..zwl {
                                    let p_idx = (ti * zhl + hi) * zwl + wi;
                                    let p_src = &src_tile[p_idx * proj_out_d..(p_idx + 1) * proj_out_d];
                                    for co in 0..OUT_CHANNELS {
                                        for pt in 0..pt_ratio {
                                            for ph in 0..VAE_RATIO {
                                                let dst_row = t4.idx(
                                                    co,
                                                    ti * pt_ratio + pt,
                                                    hi * VAE_RATIO + ph,
                                                    wi * VAE_RATIO,
                                                );
                                                let src_row =
                                                    ((co * pt_ratio + pt) * VAE_RATIO + ph) * VAE_RATIO;
                                                for pw_i in 0..VAE_RATIO {
                                                    t4.data[dst_row + pw_i] =
                                                        p_src[src_row + pw_i].to_f32();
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

            let clip_f = clip_t * arch.patch_size_t;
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
                        let st_ref = strip
                            .as_ref()
                            .unwrap()
                            .slice_w(x_idx[j], x_idx[j] + x_len[j]);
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
                        let ns = new_strip
                            .get_or_insert_with(|| Tensor4D::zeros(OUT_CHANNELS, clip_f, ov_h, out_w));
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
                                    dst_frame[pix_off + ci] =
                                        (v * IMAGENET_STD[ci] + IMAGENET_MEAN[ci]).clamp(0.0, 1.0);
                                }
                            }
                        }
                    });
                write_pos += copy_f;
            };

            if is_image_vae {
                write_part(&canvas);
            } else if video_still_mode {
                let sub = canvas.slice_f(frame_pre_padding, frame_pre_padding + 1);
                write_part(&sub);
            } else {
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
        }

        drop(pinned_proj_f16);
        // Queued work reads the weights until it has run.
        backend.sync_all()?;
        drop(head_held);

        Ok(VideoVaeDecodeResult {
            frames: final_video,
            shape: [1, out_frames, out_h, out_w, OUT_CHANNELS],
            num_resident_blocks,
        })
    }
}

/// Loads the decoder, decodes one latent, and gives all of its device memory back.
pub fn decode_minimax_video_vae(
    backend: &Arc<CudaBackend>,
    vae_ckpt: impl AsRef<Path>,
    latent: &[f32], // [1, 24, t_lat, h_lat, w_lat]
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
) -> Result<VideoVaeDecodeResult> {
    MiniMaxVideoVaeDecoder::load(backend, vae_ckpt)?.decode(latent, t_lat, h_lat, w_lat)
}
