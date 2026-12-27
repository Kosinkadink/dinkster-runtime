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
    dk_layer_norm_f16, dk_qk_rms_rope_split_half_f16, dk_vit_vae_gather_tiles_f16,
    dk_vit_vae_pack_embed_tokens_f16, dk_vit_vae_post_quant_f16,
    dk_vit_vae_unpatch_blend_tile_f16, flash_attn_f16_checked, EpilogueMode, InputAct,
    VitVaeFrameTask,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_linear, par_copy_bytes, prewarm_linear,
    shared_host::AccountedHostBuffer, BlobSink, BlockStreamer, ExecutionContext, LinearEncoding,
    LinearScratch, LinearSpec,
};
use dinkster_safetensors::{QuantSpec, SafetensorsFile};
use half::f16;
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

/// How a decoder shapes what it decodes, kept apart from the decoder so that asking for
/// a shape needs no decoder.
#[derive(Debug, Clone, Copy)]
pub struct DecodedShape {
    single_frame: bool,
}

impl DecodedShape {
    /// Shape of the decode of a latent `[1, 24, t_lat, h_lat, w_lat]`:
    /// `[1, frames, height, width, 3]`.
    pub fn of(self, t_lat: usize, h_lat: usize, w_lat: usize) -> [usize; 5] {
        let frames = if self.single_frame { 1 } else { decode_output_frames(t_lat) };
        [1, frames, h_lat * VAE_RATIO, w_lat * VAE_RATIO, OUT_CHANNELS]
    }
}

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

#[derive(Clone)]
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

fn clip_tokens(image: bool, t: usize) -> usize {
    let chunk = CLIP_LENGTH.div_ceil(VIDEO_VAE_RATIO_T);
    if image { 1 } else if t == 1 { chunk } else { chunk + (chunk - TOKEN_DROP % chunk) % chunk }
}

fn tile_batch(image: bool, quantized: bool, tiles: usize) -> usize {
    tiles.min(if image { 16 } else if quantized { 2 } else { 7 })
}

fn temporal_overlap() -> usize {
    let chunk = CLIP_LENGTH.div_ceil(VIDEO_VAE_RATIO_T);
    let overlap = clip_tokens(false, 2) - chunk;
    (overlap * VIDEO_VAE_RATIO_T).saturating_sub(chunk * VIDEO_VAE_RATIO_T - CLIP_LENGTH)
}

fn task_capacity(clip: usize, ratio: usize) -> usize {
    (clip * ratio * std::mem::size_of::<VitVaeFrameTask>()).next_multiple_of(256)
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

#[derive(Clone, Copy)]
struct TileDecodeMeta {
    yi: usize,
    xi: usize,
    zh0: i32,
    zhl: i32,
    zw0: i32,
    zwl: i32,
    x0: i32,
    out_y: i32,
    out_x: i32,
    prev_ov_h: i32,
    next_ov_h: i32,
    prev_ov_w: i32,
    next_ov_w: i32,
}

struct ChunkDecodePlan {
    ts: usize,
    clip_t: usize,
    patches_per_tile: usize,
    s_tok: usize,
    out_frame_start: usize,
    final_frame_count: usize,
    next_ov_count: usize,
    tasks_off: usize,
    num_tasks: usize,
    cos_off: usize,
    sin_off: usize,
    rope_bytes: usize,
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
    x_embed_spec: LinearSpec,
    norm_out_w_off: usize,
    norm_out_b_off: usize,
    proj_out_spec: LinearSpec,
    reg_tokens_f16: Vec<u8>,
    needs_q_scratch: bool,
    specs: Vec<VitBlockSpec>,
    streamer: BlockStreamer,
    ws: ManagedWorkspace,
    last_ws_ptr: usize,
}

/// The latent's per-channel mean and deviation, for a checkpoint that does not store them.
pub(crate) const DEFAULT_H3_LATENTS_MEAN: [f32; 24] = [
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
pub(crate) const DEFAULT_H3_LATENTS_STD: [f32; 24] = [
    1.2223774, 1.2767264, 1.6831775, 1.7549455, 1.5636216, 2.1941435, 0.9653138, 1.0569886,
    0.8419489, 0.7729953, 1.8955938, 0.94684184, 0.79968095, 0.449889, 0.71973997, 0.6936293,
    2.961095, 2.7694199, 3.0496185, 2.1088054, 3.2762263, 3.1627357, 2.2816813, 2.6127844,
];

impl MiniMaxVideoVaeDecoder {
    fn packed_bytes(st: &SafetensorsFile, arch: &VitVaeArch) -> Result<Vec<usize>> {
        let mut caps = Vec::with_capacity(arch.num_layers + 1);
        caps.push(estimate_packed_linear_bytes(st, "decoder.x_embedder", DType::F16)?
            + estimate_packed_linear_bytes(st, "decoder.proj_out", DType::F16)?
            + (2 << 20));
        for i in 0..arch.num_layers {
            let pfx = format!("decoder.transformer_blocks.{i}");
            let mut bytes = 2 << 20;
            for sub in ["attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"] {
                bytes += estimate_packed_linear_bytes(st, &format!("{pfx}.{sub}"), DType::F16)?;
            }
            caps.push(bytes);
        }
        Ok(caps)
    }

    pub fn host_weight_capacity(path: &Path, t: usize, h: usize, w: usize, ranks: usize) -> Result<(usize, usize, usize, usize)> {
        let st = SafetensorsFile::open(path)?;
        let arch = VitVaeArch::detect(&st)?;
        anyhow::ensure!(t > 0 && h > 0 && w > 0 && (arch.patch_size_t != 1 || t == 1), "Invalid VAE dimensions");
        let (total, blocks, scratch) = crate::host_layout::decoder_capacity(&Self::packed_bytes(&st, &arch)?);
        let y = split_tiles(h * VAE_RATIO).0.len();
        let x = split_tiles(w * VAE_RATIO).0.len();
        let tiles = x * y;
        let chunks = if t == 1 { 1 } else { decode_temporal_chunks(t).1 };
        let clip = clip_tokens(arch.patch_size_t == 1, t);
        let tokens = clip * h.min(TILE_SIZE / VAE_RATIO) * w.min(TILE_SIZE / VAE_RATIO) + NUM_SUFFIX_TOKENS;
        let batch = tile_batch(arch.patch_size_t == 1, Self::needs_quant_scratch(&st, &arch)?, tiles);
        let rope = 2 * (batch * tokens * arch.rot_pairs * 4).next_multiple_of(256);
        let tasks = chunks * task_capacity(clip, arch.patch_size_t);
        let latent = Z_CHANNELS * t * h * w * 4;
        let output = decode_output_frames(t) * h * w * VAE_RATIO * VAE_RATIO * OUT_CHANNELS * 4;
        let params = (3 + Z_CHANNELS) * Z_CHANNELS * 4;
        let registers = st.meta("decoder.register_tokens")?.shape.iter().product::<usize>() * 2;
        let coords = tiles * 4 * 4;
        let upload = [latent, params, coords, registers.max(256), tasks, rope]
            .into_iter().map(|n| n.next_multiple_of(256)).sum::<usize>();
        // The caller owns a contiguous input copy and the destination. The pinned
        // upload and download coexist with the host tile and frame plans.
        let lane = tiles * std::mem::size_of::<TileDecodeMeta>() + coords
            + 3 * (x + y) * std::mem::size_of::<usize>() + rope + params;
        let shared = latent + output + chunks * std::mem::size_of::<ChunkDecodePlan>() + tasks;
        let single = lane + PinnedHostBuffer::allocation_bytes(output.max(4096))
            + PinnedHostBuffer::allocation_bytes(upload.max(4096));
        let staging = shared + if ranks > 1 && chunks > 1 {
            // Each lane downloads one clip at a time. The assembler keeps both
            // sides of each seam, but the input and final destination are shared.
            let frame = h * w * VAE_RATIO * VAE_RATIO * OUT_CHANNELS * 4;
            let overlap = temporal_overlap();
            let download = PinnedHostBuffer::allocation_bytes(((CLIP_LENGTH + overlap) * frame).max(4096));
            let parallel = 2 * (chunks - 1) * overlap * frame
                + ranks.min(chunks) * (lane + rope / batch + download);
            single.max(parallel)
        } else {
            single
        };
        Ok((total, blocks, scratch, staging))
    }

    fn needs_quant_scratch(st: &SafetensorsFile, arch: &VitVaeArch) -> Result<bool> {
        for i in 0..arch.num_layers {
            let pfx = format!("decoder.transformer_blocks.{i}");
            for sub in ["attn.to_qkv", "attn.to_out", "ff.w1", "ff.w2"] {
                match st.module_quant_spec(&format!("{pfx}.{sub}"))? {
                    QuantSpec::Unquantized(dt) if dt != DType::F32 || !st.has_mixed_non_f32_weights() => {}
                    _ => return Ok(true),
                }
            }
        }
        Ok(false)
    }

    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.streamer.host_weight_owners().map(|host| host as Arc<_>).collect()
    }

    pub fn load(backend: &Arc<CudaBackend>, vae_ckpt: impl AsRef<Path>) -> Result<Self> {
        backend.bind_thread();
        let st = SafetensorsFile::open(vae_ckpt.as_ref())?;
        let arch = VitVaeArch::detect(&st)?;

        // What `decode` denormalizes the latent with, and the `post_quant_conv` it applies.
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
        fn pack_vit_head(
            st: &SafetensorsFile,
            b: &mut impl BlobSink,
        ) -> Result<(LinearSpec, usize, usize, LinearSpec)> {
            let x_embed = pack_linear(st, "decoder.x_embedder", DType::F16, None, b)?;
            let norm_w = b.push_aligned(&st.read_f16_bytes("decoder.norm_out.weight")?);
            let norm_b = b.push_aligned(&st.read_f16_bytes("decoder.norm_out.bias")?);
            let proj_out = pack_linear(st, "decoder.proj_out", DType::F16, None, b)?;
            Ok((x_embed, norm_w, norm_b, proj_out))
        }
        let reg_tokens_f16 = st.read_f16_bytes("decoder.register_tokens")?;
        let caps = Self::packed_bytes(&st, &arch)?;
        let (head_specs, head) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            vae_ckpt.as_ref(),
            "minimax_video_vae.decoder_head",
            &caps[..1],
            0,
            |st_file, _, sw| pack_vit_head(st_file, sw),
        )
        .context("Failed to load the ViT VAE decoder's first and last layers")?;
        let (x_embed_spec, norm_out_w_off, norm_out_b_off, proj_out_spec) =
            head_specs.into_iter().next().unwrap();

        let needs_q_scratch = Self::needs_quant_scratch(&st, &arch)?;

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

        let arch_for_pack = arch.clone();
        let (specs, mut streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            vae_ckpt.as_ref(),
            "minimax_video_vae.decoder_blocks",
            &caps[1..],
            0,
            move |st_file, i, sw| pack_vit_block(st_file, &arch_for_pack, i, sw),
        )
        .context("Failed to stream-build ViT VAE decoder blocks")?;
        streamer.attach_stem(head);

        Ok(Self {
            backend: Arc::clone(backend),
            arch,
            l_mean,
            l_std,
            pq_w,
            pq_b,
            x_embed_spec,
            norm_out_w_off,
            norm_out_b_off,
            proj_out_spec,
            reg_tokens_f16: reg_tokens_f16.into_owned(),
            needs_q_scratch,
            specs,
            streamer,
            ws: ManagedWorkspace::new(backend),
            last_ws_ptr: 0,
        })
    }

    /// Shape of what `decode` returns for a latent `[1, 24, t_lat, h_lat, w_lat]`:
    /// `[1, frames, height, width, 3]`.
    pub fn output_shape(&self, t_lat: usize, h_lat: usize, w_lat: usize) -> [usize; 5] {
        self.decoded_shape().of(t_lat, h_lat, w_lat)
    }

    /// How the decoder shapes what it decodes.
    pub fn decoded_shape(&self) -> DecodedShape {
        DecodedShape { single_frame: self.arch.patch_size_t == 1 }
    }

    /// Device memory the decoder holds now.
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.streamer.mapped_vmm_bytes() + self.ws.mapped_bytes()
    }

    pub fn is_parked(&self) -> bool {
        self.streamer.is_parked()
    }

    /// Where the weights are now. The decoded output does not depend on it.
    pub fn weight_placement(&self) -> dinkster_nn::WeightPlacement {
        self.streamer.placement()
    }

    /// Takes the weights and the workspace off the device; returns the bytes freed. The
    /// next decode puts back what it needs.
    pub fn park_to_host(&mut self) -> Result<usize> {
        self.last_ws_ptr = 0;
        self.streamer.invalidate_graphs();
        Ok(self.ws.release()? + self.streamer.park_to_pinned_host()?)
    }

    /// Decodes a latent `[1, 24, t_lat, h_lat, w_lat]`.
    pub fn decode(
        &mut self,
        latent: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<VideoVaeDecodeResult> {
        let shape = self.output_shape(t_lat, h_lat, w_lat);
        let total_elems = shape[1] * shape[2] * shape[3] * shape[4];
        let mut final_video = vec![0.0f32; total_elems];
        let num_resident_blocks =
            self.decode_into(latent, t_lat, h_lat, w_lat, &mut final_video)?;
        Ok(VideoVaeDecodeResult {
            frames: final_video,
            shape,
            num_resident_blocks,
        })
    }

    /// Decodes a latent `[1, 24, t_lat, h_lat, w_lat]` directly into `out_frames_f32`
    /// (`[1, frames, height, width, 3]`), reusing pinned host staging across prompts.
    pub fn decode_into(
        &mut self,
        latent: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        out_frames_f32: &mut [f32],
    ) -> Result<usize> {
        self.backend.bind_thread();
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


        let backend = &self.backend;
        let arch = &self.arch;
        let (l_mean, l_std, pq_w, pq_b) = (&self.l_mean, &self.l_std, &self.pq_w, &self.pq_b);
        if l_mean.len() != Z_CHANNELS
            || l_std.len() != Z_CHANNELS
            || pq_w.len() != Z_CHANNELS * Z_CHANNELS
            || pq_b.len() != Z_CHANNELS
        {
            bail!(
                "Unexpected ViT VAE post_quant_conv sizes: mean={}, std={}, w={}, b={}",
                l_mean.len(),
                l_std.len(),
                pq_w.len(),
                pq_b.len()
            );
        }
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

        let tokens_chunk_size = (CLIP_LENGTH + VIDEO_VAE_RATIO_T - 1) / VIDEO_VAE_RATIO_T; // 5
        let token_overlap =
            (tokens_chunk_size - (TOKEN_DROP % tokens_chunk_size)) % tokens_chunk_size; // 2
        let frame_pre_padding =
            (VIDEO_VAE_RATIO_T - (CLIP_LENGTH % VIDEO_VAE_RATIO_T)) % VIDEO_VAE_RATIO_T; // 3
        let frame_overlap =
            (token_overlap * VIDEO_VAE_RATIO_T).saturating_sub(frame_pre_padding); // 5
        let chunk_dec = tokens_chunk_size * VIDEO_VAE_RATIO_T; // 20
        let split_count = usize::from(TOKEN_DROP > 0) + 1; // 2

        let (z_t_padded, num_chunks, video_still_mode) = if is_image_vae {
            (1usize, 1usize, false)
        } else if t_lat == 1 {
            (tokens_chunk_size, 1usize, true)
        } else {
            let (pad_t, nc) = decode_temporal_chunks(t_lat);
            (t_lat + pad_t, nc, false)
        };
        let hw = h_lat * w_lat;

        let out_h = h_lat * VAE_RATIO;
        let out_w = w_lat * VAE_RATIO;
        let out_frames = if is_image_vae {
            1
        } else {
            decode_output_frames(t_lat)
        };
        let frame_stride = out_h * out_w * OUT_CHANNELS;
        let total_out_elems = out_frames * frame_stride;
        if out_frames_f32.len() != total_out_elems {
            bail!(
                "Output buffer len {} != expected {}",
                out_frames_f32.len(),
                total_out_elems
            );
        }

        let (y_idx, y_len, y_overlap) = split_tiles(out_h);
        let (x_idx, x_len, x_overlap) = split_tiles(out_w);
        let n_y = y_idx.len();
        let n_x = x_idx.len();
        let total_tiles = n_y * n_x;
        let max_th = y_len.iter().copied().max().unwrap_or(0);
        let max_y_ov = y_overlap.iter().copied().max().unwrap_or(0);
        let max_x_ov = x_overlap.iter().copied().max().unwrap_or(0);

        let mut tile_metas = Vec::with_capacity(total_tiles);
        let mut tile_coords_i32 = Vec::with_capacity(total_tiles * 4);
        let mut cur_out_y = 0usize;
        for yi in 0..n_y {
            let th = y_len[yi];
            let prev_ov_h = if yi > 0 { y_overlap[yi - 1] } else { 0 };
            let next_ov_h = if yi < n_y - 1 { y_overlap[yi] } else { 0 };
            let keep_h = if yi < n_y - 1 { th - next_ov_h } else { th };
            let mut cur_out_x = 0usize;
            for xi in 0..n_x {
                let tw = x_len[xi];
                let prev_ov_w = if xi > 0 { x_overlap[xi - 1] } else { 0 };
                let next_ov_w = if xi < n_x - 1 { x_overlap[xi] } else { 0 };
                let keep_w = if xi < n_x - 1 { tw - next_ov_w } else { tw };
                let zh0 = (y_idx[yi] / VAE_RATIO) as i32;
                let zhl = (th / VAE_RATIO) as i32;
                let zw0 = (x_idx[xi] / VAE_RATIO) as i32;
                let zwl = (tw / VAE_RATIO) as i32;
                tile_coords_i32.extend_from_slice(&[zh0, zhl, zw0, zwl]);
                tile_metas.push(TileDecodeMeta {
                    yi,
                    xi,
                    zh0,
                    zhl,
                    zw0,
                    zwl,
                    x0: x_idx[xi] as i32,
                    out_y: cur_out_y as i32,
                    out_x: cur_out_x as i32,
                    prev_ov_h: prev_ov_h as i32,
                    next_ov_h: next_ov_h as i32,
                    prev_ov_w: prev_ov_w as i32,
                    next_ov_w: next_ov_w as i32,
                });
                cur_out_x += keep_w;
            }
            cur_out_y += keep_h;
        }

        let max_clip_t = clip_tokens(is_image_vae, t_lat);
        let tile_h_lat = TILE_SIZE.min(out_h) / VAE_RATIO;
        let tile_w_lat = TILE_SIZE.min(out_w) / VAE_RATIO;
        let max_patches = max_clip_t * tile_h_lat * tile_w_lat;
        let max_s_tok = max_patches + NUM_SUFFIX_TOKENS;
        let max_tile_batch = tile_batch(is_image_vae, needs_q_scratch, total_tiles);

        let align = |x: usize| (x + 255) & !255;

        // Pre-plan every temporal chunk's frame tasks and RoPE tables once on the host so the
        // entire multi-chunk decode runs as one asynchronous GPU submission with one final sync.
        let pt_ratio = arch.patch_size_t;
        let mut chunk_plans = Vec::with_capacity(num_chunks);
        let mut all_tasks_bytes = Vec::with_capacity(num_chunks * task_capacity(max_clip_t, pt_ratio));
        // Temporal padding gives every chunk the same local positions.
        let rope_bytes = max_tile_batch * max_s_tok * arch.rot_pairs * 4;
        let sin_off = align(rope_bytes);
        let mut write_pos = 0usize;
        let mut dec_overlap_frames = 0usize;
        let mut max_active_frames = 1usize;
        let mut max_chunk_final = 1usize;
        let mut max_ov_frames = 0usize;

        for chunk_i in 0..num_chunks {
            let ts = chunk_i * tokens_chunk_size;
            let clip_t = max_clip_t;
            debug_assert!(ts + clip_t <= z_t_padded);
            let patches_per_tile = clip_t * tile_h_lat * tile_w_lat;
            let s_tok = patches_per_tile + NUM_SUFFIX_TOKENS;
            let clip_f = clip_t * pt_ratio;
            let out_frame_start = write_pos;

            let mut tasks: Vec<VitVaeFrameTask> = Vec::new();
            let mut final_count = 0usize;
            let mut next_ov_count = 0usize;

            if is_image_vae {
                if write_pos < out_frames {
                    tasks.push(VitVaeFrameTask {
                        fi: 0,
                        mode: 0,
                        dst_idx: 0,
                        prev_idx: 0,
                        wa: 0.0,
                        wb: 1.0,
                        pad0: 0.0,
                        pad1: 0.0,
                    });
                    final_count = 1;
                    write_pos += 1;
                }
            } else if video_still_mode {
                if frame_pre_padding < clip_f && write_pos < out_frames {
                    tasks.push(VitVaeFrameTask {
                        fi: frame_pre_padding as i32,
                        mode: 0,
                        dst_idx: 0,
                        prev_idx: 0,
                        wa: 0.0,
                        wb: 1.0,
                        pad0: 0.0,
                        pad1: 0.0,
                    });
                    final_count = 1;
                    write_pos += 1;
                }
            } else {
                for j in 0..split_count {
                    let fs = j * chunk_dec;
                    let fe = (fs + chunk_dec).min(clip_f);
                    if fe <= fs + frame_pre_padding {
                        continue;
                    }
                    let sub_start = fs + frame_pre_padding;
                    let sub_len = fe - sub_start;
                    if j == 0 {
                        let ext = if dec_overlap_frames > 0 {
                            frame_overlap.min(dec_overlap_frames).min(sub_len)
                        } else {
                            0
                        };
                        let prev_f0 = dec_overlap_frames - ext;
                        dec_overlap_frames = 0;
                        let copy_f = sub_len.min(out_frames.saturating_sub(write_pos));
                        for k in 0..copy_f {
                            let fi = sub_start + k;
                            let dst_idx = final_count as i32;
                            final_count += 1;
                            if k < ext {
                                let wb = f16::from_f32((k as f32) / (ext as f32)).to_f32();
                                let wa = f16::from_f32(1.0 - wb).to_f32();
                                tasks.push(VitVaeFrameTask {
                                    fi: fi as i32,
                                    mode: 1,
                                    dst_idx,
                                    prev_idx: (prev_f0 + k) as i32,
                                    wa,
                                    wb,
                                    pad0: 0.0,
                                    pad1: 0.0,
                                });
                            } else {
                                tasks.push(VitVaeFrameTask {
                                    fi: fi as i32,
                                    mode: 0,
                                    dst_idx,
                                    prev_idx: 0,
                                    wa: 0.0,
                                    wb: 1.0,
                                    pad0: 0.0,
                                    pad1: 0.0,
                                });
                            }
                        }
                        write_pos += copy_f;
                    } else if chunk_i == num_chunks - 1 {
                        let copy_f = sub_len.min(out_frames.saturating_sub(write_pos));
                        for k in 0..copy_f {
                            let dst_idx = final_count as i32;
                            final_count += 1;
                            tasks.push(VitVaeFrameTask {
                                fi: (sub_start + k) as i32,
                                mode: 0,
                                dst_idx,
                                prev_idx: 0,
                                wa: 0.0,
                                wb: 1.0,
                                pad0: 0.0,
                                pad1: 0.0,
                            });
                        }
                        write_pos += copy_f;
                    } else {
                        next_ov_count = sub_len;
                        for k in 0..sub_len {
                            tasks.push(VitVaeFrameTask {
                                fi: (sub_start + k) as i32,
                                mode: 2,
                                dst_idx: k as i32,
                                prev_idx: 0,
                                wa: 0.0,
                                wb: 1.0,
                                pad0: 0.0,
                                pad1: 0.0,
                            });
                        }
                    }
                }
                if next_ov_count > 0 {
                    dec_overlap_frames = next_ov_count;
                }
            }

            max_active_frames = max_active_frames.max(tasks.len());
            max_chunk_final = max_chunk_final.max(final_count);
            max_ov_frames = max_ov_frames.max(next_ov_count);

            let tasks_off = all_tasks_bytes.len();
            let tasks_raw = unsafe {
                std::slice::from_raw_parts(
                    tasks.as_ptr() as *const u8,
                    tasks.len() * std::mem::size_of::<VitVaeFrameTask>(),
                )
            };
            all_tasks_bytes.extend_from_slice(tasks_raw);
            let pad_t = align(all_tasks_bytes.len()) - all_tasks_bytes.len();
            all_tasks_bytes.resize(all_tasks_bytes.len() + pad_t, 0);

            chunk_plans.push(ChunkDecodePlan {
                ts,
                clip_t,
                patches_per_tile,
                s_tok,
                out_frame_start,
                final_frame_count: final_count,
                next_ov_count,
                tasks_off,
                num_tasks: tasks.len(),
                cos_off: 0,
                sin_off,
                rope_bytes,
            });
        }

        let act_elems = if needs_q_scratch {
            3 * arch.ffn_inner + arch.ffn_w1_out.max(arch.qkv_dim)
        } else {
            arch.ffn_inner + arch.dim
        };
        let max_m = max_tile_batch * max_s_tok;
        let qkv_or_w1 = arch.ffn_w1_out.max(arch.qkv_dim);
        let attn_or_proj = arch.proj_out_dim.max(arch.dim);
        let off_in_f16 = 0usize;
        let off_h = align(off_in_f16 + max_m * Z_CHANNELS * 2);
        let off_qkv = align(off_h + max_m * arch.dim * 2);
        let off_attn = align(off_qkv + max_m * qkv_or_w1 * 2);
        let off_cos = align(off_attn + max_m * attn_or_proj * 2);
        let off_sin = align(off_cos + max_m * arch.rot_pairs * 4);
        let off_act = align(off_sin + max_m * arch.rot_pairs * 4);
        let off_qi8 = align(off_act + max_m * act_elems * 2 + 4096);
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
        let off_vit_end = align(
            off_ci32
                + if needs_q_scratch {
                    (max_m * qkv_or_w1 * 4).max(48 << 20)
                } else {
                    256
                },
        );

        // Static upload region in `ws` (uploaded once at the start of `decode`).
        let latent_bytes = expected_elems * 4;
        let pq_params_floats = Z_CHANNELS + Z_CHANNELS + Z_CHANNELS * Z_CHANNELS + Z_CHANNELS;
        let pq_params_bytes = pq_params_floats * 4;
        let tile_coords_bytes = tile_coords_i32.len() * 4;
        let reg_bytes = reg_tokens_f16.len();

        let off_z_latent = off_vit_end;
        let off_pq_params = align(off_z_latent + latent_bytes);
        let off_tile_coords = align(off_pq_params + pq_params_bytes);
        let off_reg_gpu = align(off_tile_coords + tile_coords_bytes);
        let off_tasks_gpu = align(off_reg_gpu + reg_bytes.max(256));
        let off_rope_gpu = align(off_tasks_gpu + all_tasks_bytes.len().max(256));
        let upload_blob_bytes = off_rope_gpu + 2 * sin_off - off_z_latent;

        // GPU post-quant, tile-gather, spatial blend strips, temporal overlap, and chunk output.
        let off_z_pq_f16 = off_z_latent + upload_blob_bytes;
        let off_chunk_in_f16 = align(off_z_pq_f16 + z_t_padded * hw * Z_CHANNELS * 2);
        let strip_bytes = (max_active_frames * max_y_ov * out_w * OUT_CHANNELS * 4).max(256);
        let left_bytes = (max_active_frames * max_th * max_x_ov * OUT_CHANNELS * 4).max(256);
        let ov_bytes = (max_ov_frames * frame_stride * 4).max(256);
        let chunk_out_bytes = (max_chunk_final * frame_stride * 4).max(256);

        let off_strip_0 = align(off_chunk_in_f16 + total_tiles * max_patches * Z_CHANNELS * 2);
        let off_strip_1 = align(off_strip_0 + strip_bytes);
        let off_left_0 = align(off_strip_1 + strip_bytes);
        let off_left_1 = align(off_left_0 + left_bytes);
        let off_ov_0 = align(off_left_1 + left_bytes);
        let off_ov_1 = align(off_ov_0 + ov_bytes);
        let off_chunk_out = align(off_ov_1 + ov_bytes);
        let total_ws = align(off_chunk_out + chunk_out_bytes);

        // Size `ws` and lease `head` BEFORE running `streamer` so stage turn-taking keeps both
        // active and claims the remaining device budget cleanly in one pass.
        self.ws.fit(total_ws)?;
        let cur_ws_ptr = self.ws.ptr_offset(0) as usize;
        if cur_ws_ptr != self.last_ws_ptr {
            streamer.invalidate_graphs();
            self.last_ws_ptr = cur_ws_ptr;
        }
        // The submission must drain before the head lease or staging drops.
        let head_held;
        let mut staging = (None, None);
        let submission = self.ws.submission();
        let ws = &*submission.workspace;
        head_held = streamer
            .hold_stem()?
            .context("the ViT VAE decoder's first and last layers are not on the device")?;
        let head_gpu = HeadAddr(head_held[0]);

        // The host pool counts the staging while this call holds it. It ends with the
        // call, even on a failed decode, as the decoder's transient host demand says.
        let pinned_upload = AccountedHostBuffer::ensure_pinned(&mut staging.0, upload_blob_bytes)?;
        let pinned_out = AccountedHostBuffer::ensure_pinned(&mut staging.1, total_out_elems * 4)?;
        {
            let up = pinned_upload.as_mut_slice();
            let put = |up: &mut [u8], abs_off: usize, src: &[u8]| {
                let rel = abs_off - off_z_latent;
                up[rel..rel + src.len()].copy_from_slice(src);
            };
            put(
                up,
                off_z_latent,
                bytemuck::cast_slice(&latent[..expected_elems]),
            );
            let mut pq_host = Vec::with_capacity(pq_params_floats);
            pq_host.extend_from_slice(l_mean);
            pq_host.extend_from_slice(l_std);
            pq_host.extend_from_slice(pq_w);
            pq_host.extend_from_slice(pq_b);
            put(up, off_pq_params, bytemuck::cast_slice(&pq_host));
            put(up, off_tile_coords, bytemuck::cast_slice(&tile_coords_i32));
            if !reg_tokens_f16.is_empty() {
                put(up, off_reg_gpu, reg_tokens_f16);
            }
            if !all_tasks_bytes.is_empty() {
                put(up, off_tasks_gpu, &all_tasks_bytes);
            }
            let (cos, sin) = build_vit_rope(arch, max_clip_t, tile_h_lat, tile_w_lat);
            for i in 0..max_tile_batch {
                let offset = off_rope_gpu + i * cos.len() * 4;
                put(up, offset, bytemuck::cast_slice(&cos));
                put(up, offset + sin_off, bytemuck::cast_slice(&sin));
            }
        }

        let scratch = LinearScratch {
            q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
            row_scales: ws.ptr_offset(off_rsc) as *mut f32,
            c_i32: ws.ptr_offset(off_ci32) as *mut i32,
            act_buf: ws.ptr_offset(off_act),
        };

        for plan in &chunk_plans {
            for b_cand in [max_tile_batch, total_tiles % max_tile_batch] {
                if b_cand == 0 {
                    continue;
                }
                let mr = b_cand * plan.s_tok;
                prewarm_linear(backend, x_embed_spec, b_cand * plan.patches_per_tile)?;
                prewarm_linear(backend, &specs[0].to_qkv, mr)?;
                prewarm_linear(backend, &specs[0].to_out, mr)?;
                prewarm_linear(backend, &specs[0].ff_w1, mr)?;
                prewarm_linear(backend, &specs[0].ff_w2, mr)?;
                prewarm_linear(backend, proj_out_spec, mr)?;
            }
        }

        let stream = backend.compute_stream();
        ws.copy_from_host_async(
            off_z_latent,
            &pinned_upload.as_slice()[..upload_blob_bytes],
            stream,
        )?;
        unsafe {
            dk_vit_vae_post_quant_f16(
                ws.ptr_offset(off_z_latent) as *const f32,
                ws.ptr_offset(off_pq_params) as *const f32,
                ws.ptr_offset(off_z_pq_f16),
                t_lat as i32,
                z_t_padded as i32,
                hw as i32,
                stream,
            );
        }

        let vit_dim = arch.dim;
        let vit_qkv_dim = arch.qkv_dim;
        let vit_heads = arch.heads;
        let rot_dim = arch.rot_dim;
        let proj_out_d = arch.proj_out_dim;
        let mut cur_prev_ov_off = off_ov_0;
        let mut cur_next_ov_off = off_ov_1;

        for plan in &chunk_plans {
            let s_tok = plan.s_tok;
            let patches_per_tile = plan.patches_per_tile;
            let tile_in_elems = patches_per_tile * Z_CHANNELS;

            unsafe {
                dinkster_hal::d2d_copy_async(
                    ws.ptr_offset(off_cos),
                    ws.ptr_offset(off_rope_gpu + plan.cos_off) as *const c_void,
                    plan.rope_bytes,
                    stream,
                )?;
                dinkster_hal::d2d_copy_async(
                    ws.ptr_offset(off_sin),
                    ws.ptr_offset(off_rope_gpu + plan.sin_off) as *const c_void,
                    plan.rope_bytes,
                    stream,
                )?;
                dk_vit_vae_gather_tiles_f16(
                    ws.ptr_offset(off_z_pq_f16) as *const c_void,
                    ws.ptr_offset(off_tile_coords) as *const i32,
                    ws.ptr_offset(off_chunk_in_f16),
                    total_tiles as i32,
                    plan.ts as i32,
                    plan.clip_t as i32,
                    tile_h_lat as i32,
                    tile_w_lat as i32,
                    h_lat as i32,
                    w_lat as i32,
                    stream,
                );
            }

            for batch_start in (0..total_tiles).step_by(max_tile_batch) {
                let b_tiles = (batch_start + max_tile_batch).min(total_tiles) - batch_start;
                let m_rows = b_tiles * s_tok;
                let in_byte_off = batch_start * tile_in_elems * 2;
                let in_byte_len = b_tiles * tile_in_elems * 2;

                unsafe {
                    dinkster_hal::d2d_copy_async(
                        ws.ptr_offset(off_in_f16),
                        ws.ptr_offset(off_chunk_in_f16 + in_byte_off) as *const c_void,
                        in_byte_len,
                        stream,
                    )?;
                    exec_linear(
                        backend,
                        x_embed_spec,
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
                    dk_vit_vae_pack_embed_tokens_f16(
                        ws.ptr_offset(off_qkv) as *const c_void,
                        ws.ptr_offset(off_reg_gpu) as *const c_void,
                        ws.ptr_offset(off_h),
                        b_tiles as i32,
                        patches_per_tile as i32,
                        NUM_REGISTER_TOKENS as i32,
                        s_tok as i32,
                        vit_dim as i32,
                        stream,
                    );
                }

                let graph_sig = (cur_ws_ptr as u64)
                    .wrapping_mul(0x9e3779b97f4a7c15)
                    ^ (b_tiles as u64).wrapping_mul(0xbf58476d1ce4e5b9)
                    ^ (s_tok as u64).wrapping_mul(0x94d049bb133111eb);

                streamer.run_all(Some(graph_sig), |bi, blob_ptr, be| unsafe {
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

                unsafe {
                    let s_ptr = backend.compute_stream();
                    let hb_u8 = head_gpu.as_ptr() as *const u8;
                    dk_layer_norm_f16(
                        ws.ptr_offset(off_h),
                        hb_u8.add(norm_out_w_off) as *const c_void,
                        hb_u8.add(norm_out_b_off) as *const c_void,
                        ws.ptr_offset(off_qkv),
                        m_rows as i64,
                        vit_dim as i64,
                        EPS,
                        s_ptr,
                    );
                    exec_linear(
                        backend,
                        proj_out_spec,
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

                    if plan.num_tasks > 0 {
                        let tasks_ptr =
                            ws.ptr_offset(off_tasks_gpu + plan.tasks_off) as *const VitVaeFrameTask;
                        for bt in 0..b_tiles {
                            let tm = &tile_metas[batch_start + bt];
                            let _ = (tm.zh0, tm.zw0);
                            let proj_tile =
                                ws.ptr_offset(off_attn + bt * s_tok * proj_out_d * 2) as *const c_void;
                            let strip_prev = ws.ptr_offset(if (tm.yi & 1) == 0 {
                                off_strip_1
                            } else {
                                off_strip_0
                            }) as *const f32;
                            let strip_curr = ws.ptr_offset(if (tm.yi & 1) == 0 {
                                off_strip_0
                            } else {
                                off_strip_1
                            }) as *mut f32;
                            let left_prev = ws.ptr_offset(if (tm.xi & 1) == 0 {
                                off_left_1
                            } else {
                                off_left_0
                            }) as *const f32;
                            let left_curr = ws.ptr_offset(if (tm.xi & 1) == 0 {
                                off_left_0
                            } else {
                                off_left_1
                            }) as *mut f32;
                            dk_vit_vae_unpatch_blend_tile_f16(
                                proj_tile,
                                pt_ratio as i32,
                                proj_out_d as i32,
                                tm.zhl,
                                tm.zwl,
                                tm.yi as i32,
                                tm.xi as i32,
                                n_y as i32,
                                n_x as i32,
                                tm.x0,
                                tm.out_y,
                                tm.out_x,
                                out_h as i32,
                                out_w as i32,
                                tm.prev_ov_h,
                                tm.next_ov_h,
                                tm.prev_ov_w,
                                tm.next_ov_w,
                                max_th as i32,
                                max_y_ov as i32,
                                max_x_ov as i32,
                                strip_prev,
                                strip_curr,
                                left_prev,
                                left_curr,
                                ws.ptr_offset(cur_prev_ov_off) as *const f32,
                                ws.ptr_offset(off_chunk_out) as *mut f32,
                                ws.ptr_offset(cur_next_ov_off) as *mut f32,
                                tasks_ptr,
                                plan.num_tasks as i32,
                                s_ptr,
                            );
                        }
                    }
                }
            }

            if plan.final_frame_count > 0 {
                let dst_byte_off = plan.out_frame_start * frame_stride * 4;
                let dst_byte_len = plan.final_frame_count * frame_stride * 4;
                ws.copy_to_host_async(
                    off_chunk_out,
                    &mut pinned_out.as_mut_slice()[dst_byte_off..dst_byte_off + dst_byte_len],
                    stream,
                )?;
            }
            if plan.next_ov_count > 0 {
                std::mem::swap(&mut cur_prev_ov_off, &mut cur_next_ov_off);
            }
        }

        // Wait once for the entire multi-chunk GPU submission before unparking or leaving idle.
        submission.finish()?;
        let num_resident_blocks = streamer.num_resident();

        let total_out_bytes = total_out_elems * 4;
        if total_out_bytes > 0 {
            par_copy_bytes(
                bytemuck::cast_slice_mut(out_frames_f32),
                &pinned_out.as_slice()[..total_out_bytes],
            );
        }
        drop(head_held);

        Ok(num_resident_blocks)
    }

    /// Decodes a latent `[1, 24, t_lat, h_lat, w_lat]` using a per-workflow `ExecutionContext`
    /// against shared `&self` weights.
    pub fn decode_with_context(
        &self,
        ctx: &mut ExecutionContext,
        latent: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<VideoVaeDecodeResult> {
        let shape = self.output_shape(t_lat, h_lat, w_lat);
        let total_elems = shape[1] * shape[2] * shape[3] * shape[4];
        let mut final_video = vec![0.0f32; total_elems];
        let num_resident_blocks =
            self.decode_into_with_context(ctx, latent, t_lat, h_lat, w_lat, &mut final_video)?;
        Ok(VideoVaeDecodeResult {
            frames: final_video,
            shape,
            num_resident_blocks,
        })
    }

    /// Decodes directly into `out_frames_f32` on `ctx` against shared `&self` weights, reusing
    /// `ctx`'s per-workflow pinned host staging buffers.
    pub fn decode_into_with_context(
        &self,
        ctx: &mut ExecutionContext,
        latent: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        out_frames_f32: &mut [f32],
    ) -> Result<usize> {
        ctx.backend().bind_thread();
        ctx.check_cancelled()?;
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

        let arch = &self.arch;
        let (l_mean, l_std, pq_w, pq_b) = (&self.l_mean, &self.l_std, &self.pq_w, &self.pq_b);
        let (x_embed_spec, proj_out_spec) = (&self.x_embed_spec, &self.proj_out_spec);
        let (norm_out_w_off, norm_out_b_off) = (self.norm_out_w_off, self.norm_out_b_off);
        let reg_tokens_f16 = &self.reg_tokens_f16;
        let needs_q_scratch = self.needs_q_scratch;
        let specs = &self.specs;
        let is_image_vae = arch.patch_size_t == 1;
        if is_image_vae && t_lat != 1 {
            bail!(
                "MiniMax Image VAE ({:?}) decodes single-frame latents (t_lat=1), got t_lat={t_lat}",
                arch.kind
            );
        }

        let tokens_chunk_size = (CLIP_LENGTH + VIDEO_VAE_RATIO_T - 1) / VIDEO_VAE_RATIO_T;
        let token_overlap =
            (tokens_chunk_size - (TOKEN_DROP % tokens_chunk_size)) % tokens_chunk_size;
        let frame_pre_padding =
            (VIDEO_VAE_RATIO_T - (CLIP_LENGTH % VIDEO_VAE_RATIO_T)) % VIDEO_VAE_RATIO_T;
        let frame_overlap =
            (token_overlap * VIDEO_VAE_RATIO_T).saturating_sub(frame_pre_padding);
        let chunk_dec = tokens_chunk_size * VIDEO_VAE_RATIO_T;
        let split_count = usize::from(TOKEN_DROP > 0) + 1;

        let (z_t_padded, num_chunks, video_still_mode) = if is_image_vae {
            (1usize, 1usize, false)
        } else if t_lat == 1 {
            (tokens_chunk_size, 1usize, true)
        } else {
            let (pad_t, nc) = decode_temporal_chunks(t_lat);
            (t_lat + pad_t, nc, false)
        };
        let hw = h_lat * w_lat;
        let out_h = h_lat * VAE_RATIO;
        let out_w = w_lat * VAE_RATIO;
        let out_frames = if is_image_vae {
            1
        } else {
            decode_output_frames(t_lat)
        };
        let frame_stride = out_h * out_w * OUT_CHANNELS;
        let total_out_elems = out_frames * frame_stride;
        if out_frames_f32.len() != total_out_elems {
            bail!(
                "Output buffer len {} != expected {}",
                out_frames_f32.len(),
                total_out_elems
            );
        }

        let (y_idx, y_len, y_overlap) = split_tiles(out_h);
        let (x_idx, x_len, x_overlap) = split_tiles(out_w);
        let n_y = y_idx.len();
        let n_x = x_idx.len();
        let total_tiles = n_y * n_x;
        let max_th = y_len.iter().copied().max().unwrap_or(0);
        let max_y_ov = y_overlap.iter().copied().max().unwrap_or(0);
        let max_x_ov = x_overlap.iter().copied().max().unwrap_or(0);

        let mut tile_metas = Vec::with_capacity(total_tiles);
        let mut tile_coords_i32 = Vec::with_capacity(total_tiles * 4);
        let mut cur_out_y = 0usize;
        for yi in 0..n_y {
            let th = y_len[yi];
            let prev_ov_h = if yi > 0 { y_overlap[yi - 1] } else { 0 };
            let next_ov_h = if yi < n_y - 1 { y_overlap[yi] } else { 0 };
            let keep_h = if yi < n_y - 1 { th - next_ov_h } else { th };
            let mut cur_out_x = 0usize;
            for xi in 0..n_x {
                let tw = x_len[xi];
                let prev_ov_w = if xi > 0 { x_overlap[xi - 1] } else { 0 };
                let next_ov_w = if xi < n_x - 1 { x_overlap[xi] } else { 0 };
                let keep_w = if xi < n_x - 1 { tw - next_ov_w } else { tw };
                let zh0 = (y_idx[yi] / VAE_RATIO) as i32;
                let zhl = (th / VAE_RATIO) as i32;
                let zw0 = (x_idx[xi] / VAE_RATIO) as i32;
                let zwl = (tw / VAE_RATIO) as i32;
                tile_coords_i32.extend_from_slice(&[zh0, zhl, zw0, zwl]);
                tile_metas.push(TileDecodeMeta {
                    yi,
                    xi,
                    zh0,
                    zhl,
                    zw0,
                    zwl,
                    x0: x_idx[xi] as i32,
                    out_y: cur_out_y as i32,
                    out_x: cur_out_x as i32,
                    prev_ov_h: prev_ov_h as i32,
                    next_ov_h: next_ov_h as i32,
                    prev_ov_w: prev_ov_w as i32,
                    next_ov_w: next_ov_w as i32,
                });
                cur_out_x += keep_w;
            }
            cur_out_y += keep_h;
        }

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
        let max_tile_batch = (if is_image_vae {
            16
        } else if needs_q_scratch {
            2
        } else {
            7
        })
        .min(total_tiles)
        .max(1);
        let align = |x: usize| (x + 255) & !255;

        let pt_ratio = arch.patch_size_t;
        let mut chunk_plans = Vec::with_capacity(num_chunks);
        let mut all_tasks_bytes: Vec<u8> = Vec::new();
        let mut all_rope_bytes: Vec<u8> = Vec::new();
        let mut write_pos = 0usize;
        let mut dec_overlap_frames = 0usize;
        let mut max_active_frames = 1usize;
        let mut max_chunk_final = 1usize;
        let mut max_ov_frames = 0usize;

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
            let clip_f = clip_t * pt_ratio;
            let out_frame_start = write_pos;
            let mut tasks: Vec<VitVaeFrameTask> = Vec::new();
            let mut final_count = 0usize;
            let mut next_ov_count = 0usize;

            if is_image_vae {
                if write_pos < out_frames {
                    tasks.push(VitVaeFrameTask {
                        fi: 0,
                        mode: 0,
                        dst_idx: 0,
                        prev_idx: 0,
                        wa: 0.0,
                        wb: 1.0,
                        pad0: 0.0,
                        pad1: 0.0,
                    });
                    final_count = 1;
                    write_pos += 1;
                }
            } else if video_still_mode {
                if frame_pre_padding < clip_f && write_pos < out_frames {
                    tasks.push(VitVaeFrameTask {
                        fi: frame_pre_padding as i32,
                        mode: 0,
                        dst_idx: 0,
                        prev_idx: 0,
                        wa: 0.0,
                        wb: 1.0,
                        pad0: 0.0,
                        pad1: 0.0,
                    });
                    final_count = 1;
                    write_pos += 1;
                }
            } else {
                for j in 0..split_count {
                    let fs = j * chunk_dec;
                    let fe = (fs + chunk_dec).min(clip_f);
                    if fe <= fs + frame_pre_padding {
                        continue;
                    }
                    let sub_start = fs + frame_pre_padding;
                    let sub_len = fe - sub_start;
                    if j == 0 {
                        let ext = if dec_overlap_frames > 0 {
                            frame_overlap.min(dec_overlap_frames).min(sub_len)
                        } else {
                            0
                        };
                        let prev_f0 = dec_overlap_frames - ext;
                        dec_overlap_frames = 0;
                        let copy_f = sub_len.min(out_frames.saturating_sub(write_pos));
                        for k in 0..copy_f {
                            let fi = sub_start + k;
                            let dst_idx = final_count as i32;
                            final_count += 1;
                            if k < ext {
                                let wb = f16::from_f32((k as f32) / (ext as f32)).to_f32();
                                let wa = f16::from_f32(1.0 - wb).to_f32();
                                tasks.push(VitVaeFrameTask {
                                    fi: fi as i32,
                                    mode: 1,
                                    dst_idx,
                                    prev_idx: (prev_f0 + k) as i32,
                                    wa,
                                    wb,
                                    pad0: 0.0,
                                    pad1: 0.0,
                                });
                            } else {
                                tasks.push(VitVaeFrameTask {
                                    fi: fi as i32,
                                    mode: 0,
                                    dst_idx,
                                    prev_idx: 0,
                                    wa: 0.0,
                                    wb: 1.0,
                                    pad0: 0.0,
                                    pad1: 0.0,
                                });
                            }
                        }
                        write_pos += copy_f;
                    } else if chunk_i == num_chunks - 1 {
                        let copy_f = sub_len.min(out_frames.saturating_sub(write_pos));
                        for k in 0..copy_f {
                            let dst_idx = final_count as i32;
                            final_count += 1;
                            tasks.push(VitVaeFrameTask {
                                fi: (sub_start + k) as i32,
                                mode: 0,
                                dst_idx,
                                prev_idx: 0,
                                wa: 0.0,
                                wb: 1.0,
                                pad0: 0.0,
                                pad1: 0.0,
                            });
                        }
                        write_pos += copy_f;
                    } else {
                        next_ov_count = sub_len;
                        for k in 0..sub_len {
                            tasks.push(VitVaeFrameTask {
                                fi: (sub_start + k) as i32,
                                mode: 2,
                                dst_idx: k as i32,
                                prev_idx: 0,
                                wa: 0.0,
                                wb: 1.0,
                                pad0: 0.0,
                                pad1: 0.0,
                            });
                        }
                    }
                }
                if next_ov_count > 0 {
                    dec_overlap_frames = next_ov_count;
                }
            }

            max_active_frames = max_active_frames.max(tasks.len());
            max_chunk_final = max_chunk_final.max(final_count);
            max_ov_frames = max_ov_frames.max(next_ov_count);

            let tasks_off = all_tasks_bytes.len();
            let tasks_raw = unsafe {
                std::slice::from_raw_parts(
                    tasks.as_ptr() as *const u8,
                    tasks.len() * std::mem::size_of::<VitVaeFrameTask>(),
                )
            };
            all_tasks_bytes.extend_from_slice(tasks_raw);
            let pad_t = align(all_tasks_bytes.len()) - all_tasks_bytes.len();
            all_tasks_bytes.resize(all_tasks_bytes.len() + pad_t, 0);

            let (base_cos, base_sin) = build_vit_rope(arch, clip_t, tile_h_lat, tile_w_lat);
            let rope_floats = max_tile_batch * s_tok * arch.rot_pairs;
            let rope_bytes = rope_floats * 4;
            let cos_off = all_rope_bytes.len();
            for _ in 0..max_tile_batch {
                all_rope_bytes.extend_from_slice(bytemuck::cast_slice(&base_cos));
            }
            let pad_c = align(all_rope_bytes.len()) - all_rope_bytes.len();
            all_rope_bytes.resize(all_rope_bytes.len() + pad_c, 0);
            let sin_off = all_rope_bytes.len();
            for _ in 0..max_tile_batch {
                all_rope_bytes.extend_from_slice(bytemuck::cast_slice(&base_sin));
            }
            let pad_s = align(all_rope_bytes.len()) - all_rope_bytes.len();
            all_rope_bytes.resize(all_rope_bytes.len() + pad_s, 0);

            chunk_plans.push(ChunkDecodePlan {
                ts,
                clip_t,
                patches_per_tile,
                s_tok,
                out_frame_start,
                final_frame_count: final_count,
                next_ov_count,
                tasks_off,
                num_tasks: tasks.len(),
                cos_off,
                sin_off,
                rope_bytes,
            });
        }

        let act_elems = if needs_q_scratch {
            3 * arch.ffn_inner + arch.ffn_w1_out.max(arch.qkv_dim)
        } else {
            arch.ffn_inner + arch.dim
        };
        let max_m = max_tile_batch * max_s_tok;
        let qkv_or_w1 = arch.ffn_w1_out.max(arch.qkv_dim);
        let attn_or_proj = arch.proj_out_dim.max(arch.dim);
        let off_in_f16 = 0usize;
        let off_h = align(off_in_f16 + max_m * Z_CHANNELS * 2);
        let off_qkv = align(off_h + max_m * arch.dim * 2);
        let off_attn = align(off_qkv + max_m * qkv_or_w1 * 2);
        let off_cos = align(off_attn + max_m * attn_or_proj * 2);
        let off_sin = align(off_cos + max_m * arch.rot_pairs * 4);
        let off_act = align(off_sin + max_m * arch.rot_pairs * 4);
        let off_qi8 = align(off_act + max_m * act_elems * 2 + 4096);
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
        let off_vit_end = align(
            off_ci32
                + if needs_q_scratch {
                    (max_m * qkv_or_w1 * 4).max(48 << 20)
                } else {
                    256
                },
        );

        let latent_bytes = expected_elems * 4;
        let pq_params_floats = Z_CHANNELS + Z_CHANNELS + Z_CHANNELS * Z_CHANNELS + Z_CHANNELS;
        let pq_params_bytes = pq_params_floats * 4;
        let tile_coords_bytes = tile_coords_i32.len() * 4;
        let reg_bytes = reg_tokens_f16.len();
        let off_z_latent = off_vit_end;
        let off_pq_params = align(off_z_latent + latent_bytes);
        let off_tile_coords = align(off_pq_params + pq_params_bytes);
        let off_reg_gpu = align(off_tile_coords + tile_coords_bytes);
        let off_tasks_gpu = align(off_reg_gpu + reg_bytes.max(256));
        let off_rope_gpu = align(off_tasks_gpu + all_tasks_bytes.len().max(256));
        let upload_blob_bytes = align(off_rope_gpu + all_rope_bytes.len().max(256)) - off_z_latent;

        let off_z_pq_f16 = off_z_latent + upload_blob_bytes;
        let off_chunk_in_f16 = align(off_z_pq_f16 + z_t_padded * hw * Z_CHANNELS * 2);
        let strip_bytes = (max_active_frames * max_y_ov * out_w * OUT_CHANNELS * 4).max(256);
        let left_bytes = (max_active_frames * max_th * max_x_ov * OUT_CHANNELS * 4).max(256);
        let ov_bytes = (max_ov_frames * frame_stride * 4).max(256);
        let chunk_out_bytes = (max_chunk_final * frame_stride * 4).max(256);

        let off_strip_0 = align(off_chunk_in_f16 + total_tiles * max_patches * Z_CHANNELS * 2);
        let off_strip_1 = align(off_strip_0 + strip_bytes);
        let off_left_0 = align(off_strip_1 + strip_bytes);
        let off_left_1 = align(off_left_0 + left_bytes);
        let off_ov_0 = align(off_left_1 + left_bytes);
        let off_ov_1 = align(off_ov_0 + ov_bytes);
        let off_chunk_out = align(off_ov_1 + ov_bytes);
        let total_ws = align(off_chunk_out + chunk_out_bytes);

        let guard = self.streamer.enter_context_pass(ctx, total_ws)?;
        let head_gpu = HeadAddr(guard.stem_ptr0()?);
        let cur_ws_ptr = guard.ws_ptr();

        {
            let pinned_upload = ctx.ensure_pinned_in(upload_blob_bytes)?;
            let up = pinned_upload.as_mut_slice();
            let put = |up: &mut [u8], abs_off: usize, src: &[u8]| {
                let rel = abs_off - off_z_latent;
                up[rel..rel + src.len()].copy_from_slice(src);
            };
            put(
                up,
                off_z_latent,
                bytemuck::cast_slice(&latent[..expected_elems]),
            );
            let mut pq_host = Vec::with_capacity(pq_params_floats);
            pq_host.extend_from_slice(l_mean);
            pq_host.extend_from_slice(l_std);
            pq_host.extend_from_slice(pq_w);
            pq_host.extend_from_slice(pq_b);
            put(up, off_pq_params, bytemuck::cast_slice(&pq_host));
            put(up, off_tile_coords, bytemuck::cast_slice(&tile_coords_i32));
            if !reg_tokens_f16.is_empty() {
                put(up, off_reg_gpu, reg_tokens_f16);
            }
            if !all_tasks_bytes.is_empty() {
                put(up, off_tasks_gpu, &all_tasks_bytes);
            }
            if !all_rope_bytes.is_empty() {
                put(up, off_rope_gpu, &all_rope_bytes);
            }
        }
        let _ = ctx.ensure_pinned_out(total_out_elems * 4)?;

        let be_lane = Arc::clone(ctx.backend());
        for plan in &chunk_plans {
            for b_cand in [max_tile_batch, total_tiles % max_tile_batch] {
                if b_cand == 0 {
                    continue;
                }
                let mr = b_cand * plan.s_tok;
                prewarm_linear(&be_lane, x_embed_spec, b_cand * plan.patches_per_tile)?;
                prewarm_linear(&be_lane, &specs[0].to_qkv, mr)?;
                prewarm_linear(&be_lane, &specs[0].to_out, mr)?;
                prewarm_linear(&be_lane, &specs[0].ff_w1, mr)?;
                prewarm_linear(&be_lane, &specs[0].ff_w2, mr)?;
                prewarm_linear(&be_lane, proj_out_spec, mr)?;
            }
        }

        let ws_base = ctx.ws.ptr_offset(0) as *mut u8;
        let ws_at = |off: usize| -> *mut c_void { unsafe { ws_base.add(off) as *mut c_void } };
        let scratch = LinearScratch {
            q_act_i8: ws_at(off_qi8) as *mut i8,
            row_scales: ws_at(off_rsc) as *mut f32,
            c_i32: ws_at(off_ci32) as *mut i32,
            act_buf: ws_at(off_act),
        };

        let stream = be_lane.compute_stream();
        {
            let up_ptr = ctx.ensure_pinned_in(upload_blob_bytes)?.as_slice().as_ptr();
            let up_slice = unsafe { std::slice::from_raw_parts(up_ptr, upload_blob_bytes) };
            ctx.ws.copy_from_host_async(off_z_latent, up_slice, stream)?;
        }
        unsafe {
            dk_vit_vae_post_quant_f16(
                ws_at(off_z_latent) as *const f32,
                ws_at(off_pq_params) as *const f32,
                ws_at(off_z_pq_f16),
                t_lat as i32,
                z_t_padded as i32,
                hw as i32,
                stream,
            );
        }

        let vit_dim = arch.dim;
        let vit_qkv_dim = arch.qkv_dim;
        let vit_heads = arch.heads;
        let rot_dim = arch.rot_dim;
        let proj_out_d = arch.proj_out_dim;
        let mut cur_prev_ov_off = off_ov_0;
        let mut cur_next_ov_off = off_ov_1;

        for plan in &chunk_plans {
            let s_tok = plan.s_tok;
            let patches_per_tile = plan.patches_per_tile;
            let tile_in_elems = patches_per_tile * Z_CHANNELS;
            unsafe {
                dinkster_hal::d2d_copy_async(
                    ws_at(off_cos),
                    ws_at(off_rope_gpu + plan.cos_off) as *const c_void,
                    plan.rope_bytes,
                    stream,
                )?;
                dinkster_hal::d2d_copy_async(
                    ws_at(off_sin),
                    ws_at(off_rope_gpu + plan.sin_off) as *const c_void,
                    plan.rope_bytes,
                    stream,
                )?;
                dk_vit_vae_gather_tiles_f16(
                    ws_at(off_z_pq_f16) as *const c_void,
                    ws_at(off_tile_coords) as *const i32,
                    ws_at(off_chunk_in_f16),
                    total_tiles as i32,
                    plan.ts as i32,
                    plan.clip_t as i32,
                    tile_h_lat as i32,
                    tile_w_lat as i32,
                    h_lat as i32,
                    w_lat as i32,
                    stream,
                );
            }

            for batch_start in (0..total_tiles).step_by(max_tile_batch) {
                let b_tiles = (batch_start + max_tile_batch).min(total_tiles) - batch_start;
                let m_rows = b_tiles * s_tok;
                let in_byte_off = batch_start * tile_in_elems * 2;
                let in_byte_len = b_tiles * tile_in_elems * 2;

                unsafe {
                    dinkster_hal::d2d_copy_async(
                        ws_at(off_in_f16),
                        ws_at(off_chunk_in_f16 + in_byte_off) as *const c_void,
                        in_byte_len,
                        stream,
                    )?;
                    exec_linear(
                        &be_lane,
                        x_embed_spec,
                        head_gpu.as_ptr(),
                        ws_at(off_in_f16),
                        b_tiles * patches_per_tile,
                        DType::F16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws_at(off_qkv),
                        &scratch,
                    )?;
                    dk_vit_vae_pack_embed_tokens_f16(
                        ws_at(off_qkv) as *const c_void,
                        ws_at(off_reg_gpu) as *const c_void,
                        ws_at(off_h),
                        b_tiles as i32,
                        patches_per_tile as i32,
                        NUM_REGISTER_TOKENS as i32,
                        s_tok as i32,
                        vit_dim as i32,
                        stream,
                    );
                }

                let graph_sig = (cur_ws_ptr as u64)
                    .wrapping_mul(0x9e3779b97f4a7c15)
                    ^ (b_tiles as u64).wrapping_mul(0xbf58476d1ce4e5b9)
                    ^ (s_tok as u64).wrapping_mul(0x94d049bb133111eb);

                self.streamer.run_all_in_context_pass(
                    &guard,
                    ctx,
                    Some(graph_sig),
                    |bi, blob_ptr, be| unsafe {
                        let sp = &specs[bi];
                        let s_ptr = be.compute_stream();
                        let base_u8 = blob_ptr as *const u8;
                        let h_ptr = ws_at(off_h);
                        let qkv_ptr = ws_at(off_qkv);
                        let attn_ptr = ws_at(off_attn);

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
                            ws_at(off_cos) as *const f32,
                            ws_at(off_sin) as *const f32,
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
                    },
                )?;

                unsafe {
                    let s_ptr = be_lane.compute_stream();
                    let hb_u8 = head_gpu.as_ptr() as *const u8;
                    dk_layer_norm_f16(
                        ws_at(off_h),
                        hb_u8.add(norm_out_w_off) as *const c_void,
                        hb_u8.add(norm_out_b_off) as *const c_void,
                        ws_at(off_qkv),
                        m_rows as i64,
                        vit_dim as i64,
                        EPS,
                        s_ptr,
                    );
                    exec_linear(
                        &be_lane,
                        proj_out_spec,
                        head_gpu.as_ptr(),
                        ws_at(off_qkv),
                        m_rows,
                        DType::F16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ws_at(off_attn),
                        &scratch,
                    )?;
                    if plan.num_tasks > 0 {
                        let tasks_ptr =
                            ws_at(off_tasks_gpu + plan.tasks_off) as *const VitVaeFrameTask;
                        for bt in 0..b_tiles {
                            let tm = &tile_metas[batch_start + bt];
                            let proj_tile =
                                ws_at(off_attn + bt * s_tok * proj_out_d * 2) as *const c_void;
                            let strip_prev = ws_at(if (tm.yi & 1) == 0 {
                                off_strip_1
                            } else {
                                off_strip_0
                            }) as *const f32;
                            let strip_curr = ws_at(if (tm.yi & 1) == 0 {
                                off_strip_0
                            } else {
                                off_strip_1
                            }) as *mut f32;
                            let left_prev = ws_at(if (tm.xi & 1) == 0 {
                                off_left_1
                            } else {
                                off_left_0
                            }) as *const f32;
                            let left_curr = ws_at(if (tm.xi & 1) == 0 {
                                off_left_0
                            } else {
                                off_left_1
                            }) as *mut f32;
                            dk_vit_vae_unpatch_blend_tile_f16(
                                proj_tile,
                                pt_ratio as i32,
                                proj_out_d as i32,
                                tm.zhl,
                                tm.zwl,
                                tm.yi as i32,
                                tm.xi as i32,
                                n_y as i32,
                                n_x as i32,
                                tm.x0,
                                tm.out_y,
                                tm.out_x,
                                out_h as i32,
                                out_w as i32,
                                tm.prev_ov_h,
                                tm.next_ov_h,
                                tm.prev_ov_w,
                                tm.next_ov_w,
                                max_th as i32,
                                max_y_ov as i32,
                                max_x_ov as i32,
                                strip_prev,
                                strip_curr,
                                left_prev,
                                left_curr,
                                ws_at(cur_prev_ov_off) as *const f32,
                                ws_at(off_chunk_out) as *mut f32,
                                ws_at(cur_next_ov_off) as *mut f32,
                                tasks_ptr,
                                plan.num_tasks as i32,
                                s_ptr,
                            );
                        }
                    }
                }
            }

            if plan.final_frame_count > 0 {
                let dst_byte_off = plan.out_frame_start * frame_stride * 4;
                let dst_byte_len = plan.final_frame_count * frame_stride * 4;
                let out_ptr = unsafe {
                    ctx.ensure_pinned_out(total_out_elems * 4)?
                        .as_mut_ptr()
                        .add(dst_byte_off)
                };
                let out_slice = unsafe { std::slice::from_raw_parts_mut(out_ptr, dst_byte_len) };
                ctx.ws.copy_to_host_async(off_chunk_out, out_slice, stream)?;
            }
            if plan.next_ov_count > 0 {
                std::mem::swap(&mut cur_prev_ov_off, &mut cur_next_ov_off);
            }
        }

        be_lane.sync_all()?;
        let num_resident_blocks = self.streamer.num_resident();
        let total_out_bytes = total_out_elems * 4;
        if total_out_bytes > 0 {
            let pinned_out = ctx.ensure_pinned_out(total_out_bytes)?;
            par_copy_bytes(
                bytemuck::cast_slice_mut(out_frames_f32),
                &pinned_out.as_slice()[..total_out_bytes],
            );
        }
        guard.finish_pass(ctx)?;
        ctx.leave_workspace_idle();

        Ok(num_resident_blocks)
    }

    /// The number of independent temporal jobs, before any decoder is loaded.
    pub fn temporal_jobs(t_lat: usize) -> usize {
        decode_temporal_chunks(t_lat).1
    }

    /// Decode temporal chunks in parallel and blend their boundaries in frame order.
    pub fn decode_multigpu(
        workers: &mut [(&MiniMaxVideoVaeDecoder, &mut ExecutionContext)],
        latent: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<VideoVaeDecodeResult> {
        let first_dec = workers.first().context("No video decoder workers")?.0;
        let shape = first_dec.output_shape(t_lat, h_lat, w_lat);
        let mut frames = vec![0.0; shape.iter().product()];
        let num_resident_blocks = Self::decode_multigpu_into(
            workers, latent, t_lat, h_lat, w_lat, &mut frames,
        )?;
        Ok(VideoVaeDecodeResult { frames, shape, num_resident_blocks })
    }

    pub fn decode_multigpu_into(
        workers: &mut [(&MiniMaxVideoVaeDecoder, &mut ExecutionContext)],
        latent: &[f32],
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        final_video: &mut [f32],
    ) -> Result<usize> {
        let first_dec = workers.first().context("No video decoder workers")?.0;
        if t_lat == 0 || h_lat == 0 || w_lat == 0 ||
            final_video.len() != first_dec.output_shape(t_lat, h_lat, w_lat).iter().product::<usize>()
        {
            bail!("Invalid video dimensions or destination length");
        }
        let is_image_vae = first_dec.arch.patch_size_t == 1;
        let (z_t_padded, num_chunks) = if is_image_vae || t_lat <= 1 {
            (1usize, 1usize)
        } else {
            let (pad_t, nc) = decode_temporal_chunks(t_lat);
            (t_lat + pad_t, nc)
        };
        if workers.len() == 1 || num_chunks <= 1 {
            let (dec0, ctx0) = &mut workers[0];
            return dec0.decode_into_with_context(ctx0, latent, t_lat, h_lat, w_lat, final_video);
        }

        #[derive(Clone)]
        struct StandaloneChunkSpec {
            ts: usize,
            clip_t: usize,
            out_frame_start: usize,
            final_count: usize,
            head_ov_ext: usize,
            prev_f0: usize,
            tail_ov_count: usize,
            tasks: Vec<VitVaeFrameTask>,
        }

        struct StandaloneChunkOut {
            head_ov_f32: Vec<f32>,
            tail_ov_f32: Vec<f32>,
            num_resident: usize,
        }

        let pt_ratio = first_dec.arch.patch_size_t;
        let tokens_chunk_size = (CLIP_LENGTH + VIDEO_VAE_RATIO_T - 1) / VIDEO_VAE_RATIO_T;
        let token_overlap =
            (tokens_chunk_size - (TOKEN_DROP % tokens_chunk_size)) % tokens_chunk_size;
        let frame_pre_padding =
            (VIDEO_VAE_RATIO_T - (CLIP_LENGTH % VIDEO_VAE_RATIO_T)) % VIDEO_VAE_RATIO_T;
        let frame_overlap = temporal_overlap();
        let chunk_dec = tokens_chunk_size * VIDEO_VAE_RATIO_T;
        let split_count = usize::from(TOKEN_DROP > 0) + 1;
        let out_h = h_lat * VAE_RATIO;
        let out_w = w_lat * VAE_RATIO;
        let out_frames = decode_output_frames(t_lat);
        let frame_stride = out_h * out_w * OUT_CHANNELS;

        let mut specs_per_chunk = Vec::with_capacity(num_chunks);
        let mut write_pos = 0usize;
        let mut dec_overlap_frames = 0usize;
        for chunk_i in 0..num_chunks {
            let ts = chunk_i * tokens_chunk_size;
            let te = (ts + tokens_chunk_size + token_overlap).min(z_t_padded);
            let clip_t = te - ts;
            let clip_f = clip_t * pt_ratio;
            let out_frame_start = write_pos;
            let mut tasks = Vec::new();
            let mut final_count = 0usize;
            let mut head_ov_ext = 0usize;
            let mut prev_f0 = 0usize;
            let mut tail_ov_count = 0usize;

            for j in 0..split_count {
                let fs = j * chunk_dec;
                let fe = (fs + chunk_dec).min(clip_f);
                if fe <= fs + frame_pre_padding {
                    continue;
                }
                let sub_start = fs + frame_pre_padding;
                let sub_len = fe - sub_start;
                if j == 0 {
                    let ext = if dec_overlap_frames > 0 {
                        frame_overlap.min(dec_overlap_frames).min(sub_len)
                    } else {
                        0
                    };
                    head_ov_ext = ext;
                    prev_f0 = dec_overlap_frames - ext;
                    dec_overlap_frames = 0;
                    let copy_f = sub_len.min(out_frames.saturating_sub(write_pos));
                    for k in 0..copy_f {
                        let fi = sub_start + k;
                        if k < ext {
                            // Emit pre-denormalization `(r, g, b)` into `ov_buf[k]` so post-gather
                            // blend matches single-GPU `mode == 1` bit-for-bit!
                            tasks.push(VitVaeFrameTask {
                                fi: fi as i32,
                                mode: 2,
                                dst_idx: k as i32,
                                prev_idx: 0,
                                wa: 0.0,
                                wb: 1.0,
                                pad0: 0.0,
                                pad1: 0.0,
                            });
                        } else {
                            tasks.push(VitVaeFrameTask {
                                fi: fi as i32,
                                mode: 0,
                                dst_idx: (k - ext) as i32,
                                prev_idx: 0,
                                wa: 0.0,
                                wb: 1.0,
                                pad0: 0.0,
                                pad1: 0.0,
                            });
                        }
                    }
                    final_count += copy_f;
                    write_pos += copy_f;
                } else if chunk_i == num_chunks - 1 {
                    let copy_f = sub_len.min(out_frames.saturating_sub(write_pos));
                    let base_body = final_count.saturating_sub(head_ov_ext);
                    for k in 0..copy_f {
                        tasks.push(VitVaeFrameTask {
                            fi: (sub_start + k) as i32,
                            mode: 0,
                            dst_idx: (base_body + k) as i32,
                            prev_idx: 0,
                            wa: 0.0,
                            wb: 1.0,
                            pad0: 0.0,
                            pad1: 0.0,
                        });
                    }
                    final_count += copy_f;
                    write_pos += copy_f;
                } else {
                    tail_ov_count = sub_len;
                    for k in 0..sub_len {
                        tasks.push(VitVaeFrameTask {
                            fi: (sub_start + k) as i32,
                            mode: 2,
                            dst_idx: (head_ov_ext + k) as i32,
                            prev_idx: 0,
                            wa: 0.0,
                            wb: 1.0,
                            pad0: 0.0,
                            pad1: 0.0,
                        });
                    }
                }
            }
            if tail_ov_count > 0 {
                dec_overlap_frames = tail_ov_count;
            }
            specs_per_chunk.push(StandaloneChunkSpec {
                ts,
                clip_t,
                out_frame_start,
                final_count,
                head_ov_ext,
                prev_f0,
                tail_ov_count,
                tasks,
            });
        }

        // Give each job a disjoint destination. Only overlap pixels need to survive
        // until the adjacent job finishes, not a second copy of the entire video.
        let mut remaining = &mut final_video[..];
        let mut destinations = Vec::with_capacity(num_chunks);
        anyhow::ensure!(write_pos == out_frames, "Incomplete video chunk plan");
        for spec in &specs_per_chunk {
            anyhow::ensure!(spec.head_ov_ext <= spec.final_count, "Invalid video seam length");
            let (frames, rest) = remaining.split_at_mut(spec.final_count * frame_stride);
            remaining = rest;
            destinations.push(std::sync::Mutex::new(&mut frames[spec.head_ov_ext * frame_stride..]));
        }
        let chunk_outs = dinkster_nn::run_parallel_work_items(
            workers,
            num_chunks,
            |_rank, chunk_i, dec, ctx| -> Result<StandaloneChunkOut> {
                let cspec = &specs_per_chunk[chunk_i];
                ctx.backend().bind_thread();
                ctx.check_cancelled()?;
                let expected_elems = Z_CHANNELS * t_lat * h_lat * w_lat;
                if latent.len() < expected_elems {
                    bail!("Latent buffer too small");
                }
                let arch = &dec.arch;
                let hw = h_lat * w_lat;
                let (y_idx, y_len, y_overlap) = split_tiles(out_h);
                let (x_idx, x_len, x_overlap) = split_tiles(out_w);
                let n_y = y_idx.len();
                let n_x = x_idx.len();
                let total_tiles = n_y * n_x;
                let max_th = y_len.iter().copied().max().unwrap_or(0);
                let max_y_ov = y_overlap.iter().copied().max().unwrap_or(0);
                let max_x_ov = x_overlap.iter().copied().max().unwrap_or(0);

                let mut tile_metas = Vec::with_capacity(total_tiles);
                let mut tile_coords_i32 = Vec::with_capacity(total_tiles * 4);
                let mut cur_out_y = 0usize;
                for yi in 0..n_y {
                    let th = y_len[yi];
                    let prev_ov_h = if yi > 0 { y_overlap[yi - 1] } else { 0 };
                    let next_ov_h = if yi < n_y - 1 { y_overlap[yi] } else { 0 };
                    let keep_h = if yi < n_y - 1 { th - next_ov_h } else { th };
                    let mut cur_out_x = 0usize;
                    for xi in 0..n_x {
                        let tw = x_len[xi];
                        let prev_ov_w = if xi > 0 { x_overlap[xi - 1] } else { 0 };
                        let next_ov_w = if xi < n_x - 1 { x_overlap[xi] } else { 0 };
                        let keep_w = if xi < n_x - 1 { tw - next_ov_w } else { tw };
                        let zh0 = (y_idx[yi] / VAE_RATIO) as i32;
                        let zhl = (th / VAE_RATIO) as i32;
                        let zw0 = (x_idx[xi] / VAE_RATIO) as i32;
                        let zwl = (tw / VAE_RATIO) as i32;
                        tile_coords_i32.extend_from_slice(&[zh0, zhl, zw0, zwl]);
                        tile_metas.push(TileDecodeMeta {
                            yi,
                            xi,
                            zh0,
                            zhl,
                            zw0,
                            zwl,
                            x0: x_idx[xi] as i32,
                            out_y: cur_out_y as i32,
                            out_x: cur_out_x as i32,
                            prev_ov_h: prev_ov_h as i32,
                            next_ov_h: next_ov_h as i32,
                            prev_ov_w: prev_ov_w as i32,
                            next_ov_w: next_ov_w as i32,
                        });
                        cur_out_x += keep_w;
                    }
                    cur_out_y += keep_h;
                }

                let tile_h_lat = TILE_SIZE.min(out_h) / VAE_RATIO;
                let tile_w_lat = TILE_SIZE.min(out_w) / VAE_RATIO;
                let patches_per_tile = cspec.clip_t * tile_h_lat * tile_w_lat;
                let s_tok = patches_per_tile + NUM_SUFFIX_TOKENS;
                let max_tile_batch = (if dec.needs_q_scratch { 2 } else { 7 })
                    .min(total_tiles)
                    .max(1);
                let align = |x: usize| (x + 255) & !255;

                let tasks_raw = unsafe {
                    std::slice::from_raw_parts(
                        cspec.tasks.as_ptr() as *const u8,
                        cspec.tasks.len() * std::mem::size_of::<VitVaeFrameTask>(),
                    )
                };
                let (base_cos, base_sin) =
                    build_vit_rope(arch, cspec.clip_t, tile_h_lat, tile_w_lat);
                let mut cos_bytes =
                    Vec::with_capacity(max_tile_batch * s_tok * arch.rot_pairs * 4);
                let mut sin_bytes =
                    Vec::with_capacity(max_tile_batch * s_tok * arch.rot_pairs * 4);
                for _ in 0..max_tile_batch {
                    cos_bytes.extend_from_slice(bytemuck::cast_slice(&base_cos));
                    sin_bytes.extend_from_slice(bytemuck::cast_slice(&base_sin));
                }

                let act_elems = if dec.needs_q_scratch {
                    3 * arch.ffn_inner + arch.ffn_w1_out.max(arch.qkv_dim)
                } else {
                    arch.ffn_inner + arch.dim
                };
                let max_m = max_tile_batch * s_tok;
                let qkv_or_w1 = arch.ffn_w1_out.max(arch.qkv_dim);
                let attn_or_proj = arch.proj_out_dim.max(arch.dim);
                let off_in_f16 = 0usize;
                let off_h = align(off_in_f16 + max_m * Z_CHANNELS * 2);
                let off_qkv = align(off_h + max_m * arch.dim * 2);
                let off_attn = align(off_qkv + max_m * qkv_or_w1 * 2);
                let off_cos = align(off_attn + max_m * attn_or_proj * 2);
                let off_sin = align(off_cos + cos_bytes.len().max(256));
                let off_act = align(off_sin + sin_bytes.len().max(256));
                let off_qi8 = align(off_act + max_m * act_elems * 2 + 4096);
                let off_rsc = align(
                    off_qi8
                        + if dec.needs_q_scratch {
                            max_m * arch.ffn_inner + 4096
                        } else {
                            256
                        },
                );
                let off_ci32 = align(
                    off_rsc
                        + if dec.needs_q_scratch {
                            max_m * 4 + 4096
                        } else {
                            256
                        },
                );
                let off_vit_end = align(
                    off_ci32
                        + if dec.needs_q_scratch {
                            (max_m * qkv_or_w1 * 4).max(48 << 20)
                        } else {
                            256
                        },
                );

                let pq_params_floats =
                    Z_CHANNELS + Z_CHANNELS + Z_CHANNELS * Z_CHANNELS + Z_CHANNELS;
                let off_z_latent = off_vit_end;
                let off_pq_params = align(off_z_latent + expected_elems * 4);
                let off_tile_coords = align(off_pq_params + pq_params_floats * 4);
                let off_reg_gpu = align(off_tile_coords + tile_coords_i32.len() * 4);
                let off_tasks_gpu = align(off_reg_gpu + dec.reg_tokens_f16.len().max(256));
                let off_z_pq_f16 = align(off_tasks_gpu + tasks_raw.len().max(256));
                let off_chunk_in_f16 = align(off_z_pq_f16 + z_t_padded * hw * Z_CHANNELS * 2);

                let active_f = cspec.tasks.len().max(1);
                let body_frames = cspec.final_count.saturating_sub(cspec.head_ov_ext);
                let total_ov_frames = cspec.head_ov_ext + cspec.tail_ov_count;
                let strip_bytes = (active_f * max_y_ov * out_w * OUT_CHANNELS * 4).max(256);
                let left_bytes = (active_f * max_th * max_x_ov * OUT_CHANNELS * 4).max(256);
                let ov_bytes = (total_ov_frames * frame_stride * 4).max(256);
                let chunk_out_bytes = (body_frames * frame_stride * 4).max(256);

                let off_strip_0 =
                    align(off_chunk_in_f16 + total_tiles * patches_per_tile * Z_CHANNELS * 2);
                let off_strip_1 = align(off_strip_0 + strip_bytes);
                let off_left_0 = align(off_strip_1 + strip_bytes);
                let off_left_1 = align(off_left_0 + left_bytes);
                let off_ov_out = align(off_left_1 + left_bytes);
                let off_chunk_out = align(off_ov_out + ov_bytes);
                let total_ws = align(off_chunk_out + chunk_out_bytes);

                let guard = dec.streamer.enter_context_pass(ctx, total_ws)?;
                let cur_ws_ptr = guard.ws_ptr();
                let head_gpu = HeadAddr(guard.stem_ptr0()?);
                let be_lane = Arc::clone(ctx.backend());
                let stream = be_lane.compute_stream();

                if ctx.mark_prewarmed(((s_tok as u64) << 16) | (total_tiles as u64) | 0x5641_4500)
                {
                    for b_cand in [max_tile_batch, total_tiles % max_tile_batch] {
                        if b_cand == 0 {
                            continue;
                        }
                        let mr = b_cand * s_tok;
                        prewarm_linear(&be_lane, &dec.x_embed_spec, b_cand * patches_per_tile)?;
                        prewarm_linear(&be_lane, &dec.specs[0].to_qkv, mr)?;
                        prewarm_linear(&be_lane, &dec.specs[0].to_out, mr)?;
                        prewarm_linear(&be_lane, &dec.specs[0].ff_w1, mr)?;
                        prewarm_linear(&be_lane, &dec.specs[0].ff_w2, mr)?;
                        prewarm_linear(&be_lane, &dec.proj_out_spec, mr)?;
                    }
                }

                let mut pq_host = Vec::with_capacity(pq_params_floats);
                pq_host.extend_from_slice(&dec.l_mean);
                pq_host.extend_from_slice(&dec.l_std);
                pq_host.extend_from_slice(&dec.pq_w);
                pq_host.extend_from_slice(&dec.pq_b);

                ctx.ws
                    .upload_slice(off_z_latent, &latent[..expected_elems], stream)?;
                ctx.ws.upload_slice(off_pq_params, &pq_host, stream)?;
                ctx.ws
                    .upload_slice(off_tile_coords, &tile_coords_i32, stream)?;
                if !dec.reg_tokens_f16.is_empty() {
                    ctx.ws
                        .copy_from_host_async(off_reg_gpu, &dec.reg_tokens_f16, stream)?;
                }
                if !tasks_raw.is_empty() {
                    ctx.ws
                        .copy_from_host_async(off_tasks_gpu, tasks_raw, stream)?;
                }
                ctx.ws.copy_from_host_async(off_cos, &cos_bytes, stream)?;
                ctx.ws.copy_from_host_async(off_sin, &sin_bytes, stream)?;

                let ws_base = ctx.ws.ptr_offset(0) as *mut u8;
                let ws_at =
                    |off: usize| -> *mut c_void { unsafe { ws_base.add(off) as *mut c_void } };
                let scratch = LinearScratch {
                    q_act_i8: ws_at(off_qi8) as *mut i8,
                    row_scales: ws_at(off_rsc) as *mut f32,
                    c_i32: ws_at(off_ci32) as *mut i32,
                    act_buf: ws_at(off_act),
                };

                unsafe {
                    dk_vit_vae_post_quant_f16(
                        ws_at(off_z_latent) as *const f32,
                        ws_at(off_pq_params) as *const f32,
                        ws_at(off_z_pq_f16),
                        t_lat as i32,
                        z_t_padded as i32,
                        hw as i32,
                        stream,
                    );
                    dk_vit_vae_gather_tiles_f16(
                        ws_at(off_z_pq_f16) as *const c_void,
                        ws_at(off_tile_coords) as *const i32,
                        ws_at(off_chunk_in_f16),
                        total_tiles as i32,
                        cspec.ts as i32,
                        cspec.clip_t as i32,
                        tile_h_lat as i32,
                        tile_w_lat as i32,
                        h_lat as i32,
                        w_lat as i32,
                        stream,
                    );
                }

                let vit_dim = arch.dim;
                let vit_qkv_dim = arch.qkv_dim;
                let vit_heads = arch.heads;
                let rot_dim = arch.rot_dim;
                let proj_out_d = arch.proj_out_dim;
                let tile_in_elems = patches_per_tile * Z_CHANNELS;
                let specs_ref = &dec.specs;

                for batch_start in (0..total_tiles).step_by(max_tile_batch) {
                    let b_tiles = (batch_start + max_tile_batch).min(total_tiles) - batch_start;
                    let m_rows = b_tiles * s_tok;
                    let in_byte_off = batch_start * tile_in_elems * 2;
                    let in_byte_len = b_tiles * tile_in_elems * 2;

                    unsafe {
                        dinkster_hal::d2d_copy_async(
                            ws_at(off_in_f16),
                            ws_at(off_chunk_in_f16 + in_byte_off) as *const c_void,
                            in_byte_len,
                            stream,
                        )?;
                        exec_linear(
                            &be_lane,
                            &dec.x_embed_spec,
                            head_gpu.as_ptr(),
                            ws_at(off_in_f16),
                            b_tiles * patches_per_tile,
                            DType::F16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ws_at(off_qkv),
                            &scratch,
                        )?;
                        dk_vit_vae_pack_embed_tokens_f16(
                            ws_at(off_qkv) as *const c_void,
                            ws_at(off_reg_gpu) as *const c_void,
                            ws_at(off_h),
                            b_tiles as i32,
                            patches_per_tile as i32,
                            NUM_REGISTER_TOKENS as i32,
                            s_tok as i32,
                            vit_dim as i32,
                            stream,
                        );
                    }

                    let graph_sig = (cur_ws_ptr as u64)
                        .wrapping_mul(0x9e3779b97f4a7c15)
                        ^ (b_tiles as u64).wrapping_mul(0xbf58476d1ce4e5b9)
                        ^ (s_tok as u64).wrapping_mul(0x94d049bb133111eb);

                    dec.streamer.run_all_in_context_pass(
                        &guard,
                        ctx,
                        Some(graph_sig),
                        |bi, blob_ptr, be| unsafe {
                            let sp = &specs_ref[bi];
                            let s_ptr = be.compute_stream();
                            let base_u8 = blob_ptr as *const u8;
                            let h_ptr = ws_at(off_h);
                            let qkv_ptr = ws_at(off_qkv);
                            let attn_ptr = ws_at(off_attn);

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
                                ws_at(off_cos) as *const f32,
                                ws_at(off_sin) as *const f32,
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
                        },
                    )?;

                    unsafe {
                        let s_ptr = be_lane.compute_stream();
                        let hb_u8 = head_gpu.as_ptr() as *const u8;
                        dk_layer_norm_f16(
                            ws_at(off_h),
                            hb_u8.add(dec.norm_out_w_off) as *const c_void,
                            hb_u8.add(dec.norm_out_b_off) as *const c_void,
                            ws_at(off_qkv),
                            m_rows as i64,
                            vit_dim as i64,
                            EPS,
                            s_ptr,
                        );
                        exec_linear(
                            &be_lane,
                            &dec.proj_out_spec,
                            head_gpu.as_ptr(),
                            ws_at(off_qkv),
                            m_rows,
                            DType::F16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            ws_at(off_attn),
                            &scratch,
                        )?;
                        if !cspec.tasks.is_empty() {
                            let tasks_ptr = ws_at(off_tasks_gpu) as *const VitVaeFrameTask;
                            for bt in 0..b_tiles {
                                let tm = &tile_metas[batch_start + bt];
                                let proj_tile = ws_at(off_attn + bt * s_tok * proj_out_d * 2)
                                    as *const c_void;
                                let strip_prev = ws_at(if (tm.yi & 1) == 0 {
                                    off_strip_1
                                } else {
                                    off_strip_0
                                }) as *const f32;
                                let strip_curr = ws_at(if (tm.yi & 1) == 0 {
                                    off_strip_0
                                } else {
                                    off_strip_1
                                }) as *mut f32;
                                let left_prev = ws_at(if (tm.xi & 1) == 0 {
                                    off_left_1
                                } else {
                                    off_left_0
                                }) as *const f32;
                                let left_curr = ws_at(if (tm.xi & 1) == 0 {
                                    off_left_0
                                } else {
                                    off_left_1
                                }) as *mut f32;
                                dk_vit_vae_unpatch_blend_tile_f16(
                                    proj_tile,
                                    pt_ratio as i32,
                                    proj_out_d as i32,
                                    tm.zhl,
                                    tm.zwl,
                                    tm.yi as i32,
                                    tm.xi as i32,
                                    n_y as i32,
                                    n_x as i32,
                                    tm.x0,
                                    tm.out_y,
                                    tm.out_x,
                                    out_h as i32,
                                    out_w as i32,
                                    tm.prev_ov_h,
                                    tm.next_ov_h,
                                    tm.prev_ov_w,
                                    tm.next_ov_w,
                                    max_th as i32,
                                    max_y_ov as i32,
                                    max_x_ov as i32,
                                    strip_prev,
                                    strip_curr,
                                    left_prev,
                                    left_curr,
                                    std::ptr::null(),
                                    ws_at(off_chunk_out) as *mut f32,
                                    ws_at(off_ov_out) as *mut f32,
                                    tasks_ptr,
                                    cspec.tasks.len() as i32,
                                    s_ptr,
                                );
                            }
                        }
                    }
                }

                let body_bytes = body_frames * frame_stride * 4;
                let ov_dl_bytes = total_ov_frames * frame_stride * 4;
                let need_pin_out = (body_bytes + ov_dl_bytes).max(4096);
                {
                    let pout_ptr = ctx.ensure_pinned_out(need_pin_out)?.as_mut_ptr();
                    if body_bytes > 0 {
                        let dst_body =
                            unsafe { std::slice::from_raw_parts_mut(pout_ptr, body_bytes) };
                        ctx.ws
                            .copy_to_host_async(off_chunk_out, dst_body, stream)?;
                    }
                    if ov_dl_bytes > 0 {
                        let dst_ov = unsafe {
                            std::slice::from_raw_parts_mut(pout_ptr.add(body_bytes), ov_dl_bytes)
                        };
                        ctx.ws.copy_to_host_async(off_ov_out, dst_ov, stream)?;
                    }
                }
                be_lane.sync_compute()?;
                let (head_ov_f32, tail_ov_f32) = {
                    let pout = ctx.ensure_pinned_out(need_pin_out)?;
                    let raw = pout.as_slice();
                    if body_bytes > 0 {
                        let mut dst = destinations[chunk_i].lock().unwrap();
                        par_copy_bytes(bytemuck::cast_slice_mut(*dst), &raw[..body_bytes]);
                    }
                    let head_elems = cspec.head_ov_ext * frame_stride;
                    let tail_elems = cspec.tail_ov_count * frame_stride;
                    let mut head_v = vec![0.0f32; head_elems];
                    let mut tail_v = vec![0.0f32; tail_elems];
                    if head_elems > 0 {
                        par_copy_bytes(
                            bytemuck::cast_slice_mut(&mut head_v),
                            &raw[body_bytes..body_bytes + head_elems * 4],
                        );
                    }
                    if tail_elems > 0 {
                        par_copy_bytes(
                            bytemuck::cast_slice_mut(&mut tail_v),
                            &raw[body_bytes + head_elems * 4
                                ..body_bytes + (head_elems + tail_elems) * 4],
                        );
                    }
                    (head_v, tail_v)
                };
                let num_resident = dec.streamer.num_resident();
                guard.finish_pass(ctx)?;
                ctx.leave_workspace_idle();

                Ok(StandaloneChunkOut {
                    head_ov_f32,
                    tail_ov_f32,
                    num_resident,
                })
            },
        )?;

        drop(destinations);
        let mut prev_tail: Vec<f32> = Vec::new();
        let mut min_resident = usize::MAX;
        for (chunk_i, cout) in chunk_outs.into_iter().enumerate() {
            min_resident = min_resident.min(cout.num_resident);
            let cspec = &specs_per_chunk[chunk_i];
            let ext = cspec.head_ov_ext;
            for k in 0..ext {
                let wb = f16::from_f32((k as f32) / (ext as f32)).to_f32();
                let wa = f16::from_f32(1.0 - wb).to_f32();
                let prev_slice = &prev_tail
                    [(cspec.prev_f0 + k) * frame_stride..(cspec.prev_f0 + k + 1) * frame_stride];
                let curr_slice = &cout.head_ov_f32[k * frame_stride..(k + 1) * frame_stride];
                let dst_slice = &mut final_video[(cspec.out_frame_start + k) * frame_stride
                    ..(cspec.out_frame_start + k + 1) * frame_stride];
                for px in (0..frame_stride).step_by(3) {
                    let fr = f16::from_f32(prev_slice[px] * wa + curr_slice[px] * wb).to_f32();
                    let fg =
                        f16::from_f32(prev_slice[px + 1] * wa + curr_slice[px + 1] * wb).to_f32();
                    let fb =
                        f16::from_f32(prev_slice[px + 2] * wa + curr_slice[px + 2] * wb).to_f32();
                    dst_slice[px] = (fr * 0.229 + 0.485).clamp(0.0, 1.0);
                    dst_slice[px + 1] = (fg * 0.224 + 0.456).clamp(0.0, 1.0);
                    dst_slice[px + 2] = (fb * 0.225 + 0.406).clamp(0.0, 1.0);
                }
            }
            if cspec.tail_ov_count > 0 {
                prev_tail = cout.tail_ov_f32;
            }
        }

        Ok(min_resident)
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
