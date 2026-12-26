//! Native Causal 3D Video VAE Engine (`WanVaeEngine`: `Wan 2.1 VAE` `z=16` & `Wan 2.2 VAE` `z=48`)
//.
//! Full-parity native Rust/CUDA causal 3D encoder & decoder for both `Wan 2.1` (`comfy/ldm/wan/vae.py`,
//! `z_dim = 16, patch_size = 1`) and `Wan 2.2` (`comfy/ldm/wan/vae2_2.py`, `z_dim = 48, patch_size = 2`).
//! Executes entirely in `[T, H, W, C]` (`T`-outermost `NTHWC` `BF16`) on GPU:
//! - Zero 5D `rearrange('b c t h w -> (b t) c h w')` transposes across 2D `Resample` and `AttentionBlock`s
//! - Zero `torch.cat([zeros, cache_x, x], dim=2)` HBM allocations via `dk_wan_causal_im2col_3d_slice_bf16`
//!   (48 MiB L2-resident tiled `im2col` + `cuBLASLt` Tensor-Core GEMM)
//! - Exact `CACHE_T = 2` temporal chunk streaming (`O(1)` memory for arbitrarily long 81+ frame videos)
//! - `ParkableStage` integration for `VramOrchestrator`.

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, pack_conv2d_nhwc_bf16, Conv2dNhwcSpec, IM2COL_TILE_CAP_BYTES,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace, WorkspaceLayout};
use dinkster_kernels::{
    dk_bias_add_residual_bf16, dk_implicit_gemm_conv2d_takes_nhwc_bf16,
    dk_implicit_gemm_conv2d_up2x_nhwc_bf16, dk_softmax_rows_bf16, dk_transpose_to_bf16,
    dk_upsample2x_nearest_nhwc_bf16, dk_wan_avg_down_3d_bf16, dk_wan_causal_im2col_3d_slice_bf16,
    dk_wan_dup_up_3d_bf16, dk_wan_ncthw_to_nthwc_patchify_bf16, dk_wan_nthwc_unpatchify_to_ncthw,
    dk_wan_rms_norm_nthwc_bf16, dk_wan_time_upsample2x_interleave_bf16,
};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::{par_copy_bytes, BlobSink, BlockStreamer, WindowBlobSink};
use dinkster_safetensors::SafetensorsFile;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub(crate) struct CausalConv3dSpec {
    pub(crate) c_in: usize,
    pub(crate) c_out: usize,
    pub(crate) kt: usize,
    pub(crate) kh: usize,
    pub(crate) kw: usize,
    w_bf16_off: usize, // [c_out, kt * kh * kw * c_in] BF16 (`c_in` innermost!)
    bias_f32_off: Option<usize>,
}

pub(crate) fn pack_causal_conv3d_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<CausalConv3dSpec> {
    let w_key = format!("{prefix}.weight");
    let meta = st.meta(&w_key)?;
    if meta.shape.len() != 5 {
        bail!(
            "Expected 5D CausalConv3d weight at {w_key}, got {:?}",
            meta.shape
        );
    }
    let c_out = meta.shape[0];
    let c_in = meta.shape[1];
    let kt = meta.shape[2];
    let kh = meta.shape[3];
    let kw = meta.shape[4];
    let k_vol = kt * kh * kw;
    let k_col = k_vol * c_in;

    let (w_bf16_off, dst_bytes) = builder.alloc_aligned_slice(c_out * k_col * 2);
    if !dst_bytes.is_empty() {
        let raw_bf16 = st.read_bf16_bytes(&w_key)?;
        if k_vol == 1 {
            par_copy_bytes(dst_bytes, &raw_bf16);
        } else {
            // Permute `[c_out, c_in, kt, kh, kw]` -> `[c_out, kt, kh, kw, c_in]`
            let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_bytes);
            dst_u16
                .par_chunks_mut(k_col)
                .enumerate()
                .for_each(|(co, dst_row)| {
                    let src_co = &raw_bf16[co * k_col * 2..(co + 1) * k_col * 2];
                    for ci in 0..c_in {
                        let src_ci = &src_co[ci * k_vol * 2..(ci + 1) * k_vol * 2];
                        for kv in 0..k_vol {
                            let b0 = src_ci[kv * 2];
                            let b1 = src_ci[kv * 2 + 1];
                            dst_row[kv * c_in + ci] = u16::from_le_bytes([b0, b1]);
                        }
                    }
                });
        }
    }

    let b_key = format!("{prefix}.bias");
    let bias_f32_off = if st.contains(&b_key) {
        Some(builder.push_pod(&st.read_f32_vec(&b_key)?))
    } else {
        None
    };

    Ok(CausalConv3dSpec {
        c_in,
        c_out,
        kt,
        kh,
        kw,
        w_bf16_off,
        bias_f32_off,
    })
}

fn pack_rms_gamma_f32(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<(usize, usize)> {
    let g_key = format!("{prefix}.gamma");
    let g_vec = st.read_f32_vec(&g_key)?;
    let channels = g_vec.len();
    let off = builder.push_pod(&g_vec);
    Ok((off, channels))
}

#[derive(Debug, Clone)]
struct WanVaeResBlockSpec {
    in_dim: usize,
    out_dim: usize,
    norm1_gamma_f32_off: usize,
    conv1: CausalConv3dSpec,
    norm2_gamma_f32_off: usize,
    conv2: CausalConv3dSpec,
    shortcut: Option<CausalConv3dSpec>,
}

fn pack_wan_vae_resblock(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<WanVaeResBlockSpec> {
    let (norm1_gamma_f32_off, in_dim) =
        pack_rms_gamma_f32(st, &format!("{prefix}.residual.0"), builder)?;
    let conv1 = pack_causal_conv3d_bf16(st, &format!("{prefix}.residual.2"), builder)?;
    let (norm2_gamma_f32_off, out_dim) =
        pack_rms_gamma_f32(st, &format!("{prefix}.residual.3"), builder)?;
    let conv2 = pack_causal_conv3d_bf16(st, &format!("{prefix}.residual.6"), builder)?;
    let sc_key = format!("{prefix}.shortcut.weight");
    let shortcut = if st.contains(&sc_key) {
        Some(pack_causal_conv3d_bf16(
            st,
            &format!("{prefix}.shortcut"),
            builder,
        )?)
    } else {
        None
    };
    Ok(WanVaeResBlockSpec {
        in_dim,
        out_dim,
        norm1_gamma_f32_off,
        conv1,
        norm2_gamma_f32_off,
        conv2,
        shortcut,
    })
}

#[derive(Debug, Clone)]
struct WanVaeAttnSpec {
    dim: usize,
    norm_gamma_f32_off: usize,
    q: Conv2dNhwcSpec,
    k: Conv2dNhwcSpec,
    v: Conv2dNhwcSpec,
    proj: Conv2dNhwcSpec,
}

fn pack_wan_vae_attn(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<WanVaeAttnSpec> {
    let (norm_gamma_f32_off, dim) = pack_rms_gamma_f32(st, &format!("{prefix}.norm"), builder)?;
    let qkv_w_key = format!("{prefix}.to_qkv.weight");
    let qkv_meta = st.meta(&qkv_w_key)?;
    if qkv_meta.shape != [3 * dim, dim, 1, 1] {
        bail!(
            "Unexpected WanVAE AttentionBlock to_qkv shape {:?} (expected [{}, {dim}, 1, 1])",
            qkv_meta.shape,
            3 * dim
        );
    }
    let raw_w = st.read_bf16_bytes(&qkv_w_key)?;
    let part_w_bytes = dim * dim * 2;
    let q_w_off = builder.push_aligned(&raw_w[0..part_w_bytes]);
    let k_w_off = builder.push_aligned(&raw_w[part_w_bytes..2 * part_w_bytes]);
    let v_w_off = builder.push_aligned(&raw_w[2 * part_w_bytes..3 * part_w_bytes]);

    let qkv_b_key = format!("{prefix}.to_qkv.bias");
    let (q_b_off, k_b_off, v_b_off) = if st.contains(&qkv_b_key) {
        let bv = st.read_f32_vec(&qkv_b_key)?;
        (
            Some(builder.push_pod(&bv[0..dim])),
            Some(builder.push_pod(&bv[dim..2 * dim])),
            Some(builder.push_pod(&bv[2 * dim..3 * dim])),
        )
    } else {
        (None, None, None)
    };

    let q = Conv2dNhwcSpec {
        c_in: dim,
        c_out: dim,
        kh: 1,
        kw: 1,
        w_bf16_off: q_w_off,
        bias_f32_off: q_b_off,
    };
    let k = Conv2dNhwcSpec {
        c_in: dim,
        c_out: dim,
        kh: 1,
        kw: 1,
        w_bf16_off: k_w_off,
        bias_f32_off: k_b_off,
    };
    let v = Conv2dNhwcSpec {
        c_in: dim,
        c_out: dim,
        kh: 1,
        kw: 1,
        w_bf16_off: v_w_off,
        bias_f32_off: v_b_off,
    };
    let proj = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.proj"), builder)?;

    Ok(WanVaeAttnSpec {
        dim,
        norm_gamma_f32_off,
        q,
        k,
        v,
        proj,
    })
}

#[derive(Debug, Clone)]
struct WanVaeResampleSpec {
    conv2d: Conv2dNhwcSpec,
    time_conv: Option<CausalConv3dSpec>,
}

fn pack_wan_vae_resample(
    st: &SafetensorsFile,
    prefix: &str,
    _is_up: bool,
    builder: &mut impl BlobSink,
) -> Result<WanVaeResampleSpec> {
    let conv2d = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.resample.1"), builder)?;
    let tc_key = format!("{prefix}.time_conv.weight");
    let time_conv = if st.contains(&tc_key) {
        Some(pack_causal_conv3d_bf16(
            st,
            &format!("{prefix}.time_conv"),
            builder,
        )?)
    } else {
        None
    };
    Ok(WanVaeResampleSpec { conv2d, time_conv })
}

#[derive(Debug, Clone)]
enum Wan21OpSpec {
    Res(WanVaeResBlockSpec),
    Attn(WanVaeAttnSpec),
    Resample(WanVaeResampleSpec),
}

#[derive(Debug, Clone)]
struct Wan22UpBlockSpec {
    in_dim: usize,
    out_dim: usize,
    res_blocks: Vec<WanVaeResBlockSpec>,
    resample: Option<WanVaeResampleSpec>,
    dup_up: Option<(usize, usize)>, // (factor_t, factor_s)
}

#[derive(Debug, Clone)]
struct Wan22DownBlockSpec {
    in_dim: usize,
    out_dim: usize,
    res_blocks: Vec<WanVaeResBlockSpec>,
    resample: Option<WanVaeResampleSpec>,
    avg_down: (usize, usize), // (factor_t, factor_s)
}

#[derive(Debug, Clone)]
enum WanDecoderStages {
    Wan21(Vec<Wan21OpSpec>),
    Wan22(Vec<Wan22UpBlockSpec>),
}

#[derive(Debug, Clone)]
enum WanEncoderStages {
    Wan21(Vec<Wan21OpSpec>),
    Wan22(Vec<Wan22DownBlockSpec>),
}

#[derive(Debug, Clone)]
struct WanDecoderSpec {
    conv1: CausalConv3dSpec,
    mid_res0: WanVaeResBlockSpec,
    mid_attn: WanVaeAttnSpec,
    mid_res2: WanVaeResBlockSpec,
    stages: WanDecoderStages,
    head_gamma_f32_off: usize,
    head_conv: CausalConv3dSpec,
    max_channels: usize,
    num_cache_slots: usize,
}

#[derive(Debug, Clone)]
struct WanEncoderSpec {
    conv1: CausalConv3dSpec,
    stages: WanEncoderStages,
    mid_res0: WanVaeResBlockSpec,
    mid_attn: WanVaeAttnSpec,
    mid_res2: WanVaeResBlockSpec,
    head_gamma_f32_off: usize,
    head_conv: CausalConv3dSpec,
    max_channels: usize,
    num_cache_slots: usize,
}

/// One buffer of a causal cache, by its device address in the cache's workspace.
#[derive(Clone, Copy)]
struct CacheBuf(usize);

impl CacheBuf {
    fn as_ptr(&self) -> *const c_void {
        self.0 as *const c_void
    }

    fn ptr_offset(&self, byte_offset: usize) -> *mut c_void {
        (self.0 + byte_offset) as *mut c_void
    }
}

/// Whether a spatial upsample's convolution of `n` frames to `h_out` by `w_out` reads the
/// frames it upsamples where they are, so that no buffer holds the upsampling: the kernel
/// backend takes the convolution of that shape, which it writes with the values it writes
/// for a stored upsampling, and the filters lie where it reads them. A shape that folds
/// for some frames folds for more of them.
fn folds_upsample(n: usize, h_out: usize, w_out: usize, conv: &Conv2dNhwcSpec) -> bool {
    conv.w_bf16_off % 16 == 0
        && h_out % 2 == 0
        && w_out % 2 == 0
        && unsafe {
            dk_implicit_gemm_conv2d_takes_nhwc_bf16(
                n as i32,
                h_out as i32,
                w_out as i32,
                conv.c_in as i32,
                conv.c_out as i32,
                conv.kh as i32,
                conv.kw as i32,
            )
        }
}

impl WanDecoderSpec {
    /// Whether the decoder is Wan 2.2's, the side of the pixel patch its head unfolds,
    /// and the factor its stages upscale height and width by before that.
    fn geometry(&self) -> (bool, usize, usize) {
        let is_wan22 = matches!(self.stages, WanDecoderStages::Wan22(_));
        let patch_size = if is_wan22 && self.head_conv.c_out >= 12 { 2 } else { 1 };
        let spatial_upsamples = match &self.stages {
            WanDecoderStages::Wan22(stages) => {
                stages.iter().filter(|s| s.resample.is_some()).count()
            }
            WanDecoderStages::Wan21(ops) => ops
                .iter()
                .filter(|op| matches!(op, Wan21OpSpec::Resample(_)))
                .count(),
        };
        (is_wan22, patch_size, 1 << spatial_upsamples)
    }

    /// Elements of the buffers a Wan 2.2 video decode of a `h_lat` by `w_lat` latent runs in
    /// when the frames each temporal upsample makes go through the layers after it one at
    /// a time. Every layer then takes one frame beside what its causal convolutions keep,
    /// so the values are those of a chunk run whole, from smaller buffers. The frames an
    /// upsample made stay in the buffers of their depth while each goes through the next.
    fn wan22_by_frame_sizes(
        &self,
        stages: &[Wan22UpBlockSpec],
        h_lat: usize,
        w_lat: usize,
    ) -> DecodeSizes {
        let (mut h, mut w) = (h_lat, w_lat);
        // The middle block runs in the first depth's buffers.
        let mut depth = DecodeDepth { value: h * w * self.max_channels, kept: 0 };
        let mut temporary = depth.value;
        let mut depths = Vec::new();
        // Whether the stage reads a frame the depth before holds, which stays as it is.
        let mut reads_held = false;
        for stage in stages {
            if stage.dup_up.is_some() && !reads_held {
                depth.kept = depth.kept.max(h * w * stage.in_dim);
            }
            reads_held = false;
            for block in &stage.res_blocks {
                let value = h * w * block.in_dim.max(block.out_dim);
                depth.value = depth.value.max(value);
                temporary = temporary.max(value);
            }
            if let Some(resample) = &stage.resample {
                let frames = if resample.time_conv.is_some() { 2 } else { 1 };
                (h, w) = (2 * h, 2 * w);
                // A chunk's first frame goes through alone, and what folds for one frame
                // folds for more.
                if !folds_upsample(1, h, w, &resample.conv2d) {
                    temporary = temporary.max(frames * h * w * resample.conv2d.c_in);
                }
                depth.value = depth.value.max(frames * h * w * resample.conv2d.c_out);
                if frames == 2 {
                    depths.push(std::mem::take(&mut depth));
                    reads_held = true;
                }
            }
        }
        temporary = temporary.max(h * w * self.head_conv.c_in);
        depths.push(depth);
        DecodeSizes { depths, temporary, mid: 0 }
    }

    /// Bytes of one frame of the input each causal convolution of a Wan 2.2 decode keeps
    /// from chunk to chunk, in the order a chunk reaches them, and zero for one that keeps
    /// none.
    fn wan22_cache_frames(
        &self,
        stages: &[Wan22UpBlockSpec],
        h_lat: usize,
        w_lat: usize,
    ) -> KeptFrames {
        let kept = |conv: &CausalConv3dSpec, h: usize, w: usize| {
            if conv.kt / 2 > 0 { h * w * conv.c_in * 2 } else { 0 }
        };
        let (mut h, mut w) = (h_lat, w_lat);
        let mut frames = vec![kept(&self.conv1, h, w)];
        let mut sizes = Vec::new();
        for block in [&self.mid_res0, &self.mid_res2] {
            frames.extend([kept(&block.conv1, h, w), kept(&block.conv2, h, w)]);
        }
        for stage in stages {
            for block in &stage.res_blocks {
                frames.extend([kept(&block.conv1, h, w), kept(&block.conv2, h, w)]);
            }
            if let Some(resample) = &stage.resample {
                if resample.time_conv.is_some() {
                    frames.push(h * w * resample.conv2d.c_in * 2);
                }
                sizes.push(frames.len());
                (h, w) = (2 * h, 2 * w);
            }
        }
        frames.push(kept(&self.head_conv, h, w));
        sizes.push(frames.len());
        KeptFrames { frames, sizes }
    }

    /// Elements of the buffers a Wan 2.1 decode of a `h_lat` by `w_lat` latent runs in:
    /// the largest value each depth writes between two layers, the largest a layer holds
    /// while it runs, and the middle block's own buffer. A chunk of a video has one or two
    /// latent frames, and the frames a temporal upsample makes of them go on `together`
    /// at a time at the next depth: two, so a buffer holds four frames at most and the
    /// last depth two at full size, or one for a decode that runs frame by frame, whose
    /// last depth holds one. The layers after the middle block run on `rows` of the
    /// latent's rows at a time: all of them, or a band of an image.
    fn wan21_sizes(
        &self,
        ops: &[Wan21OpSpec],
        video: bool,
        together: usize,
        h_lat: usize,
        w_lat: usize,
        rows: usize,
    ) -> DecodeSizes {
        let mut sizes = DecodeSizes::default();
        // Two at a time, a chunk of one frame splits at a later upsample than a chunk of
        // two, so each depth is sized for the larger of what the two leave there.
        let chunks: &[usize] = if video { &[1, 2] } else { &[1] };
        for &chunk in chunks {
            let (mut t, mut h, mut w) = (chunk, h_lat, w_lat);
            let middle = [&self.mid_res0, &self.mid_res2];
            let middle_channels = middle.iter().map(|block| block.in_dim.max(block.out_dim));
            let middle_channels = middle_channels.max().unwrap().max(self.mid_attn.dim);
            sizes.mid = sizes.mid.max(t * h * w * self.conv1.c_out.max(self.mid_res2.out_dim));
            sizes.temporary = sizes.temporary.max(t * h * w * middle_channels);
            let mut depth = 0;
            let mut value = t * h * w * self.mid_res0.out_dim;
            h = rows;
            let close = |sizes: &mut DecodeSizes, depth: usize, value: usize| {
                if sizes.depths.len() <= depth {
                    sizes.depths.resize_with(depth + 1, DecodeDepth::default);
                }
                sizes.depths[depth].value = sizes.depths[depth].value.max(value);
            };
            for op in ops {
                match op {
                    Wan21OpSpec::Res(block) => {
                        value = value.max(t * h * w * block.out_dim);
                        let channels = block.in_dim.max(block.out_dim);
                        sizes.temporary = sizes.temporary.max(t * h * w * channels);
                    }
                    Wan21OpSpec::Attn(attn) => {
                        value = value.max(t * h * w * attn.dim);
                        sizes.temporary = sizes.temporary.max(t * h * w * attn.dim);
                    }
                    Wan21OpSpec::Resample(resample) => {
                        let c_in = resample.conv2d.c_in;
                        if let (Some(time_conv), true) = (&resample.time_conv, video) {
                            sizes.temporary = sizes.temporary.max(t * h * w * time_conv.c_out);
                            t *= 2;
                            sizes.temporary = sizes.temporary.max(t * h * w * c_in);
                        }
                        (h, w) = (2 * h, 2 * w);
                        // The first chunk has fewer frames here than the others, and what
                        // folds for one frame folds for more.
                        if !folds_upsample(1, h, w, &resample.conv2d) {
                            sizes.temporary = sizes.temporary.max(t * h * w * c_in);
                        }
                        value = value.max(t * h * w * resample.conv2d.c_out);
                        if resample.time_conv.is_some() && t > together {
                            close(&mut sizes, depth, value);
                            (depth, value, t) = (depth + 1, 0, together);
                        }
                    }
                }
            }
            sizes.temporary = sizes.temporary.max(t * h * w * self.head_conv.c_in);
            close(&mut sizes, depth, value);
        }
        sizes
    }

    /// Bytes of one frame of the input each causal convolution of a Wan 2.1 decode keeps
    /// from chunk to chunk, in the order a chunk reaches them.
    fn wan21_cache_frames(&self, ops: &[Wan21OpSpec], h_lat: usize, w_lat: usize) -> KeptFrames {
        let kept = |conv: &CausalConv3dSpec, h: usize, w: usize| {
            if conv.kt / 2 > 0 { h * w * conv.c_in * 2 } else { 0 }
        };
        let (mut h, mut w) = (h_lat, w_lat);
        let mut frames = vec![kept(&self.conv1, h, w)];
        let mut sizes = Vec::new();
        for block in [&self.mid_res0, &self.mid_res2] {
            frames.extend([kept(&block.conv1, h, w), kept(&block.conv2, h, w)]);
        }
        for op in ops {
            match op {
                Wan21OpSpec::Res(block) => {
                    frames.extend([kept(&block.conv1, h, w), kept(&block.conv2, h, w)]);
                }
                Wan21OpSpec::Attn(_) => {}
                Wan21OpSpec::Resample(resample) => {
                    if resample.time_conv.is_some() {
                        frames.push(h * w * resample.conv2d.c_in * 2);
                    }
                    sizes.push(frames.len());
                    (h, w) = (2 * h, 2 * w);
                }
            }
        }
        frames.push(kept(&self.head_conv, h, w));
        sizes.push(frames.len());
        KeptFrames { frames, sizes }
    }

    /// Whether a video decode that runs frame by frame computes every frame the way the
    /// decode of whole chunks does, so that its values are the same to the bit. The
    /// kernel backend picks a convolution's algorithm by its size, and frame by frame
    /// the layers after a temporal upsample take fewer frames at a time: `frames` gives
    /// each upsample's convolution with its size and the frames it takes each way, and
    /// it must be computed alike for both. A latent of `FRAME_POSITIONS` positions is
    /// well above the size from which the backend computes every causal convolution
    /// after a temporal upsample directly for a single frame.
    fn by_frame_computes_alike<'a>(
        h_lat: usize,
        w_lat: usize,
        frames: impl IntoIterator<Item = (&'a Conv2dNhwcSpec, usize, usize, [usize; 2])>,
    ) -> bool {
        const FRAME_POSITIONS: usize = 1024;
        h_lat * w_lat >= FRAME_POSITIONS
            && frames.into_iter().all(|(conv, h, w, [whole, single])| {
                folds_upsample(whole, h, w, conv) == folds_upsample(single, h, w, conv)
            })
    }

    /// Each spatial upsample's convolution of a Wan 2.2 video decode, the size it writes
    /// and the frames it takes when a chunk runs whole and when it runs frame by frame.
    fn wan22_upsample_frames<'a>(
        stages: &'a [Wan22UpBlockSpec],
        h_lat: usize,
        w_lat: usize,
    ) -> Vec<(&'a Conv2dNhwcSpec, usize, usize, [usize; 2])> {
        let (mut whole, mut single, mut h, mut w) = (1, 1, h_lat, w_lat);
        let resamples = stages.iter().filter_map(|stage| stage.resample.as_ref());
        resamples
            .map(|resample| {
                let temporal = resample.time_conv.is_some();
                if temporal {
                    (whole, single) = (2 * whole, 2 * single);
                }
                (h, w) = (2 * h, 2 * w);
                let frames = [whole, single];
                if temporal {
                    single = 1;
                }
                (&resample.conv2d, h, w, frames)
            })
            .collect()
    }

    /// The same for a Wan 2.1 video decode, whose chunks have two latent frames and go
    /// on two frames at a time when they run whole.
    fn wan21_upsample_frames<'a>(
        ops: &'a [Wan21OpSpec],
        h_lat: usize,
        w_lat: usize,
    ) -> Vec<(&'a Conv2dNhwcSpec, usize, usize, [usize; 2])> {
        let (mut whole, mut single, mut h, mut w) = (2, 2, h_lat, w_lat);
        let resamples = ops.iter().filter_map(|op| match op {
            Wan21OpSpec::Resample(resample) => Some(resample),
            _ => None,
        });
        resamples
            .map(|resample| {
                let temporal = resample.time_conv.is_some();
                if temporal {
                    (whole, single) = (2 * whole, 2 * single);
                }
                (h, w) = (2 * h, 2 * w);
                let frames = [whole, single];
                if temporal {
                    (whole, single) = (2, 1);
                }
                (&resample.conv2d, h, w, frames)
            })
            .collect()
    }

    /// How many latent rows beyond a band of rows the layers after the middle block of a
    /// Wan 2.1 decode read to write the band's pixels: going back from the pixels, each
    /// convolution reads half its height further at its own size, and each 2x upsample
    /// halves what the layers after it read. None when a layer reads the whole image.
    fn wan21_band_halo(&self, ops: &[Wan21OpSpec]) -> Option<usize> {
        let mut halo = self.head_conv.kh / 2;
        for op in ops.iter().rev() {
            match op {
                Wan21OpSpec::Res(block) => halo += block.conv1.kh / 2 + block.conv2.kh / 2,
                Wan21OpSpec::Attn(_) => return None,
                Wan21OpSpec::Resample(resample) => {
                    halo = (halo + resample.conv2d.kh / 2).div_ceil(2);
                }
            }
        }
        Some(halo)
    }

    /// Whether every convolution after the middle block of a Wan 2.1 image decode computes
    /// a band of `rows` latent rows the way it computes all `h_lat`, so that the band's
    /// pixels are the whole decode's to the bit. The kernel backend picks a convolution's
    /// algorithm by its size. A band of `BAND_POSITIONS` latent positions is several times
    /// the size from which it computes every causal convolution here directly, and each
    /// upsample's convolution is asked about.
    fn wan21_band_computes_alike(
        &self,
        ops: &[Wan21OpSpec],
        h_lat: usize,
        w_lat: usize,
        rows: usize,
    ) -> bool {
        const BAND_POSITIONS: usize = 4096;
        if rows * w_lat < BAND_POSITIONS {
            return false;
        }
        let (mut whole, mut band, mut w) = (h_lat, rows, w_lat);
        ops.iter().all(|op| match op {
            Wan21OpSpec::Resample(resample) => {
                (whole, band, w) = (2 * whole, 2 * band, 2 * w);
                let conv = &resample.conv2d;
                folds_upsample(1, whole, w, conv) == folds_upsample(1, band, w, conv)
            }
            _ => true,
        })
    }
}

/// The bands `count` equal runs of `rows` rows are computed in: for each, the rows read,
/// which reach `halo` beyond it on both sides as far as there are rows, and the rows kept,
/// as `[read from, kept from, kept to, read to]`.
fn row_bands(rows: usize, count: usize, halo: usize) -> Vec<[usize; 4]> {
    let each = rows.div_ceil(count);
    (0..rows)
        .step_by(each)
        .map(|from| {
            let to = (from + each).min(rows);
            [from.saturating_sub(halo), from, to, (to + halo).min(rows)]
        })
        .collect()
}

/// The frames the causal convolutions of a video decode keep from chunk to chunk.
#[derive(Default)]
struct KeptFrames {
    /// Bytes of one kept frame of each convolution, in the order a chunk reaches them,
    /// and zero for one that keeps none.
    frames: Vec<usize>,
    /// How many of them a chunk has reached when it leaves each frame size for the next
    /// larger one, and at its end: the convolutions of the smaller sizes run least often,
    /// so they are the first whose frames go to host memory.
    sizes: Vec<usize>,
}

impl KeptFrames {
    /// With the frames of the first `in_host` convolutions in host memory: the device
    /// bytes of the others, the device bytes the largest of those in host memory takes
    /// while its convolution runs, and the host bytes.
    fn bytes(&self, in_host: usize) -> [usize; 3] {
        let slots = |frames: &[usize]| {
            let kept = frames.iter().filter(|frame| **frame > 0);
            kept.map(|frame| GpuCausalCacheSlot::buffer_bytes(*frame)).collect::<Vec<_>>()
        };
        let host = slots(&self.frames[..in_host]);
        let device = slots(&self.frames[in_host..]).iter().sum();
        [device, host.iter().copied().max().unwrap_or(0), host.iter().sum()]
    }
}

/// What a decode sizes its buffers by, in elements: a Wan 2.1 decode, and a Wan 2.2 video
/// decode that runs frame by frame.
#[derive(Default)]
struct DecodeSizes {
    /// The depths a chunk passes through: the layers up to the first temporal upsample
    /// that splits it, those from it to the next, and so on to the head.
    depths: Vec<DecodeDepth>,
    /// The largest value a layer holds while it runs: each temporary buffer holds one.
    temporary: usize,
    /// The buffer the middle block of a Wan 2.1 decode keeps beside the first depth's.
    mid: usize,
}

#[derive(Default)]
struct DecodeDepth {
    /// The largest value between two layers of the depth: each of its two buffers holds
    /// one.
    value: usize,
    /// The largest stage input the depth keeps a copy of, for a stage that adds its input
    /// back to its output.
    kept: usize,
}

/// One way to run a decode, by the bytes of its buffers.
#[derive(Clone)]
struct DecodeWay {
    /// A buffer a chunk passes through between its layers.
    level: usize,
    /// Each of the two buffers a layer uses while it runs.
    temporary: usize,
    /// The buffer for the input of a stage that adds it back to its output.
    kept: usize,
    /// The middle block's own buffer in a Wan 2.1 decode.
    mid: usize,
    /// A buffer and the kept stage input of each depth after the first. Empty for a Wan
    /// 2.2 decode that runs its chunks whole.
    deeper: Vec<(usize, usize)>,
    by_frame: bool,
    /// How many of the causal convolutions, counted from the first a chunk reaches, keep
    /// their frames in host memory.
    kept_in_host: usize,
    /// How many bands of rows the layers after the middle block of an image decode run in:
    /// one for all rows at once.
    bands: usize,
    /// The buffer a band's pixels are written to before the rows kept of them go to the
    /// image. None for one band.
    band_pixels: usize,
}

impl DecodeWay {
    /// From a decode's sizes in elements.
    fn of(sizes: &DecodeSizes, by_frame: bool, bytes: impl Fn(usize) -> usize) -> Self {
        Self {
            level: bytes(sizes.depths[0].value),
            temporary: bytes(sizes.temporary),
            kept: bytes(sizes.depths[0].kept),
            mid: bytes(sizes.mid),
            deeper: sizes.depths[1..]
                .iter()
                .map(|depth| (bytes(depth.value), bytes(depth.kept)))
                .collect(),
            by_frame,
            kept_in_host: 0,
            bands: 1,
            band_pixels: 0,
        }
    }

    /// Bytes of the buffers beside the ones every way has.
    fn bytes(&self) -> usize {
        let deeper: usize = self.deeper.iter().map(|(value, kept)| 2 * value + kept).sum();
        2 * self.level + self.mid + 2 * self.temporary + self.kept + deeper + self.band_pixels
    }
}

/// What the stages of one chunk of a Wan 2.2 decode run with.
struct Wan22Run<'a> {
    backend: &'a CudaBackend,
    stages: &'a [Wan22UpBlockSpec],
    head_conv: &'a CausalConv3dSpec,
    head_gamma: *const f32,
    w_base: *const u8,
    /// Each depth's two buffers and the one it keeps a stage's input in.
    depths: &'a [[*mut c_void; 3]],
    tmp_a: *mut c_void,
    tmp_b: *mut c_void,
    im2col: *mut c_void,
    /// Whether the frames a temporal upsample makes go on one at a time.
    by_frame: bool,
    first_chunk: bool,
    /// Where the chunk's frames go, and the bytes of one.
    video: *mut u8,
    video_frame_bytes: usize,
}

/// The latents of a decode: `[b, z_dim, t_lat, h_lat, w_lat]` at a device address in the
/// given element type, or as `f32` on the host.
enum Latents<'a> {
    Device(*const c_void, DType),
    Host(&'a [f32]),
}

/// Where a decode leaves its `[b, channels, t_vid, h_vid, w_vid]` pixels: at a device
/// address in the given element type, or as `f32` on the host.
enum Decoded<'a> {
    Device(*mut c_void, DType),
    Host(&'a mut [f32]),
}

/// The frames one causal convolution keeps of its input from one chunk to the next. Its
/// memory is fitted with the first chunk that reaches it, to the frames of that
/// convolution's input, and holds nothing once the encode or decode is over.
struct GpuCausalCacheSlot {
    memory: ManagedWorkspace,
    /// The address of the kept frames when the pass placed them in its own scratch, whose
    /// one size then covers them, or zero for a slot that holds its own memory.
    placed: usize,
    /// Bytes of one cached frame, or zero before the first chunk.
    frame_bytes: usize,
    t_len: usize,
    is_rep: bool,
    /// Whether the slot holds one more frame beside the two it keeps, which the
    /// `Wan 2.1` encoder `downsample3d` defers.
    with_deferred: bool,
    has_deferred: bool,
    /// For a slot that keeps its frames in host memory, where they are there.
    in_host: Option<HostFrames>,
}

/// Where a causal cache keeps its two frames in host memory.
#[derive(Clone, Copy)]
struct HostFrames {
    /// The host offset of the first of the two frame positions.
    offset: usize,
    /// The position that holds the older frame when both are kept. One kept frame is at
    /// position 0.
    older: usize,
    /// The device offset the frames are brought to for the slot's convolution to read.
    staging: usize,
}

/// The causal caches of one pass, with the host memory that some keep their frames in and
/// the device workspace those frames are brought to.
struct CausalCaches<'a> {
    slots: &'a mut [GpuCausalCacheSlot],
    host: Option<(&'a mut dinkster_hal::HostWorkspace, &'a ManagedWorkspace)>,
}

impl GpuCausalCacheSlot {
    fn new(backend: &Arc<CudaBackend>, with_deferred: bool) -> Self {
        Self {
            memory: ManagedWorkspace::new(backend),
            placed: 0,
            frame_bytes: 0,
            t_len: 0,
            is_rep: false,
            with_deferred,
            has_deferred: false,
            in_host: None,
        }
    }

    /// Starts the slot empty with its two frames of `frame_bytes` in host memory at
    /// `offset`, to be read at `staging` of the device workspace, which is at `address`.
    fn place_in_host(&mut self, address: usize, staging: usize, offset: usize, frame_bytes: usize) {
        self.place_at(address + staging, frame_bytes);
        self.in_host = Some(HostFrames { offset, older: 0, staging });
    }

    /// Brings the frames a slot keeps in host memory to the device, oldest first, for its
    /// convolution to read. A slot that keeps them on the device has them there.
    fn bring(&self, host: Option<&mut (&mut dinkster_hal::HostWorkspace, &ManagedWorkspace)>) -> Result<()> {
        let (Some(at), Some((memory, device))) = (self.in_host, host) else {
            return Ok(());
        };
        let frame = self.frame_bytes;
        for (to, position) in [at.older, at.older ^ 1].into_iter().take(self.t_len).enumerate() {
            memory.copy_to_device(at.offset + position * frame, frame, device, at.staging + to * frame)?;
        }
        Ok(())
    }

    /// Starts the slot empty with its two frames of `frame_bytes` at `address`, which the
    /// pass keeps valid until it ends.
    fn place_at(&mut self, address: usize, frame_bytes: usize) {
        self.leave_idle();
        self.placed = address;
        self.frame_bytes = frame_bytes;
    }

    /// Bytes of the slot's two kept frames.
    fn buffer_bytes(frame_bytes: usize) -> usize {
        (2 * frame_bytes).max(4096).next_multiple_of(4096)
    }

    /// Makes room for frames of `frame_bytes`, which every chunk of one pass gives the
    /// slot's convolution at the same size.
    fn fit(&mut self, frame_bytes: usize) -> Result<()> {
        if self.frame_bytes == 0 {
            let deferred = if self.with_deferred { frame_bytes.next_multiple_of(4096) } else { 0 };
            self.memory.fit(Self::buffer_bytes(frame_bytes) + deferred)?;
            self.frame_bytes = frame_bytes;
        }
        if self.frame_bytes != frame_bytes {
            bail!("A causal cache was given frames of {frame_bytes} bytes after {}", self.frame_bytes);
        }
        Ok(())
    }

    /// The kept frames, oldest first.
    fn kept(&self) -> CacheBuf {
        match self.placed {
            0 => CacheBuf(self.memory.ptr_offset(0) as usize),
            address => CacheBuf(address),
        }
    }

    fn deferred(&self) -> CacheBuf {
        CacheBuf(self.memory.ptr_offset(Self::buffer_bytes(self.frame_bytes)) as usize)
    }

    /// Keeps the last frames of the `t_x` frames at `x_ptr` for the next chunk, once the
    /// convolution has read what the slot kept of the chunk before: the last two, or with
    /// `single_frames` for one frame the last kept frame and that one, and a frame of
    /// zeros before it after a temporal upsample that only repeated. Wan 2.2 chunks and
    /// decodes that run frame by frame bring single frames to a slot that kept some.
    unsafe fn keep(
        &mut self,
        x_ptr: *const c_void,
        t_x: usize,
        frame_bytes: usize,
        single_frames: bool,
        stream: *mut c_void,
        host: Option<&mut (&mut dinkster_hal::HostWorkspace, &ManagedWorkspace)>,
    ) -> Result<()> {
        self.fit(frame_bytes)?;
        let kept = self.kept();
        let take_x = t_x.min(2);
        let x_tail = (x_ptr as *const u8).add((t_x - take_x) * frame_bytes) as *const c_void;
        if let (Some(at), Some((memory, device))) = (self.in_host.as_mut(), host) {
            // The frames go from where they are on the device to their positions in host
            // memory, where a single new frame takes the place of the older of two.
            let from = x_tail as usize - device.ptr_offset(0) as usize;
            let position = |position: usize| at.offset + position * frame_bytes;
            if single_frames && take_x < 2 && (self.is_rep || self.t_len > 0) {
                if self.is_rep {
                    dinkster_hal::memset_async(kept.ptr_offset(0), 0, frame_bytes, stream)?;
                    memory.copy_from_device(position(0), frame_bytes, device, at.staging)?;
                    memory.copy_from_device(position(1), frame_bytes, device, from)?;
                    at.older = 0;
                } else if self.t_len == 2 {
                    memory.copy_from_device(position(at.older), frame_bytes, device, from)?;
                    at.older ^= 1;
                } else {
                    memory.copy_from_device(position(1), frame_bytes, device, from)?;
                }
                self.t_len = 2;
            } else {
                memory.copy_from_device(position(0), take_x * frame_bytes, device, from)?;
                at.older = 0;
                self.t_len = take_x;
            }
            self.is_rep = false;
            return Ok(());
        }
        if single_frames && take_x < 2 && (self.is_rep || self.t_len > 0) {
            if self.is_rep {
                dinkster_hal::memset_async(kept.ptr_offset(0), 0, frame_bytes, stream)?;
            } else if self.t_len == 2 {
                let last = kept.ptr_offset(frame_bytes) as *const c_void;
                dinkster_hal::d2d_copy_async(kept.ptr_offset(0), last, frame_bytes, stream)?;
            }
            dinkster_hal::d2d_copy_async(kept.ptr_offset(frame_bytes), x_tail, frame_bytes, stream)?;
            self.t_len = 2;
        } else {
            dinkster_hal::d2d_copy_async(kept.ptr_offset(0), x_tail, take_x * frame_bytes, stream)?;
            self.t_len = take_x;
        }
        self.is_rep = false;
        Ok(())
    }

    /// Empties the slot and lets the pool take its memory back.
    fn leave_idle(&mut self) {
        self.placed = 0;
        self.in_host = None;
        self.frame_bytes = 0;
        self.t_len = 0;
        self.is_rep = false;
        self.has_deferred = false;
        self.memory.leave_idle();
    }

    fn cur_ptr(&self) -> *const c_void {
        if self.t_len == 0 {
            std::ptr::null()
        } else {
            self.kept().as_ptr()
        }
    }
}

/// The encoder's weights, which only an encode reads: the checkpoint's `conv1` and its
/// encoder as one block of their own.
struct WanEncoderWeights {
    weights: BlockStreamer,
    weight_bytes: usize,
    conv1: CausalConv3dSpec, // [2 * z_dim, 2 * z_dim, 1, 1, 1]
    spec: WanEncoderSpec,
}

pub struct WanVaeEngine {
    backend: Arc<CudaBackend>,
    ckpt_path: PathBuf,
    /// The decoder's weights, `conv2` and the decoder: all that a decode reads.
    weights: BlockStreamer,
    weight_bytes: usize,

    is_wan22: bool,
    z_dim: usize,
    image_channels: usize,
    patch_size: usize,
    spatial_upscale_factor: usize,

    conv2: CausalConv3dSpec, // [z_dim, z_dim, 1, 1, 1]
    decoder: WanDecoderSpec,
    /// Loaded by the first encode, so a handle that only decodes holds no encoder weight
    /// on the host or the device.
    encoder: Option<WanEncoderWeights>,

    scratch: ManagedWorkspace,
    /// The causal caches of the last encode or decode, which hold memory only while one
    /// is running.
    caches: Vec<GpuCausalCacheSlot>,
}

impl WanVaeEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!("Failed to open WanVAE checkpoint {:?}", ckpt_path.as_ref())
        })?;
        Self::from_archive(backend, &st)
    }

    /// Host bytes of the checkpoint's packed weights with none on a device, the part of
    /// them a device holds instead when it has room, the block they pack in, and the
    /// host bytes that one decode of a latent of `[frames, height, width]` uses and
    /// returns.
    pub fn host_weight_capacity(
        path: &Path,
        [t_lat, h_lat, w_lat]: [usize; 3],
    ) -> Result<(usize, usize, usize, usize)> {
        let st = SafetensorsFile::open(path)?;
        let mut layout = WindowBlobSink::measure();
        let (_, decoder) = Self::pack_decoder(&st, &mut layout)?;
        let (_, patch_size, upscale) = decoder.geometry();
        let channels = decoder.head_conv.c_out / (patch_size * patch_size);
        let t_vid = if t_lat == 1 { 1 } else { 1 + 4 * t_lat.saturating_sub(1) };
        let scale = upscale * patch_size;
        // The caller owns the latent. The decoded pixels are copied from the device
        // into the destination the binding provides, and nowhere else on the host.
        let transient = [channels, t_vid, h_lat, scale, w_lat, scale, size_of::<f32>()]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&bytes| bytes > 0)
            .context("Invalid decoder output shape")?;
        let (total, streamed, largest) =
            crate::host_layout::decoder_capacity(&[layout.next_offset()]);
        Ok((total, streamed, largest, transient))
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mut layout = WindowBlobSink::measure();
        Self::pack_decoder(st, &mut layout)?;
        let ((conv2, decoder), weights, weight_bytes) = BlockStreamer::build_checkpoint_block(
            backend,
            st,
            "wan_vae.decoder",
            layout,
            |st, writer| Self::pack_decoder(st, writer),
        )?;
        let (is_wan22, patch_size, spatial_upscale_factor) = decoder.geometry();
        Ok(Self {
            backend: Arc::clone(backend),
            ckpt_path: st.path().to_path_buf(),
            weights,
            weight_bytes,
            is_wan22,
            z_dim: conv2.c_in,
            image_channels: decoder.head_conv.c_out / (patch_size * patch_size),
            patch_size,
            spatial_upscale_factor,
            conv2,
            decoder,
            encoder: None,
            scratch: ManagedWorkspace::new(backend),
            caches: Vec::new(),
        })
    }

    /// The prefix of the checkpoint's VAE keys and whether they are a Wan 2.2 VAE's.
    fn key_layout(st: &SafetensorsFile) -> Result<(&'static str, bool)> {
        let pfx = if st.contains("decoder.conv1.weight") {
            ""
        } else if st.contains("vae.decoder.conv1.weight") {
            "vae."
        } else {
            bail!("Checkpoint does not match Wan 2.1 / 2.2 3D VAE (missing decoder.conv1.weight)")
        };
        let is_wan22 = st.contains(&format!(
            "{pfx}decoder.upsamples.0.upsamples.0.residual.2.weight"
        ));
        Ok((pfx, is_wan22))
    }

    fn pack_decoder(
        st: &SafetensorsFile,
        builder: &mut impl BlobSink,
    ) -> Result<(CausalConv3dSpec, WanDecoderSpec)> {
        let (pfx, is_wan22) = Self::key_layout(st)?;
        let conv2 = pack_causal_conv3d_bf16(st, &format!("{pfx}conv2"), builder)?;

        // Pack Decoder
        let dec_conv1 = pack_causal_conv3d_bf16(st, &format!("{pfx}decoder.conv1"), builder)?;
        let dec_mid_res0 = pack_wan_vae_resblock(st, &format!("{pfx}decoder.middle.0"), builder)?;
        let dec_mid_attn = pack_wan_vae_attn(st, &format!("{pfx}decoder.middle.1"), builder)?;
        let dec_mid_res2 = pack_wan_vae_resblock(st, &format!("{pfx}decoder.middle.2"), builder)?;
        let mut dec_max_ch = dec_conv1.c_out;
        let mut dec_cache_slots = 1 + 2 + 2 + 1; // conv1 + mid_res0(2) + mid_res2(2) + head_conv(1)

        let dec_stages = if is_wan22 {
            let mut stages = Vec::new();
            let mut bi = 0usize;
            while st.contains(&format!(
                "{pfx}decoder.upsamples.{bi}.upsamples.0.residual.2.weight"
            )) {
                let mut res_blocks = Vec::new();
                let mut si = 0usize;
                while st.contains(&format!(
                    "{pfx}decoder.upsamples.{bi}.upsamples.{si}.residual.2.weight"
                )) {
                    let rb = pack_wan_vae_resblock(
                        st,
                        &format!("{pfx}decoder.upsamples.{bi}.upsamples.{si}"),
                        builder,
                    )?;
                    dec_max_ch = dec_max_ch.max(rb.in_dim).max(rb.out_dim);
                    dec_cache_slots += 2;
                    res_blocks.push(rb);
                    si += 1;
                }
                let rs_pfx = format!("{pfx}decoder.upsamples.{bi}.upsamples.{si}");
                let resample = if st.contains(&format!("{rs_pfx}.resample.1.weight")) {
                    let rs = pack_wan_vae_resample(st, &rs_pfx, true, builder)?;
                    dec_max_ch = dec_max_ch.max(rs.conv2d.c_in).max(rs.conv2d.c_out);
                    if rs.time_conv.is_some() {
                        dec_cache_slots += 1;
                    }
                    Some(rs)
                } else {
                    None
                };
                let in_dim = res_blocks[0].in_dim;
                let out_dim = resample
                    .as_ref()
                    .map(|r| r.conv2d.c_out)
                    .unwrap_or_else(|| res_blocks.last().unwrap().out_dim);
                let dup_up = resample.as_ref().map(|r| {
                    let ft = if r.time_conv.is_some() { 2 } else { 1 };
                    (ft, 2usize)
                });
                stages.push(Wan22UpBlockSpec {
                    in_dim,
                    out_dim,
                    res_blocks,
                    resample,
                    dup_up,
                });
                bi += 1;
            }
            WanDecoderStages::Wan22(stages)
        } else {
            let mut ops = Vec::new();
            let mut li = 0usize;
            loop {
                let lp = format!("{pfx}decoder.upsamples.{li}");
                if st.contains(&format!("{lp}.residual.2.weight")) {
                    let rb = pack_wan_vae_resblock(st, &lp, builder)?;
                    dec_max_ch = dec_max_ch.max(rb.in_dim).max(rb.out_dim);
                    dec_cache_slots += 2;
                    ops.push(Wan21OpSpec::Res(rb));
                } else if st.contains(&format!("{lp}.to_qkv.weight")) {
                    let ab = pack_wan_vae_attn(st, &lp, builder)?;
                    dec_max_ch = dec_max_ch.max(ab.dim);
                    ops.push(Wan21OpSpec::Attn(ab));
                } else if st.contains(&format!("{lp}.resample.1.weight")) {
                    let rs = pack_wan_vae_resample(st, &lp, true, builder)?;
                    dec_max_ch = dec_max_ch.max(rs.conv2d.c_in).max(rs.conv2d.c_out);
                    if rs.time_conv.is_some() {
                        dec_cache_slots += 1;
                    }
                    ops.push(Wan21OpSpec::Resample(rs));
                } else {
                    break;
                }
                li += 1;
            }
            WanDecoderStages::Wan21(ops)
        };

        let (dec_head_gamma, _) = pack_rms_gamma_f32(st, &format!("{pfx}decoder.head.0"), builder)?;
        let dec_head_conv = pack_causal_conv3d_bf16(st, &format!("{pfx}decoder.head.2"), builder)?;

        let decoder = WanDecoderSpec {
            conv1: dec_conv1,
            mid_res0: dec_mid_res0,
            mid_attn: dec_mid_attn,
            mid_res2: dec_mid_res2,
            stages: dec_stages,
            head_gamma_f32_off: dec_head_gamma,
            head_conv: dec_head_conv,
            max_channels: dec_max_ch,
            num_cache_slots: dec_cache_slots + 4,
        };
        Ok((conv2, decoder))
    }

    fn pack_encoder(
        st: &SafetensorsFile,
        builder: &mut impl BlobSink,
    ) -> Result<(CausalConv3dSpec, WanEncoderSpec)> {
        let (pfx, is_wan22) = Self::key_layout(st)?;
        if !st.contains(&format!("{pfx}encoder.conv1.weight")) {
            bail!("WanVAE checkpoint does not include encoder weights");
        }
        let conv1 = pack_causal_conv3d_bf16(st, &format!("{pfx}conv1"), builder)?;
        {
            let enc_conv1 = pack_causal_conv3d_bf16(st, &format!("{pfx}encoder.conv1"), builder)?;
            let mut enc_max_ch = enc_conv1.c_out;
            let mut enc_cache_slots = 1 + 2 + 2 + 1;

            let enc_stages = if is_wan22 {
                let mut stages = Vec::new();
                let mut bi = 0usize;
                while st.contains(&format!(
                    "{pfx}encoder.downsamples.{bi}.downsamples.0.residual.2.weight"
                )) {
                    let mut res_blocks = Vec::new();
                    let mut si = 0usize;
                    while st.contains(&format!(
                        "{pfx}encoder.downsamples.{bi}.downsamples.{si}.residual.2.weight"
                    )) {
                        let rb = pack_wan_vae_resblock(
                            st,
                            &format!("{pfx}encoder.downsamples.{bi}.downsamples.{si}"),
                            builder,
                        )?;
                        enc_max_ch = enc_max_ch.max(rb.in_dim).max(rb.out_dim);
                        enc_cache_slots += 2;
                        res_blocks.push(rb);
                        si += 1;
                    }
                    let rs_pfx = format!("{pfx}encoder.downsamples.{bi}.downsamples.{si}");
                    let resample = if st.contains(&format!("{rs_pfx}.resample.1.weight")) {
                        let rs = pack_wan_vae_resample(st, &rs_pfx, false, builder)?;
                        enc_max_ch = enc_max_ch.max(rs.conv2d.c_in).max(rs.conv2d.c_out);
                        if rs.time_conv.is_some() {
                            enc_cache_slots += 1;
                        }
                        Some(rs)
                    } else {
                        None
                    };
                    let in_dim = res_blocks[0].in_dim;
                    let out_dim = res_blocks.last().unwrap().out_dim;
                    let avg_down = match &resample {
                        Some(r) => (if r.time_conv.is_some() { 2 } else { 1 }, 2),
                        None => (1, 1),
                    };
                    stages.push(Wan22DownBlockSpec {
                        in_dim,
                        out_dim,
                        res_blocks,
                        resample,
                        avg_down,
                    });
                    bi += 1;
                }
                WanEncoderStages::Wan22(stages)
            } else {
                let mut ops = Vec::new();
                let mut li = 0usize;
                loop {
                    let lp = format!("{pfx}encoder.downsamples.{li}");
                    if st.contains(&format!("{lp}.residual.2.weight")) {
                        let rb = pack_wan_vae_resblock(st, &lp, builder)?;
                        enc_max_ch = enc_max_ch.max(rb.in_dim).max(rb.out_dim);
                        enc_cache_slots += 2;
                        ops.push(Wan21OpSpec::Res(rb));
                    } else if st.contains(&format!("{lp}.to_qkv.weight")) {
                        let ab = pack_wan_vae_attn(st, &lp, builder)?;
                        enc_max_ch = enc_max_ch.max(ab.dim);
                        ops.push(Wan21OpSpec::Attn(ab));
                    } else if st.contains(&format!("{lp}.resample.1.weight")) {
                        let rs = pack_wan_vae_resample(st, &lp, false, builder)?;
                        enc_max_ch = enc_max_ch.max(rs.conv2d.c_in).max(rs.conv2d.c_out);
                        if rs.time_conv.is_some() {
                            enc_cache_slots += 2; // slot + deferred
                        }
                        ops.push(Wan21OpSpec::Resample(rs));
                    } else {
                        break;
                    }
                    li += 1;
                }
                WanEncoderStages::Wan21(ops)
            };

            let enc_mid_res0 =
                pack_wan_vae_resblock(st, &format!("{pfx}encoder.middle.0"), builder)?;
            let enc_mid_attn = pack_wan_vae_attn(st, &format!("{pfx}encoder.middle.1"), builder)?;
            let enc_mid_res2 =
                pack_wan_vae_resblock(st, &format!("{pfx}encoder.middle.2"), builder)?;
            enc_max_ch = enc_max_ch.max(enc_mid_res0.out_dim);
            let (enc_head_gamma, _) =
                pack_rms_gamma_f32(st, &format!("{pfx}encoder.head.0"), builder)?;
            let enc_head_conv =
                pack_causal_conv3d_bf16(st, &format!("{pfx}encoder.head.2"), builder)?;

            Ok((conv1, WanEncoderSpec {
                conv1: enc_conv1,
                stages: enc_stages,
                mid_res0: enc_mid_res0,
                mid_attn: enc_mid_attn,
                mid_res2: enc_mid_res2,
                head_gamma_f32_off: enc_head_gamma,
                head_conv: enc_head_conv,
                max_channels: enc_max_ch,
                num_cache_slots: enc_cache_slots + 4,
            }))
        }
    }

    /// Loads the encoder's weights when an encode first needs them.
    fn encoder(&mut self) -> Result<&WanEncoderWeights> {
        if self.encoder.is_none() {
            let st = SafetensorsFile::open(&self.ckpt_path).with_context(|| {
                format!("Failed to open WanVAE checkpoint {:?}", self.ckpt_path)
            })?;
            let mut layout = WindowBlobSink::measure();
            Self::pack_encoder(&st, &mut layout)?;
            let ((conv1, spec), weights, weight_bytes) = BlockStreamer::build_checkpoint_block(
                &self.backend,
                &st,
                "wan_vae.encoder",
                layout,
                |st, writer| Self::pack_encoder(st, writer),
            )?;
            self.encoder = Some(WanEncoderWeights { weights, weight_bytes, conv1, spec });
        }
        Ok(self.encoder.as_ref().unwrap())
    }

    pub fn is_wan22(&self) -> bool {
        self.is_wan22
    }

    pub fn z_dim(&self) -> usize {
        self.z_dim
    }

    pub fn image_channels(&self) -> usize {
        self.image_channels
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn spatial_scale_factor(&self) -> usize {
        self.spatial_upscale_factor * self.patch_size
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self.encoder.as_ref().map_or(0, |encoder| encoder.weights.mapped_vmm_bytes())
            + self.scratch.mapped_bytes()
            + self.caches.iter().map(|slot| slot.memory.mapped_bytes()).sum::<usize>()
    }

    /// The host copies of the checkpoint this engine reads its weights from.
    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        let encoder = self.encoder.iter().flat_map(|encoder| encoder.weights.host_weight_owners());
        self.weights.host_weight_owners().chain(encoder).map(|host| host as Arc<_>).collect()
    }

    /// Starts `count` empty causal caches for one encode or decode.
    fn start_caches(&mut self, count: usize, with_deferred: bool) {
        let reusable = self.caches.len() == count
            && self.caches.iter().all(|slot| slot.with_deferred == with_deferred);
        if !reusable {
            let backend = &self.backend;
            self.caches =
                (0..count).map(|_| GpuCausalCacheSlot::new(backend, with_deferred)).collect();
        }
    }

    /// Lets the pool take the scratch and cache memory back once a pass has ended.
    fn leave_idle(&mut self) {
        self.caches.iter_mut().for_each(GpuCausalCacheSlot::leave_idle);
        self.scratch.leave_idle();
    }
}

impl CausalConv3dSpec {
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn exec_causal_conv3d_raw(
        backend: &CudaBackend,
        spec: &CausalConv3dSpec,
        w_base: *const u8,
        x_ptr: *const c_void,
        t_x: usize,
        cache_ptr: *const c_void,
        t_cache: usize,
        t_pad_zeros: usize,
        im2col_buf: *mut c_void,
        out_ptr: *mut c_void,
        resid_ptr: *const c_void,
        resid_scale: f32,
        h_in: usize,
        w_in: usize,
        t_out: usize,
        h_out: usize,
        w_out: usize,
        st: usize,
        sh: usize,
        sw: usize,
        pad_h: i32,
        pad_w: i32,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let m = t_out * h_out * w_out;
        let k = spec.kt * spec.kh * spec.kw * spec.c_in;
        let w_ptr = w_base.add(spec.w_bf16_off) as *const c_void;
        let inplace_resid = !resid_ptr.is_null() && resid_ptr == (out_ptr as *const c_void);
        let gemm_beta = if inplace_resid { resid_scale } else { 0.0 };

        if spec.kt == 1
            && spec.kh == 1
            && spec.kw == 1
            && st == 1
            && sh == 1
            && sw == 1
            && pad_h == 0
            && pad_w == 0
            && t_cache == 0
            && t_pad_zeros == 0
        {
            backend.gemm_float_raw(
                x_ptr,
                w_ptr,
                std::ptr::null(),
                out_ptr,
                m,
                spec.c_out,
                k,
                DType::BF16,
                1.0,
                gemm_beta,
            )?;
        } else {
            let b_ptr = spec
                .bias_f32_off
                .map(|o| w_base.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            if dinkster_kernels::dk_implicit_gemm_conv3d_causal_bf16(
                x_ptr,
                1,
                t_x as i32,
                cache_ptr,
                t_cache as i32,
                t_pad_zeros as i32,
                w_ptr,
                b_ptr,
                resid_ptr,
                resid_scale,
                out_ptr,
                h_in as i32,
                w_in as i32,
                spec.c_in as i32,
                spec.c_out as i32,
                t_out as i32,
                h_out as i32,
                w_out as i32,
                spec.kt as i32,
                spec.kh as i32,
                spec.kw as i32,
                st as i32,
                sh as i32,
                sw as i32,
                pad_h,
                pad_w,
                stream,
            ) {
                return Ok(());
            }

            let max_tile_rows = ((IM2COL_TILE_CAP_BYTES / (k * 2).max(1)).max(256) & !255)
                .min(m)
                .max(1);
            let mut row_off = 0usize;
            while row_off < m {
                let take = (m - row_off).min(max_tile_rows);
                dk_wan_causal_im2col_3d_slice_bf16(
                    x_ptr,
                    t_x as i32,
                    cache_ptr,
                    t_cache as i32,
                    im2col_buf,
                    row_off as i64,
                    take as i64,
                    t_pad_zeros as i32,
                    h_in as i32,
                    w_in as i32,
                    spec.c_in as i32,
                    t_out as i32,
                    h_out as i32,
                    w_out as i32,
                    spec.kt as i32,
                    spec.kh as i32,
                    spec.kw as i32,
                    st as i32,
                    sh as i32,
                    sw as i32,
                    pad_h,
                    pad_w,
                    stream,
                );
                let out_tile = (out_ptr as *mut u8).add(row_off * spec.c_out * 2) as *mut c_void;
                backend.gemm_float_raw(
                    im2col_buf as *const c_void,
                    w_ptr,
                    std::ptr::null(),
                    out_tile,
                    take,
                    spec.c_out,
                    k,
                    DType::BF16,
                    1.0,
                    gemm_beta,
                )?;
                row_off += take;
            }
        }

        let post_resid = if inplace_resid {
            std::ptr::null()
        } else {
            resid_ptr
        };
        if spec.bias_f32_off.is_some() || !post_resid.is_null() {
            let b_ptr = spec
                .bias_f32_off
                .map(|o| w_base.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            dk_bias_add_residual_bf16(
                out_ptr,
                b_ptr,
                post_resid,
                m as i64,
                spec.c_out as i32,
                resid_scale,
                stream,
            );
        }
        Ok(())
    }
}

impl WanVaeEngine {
    /// Runs a standard `CausalConv3d(kt=3, padding=(2, pad_hw, pad_hw))` with `CACHE_T = 2` slot update.
    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_cached_conv3d(
        backend: &CudaBackend,
        spec: &CausalConv3dSpec,
        w_base: *const u8,
        x_ptr: *const c_void,
        t_x: usize,
        h: usize,
        w: usize,
        im2col_buf: *mut c_void,
        out_ptr: *mut c_void,
        resid_ptr: *const c_void,
        resid_scale: f32,
        caches: Option<&mut CausalCaches<'_>>,
        cache_idx: &mut usize,
        single_frames: bool,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let pad_t_total = 2 * (spec.kt / 2); // 2 for kt=3, 0 for kt=1
        let pad_h = (spec.kh / 2) as i32;
        let pad_w = (spec.kw / 2) as i32;

        // The convolution reads what the slot kept of the chunk before, and the slot then
        // keeps the end of this one. Neither writes `x_ptr`.
        let mut slot = caches.map(|caches| {
            let idx = *cache_idx;
            *cache_idx += 1;
            (&mut caches.slots[idx], caches.host.as_mut())
        });
        if let Some((slot, host)) = &mut slot {
            slot.bring(host.as_deref_mut())?;
        }
        let (c_ptr, c_len) =
            slot.as_ref().map_or((std::ptr::null(), 0), |(slot, _)| (slot.cur_ptr(), slot.t_len));
        CausalConv3dSpec::exec_causal_conv3d_raw(
            backend,
            spec,
            w_base,
            x_ptr,
            t_x,
            c_ptr,
            c_len,
            pad_t_total.saturating_sub(c_len),
            im2col_buf,
            out_ptr,
            resid_ptr,
            resid_scale,
            h,
            w,
            t_x,
            h,
            w,
            1,
            1,
            1,
            pad_h,
            pad_w,
        )?;
        if let (Some((slot, host)), true) = (slot, pad_t_total > 0) {
            slot.keep(x_ptr, t_x, h * w * spec.c_in * 2, single_frames, stream, host)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_resblock(
        backend: &CudaBackend,
        rb: &WanVaeResBlockSpec,
        w_base: *const u8,
        x_in: *const c_void,
        tmp_a: *mut c_void,
        tmp_b: *mut c_void,
        im2col_buf: *mut c_void,
        out_ptr: *mut c_void,
        t_x: usize,
        h: usize,
        w: usize,
        mut caches: Option<&mut CausalCaches<'_>>,
        cache_idx: &mut usize,
        single_frames: bool,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        let rows = (t_x * h * w) as i64;
        dk_wan_rms_norm_nthwc_bf16(
            x_in,
            w_base.add(rb.norm1_gamma_f32_off) as *const f32,
            tmp_a,
            rows,
            rb.in_dim as i32,
            1, // fused SiLU!
            stream,
        );
        Self::exec_cached_conv3d(
            backend,
            &rb.conv1,
            w_base,
            tmp_a,
            t_x,
            h,
            w,
            im2col_buf,
            tmp_b,
            std::ptr::null(),
            0.0,
            caches.as_deref_mut(),
            cache_idx,
            single_frames,
        )?;
        dk_wan_rms_norm_nthwc_bf16(
            tmp_b,
            w_base.add(rb.norm2_gamma_f32_off) as *const f32,
            tmp_a,
            rows,
            rb.out_dim as i32,
            1,
            stream,
        );
        if let Some(ref sc) = rb.shortcut {
            // `shortcut` is 1x1x1 CausalConv3d (no temporal cache consumed in `vae.py:181`)
            CausalConv3dSpec::exec_causal_conv3d_raw(
                backend,
                sc,
                w_base,
                x_in,
                t_x,
                std::ptr::null(),
                0,
                0,
                im2col_buf,
                tmp_b,
                std::ptr::null(),
                0.0,
                h,
                w,
                t_x,
                h,
                w,
                1,
                1,
                1,
                0,
                0,
            )?;
            Self::exec_cached_conv3d(
                backend, &rb.conv2, w_base, tmp_a, t_x, h, w, im2col_buf, out_ptr, tmp_b, 1.0,
                caches, cache_idx, single_frames,
            )?;
        } else {
            Self::exec_cached_conv3d(
                backend, &rb.conv2, w_base, tmp_a, t_x, h, w, im2col_buf, out_ptr, x_in, 1.0,
                caches, cache_idx, single_frames,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_attn(
        backend: &CudaBackend,
        attn: &WanVaeAttnSpec,
        w_base: *const u8,
        x_in_out: *mut c_void,
        norm_buf: *mut c_void,
        q_buf: *mut c_void,
        k_buf: *mut c_void,
        vt_buf: *mut c_void,
        scores_buf: *mut c_void,
        t_x: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let s = h * w;
        let c = attn.dim;
        let stream = backend.compute_stream();

        dk_wan_rms_norm_nthwc_bf16(
            x_in_out,
            w_base.add(attn.norm_gamma_f32_off) as *const f32,
            norm_buf,
            (t_x * s) as i64,
            c as i32,
            0,
            stream,
        );
        exec_conv2d_nhwc_bf16(
            backend,
            &attn.q,
            w_base,
            norm_buf,
            std::ptr::null_mut(),
            q_buf,
            std::ptr::null(),
            0.0,
            t_x,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
        )?;
        exec_conv2d_nhwc_bf16(
            backend,
            &attn.k,
            w_base,
            norm_buf,
            std::ptr::null_mut(),
            k_buf,
            std::ptr::null(),
            0.0,
            t_x,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
        )?;
        exec_conv2d_nhwc_bf16(
            backend,
            &attn.v,
            w_base,
            norm_buf,
            std::ptr::null_mut(),
            scores_buf,
            std::ptr::null(),
            0.0,
            t_x,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
        )?;

        let scale = (c as f32).powf(-0.5);
        let q_tile_max = 1024usize;
        let q_u8 = q_buf as *const u8;
        let k_u8 = k_buf as *const u8;
        let v_u8 = scores_buf as *const u8;
        let attn_out_u8 = norm_buf as *mut u8;
        let v_total_bytes = ((t_x * s * c * 2) + 255) & !255;
        let tile_scores_ptr = (scores_buf as *mut u8).add(v_total_bytes) as *mut c_void;

        for ti in 0..t_x {
            let b_off = ti * s * c * 2;
            dk_transpose_to_bf16(
                v_u8.add(b_off) as *const c_void,
                vt_buf,
                s as i64,
                c as i64,
                DType::BF16.gemm_code(),
                stream,
            );
            let mut q0 = 0usize;
            while q0 < s {
                let bq = (s - q0).min(q_tile_max);
                let q_tile = q_u8.add(b_off + q0 * c * 2) as *const c_void;
                let out_tile = attn_out_u8.add(b_off + q0 * c * 2) as *mut c_void;
                backend.gemm_float_raw(
                    q_tile,
                    k_u8.add(b_off) as *const c_void,
                    std::ptr::null(),
                    tile_scores_ptr,
                    bq,
                    s,
                    c,
                    DType::BF16,
                    scale,
                    0.0,
                )?;
                dk_softmax_rows_bf16(tile_scores_ptr, bq as i32, s as i32, stream);
                backend.gemm_float_raw(
                    tile_scores_ptr,
                    vt_buf,
                    std::ptr::null(),
                    out_tile,
                    bq,
                    c,
                    s,
                    DType::BF16,
                    1.0,
                    0.0,
                )?;
                q0 += bq;
            }
        }

        exec_conv2d_nhwc_bf16(
            backend,
            &attn.proj,
            w_base,
            norm_buf,
            std::ptr::null_mut(),
            x_in_out,
            x_in_out,
            1.0,
            t_x,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
        )?;
        Ok(())
    }

    /// Runs the stages from `at` on and the head on the `t` frames of `h` by `w` at
    /// `input`, and adds the frames it wrote to `frames_out`. `held` says that `input` is
    /// the caller's, which the stages leave as it is; otherwise it is the first buffer of
    /// `depth`.
    ///
    /// A decode that runs frame by frame gives each frame a temporal upsample made to the
    /// stages after it in turn, at the next depth. Each frame starts at the causal
    /// convolution the one before it started at, which holds what that one kept.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_wan22_stages(
        run: &Wan22Run<'_>,
        mut caches: Option<&mut CausalCaches<'_>>,
        cache_idx: &mut usize,
        at: usize,
        depth: usize,
        input: *const c_void,
        held: bool,
        mut t: usize,
        mut h: usize,
        mut w: usize,
        frames_out: &mut usize,
    ) -> Result<()> {
        let stream = run.backend.compute_stream();
        let [first, second, kept] = run.depths[depth];
        let own = [first, second];
        let mut cur_in = input;
        // The buffer the next layer writes, and whether `cur_in` is still the caller's.
        let mut next = usize::from(!held);
        let mut held = held;
        for (at, stage) in run.stages.iter().enumerate().skip(at) {
            let (in_t, in_h, in_w) = (t, h, w);
            let stage_in = match (stage.dup_up, held) {
                (Some(_), false) => {
                    let bytes = in_t * in_h * in_w * stage.in_dim * 2;
                    dinkster_hal::d2d_copy_async(kept, cur_in, bytes, stream)?;
                    kept as *const c_void
                }
                _ => cur_in,
            };
            for block in &stage.res_blocks {
                Self::exec_resblock(
                    run.backend,
                    block,
                    run.w_base,
                    cur_in,
                    run.tmp_a,
                    run.tmp_b,
                    run.im2col,
                    own[next],
                    t,
                    h,
                    w,
                    caches.as_deref_mut(),
                    cache_idx,
                    true,
                )?;
                (cur_in, next, held) = (own[next], next ^ 1, false);
            }
            if let Some(resample) = &stage.resample {
                (t, h, w) = Self::exec_resample_up(
                    run.backend,
                    resample,
                    run.w_base,
                    cur_in,
                    run.tmp_a,
                    run.tmp_b,
                    run.im2col,
                    own[next],
                    t,
                    h,
                    w,
                    caches.as_deref_mut(),
                    cache_idx,
                    true,
                )?;
                (cur_in, next, held) = (own[next], next ^ 1, false);
            }
            if let Some((factor_t, factor_s)) = stage.dup_up {
                dk_wan_dup_up_3d_bf16(
                    stage_in,
                    cur_in as *mut c_void,
                    1,
                    in_t as i32,
                    in_h as i32,
                    in_w as i32,
                    stage.in_dim as i32,
                    stage.out_dim as i32,
                    factor_t as i32,
                    factor_s as i32,
                    i32::from(run.first_chunk),
                    1,
                    stream,
                );
            }
            let temporal = stage.resample.as_ref().is_some_and(|rs| rs.time_conv.is_some());
            if run.by_frame && temporal {
                let frame_bytes = h * w * stage.out_dim * 2;
                let from = *cache_idx;
                for frame in 0..t {
                    *cache_idx = from;
                    Self::run_wan22_stages(
                        run,
                        caches.as_deref_mut(),
                        cache_idx,
                        at + 1,
                        depth + 1,
                        (cur_in as *const u8).add(frame * frame_bytes) as *const c_void,
                        true,
                        1,
                        h,
                        w,
                        frames_out,
                    )?;
                }
                return Ok(());
            }
        }
        dk_wan_rms_norm_nthwc_bf16(
            cur_in,
            run.head_gamma,
            run.tmp_a,
            (t * h * w) as i64,
            run.head_conv.c_in as i32,
            1,
            stream,
        );
        Self::exec_cached_conv3d(
            run.backend,
            run.head_conv,
            run.w_base,
            run.tmp_a,
            t,
            h,
            w,
            run.im2col,
            run.video.add(*frames_out * run.video_frame_bytes) as *mut c_void,
            std::ptr::null(),
            0.0,
            caches,
            cache_idx,
            true,
        )?;
        *frames_out += t;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_resample_up(
        backend: &CudaBackend,
        rs: &WanVaeResampleSpec,
        w_base: *const u8,
        x_in: *const c_void,
        tmp_a: *mut c_void,
        tmp_b: *mut c_void,
        im2col_buf: *mut c_void,
        out_ptr: *mut c_void,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        caches: Option<&mut CausalCaches<'_>>,
        cache_idx: &mut usize,
        single_frames: bool,
    ) -> Result<(usize, usize, usize)> {
        let stream = backend.compute_stream();
        let c_in = rs.conv2d.c_in;
        let mut cur_ptr = x_in;
        let mut cur_t = t_in;

        if let (Some(ref tc), Some(caches)) = (&rs.time_conv, caches) {
            let idx = *cache_idx;
            *cache_idx += 1;
            let (slot, mut host) = (&mut caches.slots[idx], caches.host.as_mut());
            if !slot.is_rep && slot.t_len == 0 {
                slot.is_rep = true;
                slot.t_len = 0;
            } else {
                // A slot that only repeated so far kept nothing for the convolution to
                // read (`vae2_2.py:80-88`).
                let frame_bytes = h_in * w_in * c_in * 2;
                let pad_tc = 2 * (tc.kt / 2);
                let tc_cache_len = slot.t_len.min(pad_tc);
                slot.bring(host.as_deref_mut())?;
                CausalConv3dSpec::exec_causal_conv3d_raw(
                    backend,
                    tc,
                    w_base,
                    x_in,
                    t_in,
                    slot.cur_ptr(),
                    tc_cache_len,
                    pad_tc - tc_cache_len,
                    im2col_buf,
                    tmp_a,
                    std::ptr::null(),
                    0.0,
                    h_in,
                    w_in,
                    t_in,
                    h_in,
                    w_in,
                    1,
                    1,
                    1,
                    0,
                    0,
                )?;
                slot.keep(x_in, t_in, frame_bytes, single_frames, stream, host)?;

                dk_wan_time_upsample2x_interleave_bf16(
                    tmp_a,
                    tmp_b,
                    1,
                    t_in as i32,
                    (h_in * w_in) as i32,
                    c_in as i32,
                    stream,
                );
                cur_ptr = tmp_b as *const c_void;
                cur_t = t_in * 2;
            }
        }

        let h_out = h_in * 2;
        let w_out = w_in * 2;
        if folds_upsample(cur_t, h_out, w_out, &rs.conv2d) {
            let conv = &rs.conv2d;
            let bias = conv.bias_f32_off.map_or(std::ptr::null(), |o| w_base.add(o) as *const f32);
            let done = dk_implicit_gemm_conv2d_up2x_nhwc_bf16(
                cur_ptr,
                w_base.add(conv.w_bf16_off) as *const c_void,
                bias,
                std::ptr::null(),
                0.0,
                out_ptr,
                cur_t as i32,
                c_in as i32,
                conv.c_out as i32,
                h_out as i32,
                w_out as i32,
                conv.kh as i32,
                conv.kw as i32,
                1,
                1,
                stream,
            );
            if !done {
                bail!("Wan VAE: the kernel backend did not take the upsampled convolution it said it takes");
            }
            return Ok((cur_t, h_out, w_out));
        }
        dk_upsample2x_nearest_nhwc_bf16(
            cur_ptr,
            tmp_a,
            cur_t as i32,
            h_in as i32,
            w_in as i32,
            c_in as i32,
            stream,
        );
        exec_conv2d_nhwc_bf16(
            backend,
            &rs.conv2d,
            w_base,
            tmp_a,
            im2col_buf,
            out_ptr,
            std::ptr::null(),
            0.0,
            cur_t,
            h_out,
            w_out,
            h_out,
            w_out,
            1,
            1,
            1,
            1,
        )?;
        Ok((cur_t, h_out, w_out))
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_resample_down(
        backend: &CudaBackend,
        rs: &WanVaeResampleSpec,
        w_base: *const u8,
        x_in: *const c_void,
        tmp_a: *mut c_void,
        im2col_buf: *mut c_void,
        out_ptr: *mut c_void,
        t_in: usize,
        h_in: usize,
        w_in: usize,
        caches: Option<&mut CausalCaches<'_>>,
        cache_idx: &mut usize,
        is_wan22: bool,
        final_chunk: bool,
    ) -> Result<Option<(usize, usize, usize)>> {
        let stream = backend.compute_stream();
        let h_out = h_in / 2;
        let w_out = w_in / 2;
        let c = rs.conv2d.c_out;

        // 2D `ZeroPad2d((0, 1, 0, 1))` + `Conv2d(k=3, stride=2, pad=0)` -> `pad_top=0, pad_left=0, h_out=h_in/2, w_out=w_in/2`.
        let spatial_dst = if rs.time_conv.is_some() && caches.is_some() {
            tmp_a
        } else {
            out_ptr
        };
        exec_conv2d_nhwc_bf16(
            backend,
            &rs.conv2d,
            w_base,
            x_in,
            im2col_buf,
            spatial_dst,
            std::ptr::null(),
            0.0,
            t_in,
            h_in,
            w_in,
            h_out,
            w_out,
            2,
            2,
            0,
            0,
        )?;

        if let (Some(ref tc), Some(caches)) = (&rs.time_conv, caches) {
            let idx = *cache_idx;
            *cache_idx += 1;
            let slot = &mut caches.slots[idx];
            let frame_bytes = h_out * w_out * c * 2;
            slot.fit(frame_bytes)?;
            let last_ptr =
                (spatial_dst as *const u8).add((t_in - 1) * frame_bytes) as *const c_void;
            if slot.t_len == 0 {
                dinkster_hal::d2d_copy_async(
                    slot.kept().ptr_offset(0),
                    last_ptr,
                    frame_bytes,
                    stream,
                )?;
                slot.t_len = 1;
                dinkster_hal::d2d_copy_async(out_ptr, spatial_dst, t_in * frame_bytes, stream)?;
                Ok(Some((t_in, h_out, w_out)))
            } else {
                let prev_used = if tc.kt >= 3 { 1usize } else { 0usize };
                let tc_t_out = (prev_used + t_in).saturating_sub(tc.kt) / 2 + 1;
                let has_def = !is_wan22 && slot.has_deferred;
                let conv_dst = if has_def {
                    (out_ptr as *mut u8).add(frame_bytes) as *mut c_void
                } else {
                    out_ptr
                };
                CausalConv3dSpec::exec_causal_conv3d_raw(
                    backend,
                    tc,
                    w_base,
                    spatial_dst,
                    t_in,
                    if prev_used > 0 {
                        slot.cur_ptr()
                    } else {
                        std::ptr::null()
                    },
                    prev_used,
                    0,
                    im2col_buf,
                    conv_dst,
                    std::ptr::null(),
                    0.0,
                    h_out,
                    w_out,
                    tc_t_out,
                    h_out,
                    w_out,
                    2,
                    1,
                    1,
                    0,
                    0,
                )?;
                // The convolution has read the frame kept before, and the last of this
                // chunk's takes its place.
                dinkster_hal::d2d_copy_async(
                    slot.kept().ptr_offset(0),
                    last_ptr,
                    frame_bytes,
                    stream,
                )?;
                slot.t_len = 1;

                let mut total_t = tc_t_out;
                if has_def {
                    let def_vmm = slot.deferred();
                    dinkster_hal::d2d_copy_async(out_ptr, def_vmm.as_ptr(), frame_bytes, stream)?;
                    slot.has_deferred = false;
                    total_t += 1;
                }
                if !is_wan22 && total_t == 1 && !final_chunk {
                    let def_vmm = slot.deferred();
                    dinkster_hal::d2d_copy_async(
                        def_vmm.ptr_offset(0),
                        out_ptr,
                        frame_bytes,
                        stream,
                    )?;
                    slot.has_deferred = true;
                    return Ok(None);
                }
                Ok(Some((total_t, h_out, w_out)))
            }
        } else {
            Ok(Some((t_in, h_out, w_out)))
        }
    }

    /// Hands the frames a chunk left at the start of the device's video buffer to the host:
    /// frames `chunk` of a video of `[channels, t_vid, h_dec * p, w_dec * p]`. `offsets`
    /// are those of the device's video buffer and of the buffer the frames are laid out
    /// for the host in.
    unsafe fn hand_over_chunk(
        scratch: &ManagedWorkspace,
        [off_vid_nthwc, off_out]: [usize; 2],
        video: &mut [f32],
        [channels, t_vid, h_dec, w_dec, p]: [usize; 5],
        chunk: std::ops::Range<usize>,
        stream: *mut c_void,
    ) -> Result<()> {
        let frames = chunk.len();
        dk_wan_nthwc_unpatchify_to_ncthw(
            scratch.ptr_offset(off_vid_nthwc) as *const c_void,
            scratch.ptr_offset(off_out),
            1,
            channels as i32,
            frames as i32,
            h_dec as i32,
            w_dec as i32,
            p as i32,
            0,
            stream,
        );
        // The chunk is `[channels, frames, h_vid, w_vid]` and the video `[channels, t_vid,
        // h_vid, w_vid]`: each channel's frames go to their place among that channel's.
        let plane = h_dec * p * w_dec * p;
        for channel in 0..channels {
            let to = &mut video[(channel * t_vid + chunk.start) * plane..][..frames * plane];
            scratch.copy_to_host_async(
                off_out + channel * frames * plane * 4,
                bytemuck::cast_slice_mut(to),
                stream,
            )?;
        }
        Ok(())
    }

    /// Recursive `Wan 2.1` `run_up` (`vae.py:363-398`): the frames a temporal upsample
    /// made go on `together` at a time, at the next depth. Two at a time is the split the
    /// reference makes of more than two frames. One at a time runs the decode frame by
    /// frame, with the same values from smaller buffers: every temporal upsample then hands
    /// on to the next depth, and each convolution joins a single frame to the last it kept.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_wan21_up_recursive(
        backend: &CudaBackend,
        ops: &[Wan21OpSpec],
        head_gamma_off: usize,
        head_conv: &CausalConv3dSpec,
        w_base: *const u8,
        layer_idx: usize,
        x_in_ptr: *const c_void,
        t_cur: usize,
        h_cur: usize,
        w_cur: usize,
        depths: &[[*mut c_void; 2]],
        depth: usize,
        parity: usize,
        together: usize,
        tmp_a: *mut c_void,
        tmp_b: *mut c_void,
        q_buf: *mut c_void,
        k_buf: *mut c_void,
        vt_buf: *mut c_void,
        scores_buf: *mut c_void,
        im2col_buf: *mut c_void,
        mut caches: Option<&mut CausalCaches<'_>>,
        mut cache_idx: usize,
        out_video_nthwc_base: *mut u8,
        out_frame_cursor: &mut usize,
        full_h: usize,
        full_w: usize,
        out_c: usize,
    ) -> Result<()> {
        let stream = backend.compute_stream();
        if layer_idx >= ops.len() {
            dk_wan_rms_norm_nthwc_bf16(
                x_in_ptr,
                w_base.add(head_gamma_off) as *const f32,
                tmp_a,
                (t_cur * h_cur * w_cur) as i64,
                head_conv.c_in as i32,
                1,
                stream,
            );
            let dst_frame_off = (*out_frame_cursor) * full_h * full_w * out_c * 2;
            let dst_ptr = out_video_nthwc_base.add(dst_frame_off) as *mut c_void;
            Self::exec_cached_conv3d(
                backend,
                head_conv,
                w_base,
                tmp_a,
                t_cur,
                h_cur,
                w_cur,
                im2col_buf,
                dst_ptr,
                std::ptr::null(),
                0.0,
                caches,
                &mut cache_idx,
                together == 1,
            )?;
            *out_frame_cursor += t_cur;
            return Ok(());
        }

        let level_out = depths[depth][parity & 1];
        match &ops[layer_idx] {
            Wan21OpSpec::Res(rb) => {
                Self::exec_resblock(
                    backend,
                    rb,
                    w_base,
                    x_in_ptr,
                    tmp_a,
                    tmp_b,
                    im2col_buf,
                    level_out,
                    t_cur,
                    h_cur,
                    w_cur,
                    caches.as_deref_mut(),
                    &mut cache_idx,
                    together == 1,
                )?;
                Self::run_wan21_up_recursive(
                    backend,
                    ops,
                    head_gamma_off,
                    head_conv,
                    w_base,
                    layer_idx + 1,
                    level_out,
                    t_cur,
                    h_cur,
                    w_cur,
                    depths,
                    depth,
                    parity ^ 1,
                    together,
                    tmp_a,
                    tmp_b,
                    q_buf,
                    k_buf,
                    vt_buf,
                    scores_buf,
                    im2col_buf,
                    caches,
                    cache_idx,
                    out_video_nthwc_base,
                    out_frame_cursor,
                    full_h,
                    full_w,
                    out_c,
                )
            }
            Wan21OpSpec::Attn(ab) => {
                dinkster_hal::d2d_copy_async(
                    level_out,
                    x_in_ptr,
                    t_cur * h_cur * w_cur * ab.dim * 2,
                    stream,
                )?;
                Self::exec_attn(
                    backend, ab, w_base, level_out, tmp_a, q_buf, k_buf, vt_buf, scores_buf, t_cur,
                    h_cur, w_cur,
                )?;
                Self::run_wan21_up_recursive(
                    backend,
                    ops,
                    head_gamma_off,
                    head_conv,
                    w_base,
                    layer_idx + 1,
                    level_out,
                    t_cur,
                    h_cur,
                    w_cur,
                    depths,
                    depth,
                    parity ^ 1,
                    together,
                    tmp_a,
                    tmp_b,
                    q_buf,
                    k_buf,
                    vt_buf,
                    scores_buf,
                    im2col_buf,
                    caches,
                    cache_idx,
                    out_video_nthwc_base,
                    out_frame_cursor,
                    full_h,
                    full_w,
                    out_c,
                )
            }
            Wan21OpSpec::Resample(rs) => {
                let (next_t, next_h, next_w) = Self::exec_resample_up(
                    backend,
                    rs,
                    w_base,
                    x_in_ptr,
                    tmp_a,
                    tmp_b,
                    im2col_buf,
                    level_out,
                    t_cur,
                    h_cur,
                    w_cur,
                    caches.as_deref_mut(),
                    &mut cache_idx,
                    together == 1,
                )?;
                if rs.time_conv.is_some() && (next_t > together || together == 1) {
                    let frame_bytes = next_h * next_w * rs.conv2d.c_out * 2;
                    let mut fi = 0usize;
                    while fi < next_t {
                        let sub_t = (next_t - fi).min(together);
                        let sub_ptr =
                            (level_out as *const u8).add(fi * frame_bytes) as *const c_void;
                        Self::run_wan21_up_recursive(
                            backend,
                            ops,
                            head_gamma_off,
                            head_conv,
                            w_base,
                            layer_idx + 1,
                            sub_ptr,
                            sub_t,
                            next_h,
                            next_w,
                            depths,
                            depth + 1,
                            0,
                            together,
                            tmp_a,
                            tmp_b,
                            q_buf,
                            k_buf,
                            vt_buf,
                            scores_buf,
                            im2col_buf,
                            caches.as_deref_mut(),
                            cache_idx, // `feat_idx.copy()` in `vae.py:390`!
                            out_video_nthwc_base,
                            out_frame_cursor,
                            full_h,
                            full_w,
                            out_c,
                        )?;
                        fi += together;
                    }
                    Ok(())
                } else {
                    Self::run_wan21_up_recursive(
                        backend,
                        ops,
                        head_gamma_off,
                        head_conv,
                        w_base,
                        layer_idx + 1,
                        level_out,
                        next_t,
                        next_h,
                        next_w,
                        depths,
                        depth,
                        parity ^ 1,
                        together,
                        tmp_a,
                        tmp_b,
                        q_buf,
                        k_buf,
                        vt_buf,
                        scores_buf,
                        im2col_buf,
                        caches,
                        cache_idx,
                        out_video_nthwc_base,
                        out_frame_cursor,
                        full_h,
                        full_w,
                        out_c,
                    )
                }
            }
        }
    }

    /// Decodes 5D video latents `[b, z_dim, t_lat, h_lat, w_lat]` (`in_dtype`) into RGB video
    /// `[b, 3, t_vid, h_vid, w_vid]` (`out_dtype`), where `t_vid = 1 + 4 * (t_lat - 1)`,
    /// `h_vid = h_lat * 8 * patch_size`, `w_vid = w_lat * 8 * patch_size`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn decode_device(
        &mut self,
        z_dev: *const c_void,
        in_dtype: DType,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        let result = self.decode_inner(
            Latents::Device(z_dev, in_dtype),
            Decoded::Device(out_dev, out_dtype),
            b,
            t_lat,
            h_lat,
            w_lat,
        );
        self.leave_idle();
        result
    }

    unsafe fn decode_inner(
        &mut self,
        latents: Latents<'_>,
        mut decoded: Decoded<'_>,
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        if b == 0 || t_lat == 0 || h_lat == 0 || w_lat == 0 {
            bail!("WanVaeEngine::decode_device requires non-zero dimensions");
        }

        let t_vid = if t_lat == 1 { 1 } else { 1 + 4 * (t_lat - 1) };
        let h_dec = h_lat * self.spatial_upscale_factor;
        let w_dec = w_lat * self.spatial_upscale_factor;
        let p = self.patch_size;
        let h_vid = h_dec * p;
        let w_vid = w_dec * p;
        let dec_out_c = self.decoder.head_conv.c_out; // 3 for Wan 2.1, 12 for Wan 2.2, 4 for Qwen-Image 2.1
        let peak_hw_ch = {
            let mut ch = h_lat * w_lat * self.decoder.max_channels;
            let mut cur_h = h_lat;
            let mut cur_w = w_lat;
            match &self.decoder.stages {
                WanDecoderStages::Wan22(stages) => {
                    for stg in stages {
                        for rb in &stg.res_blocks {
                            ch = ch.max(cur_h * cur_w * rb.in_dim.max(rb.out_dim));
                        }
                        if let Some(ref rs) = stg.resample {
                            cur_h *= 2;
                            cur_w *= 2;
                            ch = ch.max(cur_h * cur_w * rs.conv2d.c_in.max(rs.conv2d.c_out));
                        }
                    }
                }
                WanDecoderStages::Wan21(ops) => {
                    for op in ops {
                        match op {
                            Wan21OpSpec::Res(rb) => {
                                ch = ch.max(cur_h * cur_w * rb.in_dim.max(rb.out_dim));
                            }
                            Wan21OpSpec::Attn(ab) => {
                                ch = ch.max(cur_h * cur_w * ab.dim);
                            }
                            Wan21OpSpec::Resample(rs) => {
                                cur_h *= 2;
                                cur_w *= 2;
                                ch = ch.max(cur_h * cur_w * rs.conv2d.c_in.max(rs.conv2d.c_out));
                            }
                        }
                    }
                }
            }
            ch.max(h_dec * w_dec * self.decoder.head_conv.c_in.max(dec_out_c))
        };

        // Worst-case chunk spatial*channel activation elements (`t_chunk = 1` for single image `t_lat == 1`, `4` for video)
        let max_t_chunk = if t_lat == 1 { 1 } else { 4 };
        let max_chunk_elems = (max_t_chunk * peak_hw_ch).max(t_lat * h_lat * w_lat * self.z_dim);
        let mid_s = h_lat * w_lat;
        let mid_c = self.decoder.mid_attn.dim;
        let align = |v: usize| (v + 255) & !255;

        let z_elems = self.z_dim * t_lat * h_lat * w_lat;
        let out_frame_elems = self.image_channels * h_vid * w_vid;
        // A decode to the host hands over each chunk's frames as they are made: the four
        // of a Wan 2.2 latent frame, or the eight of two Wan 2.1 latent frames. A decode
        // to the device writes the whole video there.
        let streamed = matches!(decoded, Decoded::Host(_));
        let chunk_frames = match (t_lat, self.is_wan22) {
            (1, _) => 1,
            (_, true) => 4,
            (_, false) => 8,
        };
        let held_frames = if streamed { chunk_frames } else { t_vid };
        // Wan 2.2 keeps the input of a stage that adds it back to its output beside the
        // buffers a chunk passes through.
        let stage_in_elems = match &self.decoder.stages {
            WanDecoderStages::Wan22(stages) => {
                let (mut t, mut h, mut w, mut kept) = (1, h_lat, w_lat, 0);
                for stage in stages {
                    if stage.dup_up.is_some() {
                        kept = kept.max(t * h * w * stage.in_dim);
                    }
                    if let Some(resample) = &stage.resample {
                        if resample.time_conv.is_some() && t_lat > 1 {
                            t *= 2;
                        }
                        (h, w) = (2 * h, 2 * w);
                    }
                }
                kept
            }
            WanDecoderStages::Wan21(_) => 0,
        };

        let mut cur = 0usize;
        let off_z_in = cur;
        if matches!(latents, Latents::Host(_)) {
            cur += align(b * z_elems * 4);
        }
        let off_z_nthwc = cur;
        cur += align(t_lat * h_lat * w_lat * self.z_dim * 2);
        let off_z_conv2 = cur;
        cur += align(t_lat * h_lat * w_lat * self.z_dim * 2);
        let off_vid_nthwc = cur;
        cur += align(held_frames * h_dec * w_dec * dec_out_c * 2);
        let off_out = cur;
        if matches!(decoded, Decoded::Host(_)) {
            cur += align(held_frames * out_frame_elems * 4);
        }

        let off_q = cur;
        cur += align(2 * mid_s * mid_c * 2);
        let off_k = cur;
        cur += align(2 * mid_s * mid_c * 2);
        let off_vt = cur;
        cur += align(mid_s * mid_c * 2);
        let off_scores = cur;
        cur += align(2 * mid_s * mid_c * 2) + align(1024 * mid_s.max(64) * 2);
        let off_im2col = cur;
        cur += align(IM2COL_TILE_CAP_BYTES);

        // The ways to run the same decode, the faster first. A decode runs every chunk
        // whole, a video also frame by frame and a Wan 2.1 image also in bands of rows,
        // which give the same values from smaller buffers. Each is sized with the frames
        // a video's causal convolutions keep, which lie beside its buffers. The last of
        // those ways is then offered with the kept frames of more and more convolutions
        // in host memory, where each convolution's are brought to the device while it
        // runs: the same values again, for the time the copies take. Which way runs is
        // the workspace's choice.
        let wan22_video = match &self.decoder.stages {
            WanDecoderStages::Wan22(stages) if t_lat > 1 => Some(stages),
            _ => None,
        };
        let kept = match &self.decoder.stages {
            _ if t_lat == 1 => KeptFrames::default(),
            WanDecoderStages::Wan22(stages) => {
                self.decoder.wan22_cache_frames(stages, h_lat, w_lat)
            }
            WanDecoderStages::Wan21(ops) => self.decoder.wan21_cache_frames(ops, h_lat, w_lat),
        };
        let bytes = |elems: usize| align(elems * 2);
        let mut ways = Vec::new();
        match &self.decoder.stages {
            WanDecoderStages::Wan22(_) => {
                let whole = align(max_chunk_elems * 2);
                ways.push(DecodeWay {
                    level: whole,
                    temporary: whole,
                    kept: align(stage_in_elems * 2),
                    mid: 0,
                    deeper: Vec::new(),
                    by_frame: false,
                    kept_in_host: 0,
                    bands: 1,
                    band_pixels: 0,
                });
            }
            WanDecoderStages::Wan21(ops) => {
                let sizes = self.decoder.wan21_sizes(ops, t_lat > 1, 2, h_lat, w_lat, h_lat);
                ways.push(DecodeWay::of(&sizes, false, bytes));
                if t_lat > 1 {
                    let frames = WanDecoderSpec::wan21_upsample_frames(ops, h_lat, w_lat);
                    if WanDecoderSpec::by_frame_computes_alike(h_lat, w_lat, frames) {
                        let sizes = self.decoder.wan21_sizes(ops, true, 1, h_lat, w_lat, h_lat);
                        ways.push(DecodeWay::of(&sizes, true, bytes));
                    }
                } else if let Some(halo) = self.decoder.wan21_band_halo(ops) {
                    // An image also in bands of rows, in more of them as long as that
                    // takes less memory: each band is computed from the rows around it
                    // that its pixels depend on, so they are the whole decode's.
                    for count in [2, 3, 4, 6, 8, 12, 16] {
                        // The bands at the image's edges read fewer rows than the others.
                        let bands = row_bands(h_lat, count, halo);
                        let mut read = bands.iter().map(|[from, .., to]| to - from);
                        if !read.all(|rows| {
                            self.decoder.wan21_band_computes_alike(ops, h_lat, w_lat, rows)
                        }) {
                            break;
                        }
                        let rows = bands.iter().map(|[from, .., to]| to - from).max().unwrap();
                        let sizes = self.decoder.wan21_sizes(ops, false, 2, h_lat, w_lat, rows);
                        let pixels = rows * self.spatial_upscale_factor * w_dec * dec_out_c;
                        let way = DecodeWay {
                            bands: count,
                            band_pixels: bytes(pixels),
                            ..DecodeWay::of(&sizes, false, bytes)
                        };
                        if way.bytes() < ways.last().unwrap().bytes() {
                            ways.push(way);
                        }
                    }
                }
            }
        }
        if let Some(stages) = wan22_video {
            let frames = WanDecoderSpec::wan22_upsample_frames(stages, h_lat, w_lat);
            if WanDecoderSpec::by_frame_computes_alike(h_lat, w_lat, frames) {
                let sizes = self.decoder.wan22_by_frame_sizes(stages, h_lat, w_lat);
                ways.push(DecodeWay::of(&sizes, true, bytes));
            }
        }
        let last = ways.last().unwrap().clone();
        let mut in_host = 0;
        for &convolutions in &kept.sizes {
            if kept.bytes(convolutions)[2] > kept.bytes(in_host)[2] {
                in_host = convolutions;
                ways.push(DecodeWay { kept_in_host: in_host, ..last.clone() });
            }
        }
        let layouts: Vec<WorkspaceLayout> = ways
            .iter()
            .map(|way| {
                let [device, staging, host] = kept.bytes(way.kept_in_host);
                WorkspaceLayout {
                    device_bytes: cur + way.bytes() + staging + device,
                    host_bytes: host,
                }
            })
            .collect();

        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        let placement = self.scratch.place(&layouts)?;
        let way = &ways[placement.layout];
        let mut host = placement.host;
        let per_level_bytes = way.level;
        let [kept_device, kept_staging, kept_host] = kept.bytes(way.kept_in_host);
        if std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1") {
            eprintln!(
                "wan vae decode: layouts of {:?} MiB, took {} in {} bands; a buffer is {} MiB, a temporary {} MiB, kept frames {} MiB on the device with {} MiB to read those of the host's {} MiB",
                layouts.iter().map(|layout| layout.device_bytes >> 20).collect::<Vec<_>>(),
                placement.layout,
                way.bands,
                way.level >> 20,
                way.temporary >> 20,
                kept_device >> 20,
                kept_staging >> 20,
                kept_host >> 20,
            );
        }
        let off_buf_pool = cur;
        cur += 2 * way.level;
        let off_mid_buf = cur;
        cur += way.mid;
        let off_stage_in = cur;
        cur += way.kept;
        // Each deeper depth's two buffers and kept stage input, one after another.
        let mut off_deeper = Vec::with_capacity(way.deeper.len());
        for &(value, kept) in &way.deeper {
            off_deeper.push([cur, cur + value, cur + 2 * value]);
            cur += 2 * value + kept;
        }
        let off_tmp_a = cur;
        cur += way.temporary;
        let off_tmp_b = cur;
        cur += way.temporary;
        let off_band_pixels = cur;
        cur += way.band_pixels;
        let off_caches = cur;
        let s_base = self.scratch.ptr_offset(0) as *mut u8;
        let w_base = weights[0] as *const u8;
        let stream = self.backend.compute_stream();

        let code = |dtype: DType| match dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        let (z_dev, in_dtype) = match latents {
            Latents::Device(z_dev, dtype) => (z_dev, dtype),
            Latents::Host(z) => {
                self.scratch.copy_from_host_async(off_z_in, bytemuck::cast_slice(z), stream)?;
                (s_base.add(off_z_in) as *const c_void, DType::F32)
            }
        };
        let in_code = code(in_dtype);
        let z_batch_bytes = z_elems * in_dtype.byte_size();

        for bi in 0..b {
            let z_bi_dev = (z_dev as *const u8).add(bi * z_batch_bytes) as *const c_void;

            // 1. `[1, z_dim, t_lat, h_lat, w_lat]` -> `[t_lat, h_lat, w_lat, z_dim]` BF16 -> `self.conv2`
            dk_wan_ncthw_to_nthwc_patchify_bf16(
                z_bi_dev,
                s_base.add(off_z_nthwc) as *mut c_void,
                1,
                self.z_dim as i32,
                t_lat as i32,
                h_lat as i32,
                w_lat as i32,
                1,
                in_code,
                stream,
            );
            CausalConv3dSpec::exec_causal_conv3d_raw(
                &self.backend,
                &self.conv2,
                w_base,
                s_base.add(off_z_nthwc) as *const c_void,
                t_lat,
                std::ptr::null(),
                0,
                0,
                s_base.add(off_im2col) as *mut c_void,
                s_base.add(off_z_conv2) as *mut c_void,
                std::ptr::null(),
                0.0,
                h_lat,
                w_lat,
                t_lat,
                h_lat,
                w_lat,
                1,
                1,
                1,
                0,
                0,
            )?;

            // A decode of one latent frame, an image, reads no causal cache.
            let use_dec_caches = t_lat > 1;
            if use_dec_caches {
                self.start_caches(self.decoder.num_cache_slots, false);
                if kept.frames.len() > self.caches.len() {
                    bail!(
                        "A Wan decode has {} causal caches for {} convolutions",
                        self.caches.len(),
                        kept.frames.len()
                    );
                }
                // The device has, from `off_caches` on, the bytes the frames kept in host
                // memory are read at, and then the frames kept on the device.
                let mut address = s_base as usize + off_caches + kept_staging;
                let mut host_offset = 0;
                for (index, (slot, &frame)) in self.caches.iter_mut().zip(&kept.frames).enumerate() {
                    if frame == 0 {
                        continue;
                    }
                    let bytes = GpuCausalCacheSlot::buffer_bytes(frame);
                    if index < way.kept_in_host {
                        slot.place_in_host(s_base as usize, off_caches, host_offset, frame);
                        host_offset += bytes;
                    } else {
                        slot.place_at(address, frame);
                        address += bytes;
                    }
                }
            }
            if self.is_wan22 {
                // `vae2_2.py:749-770`: `iter_ = t_lat` (1 latent frame per iteration, `first_chunk = (i == 0)`).
                let backend = Arc::clone(&self.backend);
                let mut caches = CausalCaches {
                    slots: &mut self.caches[..],
                    host: host.as_mut().map(|memory| (memory, &self.scratch)),
                };
                let mut caches_opt = use_dec_caches.then_some(&mut caches);
                let stages = match &self.decoder.stages {
                    WanDecoderStages::Wan22(s) => s.clone(),
                    _ => unreachable!(),
                };
                let dec_conv1 = self.decoder.conv1.clone();
                let dec_mid0 = self.decoder.mid_res0.clone();
                let dec_mida = self.decoder.mid_attn.clone();
                let dec_mid2 = self.decoder.mid_res2.clone();
                let dec_hg = self.decoder.head_gamma_f32_off;
                let dec_hc = self.decoder.head_conv.clone();

                let mut out_frame_cursor = 0usize;
                let z_frame_bytes = h_lat * w_lat * self.z_dim * 2;
                let buf0 = s_base.add(off_buf_pool) as *mut c_void;
                let buf1 = s_base.add(off_buf_pool + per_level_bytes) as *mut c_void;
                let tmp_a = s_base.add(off_tmp_a) as *mut c_void;
                let tmp_b = s_base.add(off_tmp_b) as *mut c_void;
                let im2col = s_base.add(off_im2col) as *mut c_void;
                let at = |offset: usize| s_base.add(offset) as *mut c_void;
                let depths: Vec<[*mut c_void; 3]> =
                    std::iter::once([off_buf_pool, off_buf_pool + per_level_bytes, off_stage_in])
                        .chain(off_deeper.iter().copied())
                        .map(|[first, second, kept]| [at(first), at(second), at(kept)])
                        .collect();
                let by_frame = way.by_frame;

                for i in 0..t_lat {
                    let first_chunk = i == 0;
                    let mut c_idx = 0usize;
                    let x_chunk = s_base.add(off_z_conv2 + i * z_frame_bytes) as *const c_void;
                    let (cur_t, cur_h, cur_w) = (1usize, h_lat, w_lat);

                    Self::exec_cached_conv3d(
                        &backend,
                        &dec_conv1,
                        w_base,
                        x_chunk,
                        cur_t,
                        cur_h,
                        cur_w,
                        im2col,
                        buf0,
                        std::ptr::null(),
                        0.0,
                        caches_opt.as_deref_mut(),
                        &mut c_idx,
                        true,
                    )?;
                    Self::exec_resblock(
                        &backend,
                        &dec_mid0,
                        w_base,
                        buf0,
                        tmp_a,
                        tmp_b,
                        im2col,
                        buf1,
                        cur_t,
                        cur_h,
                        cur_w,
                        caches_opt.as_deref_mut(),
                        &mut c_idx,
                        true,
                    )?;
                    Self::exec_attn(
                        &backend,
                        &dec_mida,
                        w_base,
                        buf1,
                        tmp_a,
                        s_base.add(off_q) as *mut c_void,
                        s_base.add(off_k) as *mut c_void,
                        s_base.add(off_vt) as *mut c_void,
                        s_base.add(off_scores) as *mut c_void,
                        cur_t,
                        cur_h,
                        cur_w,
                    )?;
                    Self::exec_resblock(
                        &backend,
                        &dec_mid2,
                        w_base,
                        buf1,
                        tmp_a,
                        tmp_b,
                        im2col,
                        buf0,
                        cur_t,
                        cur_h,
                        cur_w,
                        caches_opt.as_deref_mut(),
                        &mut c_idx,
                        true,
                    )?;

                    let held_at = if streamed { 0 } else { out_frame_cursor };
                    let video_frame_bytes = h_dec * w_dec * dec_out_c * 2;
                    let run = Wan22Run {
                        backend: &backend,
                        stages: &stages,
                        head_conv: &dec_hc,
                        head_gamma: w_base.add(dec_hg) as *const f32,
                        w_base,
                        depths: &depths,
                        tmp_a,
                        tmp_b,
                        im2col,
                        by_frame,
                        first_chunk,
                        video: s_base.add(off_vid_nthwc + held_at * video_frame_bytes),
                        video_frame_bytes,
                    };
                    let mut chunk_frames = 0usize;
                    Self::run_wan22_stages(
                        &run,
                        caches_opt.as_deref_mut(),
                        &mut c_idx,
                        0,
                        0,
                        buf0,
                        false,
                        1,
                        h_lat,
                        w_lat,
                        &mut chunk_frames,
                    )?;
                    if use_dec_caches && c_idx != kept.frames.len() {
                        bail!(
                            "A Wan 2.2 decode reached {c_idx} causal convolutions and placed the caches of {}",
                            kept.frames.len()
                        );
                    }
                    if let (true, Decoded::Host(out)) = (streamed, &mut decoded) {
                        let video = &mut out[bi * t_vid * out_frame_elems..][..t_vid * out_frame_elems];
                        let chunk = out_frame_cursor..out_frame_cursor + chunk_frames;
                        Self::hand_over_chunk(
                            &self.scratch,
                            [off_vid_nthwc, off_out],
                            video,
                            [self.image_channels, t_vid, h_dec, w_dec, p],
                            chunk,
                            stream,
                        )?;
                    }
                    out_frame_cursor += chunk_frames;
                }
            } else {
                // `vae.py:491-511`: `iter_ = 1 + (t_lat - 1).div_ceil(2)` (chunk 0: 1 frame, chunks 1..: up to 2 frames)
                let iter_count = if t_lat <= 1 {
                    1
                } else {
                    1 + (t_lat - 1).div_ceil(2)
                };
                let backend = Arc::clone(&self.backend);
                let ops = match &self.decoder.stages {
                    WanDecoderStages::Wan21(o) => o.clone(),
                    _ => unreachable!(),
                };
                let dec_conv1 = self.decoder.conv1.clone();
                let dec_mid0 = self.decoder.mid_res0.clone();
                let dec_mida = self.decoder.mid_attn.clone();
                let dec_mid2 = self.decoder.mid_res2.clone();
                let dec_hg = self.decoder.head_gamma_f32_off;
                let dec_hc = self.decoder.head_conv.clone();
                let mut caches = CausalCaches {
                    slots: &mut self.caches[..],
                    host: host.as_mut().map(|memory| (memory, &self.scratch)),
                };
                let mut caches_opt = use_dec_caches.then_some(&mut caches);

                let mut out_frame_cursor = 0usize;
                let z_frame_bytes = h_lat * w_lat * self.z_dim * 2;
                let mid_buf0 = s_base.add(off_mid_buf) as *mut c_void;
                let at = |offset: usize| s_base.add(offset) as *mut c_void;
                let depths: Vec<[*mut c_void; 2]> =
                    std::iter::once([off_buf_pool, off_buf_pool + per_level_bytes])
                        .chain(off_deeper.iter().map(|&[first, second, _]| [first, second]))
                        .map(|[first, second]| [at(first), at(second)])
                        .collect();
                let tmp_a = s_base.add(off_tmp_a) as *mut c_void;
                let tmp_b = s_base.add(off_tmp_b) as *mut c_void;
                let im2col = s_base.add(off_im2col) as *mut c_void;
                let together = if way.by_frame { 1 } else { 2 };

                for i in 0..iter_count {
                    let (f_start, f_end) = if i == 0 {
                        (0, 1)
                    } else {
                        let s = 1 + 2 * (i - 1);
                        (s, (s + 2).min(t_lat))
                    };
                    if f_start >= f_end {
                        break;
                    }
                    let chunk_t = f_end - f_start;
                    let x_chunk =
                        s_base.add(off_z_conv2 + f_start * z_frame_bytes) as *const c_void;
                    let mut c_idx = 0usize;
                    // The frame of the device's video buffer the chunk's first goes to.
                    let held_at = if streamed { 0 } else { out_frame_cursor };
                    let mut held_cursor = held_at;

                    Self::exec_cached_conv3d(
                        &backend,
                        &dec_conv1,
                        w_base,
                        x_chunk,
                        chunk_t,
                        h_lat,
                        w_lat,
                        im2col,
                        mid_buf0,
                        std::ptr::null(),
                        0.0,
                        caches_opt.as_deref_mut(),
                        &mut c_idx,
                        false,
                    )?;
                    Self::exec_resblock(
                        &backend,
                        &dec_mid0,
                        w_base,
                        mid_buf0,
                        tmp_a,
                        tmp_b,
                        im2col,
                        s_base.add(off_buf_pool) as *mut c_void,
                        chunk_t,
                        h_lat,
                        w_lat,
                        caches_opt.as_deref_mut(),
                        &mut c_idx,
                        false,
                    )?;
                    Self::exec_attn(
                        &backend,
                        &dec_mida,
                        w_base,
                        s_base.add(off_buf_pool) as *mut c_void,
                        tmp_a,
                        s_base.add(off_q) as *mut c_void,
                        s_base.add(off_k) as *mut c_void,
                        s_base.add(off_vt) as *mut c_void,
                        s_base.add(off_scores) as *mut c_void,
                        chunk_t,
                        h_lat,
                        w_lat,
                    )?;
                    Self::exec_resblock(
                        &backend,
                        &dec_mid2,
                        w_base,
                        s_base.add(off_buf_pool) as *const c_void,
                        tmp_a,
                        tmp_b,
                        im2col,
                        mid_buf0,
                        chunk_t,
                        h_lat,
                        w_lat,
                        caches_opt.as_deref_mut(),
                        &mut c_idx,
                        false,
                    )?;

                    // All rows at once write the chunk's frames where they are held. A
                    // band of rows writes its pixels to their own buffer, and the rows
                    // kept of them go to their place in the image.
                    let bands = match way.bands {
                        1 => vec![[0, 0, h_lat, h_lat]],
                        count => {
                            let halo = self.decoder.wan21_band_halo(&ops).unwrap_or(0);
                            row_bands(h_lat, count, halo)
                        }
                    };
                    let scale = self.spatial_upscale_factor;
                    let latent_row = w_lat * dec_mid2.out_dim * 2;
                    let pixel_row = w_dec * dec_out_c * 2;
                    for [from, kept_from, kept_to, to] in bands {
                        let banded = way.bands > 1;
                        let mut band_cursor = 0;
                        Self::run_wan21_up_recursive(
                            &backend,
                            &ops,
                            dec_hg,
                            &dec_hc,
                            w_base,
                            0,
                            (mid_buf0 as *const u8).add(from * latent_row) as *const c_void,
                            chunk_t,
                            to - from,
                            w_lat,
                            &depths,
                            0,
                            0,
                            together,
                            tmp_a,
                            tmp_b,
                            s_base.add(off_q) as *mut c_void,
                            s_base.add(off_k) as *mut c_void,
                            s_base.add(off_vt) as *mut c_void,
                            s_base.add(off_scores) as *mut c_void,
                            im2col,
                            caches_opt.as_deref_mut(),
                            c_idx,
                            s_base.add(if banded { off_band_pixels } else { off_vid_nthwc }),
                            if banded { &mut band_cursor } else { &mut held_cursor },
                            (to - from) * scale,
                            w_dec,
                            dec_out_c,
                        )?;
                        if banded {
                            dinkster_hal::d2d_copy_async(
                                s_base.add(
                                    off_vid_nthwc
                                        + (held_cursor * h_dec + kept_from * scale) * pixel_row,
                                ) as *mut c_void,
                                s_base.add(off_band_pixels + (kept_from - from) * scale * pixel_row)
                                    as *const c_void,
                                (kept_to - kept_from) * scale * pixel_row,
                                stream,
                            )?;
                            if kept_to == h_lat {
                                held_cursor += band_cursor;
                            }
                        }
                    }
                    let chunk_frames = held_cursor - held_at;
                    if let (true, Decoded::Host(out)) = (streamed, &mut decoded) {
                        let video = &mut out[bi * t_vid * out_frame_elems..][..t_vid * out_frame_elems];
                        let chunk = out_frame_cursor..out_frame_cursor + chunk_frames;
                        Self::hand_over_chunk(
                            &self.scratch,
                            [off_vid_nthwc, off_out],
                            video,
                            [self.image_channels, t_vid, h_dec, w_dec, p],
                            chunk,
                            stream,
                        )?;
                    }
                    out_frame_cursor += chunk_frames;
                }
            }

            if streamed {
                continue;
            }
            // Unpatchify `[1, t_vid, h_dec, w_dec, dec_out_c]` -> `[1, 3, t_vid, h_vid, w_vid]`.
            let (out_bi_dev, out_code) = match &decoded {
                Decoded::Device(out_dev, dtype) => {
                    let batch_bytes = t_vid * out_frame_elems * dtype.byte_size();
                    ((*out_dev as *mut u8).add(bi * batch_bytes) as *mut c_void, code(*dtype))
                }
                Decoded::Host(_) => (s_base.add(off_out) as *mut c_void, 0),
            };
            dk_wan_nthwc_unpatchify_to_ncthw(
                s_base.add(off_vid_nthwc) as *const c_void,
                out_bi_dev,
                1,
                self.image_channels as i32,
                t_vid as i32,
                h_dec as i32,
                w_dec as i32,
                p as i32,
                out_code,
                stream,
            );
            if let Decoded::Host(out) = &mut decoded {
                let video = &mut out[bi * t_vid * out_frame_elems..][..t_vid * out_frame_elems];
                self.scratch.copy_to_host_async(off_out, bytemuck::cast_slice_mut(video), stream)?;
            }
        }
        host.map_or(Ok(()), dinkster_hal::HostWorkspace::finish)
    }

    /// Encodes 5D RGB video `[b, 3, t_vid, h_vid, w_vid]` (`in_dtype`, `t_vid = 4*N + 1`) into
    /// posterior mean `mu` `[b, z_dim, t_lat, h_lat, w_lat]` (`out_dtype`), where `t_lat = 1 + (t_vid - 1) / 4`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_device(
        &mut self,
        x_dev: *const c_void,
        in_dtype: DType,
        out_mu_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        t_vid_raw: usize,
        h_vid: usize,
        w_vid: usize,
    ) -> Result<()> {
        let result = self.encode_inner(
            x_dev, in_dtype, out_mu_dev, out_dtype, b, t_vid_raw, h_vid, w_vid,
        );
        self.leave_idle();
        result
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_inner(
        &mut self,
        x_dev: *const c_void,
        in_dtype: DType,
        out_mu_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        t_vid_raw: usize,
        h_vid: usize,
        w_vid: usize,
    ) -> Result<()> {
        let (enc, enc_conv1) = {
            let encoder = self.encoder()?;
            (encoder.spec.clone(), encoder.conv1.clone())
        };
        let p = self.patch_size;
        let sp_up = self.spatial_upscale_factor;
        if h_vid % (sp_up * p) != 0 || w_vid % (sp_up * p) != 0 {
            bail!(
                "WanVaeEngine::encode_device requires h_vid ({h_vid}), w_vid ({w_vid}) divisible by {}",
                sp_up * p
            );
        }
        let t_vid = 1 + ((t_vid_raw.saturating_sub(1)) / 4) * 4;
        let t_lat = 1 + (t_vid - 1) / 4;
        let h_p = h_vid / p;
        let w_p = w_vid / p;
        let h_lat = h_p / sp_up;
        let w_lat = w_p / sp_up;
        let enc_in_c = self.image_channels * p * p;
        let peak_enc_hw_ch = {
            let mut ch =
                (h_p * w_p * enc_in_c.max(enc.conv1.c_out)).max(h_lat * w_lat * enc.max_channels);
            let mut cur_h = h_p;
            let mut cur_w = w_p;
            match &enc.stages {
                WanEncoderStages::Wan22(stages) => {
                    for stg in stages {
                        for rb in &stg.res_blocks {
                            ch = ch.max(cur_h * cur_w * rb.in_dim.max(rb.out_dim));
                        }
                        if let Some(ref rs) = stg.resample {
                            ch = ch.max(cur_h * cur_w * rs.conv2d.c_in);
                            cur_h /= 2;
                            cur_w /= 2;
                            ch = ch.max(cur_h * cur_w * rs.conv2d.c_out);
                        }
                    }
                }
                WanEncoderStages::Wan21(ops) => {
                    for op in ops {
                        match op {
                            Wan21OpSpec::Res(rb) => {
                                ch = ch.max(cur_h * cur_w * rb.in_dim.max(rb.out_dim));
                            }
                            Wan21OpSpec::Attn(ab) => {
                                ch = ch.max(cur_h * cur_w * ab.dim);
                            }
                            Wan21OpSpec::Resample(rs) => {
                                ch = ch.max(cur_h * cur_w * rs.conv2d.c_in);
                                cur_h /= 2;
                                cur_w /= 2;
                                ch = ch.max(cur_h * cur_w * rs.conv2d.c_out);
                            }
                        }
                    }
                }
            }
            ch.max(h_lat * w_lat * enc.mid_res0.out_dim.max(enc.head_conv.c_out))
        };
        let mid_s = h_lat * w_lat;
        let mid_c = enc.mid_attn.dim;

        let max_chunk_t = if t_vid == 1 {
            1
        } else if self.is_wan22 {
            4
        } else {
            2
        };
        let max_chunk_elems =
            (max_chunk_t * peak_enc_hw_ch).max(t_lat * h_lat * w_lat * (2 * self.z_dim));
        let align = |v: usize| (v + 255) & !255;

        let mut cur = 0usize;
        let off_in_nthwc = cur;
        cur += align(t_vid * h_p * w_p * enc_in_c * 2);
        let off_enc_out = cur;
        cur += align(t_lat * h_lat * w_lat * (2 * self.z_dim) * 2);
        let off_conv1_out = cur;
        cur += align(t_lat * h_lat * w_lat * (2 * self.z_dim) * 2);
        let off_mu_nthwc = cur;
        cur += align(t_lat * h_lat * w_lat * self.z_dim * 2);

        let per_buf = align(max_chunk_elems * 2);
        let off_buf0 = cur;
        cur += per_buf;
        let off_buf1 = cur;
        cur += per_buf;
        let off_buf_copy = cur;
        cur += per_buf;
        let off_tmp_a = cur;
        cur += per_buf;
        let off_tmp_b = cur;
        cur += per_buf;

        let off_q = cur;
        cur += align(4 * mid_s * mid_c * 2);
        let off_k = cur;
        cur += align(4 * mid_s * mid_c * 2);
        let off_vt = cur;
        cur += align(mid_s * mid_c * 2);
        let off_scores = cur;
        cur += align(4 * mid_s * mid_c * 2) + align(1024 * mid_s.max(64) * 2);
        let off_im2col = cur;
        cur += align(IM2COL_TILE_CAP_BYTES);

        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.encoder.as_ref().unwrap().weights.hold_all()?;
        self.scratch.fit(cur)?;
        let s_base = self.scratch.ptr_offset(0) as *mut u8;
        let w_base = weights[0] as *const u8;
        let stream = self.backend.compute_stream();

        let in_code = match in_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        let x_batch_bytes = self.image_channels * t_vid_raw * h_vid * w_vid * in_dtype.byte_size();
        let mu_batch_bytes = self.z_dim * t_lat * h_lat * w_lat * out_dtype.byte_size();

        for bi in 0..b {
            let x_bi_dev = (x_dev as *const u8).add(bi * x_batch_bytes) as *const c_void;
            let mu_bi_dev = (out_mu_dev as *mut u8).add(bi * mu_batch_bytes) as *mut c_void;

            //Note: if `t_vid < t_vid_raw`, `wan_ncthw_to_nthwc_patchify_bf16` only works when channel stride in `src` has `t_vid_raw` frames!
            //When `t_vid == t_vid_raw` (standard `4N + 1`), patchify directly!
            if t_vid != t_vid_raw {
                bail!("WanVaeEngine::encode_device expects t_vid = 4*N + 1 (got {t_vid_raw})");
            }
            dk_wan_ncthw_to_nthwc_patchify_bf16(
                x_bi_dev,
                s_base.add(off_in_nthwc) as *mut c_void,
                1,
                self.image_channels as i32,
                t_vid as i32,
                h_vid as i32,
                w_vid as i32,
                p as i32,
                in_code,
                stream,
            );

            let chunk_step = if self.is_wan22 { 4usize } else { 2usize };
            let iter_count = 1 + (t_vid - 1) / chunk_step;
            let use_caches = iter_count > 1;
            let is_wan22 = self.is_wan22;
            let z_dim = self.z_dim;
            if use_caches {
                self.start_caches(enc.num_cache_slots, !is_wan22);
            }
            let backend = Arc::clone(&self.backend);
            let mut caches = CausalCaches { slots: &mut self.caches[..], host: None };
            let mut caches_opt = use_caches.then_some(&mut caches);

            let in_frame_bytes = h_p * w_p * enc_in_c * 2;
            let enc_out_frame_bytes = h_lat * w_lat * (2 * z_dim) * 2;
            let mut lat_cursor = 0usize;

            let buf0 = s_base.add(off_buf0) as *mut c_void;
            let buf1 = s_base.add(off_buf1) as *mut c_void;
            let buf_copy = s_base.add(off_buf_copy) as *mut c_void;
            let tmp_a = s_base.add(off_tmp_a) as *mut c_void;
            let tmp_b = s_base.add(off_tmp_b) as *mut c_void;
            let im2col = s_base.add(off_im2col) as *mut c_void;

            for i in 0..iter_count {
                let (f_start, f_end) = if i == 0 {
                    (0, 1)
                } else {
                    let s = 1 + chunk_step * (i - 1);
                    (s, s + chunk_step)
                };
                let mut cur_t = f_end - f_start;
                let mut cur_h = h_p;
                let mut cur_w = w_p;
                let x_chunk = s_base.add(off_in_nthwc + f_start * in_frame_bytes) as *const c_void;
                let mut c_idx = 0usize;
                let final_chunk = i + 1 == iter_count;

                Self::exec_cached_conv3d(
                    &backend,
                    &enc.conv1,
                    w_base,
                    x_chunk,
                    cur_t,
                    cur_h,
                    cur_w,
                    im2col,
                    buf0,
                    std::ptr::null(),
                    0.0,
                    caches_opt.as_deref_mut(),
                    &mut c_idx,
                    is_wan22,
                )?;

                let mut cur_in = buf0;
                let mut cur_out = buf1;
                let mut deferred_abort = false;

                match &enc.stages {
                    WanEncoderStages::Wan22(stages) => {
                        for stg in stages {
                            let stg_in_t = cur_t;
                            let stg_in_h = cur_h;
                            let stg_in_w = cur_w;
                            dinkster_hal::d2d_copy_async(
                                buf_copy,
                                cur_in,
                                stg_in_t * stg_in_h * stg_in_w * stg.in_dim * 2,
                                stream,
                            )?;
                            for rb in &stg.res_blocks {
                                Self::exec_resblock(
                                    &backend,
                                    rb,
                                    w_base,
                                    cur_in,
                                    tmp_a,
                                    tmp_b,
                                    im2col,
                                    cur_out,
                                    cur_t,
                                    cur_h,
                                    cur_w,
                                    caches_opt.as_deref_mut(),
                                    &mut c_idx,
                                    true,
                                )?;
                                std::mem::swap(&mut cur_in, &mut cur_out);
                            }
                            if let Some(ref rs) = stg.resample {
                                let (nt, nh, nw) = Self::exec_resample_down(
                                    &backend,
                                    rs,
                                    w_base,
                                    cur_in,
                                    tmp_a,
                                    im2col,
                                    cur_out,
                                    cur_t,
                                    cur_h,
                                    cur_w,
                                    caches_opt.as_deref_mut(),
                                    &mut c_idx,
                                    true,
                                    final_chunk,
                                )?
                                .unwrap();
                                std::mem::swap(&mut cur_in, &mut cur_out);
                                cur_t = nt;
                                cur_h = nh;
                                cur_w = nw;
                            }
                            dk_wan_avg_down_3d_bf16(
                                buf_copy,
                                cur_in,
                                1,
                                stg_in_t as i32,
                                stg_in_h as i32,
                                stg_in_w as i32,
                                stg.in_dim as i32,
                                stg.out_dim as i32,
                                stg.avg_down.0 as i32,
                                stg.avg_down.1 as i32,
                                1, // add_to_dst = 1!
                                stream,
                            );
                        }
                    }
                    WanEncoderStages::Wan21(ops) => {
                        for op in ops {
                            match op {
                                Wan21OpSpec::Res(rb) => {
                                    Self::exec_resblock(
                                        &backend,
                                        rb,
                                        w_base,
                                        cur_in,
                                        tmp_a,
                                        tmp_b,
                                        im2col,
                                        cur_out,
                                        cur_t,
                                        cur_h,
                                        cur_w,
                                        caches_opt.as_deref_mut(),
                                        &mut c_idx,
                                        false,
                                    )?;
                                    std::mem::swap(&mut cur_in, &mut cur_out);
                                }
                                Wan21OpSpec::Attn(ab) => {
                                    Self::exec_attn(
                                        &backend,
                                        ab,
                                        w_base,
                                        cur_in,
                                        tmp_a,
                                        s_base.add(off_q) as *mut c_void,
                                        s_base.add(off_k) as *mut c_void,
                                        s_base.add(off_vt) as *mut c_void,
                                        s_base.add(off_scores) as *mut c_void,
                                        cur_t,
                                        cur_h,
                                        cur_w,
                                    )?;
                                }
                                Wan21OpSpec::Resample(rs) => {
                                    if let Some((nt, nh, nw)) = Self::exec_resample_down(
                                        &backend,
                                        rs,
                                        w_base,
                                        cur_in,
                                        tmp_a,
                                        im2col,
                                        cur_out,
                                        cur_t,
                                        cur_h,
                                        cur_w,
                                        caches_opt.as_deref_mut(),
                                        &mut c_idx,
                                        false,
                                        final_chunk,
                                    )? {
                                        std::mem::swap(&mut cur_in, &mut cur_out);
                                        cur_t = nt;
                                        cur_h = nh;
                                        cur_w = nw;
                                    } else {
                                        deferred_abort = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if deferred_abort {
                    continue;
                }

                // Middle + Head
                Self::exec_resblock(
                    &backend,
                    &enc.mid_res0,
                    w_base,
                    cur_in,
                    tmp_a,
                    tmp_b,
                    im2col,
                    cur_out,
                    cur_t,
                    cur_h,
                    cur_w,
                    caches_opt.as_deref_mut(),
                    &mut c_idx,
                    is_wan22,
                )?;
                std::mem::swap(&mut cur_in, &mut cur_out);
                Self::exec_attn(
                    &backend,
                    &enc.mid_attn,
                    w_base,
                    cur_in,
                    tmp_a,
                    s_base.add(off_q) as *mut c_void,
                    s_base.add(off_k) as *mut c_void,
                    s_base.add(off_vt) as *mut c_void,
                    s_base.add(off_scores) as *mut c_void,
                    cur_t,
                    cur_h,
                    cur_w,
                )?;
                Self::exec_resblock(
                    &backend,
                    &enc.mid_res2,
                    w_base,
                    cur_in,
                    tmp_a,
                    tmp_b,
                    im2col,
                    cur_out,
                    cur_t,
                    cur_h,
                    cur_w,
                    caches_opt.as_deref_mut(),
                    &mut c_idx,
                    is_wan22,
                )?;
                std::mem::swap(&mut cur_in, &mut cur_out);

                dk_wan_rms_norm_nthwc_bf16(
                    cur_in,
                    w_base.add(enc.head_gamma_f32_off) as *const f32,
                    tmp_a,
                    (cur_t * cur_h * cur_w) as i64,
                    enc.head_conv.c_in as i32,
                    1,
                    stream,
                );
                Self::exec_cached_conv3d(
                    &backend,
                    &enc.head_conv,
                    w_base,
                    tmp_a,
                    cur_t,
                    cur_h,
                    cur_w,
                    im2col,
                    s_base.add(off_enc_out + lat_cursor * enc_out_frame_bytes) as *mut c_void,
                    std::ptr::null(),
                    0.0,
                    caches_opt.as_deref_mut(),
                    &mut c_idx,
                    is_wan22,
                )?;
                lat_cursor += cur_t;
            }

            // `mu, log_var = self.conv1(out).chunk(2, dim=1)` -> extract `mu` (`0..z_dim`)
            CausalConv3dSpec::exec_causal_conv3d_raw(
                &self.backend,
                &enc_conv1,
                w_base,
                s_base.add(off_enc_out) as *const c_void,
                t_lat,
                std::ptr::null(),
                0,
                0,
                im2col,
                s_base.add(off_conv1_out) as *mut c_void,
                std::ptr::null(),
                0.0,
                h_lat,
                w_lat,
                t_lat,
                h_lat,
                w_lat,
                1,
                1,
                1,
                0,
                0,
            )?;
            let total_lat_voxels = t_lat * h_lat * w_lat;
            dinkster_kernels::dk_copy_2d_strided_bf16(
                s_base.add(off_conv1_out) as *const c_void,
                (total_lat_voxels * 2 * self.z_dim) as i64,
                (2 * self.z_dim) as i64,
                s_base.add(off_mu_nthwc) as *mut c_void,
                (total_lat_voxels * self.z_dim) as i64,
                self.z_dim as i64,
                1,
                total_lat_voxels as i32,
                self.z_dim as i32,
                stream,
            );
            dk_wan_nthwc_unpatchify_to_ncthw(
                s_base.add(off_mu_nthwc) as *const c_void,
                mu_bi_dev,
                1,
                self.z_dim as i32,
                t_lat as i32,
                h_lat as i32,
                w_lat as i32,
                1,
                out_code,
                stream,
            );
        }
        Ok(())
    }

    pub fn decode_host_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        let [_, t_vid, h_vid, w_vid] = self.decoded_shape(t_lat, h_lat, w_lat);
        let mut out = vec![0.0f32; b * self.image_channels * t_vid * h_vid * w_vid];
        self.decode_host_into_f32(z_bcthw, b, t_lat, h_lat, w_lat, &mut out)?;
        Ok(out)
    }

    /// The `[channels, frames, height, width]` a `[t_lat, h_lat, w_lat]` latent decodes to.
    pub fn decoded_shape(&self, t_lat: usize, h_lat: usize, w_lat: usize) -> [usize; 4] {
        let t_vid = if t_lat == 1 { 1 } else { 1 + 4 * (t_lat - 1) };
        let sp = self.spatial_scale_factor();
        [self.image_channels, t_vid, h_lat * sp, w_lat * sp]
    }

    /// `decode_host_f32` into pixels the caller owns.
    pub fn decode_host_into_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let expected = b * self.z_dim * t_lat * h_lat * w_lat;
        if z_bcthw.len() != expected {
            bail!("z len {} != expected {}", z_bcthw.len(), expected);
        }
        let [channels, t_vid, h_vid, w_vid] = self.decoded_shape(t_lat, h_lat, w_lat);
        let out_elems = b * channels * t_vid * h_vid * w_vid;
        if out.len() != out_elems {
            bail!("decoded pixels len {} != expected {}", out.len(), out_elems);
        }

        let result = unsafe {
            self.decode_inner(Latents::Host(z_bcthw), Decoded::Host(out), b, t_lat, h_lat, w_lat)
        };
        // The copies to `out` are queued behind the decode.
        let finished = self.backend.sync_compute();
        self.leave_idle();
        result.and(finished)
    }

    /// Overlap-feathered 3D tiled decode (`tile = (tile_t, tile_h, tile_w)` in latent space,
    /// defaults `(999, 32, 32)`, `overlap = (1, 8, 8)`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_tiled_3d_f32(
        &mut self,
        z_bcthw: &[f32],
        b: usize,
        t_lat: usize,
        h_lat: usize,
        w_lat: usize,
        tile_t: usize,
        tile_h: usize,
        tile_w: usize,
        overlap_t: usize,
        overlap_h: usize,
        overlap_w: usize,
    ) -> Result<Vec<f32>> {
        let sp = self.spatial_scale_factor();
        let t_vid = if t_lat == 1 { 1 } else { 1 + 4 * (t_lat - 1) };
        let out_c = self.image_channels;
        crate::tiled_nd::tiled_scale_multidim_f32(
            z_bcthw,
            &[b, self.z_dim, t_lat, h_lat, w_lat],
            &[t_vid, h_lat * sp, w_lat * sp],
            out_c,
            &[tile_t.max(1), tile_h.max(4), tile_w.max(4)],
            &[overlap_t, overlap_h, overlap_w],
            &[if t_lat == 1 { 1.0 } else { 4.0 }, sp as f64, sp as f64],
            |tile_in, t_sh| {
                let (tb, _, tt, th, tw) = (t_sh[0], t_sh[1], t_sh[2], t_sh[3], t_sh[4]);
                let to = if tt == 1 { 1 } else { 1 + 4 * (tt - 1) };
                let out = self.decode_host_f32(tile_in, tb, tt, th, tw)?;
                Ok((out, vec![to, th * sp, tw * sp]))
            },
        )
    }

    /// Overlap-feathered 3D tiled encode (`tile_px = (9999, 512, 512)`, `overlap_px = (4, 64, 64)`).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tiled_3d_f32(
        &mut self,
        x_bcthw: &[f32],
        b: usize,
        t_vid: usize,
        h_vid: usize,
        w_vid: usize,
        tile_t_px: usize,
        tile_h_px: usize,
        tile_w_px: usize,
        overlap_t_px: usize,
        overlap_h_px: usize,
        overlap_w_px: usize,
    ) -> Result<Vec<f32>> {
        let sp = self.spatial_scale_factor();
        let t_eff = 1 + ((t_vid.saturating_sub(1)) / 4) * 4;
        let t_lat = 1 + (t_eff - 1) / 4;
        let h_lat = h_vid / sp;
        let w_lat = w_vid / sp;
        let z_dim = self.z_dim;
        let th = ((tile_h_px / sp).max(4)) * sp;
        let tw = ((tile_w_px / sp).max(4)) * sp;
        let oh = ((overlap_h_px / sp).max(1)) * sp;
        let ow = ((overlap_w_px / sp).max(1)) * sp;
        let tt = if tile_t_px >= t_vid {
            t_vid
        } else {
            1 + ((tile_t_px.saturating_sub(1)) / 4).max(1) * 4
        };
        let ot = if tile_t_px >= t_vid {
            0
        } else {
            ((overlap_t_px / 4).max(1)) * 4
        };
        crate::tiled_nd::tiled_scale_multidim_f32(
            x_bcthw,
            &[b, self.image_channels, t_vid, h_vid, w_vid],
            &[t_lat, h_lat, w_lat],
            z_dim,
            &[tt, th, tw],
            &[ot, oh, ow],
            &[
                if t_vid == 1 { 1.0 } else { 0.25 },
                1.0 / (sp as f64),
                1.0 / (sp as f64),
            ],
            |tile_in, t_sh| {
                let (tb, _, ttv, thv, twv) = (t_sh[0], t_sh[1], t_sh[2], t_sh[3], t_sh[4]);
                let tl = 1 + (ttv.saturating_sub(1)) / 4;
                let out = self.encode_host_f32(tile_in, tb, ttv, thv, twv)?;
                Ok((out, vec![tl, thv / sp, twv / sp]))
            },
        )
    }

    pub fn encode_host_f32(
        &mut self,
        x_bcthw: &[f32],
        b: usize,
        t_vid: usize,
        h_vid: usize,
        w_vid: usize,
    ) -> Result<Vec<f32>> {
        let expected = b * self.image_channels * t_vid * h_vid * w_vid;
        if x_bcthw.len() != expected {
            bail!("x len {} != expected {}", x_bcthw.len(), expected);
        }
        let t_eff = 1 + ((t_vid.saturating_sub(1)) / 4) * 4;
        let t_lat = 1 + (t_eff - 1) / 4;
        let sp = self.spatial_scale_factor();
        let h_lat = h_vid / sp;
        let w_lat = w_vid / sp;
        let out_elems = b * self.z_dim * t_lat * h_lat * w_lat;

        // The pixels and the latent share one workspace for the call.
        let stream = self.backend.compute_stream();
        let off_out = (expected * 4).max(256).next_multiple_of(256);
        let io = ManagedWorkspace::with_bytes(&self.backend, off_out + (out_elems * 4).max(256))?;
        io.copy_from_host_async(0, bytemuck::cast_slice(x_bcthw), stream)?;
        unsafe {
            self.encode_device(
                io.as_ptr(),
                DType::F32,
                io.ptr_offset(off_out),
                DType::F32,
                b,
                t_vid,
                h_vid,
                w_vid,
            )?;
        }
        self.backend.sync_compute()?;
        io.download_vec::<f32>(off_out, out_elems)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "wan_vae",
            self.weight_bytes + self.encoder.as_ref().map_or(0, |encoder| encoder.weight_bytes),
            scratch_estimate_bytes,
            Vec::new(),
        )
    }
}

impl ParkableStage for WanVaeEngine {
    fn stage_name(&self) -> &str {
        "wan_vae"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
            && self.encoder.as_ref().is_none_or(|encoder| encoder.weights.is_parked())
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = self.scratch.release()?;
        for slot in &mut self.caches {
            slot.leave_idle();
            freed += slot.memory.release()?;
        }
        freed += self.weights.park_to_pinned_host()?;
        if let Some(encoder) = &mut self.encoder {
            freed += encoder.weights.park_to_pinned_host()?;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        let mut resumed = self.weights.resume_from_pinned_host(headroom_bytes)?;
        if let Some(encoder) = &mut self.encoder {
            resumed += encoder.weights.resume_from_pinned_host(headroom_bytes)?;
        }
        Ok(resumed)
    }
}
