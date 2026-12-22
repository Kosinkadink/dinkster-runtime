//! MiniMax H3 encodes independent 17-frame clips in overlapping spatial tiles.
//! Keyframes use one temporal position with the same causal front padding.
//!
//! The weights are one block of a `BlockStreamer` in the weight arena and the activations
//! are in a `ManagedWorkspace`.

use crate::autoencoder_kl::{
    exec_conv2d_nhwc_bf16, exec_groupnorm_nhwc_bf16, pack_groupnorm_f32, Conv2dNhwcSpec,
    GroupNormSpec, IM2COL_TILE_CAP_BYTES,
};
use crate::minimax_video_vae::{DEFAULT_H3_LATENTS_MEAN, DEFAULT_H3_LATENTS_STD};
use crate::wan_vae::{pack_causal_conv3d_bf16, CausalConv3dSpec};
use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace};
use dinkster_kernels::{
    dk_cast_bf16_to_f32, dk_cast_f16_to_bf16, dk_cast_f32_to_f16, dk_copy_2d_strided_bf16,
    dk_wan_causal_im2col_3d_slice_bf16,
};
use dinkster_nn::{BlobSink, BlockStreamer, WindowBlobSink};
use dinkster_safetensors::SafetensorsFile;
use half::{bf16, f16};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const GROUPS: usize = 32;
const GROUP_NORM_EPS: f32 = 1e-6;
const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Side of a tile in pixels and the least overlap of neighbouring tiles.
const TILE_SIZE: usize = 256;
const TILE_OVERLAP_MIN: usize = 64;

#[derive(Clone)]
struct ResBlockSpec {
    /// `None` for a block pruned to its shortcut.
    body: Option<(
        GroupNormSpec,
        CausalConv3dSpec,
        GroupNormSpec,
        CausalConv3dSpec,
    )>,
    shortcut: Option<Conv2dNhwcSpec>,
}

#[derive(Clone)]
enum Layer {
    Res(ResBlockSpec),
    /// A stride-2 convolution over an input padded on the bottom and right.
    Down(CausalConv3dSpec, usize),
}

#[derive(Clone)]
struct EncoderSpec {
    rgb_weights_f16: usize,
    rgb_bias_f16: Option<usize>,
    rgb_channels: usize,
    rgb_taps: usize,
    layers: Vec<Layer>,
    norm_out: GroupNormSpec,
    conv_out: CausalConv3dSpec,
    quant: Conv2dNhwcSpec,
    /// Pixels per latent position along a side.
    ratio: usize,
}

impl EncoderSpec {
    /// Frames left of `frames` after the temporal strides.
    fn output_frames(&self, frames: usize) -> usize {
        self.layers.iter().fold(frames, |n, layer| match layer {
            Layer::Down(_, stride) => n.div_ceil(*stride),
            Layer::Res(_) => n,
        })
    }

    /// The most 16-bit values any activation holds while `frames` frames of `rows` by
    /// `cols` pixels are encoded: every layer's output, and every convolution's input with
    /// its reflected border.
    fn widest_activation(&self, frames: usize, rows: usize, cols: usize) -> usize {
        let (mut n, mut rows, mut cols) = (frames, rows, cols);
        let mut most = (n * (rows + 2) * (cols + 2) * 3).max(n * rows * cols * self.rgb_channels);
        for layer in &self.layers {
            match layer {
                Layer::Res(block) => {
                    if let Some(sc) = &block.shortcut {
                        most = most.max(n * rows * cols * sc.c_out);
                    }
                    if let Some((_, conv1, _, conv2)) = &block.body {
                        let widest_input = conv1.c_in.max(conv2.c_in);
                        most = most
                            .max(n * (rows + 2) * (cols + 2) * widest_input)
                            .max(n * rows * cols * conv1.c_out.max(conv2.c_out));
                    }
                }
                Layer::Down(conv, stride) => {
                    most = most.max(n * (rows + 1) * (cols + 1) * conv.c_in);
                    n = n.div_ceil(*stride);
                    rows /= 2;
                    cols /= 2;
                    most = most.max(n * rows * cols * conv.c_out);
                }
            }
        }
        most.max(n * (rows + 2) * (cols + 2) * self.conv_out.c_in)
            .max(n * rows * cols * self.conv_out.c_out.max(self.quant.c_out))
    }
}

/// Packs RGB and pointwise projections as `[c_out, kt, kh, kw, c_in]`.
fn pack_weights(
    st: &SafetensorsFile,
    prefix: &str,
    b: &mut impl BlobSink,
    encode: impl Fn(f32) -> u16,
) -> Result<(usize, [usize; 5])> {
    let w_key = format!("{prefix}.weight");
    let shape = st.meta(&w_key)?.shape.clone();
    let [c_out, c_in, kt, kh, kw] = shape[..] else {
        bail!("{w_key} is not a 3D convolution: {shape:?}");
    };
    let area = kt * kh * kw;
    let offset = b.push_made(c_out * area * c_in * 2, || -> Result<Vec<u8>> {
        let w = st.read_f32_vec(&w_key)?;
        let mut out = vec![0u8; c_out * area * c_in * 2];
        for co in 0..c_out {
            for ci in 0..c_in {
                let src = &w[(co * c_in + ci) * area..][..area];
                for (k, v) in src.iter().enumerate() {
                    let at = ((co * area + k) * c_in + ci) * 2;
                    out[at..at + 2].copy_from_slice(&encode(*v).to_le_bytes());
                }
            }
        }
        Ok(out)
    })?;
    Ok((offset, [c_out, kt, kh, kw, c_in]))
}

fn pack_pointwise(
    st: &SafetensorsFile,
    prefix: &str,
    b: &mut impl BlobSink,
) -> Result<Conv2dNhwcSpec> {
    let (w_bf16_off, [c_out, kt, kh, kw, c_in]) =
        pack_weights(st, prefix, b, |v| bf16::from_f32(v).to_bits())?;
    ensure!(
        (kt, kh, kw) == (1, 1, 1),
        "expected pointwise projection at {prefix}"
    );
    let b_key = format!("{prefix}.bias");
    let bias_f32_off = if st.contains(&b_key) {
        Some(b.push_made(c_out * 4, || {
            st.read_f32_vec(&b_key)
                .map(|v| bytemuck::cast_slice::<f32, u8>(&v).to_vec())
        })?)
    } else {
        None
    };
    Ok(Conv2dNhwcSpec {
        c_in,
        c_out,
        kh,
        kw,
        w_bf16_off,
        bias_f32_off,
    })
}

fn pack_encoder(st: &SafetensorsFile, b: &mut impl BlobSink) -> Result<EncoderSpec> {
    let (rgb_weights_f16, [rgb_channels, rgb_taps, kh, kw, inputs]) =
        pack_weights(st, "encoder.conv_in", b, |v| f16::from_f32(v).to_bits())?;
    ensure!(
        matches!(rgb_taps, 1 | 3) && (kh, kw, inputs) == (3, 3, 3),
        "expected a spatial 3x3 RGB projection with one or three temporal taps"
    );
    let rgb_bias_f16 = if st.contains("encoder.conv_in.bias") {
        Some(b.push_made(rgb_channels * 2, || {
            st.read_f16_bytes("encoder.conv_in.bias")
        })?)
    } else {
        None
    };
    let mut layers = Vec::new();
    let mut ratio = 1usize;
    let mut level = 0;
    while st.contains(&format!("encoder.down.{level}.block.0.conv1.weight"))
        || st.contains(&format!("encoder.down.{level}.block.0.nin_shortcut.weight"))
        || st.contains(&format!("encoder.down.{level}.downsample.conv.weight"))
    {
        let mut i = 0;
        loop {
            let pfx = format!("encoder.down.{level}.block.{i}");
            let has_body = st.contains(&format!("{pfx}.conv1.weight"));
            let has_shortcut = st.contains(&format!("{pfx}.nin_shortcut.weight"));
            if !has_body && !has_shortcut {
                break;
            }
            let body = if has_body {
                Some((
                    pack_groupnorm_f32(st, &format!("{pfx}.norm1"), GROUPS, GROUP_NORM_EPS, b)?,
                    pack_causal_conv3d_bf16(st, &format!("{pfx}.conv1"), b)?,
                    pack_groupnorm_f32(st, &format!("{pfx}.norm2"), GROUPS, GROUP_NORM_EPS, b)?,
                    pack_causal_conv3d_bf16(st, &format!("{pfx}.conv2"), b)?,
                ))
            } else {
                None
            };
            let shortcut = if has_shortcut {
                Some(pack_pointwise(st, &format!("{pfx}.nin_shortcut"), b)?)
            } else {
                None
            };
            layers.push(Layer::Res(ResBlockSpec { body, shortcut }));
            i += 1;
        }
        let down = format!("encoder.down.{level}.downsample.conv");
        if st.contains(&format!("{down}.weight")) {
            let conv = pack_causal_conv3d_bf16(st, &down, b)?;
            layers.push(Layer::Down(
                conv,
                if matches!(level, 1 | 2) { 2 } else { 1 },
            ));
            ratio *= 2;
        }
        level += 1;
    }
    ensure!(
        !layers.is_empty(),
        "the checkpoint has no video VAE encoder"
    );
    let norm_out = pack_groupnorm_f32(st, "encoder.norm_out", GROUPS, GROUP_NORM_EPS, b)?;
    let conv_out = pack_causal_conv3d_bf16(st, "encoder.conv_out", b)?;
    let quant = pack_pointwise(st, "quant_conv", b)?;
    Ok(EncoderSpec {
        rgb_weights_f16,
        rgb_bias_f16,
        rgb_channels,
        rgb_taps,
        layers,
        norm_out,
        conv_out,
        quant,
        ratio,
    })
}

/// Where the tiles along a side of `len` pixels start, their size, and each pair's overlap.
fn split_tiles(len: usize, ratio: usize) -> (Vec<usize>, usize, Vec<usize>) {
    if TILE_SIZE >= len {
        return (vec![0], len, Vec::new());
    }
    let mut n = len.div_ceil(TILE_SIZE);
    let spare = loop {
        let covered = TILE_SIZE * n - TILE_OVERLAP_MIN * (n - 1);
        if covered >= len {
            break covered - len;
        }
        n += 1;
    };
    let mut overlaps = vec![TILE_OVERLAP_MIN; n - 1];
    for i in 0..spare / ratio {
        overlaps[i % (n - 1)] += ratio;
    }
    let mut starts = vec![0usize];
    for o in &overlaps {
        starts.push(starts.last().unwrap() + TILE_SIZE - o);
    }
    (starts, TILE_SIZE, overlaps)
}

/// One tile's latent means, `[channels, rows, cols]`.
#[derive(Clone)]
struct TileLatent {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl TileLatent {
    fn channels(&self) -> usize {
        self.data.len() / (self.rows * self.cols)
    }

    /// `b` with its first `extent` rows cross-faded from the last rows of `a`.
    fn blend_rows(a: &Self, b: &Self, extent: usize) -> Self {
        let extent = extent.min(a.rows).min(b.rows);
        let mut out = b.clone();
        for c in 0..b.channels() {
            for k in 0..extent {
                let wb = k as f32 / extent as f32;
                let ar = (c * a.rows + a.rows - extent + k) * a.cols;
                let br = (c * b.rows + k) * b.cols;
                for x in 0..b.cols {
                    out.data[br + x] = a.data[ar + x] * (1.0 - wb) + b.data[br + x] * wb;
                }
            }
        }
        out
    }

    /// `b` with its first `extent` columns cross-faded from the last columns of `a`.
    fn blend_cols(a: &Self, b: &Self, extent: usize) -> Self {
        let extent = extent.min(a.cols).min(b.cols);
        let mut out = b.clone();
        for c in 0..b.channels() {
            for y in 0..b.rows {
                for k in 0..extent {
                    let wb = k as f32 / extent as f32;
                    let av = a.data[(c * a.rows + y) * a.cols + a.cols - extent + k];
                    let at = (c * b.rows + y) * b.cols + k;
                    out.data[at] = av * (1.0 - wb) + b.data[at] * wb;
                }
            }
        }
        out
    }
}

/// The MiniMax H3 video VAE encoder.
pub struct MiniMaxVideoVaeFrameEncoder {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    ws: ManagedWorkspace,
    spec: EncoderSpec,
    l_mean: Vec<f32>,
    l_std: Vec<f32>,
}

impl MiniMaxVideoVaeFrameEncoder {
    pub fn host_weight_capacity(path: &Path) -> Result<(usize, usize)> {
        let st = SafetensorsFile::open(path)?;
        let mut layout = WindowBlobSink::measure();
        let spec = pack_encoder(&st, &mut layout)?;
        ensure!(
            spec.ratio == 16 && spec.quant.c_out == 48,
            "Expected a MiniMax H3 video VAE"
        );
        let block = crate::host_layout::mapped_blocks(&[layout.next_offset()]);
        Ok((
            block + dinkster_safetensors::OpenFileReadAhead::host_capacity(),
            block,
        ))
    }

    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.weights
            .host_weight_owners()
            .map(|host| host as Arc<_>)
            .collect()
    }

    pub fn load(backend: &Arc<CudaBackend>, vae_ckpt: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(vae_ckpt.as_ref())?;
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
        let mut layout = WindowBlobSink::measure();
        let spec = pack_encoder(&st, &mut layout)?;
        ensure!(
            spec.quant.c_out == 2 * l_mean.len() && l_std.len() == l_mean.len(),
            "the video VAE encoder returns {} channels for a latent of {}",
            spec.quant.c_out,
            l_mean.len()
        );
        let (spec, weights, _) = BlockStreamer::build_checkpoint_block(
            backend,
            &st,
            "minimax_h3.video_frame_encoder",
            layout,
            |st, sw| pack_encoder(st, sw),
        )
        .context("Failed to load the MiniMax H3 video VAE encoder")?;
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            ws: ManagedWorkspace::new(backend),
            spec,
            l_mean,
            l_std,
        })
    }

    /// Device memory the encoder holds now.
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes() + self.ws.mapped_bytes()
    }

    pub fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    /// Where the weights are now. The latent does not depend on it.
    pub fn weight_placement(&self) -> dinkster_nn::WeightPlacement {
        self.weights.placement()
    }

    /// Takes the weights and the workspace off the device; returns the bytes freed. The
    /// next encode puts back what it needs.
    pub fn park_to_host(&mut self) -> Result<usize> {
        Ok(self.ws.release()? + self.weights.park_to_pinned_host()?)
    }

    /// Pixels per latent position along a side.
    pub fn ratio(&self) -> usize {
        self.spec.ratio
    }

    pub fn latent_channels(&self) -> usize {
        self.l_mean.len()
    }

    /// Encodes one frame `[3, height, width]` with values in `[-1, 1]` to its normalized
    /// latent `[latent_channels, height / ratio, width / ratio]`.
    pub fn encode_frame(
        &mut self,
        pixels: &[f32],
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        self.encode_video(pixels, 1, height, width)
    }

    /// `[T,3,H,W]` to `[24,T_lat,H/16,W/16]`. Only the final clip loses its last three ticks.
    pub fn encode_video(
        &mut self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let ratio = self.spec.ratio;
        ensure!(
            frames > 0 && pixels.len() == frames * 3 * height * width,
            "invalid video dimensions"
        );
        ensure!(
            height % ratio == 0 && width % ratio == 0 && height >= ratio && width >= ratio,
            "a frame of {height} by {width} is not a multiple of {ratio} on each side"
        );
        let ticks = if frames == 1 {
            1
        } else {
            frames.div_ceil(17) * 5 - 3
        };
        let plane = (height / ratio) * (width / ratio);
        let mut output = vec![0.; self.latent_channels() * ticks * plane];
        for (i, clip) in pixels.chunks(17 * 3 * height * width).enumerate() {
            let n = if frames == 1 { 1 } else { 17 };
            let keep = (ticks - i * 5).min(5);
            let latent = self.encode_clip(clip, n, height, width)?;
            for (dst, src) in output
                .chunks_exact_mut(ticks * plane)
                .zip(latent.chunks_exact(n.div_ceil(4) * plane))
            {
                dst[i * 5 * plane..][..keep * plane].copy_from_slice(&src[..keep * plane]);
            }
        }
        Ok(output)
    }

    fn encode_clip(
        &mut self,
        pixels: &[f32],
        frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>> {
        let ratio = self.spec.ratio;
        let (ys, th, y_overlap) = split_tiles(height, ratio);
        let (xs, tw, x_overlap) = split_tiles(width, ratio);
        let channels = self.l_mean.len();
        let ticks = frames.div_ceil(4);
        let zc = channels * ticks;
        let (lr, lc) = (th / ratio, tw / ratio);

        let positions: Vec<(usize, usize)> = ys
            .iter()
            .flat_map(|&y| xs.iter().map(move |&x| (y, x)))
            .collect();
        let tile_values = th * tw * 3;
        let mut tiles = vec![0.0f32; frames * tile_values];
        let mut raw = Vec::with_capacity(positions.len());
        let available = pixels.len() / (3 * height * width);
        for (y0, x0) in positions {
            for (t, dst) in tiles.chunks_exact_mut(tile_values).enumerate() {
                let pixels = &pixels[t.min(available - 1) * 3 * height * width..];
                for c in 0..3 {
                    for y in 0..th {
                        let src = &pixels[(c * height + y0 + y) * width + x0..][..tw];
                        for (x, v) in src.iter().enumerate() {
                            dst[(y * tw + x) * 3 + c] =
                                ((v + 1.0) * 0.5 - PIXEL_MEAN[c]) / PIXEL_STD[c];
                        }
                    }
                }
            }

            let src = self.encode_tiles(&tiles, frames, th, tw)?;
            let mut data = vec![0.0f32; zc * lr * lc];
            for p in 0..ticks * lr * lc {
                for c in 0..channels {
                    data[c * ticks * lr * lc + p] = src[p * 2 * channels + c];
                }
            }
            raw.push(TileLatent {
                rows: lr,
                cols: lc,
                data,
            });
        }

        // Each tile is cross-faded with the unblended tile above and the one to its left,
        // then cut where the next tile takes over.
        let (h_lat, w_lat) = (height / ratio, width / ratio);
        let mut out = vec![0.0f32; zc * h_lat * w_lat];
        let mut row_at = 0usize;
        for i in 0..ys.len() {
            let mut col_at = 0usize;
            let keep_rows = if i + 1 < ys.len() {
                lr - y_overlap[i] / ratio
            } else {
                lr
            };
            for j in 0..xs.len() {
                let mut tile = raw[i * xs.len() + j].clone();
                if i > 0 {
                    tile = TileLatent::blend_rows(
                        &raw[(i - 1) * xs.len() + j],
                        &tile,
                        y_overlap[i - 1] / ratio,
                    );
                }
                if j > 0 {
                    tile = TileLatent::blend_cols(
                        &raw[i * xs.len() + j - 1],
                        &tile,
                        x_overlap[j - 1] / ratio,
                    );
                }
                let keep_cols = if j + 1 < xs.len() {
                    lc - x_overlap[j] / ratio
                } else {
                    lc
                };
                for c in 0..zc {
                    for y in 0..keep_rows {
                        let src = &tile.data[(c * lr + y) * lc..][..keep_cols];
                        let dst =
                            &mut out[(c * h_lat + row_at + y) * w_lat + col_at..][..keep_cols];
                        for (d, s) in dst.iter_mut().zip(src) {
                            *d = (s - self.l_mean[c / ticks]) / self.l_std[c / ticks];
                        }
                    }
                }
                col_at += keep_cols;
            }
            ensure!(
                col_at == w_lat,
                "the tiles of a row cover {col_at} of {w_lat} latent columns"
            );
            row_at += keep_rows;
        }
        ensure!(
            row_at == h_lat,
            "the tiles cover {row_at} of {h_lat} latent rows"
        );
        Ok(out)
    }

    /// Run one spatial tile, keeping the temporal dimension intact through both strides.
    fn encode_tiles(
        &mut self,
        tiles: &[f32],
        count: usize,
        th: usize,
        tw: usize,
    ) -> Result<Vec<f32>> {
        if self.weights.is_parked() {
            self.weights.resume_from_pinned_host(0)?;
        }
        let spec = &self.spec;
        let ratio = spec.ratio;
        let out_c = spec.quant.c_out;
        let (lr, lc) = (th / ratio, tw / ratio);
        let align = |x: usize| (x + 255) & !255;
        // Three activations are alive at once: an operation reads one and writes another
        // while a block's input or projection waits to be added to its output.
        let act_values = spec.widest_activation(count, th, tw);
        let act_bytes = align(act_values * 2);
        let f32_in = align(count * th * tw * 3 * 4);
        let f32_out = align(spec.output_frames(count) * lr * lc * out_c * 4);
        let im2col = align(IM2COL_TILE_CAP_BYTES + 4096);

        let held = self.weights.hold_all()?;
        self.ws.fit(3 * act_bytes + f32_in + f32_out + im2col)?;
        let ws = &self.ws;
        let be: &CudaBackend = &self.backend;
        let stream = be.compute_stream();
        let base = held[0] as *const u8;
        let off_in = 3 * act_bytes;
        let off_out = off_in + f32_in;
        let im2col_ptr = ws.ptr_offset(off_out + f32_out);
        let read = |i: usize| ws.ptr_offset(i * act_bytes) as *const c_void;
        // Where an operation writes `values` 16-bit values of activation `i`.
        let write = |i: usize, values: usize| -> Result<*mut c_void> {
            ensure!(
                values <= act_values,
                "an activation of {values} values does not fit the {act_values} planned"
            );
            Ok(ws.ptr_offset(i * act_bytes))
        };

        // `a` holds the running activation; `b` and `c` are the other two.
        let (mut a, mut b, mut c) = (0usize, 1usize, 2usize);
        let mut n = count;
        ws.upload_slice(off_in, tiles, stream)?;
        unsafe {
            dk_cast_f32_to_f16(
                ws.ptr_offset(off_in) as *const f32,
                write(a, n * th * tw * 3)?,
                (n * th * tw * 3) as i64,
                stream,
            );
            let (mut rows, mut cols) = (th, tw);
            // `dst = conv(reflect_pad(src)) + resid` for a 3 by 3 convolution of stride 1.
            // The padded input goes to `padded`, which may not be `src`, `dst` or `resid`.
            let conv3 = |conv: &CausalConv3dSpec,
                         n: usize,
                         src: usize,
                         padded: usize,
                         dst: usize,
                         resid: Option<usize>,
                         rows: usize,
                         cols: usize|
             -> Result<()> {
                reflect_pad(
                    read(src),
                    write(padded, n * (rows + 2) * (cols + 2) * conv.c_in)?,
                    n,
                    rows,
                    cols,
                    conv.c_in,
                    1,
                    stream,
                );
                CausalConv3dSpec::exec_causal_conv3d_raw(
                    be,
                    conv,
                    base,
                    read(padded),
                    n,
                    std::ptr::null(),
                    0,
                    conv.kt - 1,
                    im2col_ptr,
                    write(dst, n * rows * cols * conv.c_out)?,
                    resid.map_or(std::ptr::null(), read),
                    1.0,
                    rows + 2,
                    cols + 2,
                    n,
                    rows,
                    cols,
                    1,
                    1,
                    1,
                    0,
                    0,
                )
            };
            // `dst = project(src)` for a 1 by 1 convolution.
            let pointwise = |conv: &Conv2dNhwcSpec,
                             n: usize,
                             src: usize,
                             dst: usize,
                             rows: usize,
                             cols: usize|
             -> Result<()> {
                exec_conv2d_nhwc_bf16(
                    be,
                    conv,
                    base,
                    read(src),
                    im2col_ptr,
                    write(dst, n * rows * cols * conv.c_out)?,
                    std::ptr::null(),
                    1.0,
                    n,
                    rows,
                    cols,
                    rows,
                    cols,
                    1,
                    1,
                    0,
                    0,
                )
            };
            // `dst = activate(normalize(src))`. The kernel may not write where it reads.
            let norm = |norm: &GroupNormSpec,
                        n: usize,
                        src: usize,
                        dst: usize,
                        channels: usize,
                        rows: usize,
                        cols: usize|
             -> Result<()> {
                exec_groupnorm_nhwc_bf16(
                    be,
                    norm,
                    base,
                    read(src),
                    write(dst, n * rows * cols * channels)?,
                    n,
                    rows * cols,
                    true,
                );
                Ok(())
            };
            // Rounding normalized RGB to BF16 before the first filters loses fine contrast.
            // Padding and im2col only copy 16-bit lanes. Round to BF16 after projection.
            reflect_pad(
                read(a),
                write(b, n * (rows + 2) * (cols + 2) * 3)?,
                n,
                rows,
                cols,
                3,
                1,
                stream,
            );
            let m = rows * cols;
            let projected = write(c, n * m * spec.rgb_channels)? as *mut u8;
            for frame in 0..n {
                dk_wan_causal_im2col_3d_slice_bf16(
                    read(b),
                    n as i32,
                    std::ptr::null(),
                    0,
                    im2col_ptr,
                    (frame * m) as i64,
                    m as i64,
                    (spec.rgb_taps - 1) as i32,
                    (rows + 2) as i32,
                    (cols + 2) as i32,
                    3,
                    n as i32,
                    rows as i32,
                    cols as i32,
                    spec.rgb_taps as i32,
                    3,
                    3,
                    1,
                    1,
                    1,
                    0,
                    0,
                    stream,
                );
                be.gemm_float_raw(
                    im2col_ptr,
                    base.add(spec.rgb_weights_f16).cast(),
                    spec.rgb_bias_f16
                        .map_or(std::ptr::null(), |o| base.add(o).cast()),
                    projected.add(frame * m * spec.rgb_channels * 2).cast(),
                    m,
                    spec.rgb_channels,
                    27 * spec.rgb_taps,
                    DType::F16,
                    1.0,
                    0.0,
                )?;
            }
            dk_cast_f16_to_bf16(
                read(c),
                write(a, n * m * spec.rgb_channels)?,
                (n * m * spec.rgb_channels) as i64,
                stream,
            );
            let mut channels = spec.rgb_channels;
            for layer in &spec.layers {
                match layer {
                    Layer::Res(block) => match (&block.body, &block.shortcut) {
                        (Some((norm1, conv1, norm2, conv2)), shortcut) => {
                            norm(norm1, n, a, b, channels, rows, cols)?;
                            conv3(conv1, n, b, c, b, None, rows, cols)?;
                            match shortcut {
                                // The input is projected once the first convolution has
                                // read it, and then gives its place to the output.
                                Some(sc) => {
                                    pointwise(sc, n, a, c, rows, cols)?;
                                    norm(norm2, n, b, a, conv1.c_out, rows, cols)?;
                                    conv3(conv2, n, a, b, a, Some(c), rows, cols)?;
                                }
                                None => {
                                    norm(norm2, n, b, c, conv1.c_out, rows, cols)?;
                                    conv3(conv2, n, c, b, c, Some(a), rows, cols)?;
                                    std::mem::swap(&mut a, &mut c);
                                }
                            }
                            channels = conv2.c_out;
                        }
                        // A block pruned to its projection: the projection is the output.
                        (None, Some(sc)) => {
                            pointwise(sc, n, a, b, rows, cols)?;
                            std::mem::swap(&mut a, &mut b);
                            channels = sc.c_out;
                        }
                        (None, None) => {}
                    },
                    Layer::Down(conv, stride) => {
                        reflect_pad(
                            read(a),
                            write(b, n * (rows + 1) * (cols + 1) * conv.c_in)?,
                            n,
                            rows,
                            cols,
                            conv.c_in,
                            0,
                            stream,
                        );
                        let n_out = n.div_ceil(*stride);
                        CausalConv3dSpec::exec_causal_conv3d_raw(
                            be,
                            conv,
                            base,
                            read(b),
                            n,
                            std::ptr::null(),
                            0,
                            conv.kt - 1,
                            im2col_ptr,
                            write(c, n_out * (rows / 2) * (cols / 2) * conv.c_out)?,
                            std::ptr::null(),
                            1.0,
                            rows + 1,
                            cols + 1,
                            n_out,
                            rows / 2,
                            cols / 2,
                            *stride,
                            2,
                            2,
                            0,
                            0,
                        )?;
                        std::mem::swap(&mut a, &mut c);
                        rows /= 2;
                        cols /= 2;
                        n = n_out;
                        channels = conv.c_out;
                    }
                }
            }
            norm(&spec.norm_out, n, a, b, channels, rows, cols)?;
            conv3(&spec.conv_out, n, b, c, b, None, rows, cols)?;
            pointwise(&spec.quant, n, b, a, rows, cols)?;
            dk_cast_bf16_to_f32(
                read(a),
                ws.ptr_offset(off_out) as *mut f32,
                (n * lr * lc * out_c) as i64,
                stream,
            );
        }
        let moments = ws.download_vec::<f32>(off_out, n * lr * lc * out_c)?;
        drop(held);
        self.ws.leave_idle();
        Ok(moments)
    }
}

/// Writes `[n, rows, cols, c]` at `src` to `dst` with a border of one reflected position:
/// on every side when `before` is 1, on the bottom and right only when it is 0.
///
/// # Safety
/// `src` holds `n * rows * cols * c` 16-bit values and `dst` has room for
/// `n * (rows + before + 1) * (cols + before + 1) * c`.
#[allow(clippy::too_many_arguments)]
unsafe fn reflect_pad(
    src: *const c_void,
    dst: *mut c_void,
    n: usize,
    rows: usize,
    cols: usize,
    c: usize,
    before: usize,
    stream: *mut c_void,
) {
    let (pr, pc) = (rows + before + 1, cols + before + 1);
    let src_row = (cols * c) as i64;
    let dst_row = (pc * c) as i64;
    let src = src as *const u16;
    let dst = dst as *mut u16;
    for t in 0..n {
        let s = src.add(t * rows * cols * c);
        let d = dst.add(t * pr * pc * c);
        // One source row, `row`, to padded row `to`, between the side columns.
        let copy_row = |row: usize, to: usize, count: usize| {
            dk_copy_2d_strided_bf16(
                s.add(row * cols * c) as *const c_void,
                src_row,
                c as i64,
                d.add((to * pc + before) * c) as *mut c_void,
                dst_row,
                c as i64,
                count as i32,
                cols as i32,
                c as i32,
                stream,
            );
        };
        copy_row(0, before, rows);
        if before == 1 {
            copy_row(1, 0, 1);
        }
        copy_row(rows - 2, pr - 1, 1);
        // A padded column from the column two inside it, over every padded row.
        let copy_col = |from: usize, to: usize| {
            dk_copy_2d_strided_bf16(
                d.add(from * c) as *const c_void,
                dst_row,
                c as i64,
                d.add(to * c) as *mut c_void,
                dst_row,
                c as i64,
                pr as i32,
                1,
                c as i32,
                stream,
            );
        };
        if before == 1 {
            copy_col(2, 0);
        }
        copy_col(pc - 3, pc - 1);
    }
}

#[cfg(test)]
mod tests {
    use super::split_tiles;

    #[test]
    fn guide_preserves_contrast_smaller_than_one_bf16_step() -> anyhow::Result<()> {
        // The encoder's workspace is counted in the process's host pool.
        let _device = dinkster_hal::device_test_guard();
        // A horizontal difference filter sees alternating normalized reds of 1 and
        // 1 + 1/512. Both would round to 1 if converted to BF16 before filtering.
        let mut filter = [0.0; 32 * 3 * 9];
        filter[3] = -1.0;
        filter[4] = 1.0;
        let mut shortcut = [0.0; 32 * 32];
        shortcut[0] = 1.0;
        let mut output = [0.0; 32 * 9];
        output[4] = 1.0;
        let path = std::env::temp_dir().join(format!("guide-{}.safetensors", std::process::id()));
        std::fs::File::create_new(&path)?;
        dinkster_safetensors::write_f32_safetensors(
            &path,
            &[
                ("encoder.conv_in.weight", &[32, 3, 1, 3, 3], &filter),
                (
                    "encoder.down.0.block.0.nin_shortcut.weight",
                    &[32, 32, 1, 1, 1],
                    &shortcut,
                ),
                ("encoder.norm_out.weight", &[32], &[1.0; 32]),
                ("encoder.norm_out.bias", &[32], &[0.0; 32]),
                ("encoder.conv_out.weight", &[1, 32, 1, 3, 3], &output),
                ("quant_conv.weight", &[2, 1, 1, 1, 1], &[1.0, 0.0]),
                ("latents_mean", &[1], &[0.0]),
                ("latents_std", &[1], &[1.0]),
            ],
        )?;
        let backend = super::CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, usize::MAX)?;
        let mut encoder = super::MiniMaxVideoVaeFrameEncoder::load(&backend, &path)?;
        let mut pixels = [0.0; 3 * 16 * 16];
        for (i, red) in pixels[..256].iter_mut().enumerate() {
            *red = 2.0 * (0.485 + 0.229 * (1.0 + (i % 2) as f32 / 512.0)) - 1.0;
        }
        let latent = encoder.encode_frame(&pixels, 16, 16)?;
        drop(encoder);
        std::fs::remove_file(path)?;
        assert_eq!(latent.len(), 256);
        for pair in latent.chunks_exact(2) {
            assert!(pair[0] < 0.0 && pair[1] > 0.0, "{pair:?}");
        }
        Ok(())
    }

    /// Tile starts and overlaps for a 768 by 1344 frame and for a side just over one tile,
    /// as `MiniMaxH3VideoVAE.split_tiles` of ComfyUI `9088485` returns them.
    #[test]
    fn tiles_start_and_overlap_where_the_reference_puts_them() {
        assert_eq!(
            split_tiles(768, 16),
            (vec![0, 160, 336, 512], 256, vec![96, 80, 80])
        );
        assert_eq!(
            split_tiles(1344, 16),
            (
                vec![0, 176, 352, 528, 704, 896, 1088],
                256,
                vec![80, 80, 80, 80, 64, 64]
            )
        );
        assert_eq!(split_tiles(272, 16), (vec![0, 16], 256, vec![240]));
        assert_eq!(split_tiles(200, 16), (vec![0], 200, vec![]));
    }
}
