//! 2D Image VAE (`AutoencoderKL`) Encoder & Decoder (`SD1.5`, `SDXL`, `Flux.1`)
//! Supports `.safetensors`, `.pt`, `.pth`, and embedded `first_stage_model.*` inside `.ckpt` archives.
//! Runs entirely in NHWC `BF16` with FP32 GroupNorm accumulation, vectorized `uint4` `im2col` +
//! `cuBLASLt` matrix products and tiled attention.

use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_bias_add_residual_bf16, dk_groupnorm_silu_inplace_nhwc_bf16,
    dk_groupnorm_silu_nhwc_bf16, dk_implicit_gemm_conv2d_takes_nhwc_bf16,
    dk_implicit_gemm_conv2d_up2x_nhwc_bf16,
    dk_im2col_2d_slice_nhwc_bf16, dk_nchw_to_nhwc_bf16, dk_nhwc_bf16_to_nchw, dk_softmax_rows_bf16,
    dk_transpose_to_bf16, dk_upsample2x_nearest_nhwc_bf16,
};

/// 48 MiB L2-resident `im2col` tile cap (stays inside 96 MiB GPU L2 cache and eliminates multi-GiB HBM workspaces).
pub const IM2COL_TILE_CAP_BYTES: usize = 48 << 20;
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::{BlobSink, BlockStreamer, WindowBlobSink};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const VAE_GN_GROUPS: usize = 32;
const VAE_GN_EPS: f32 = 1e-6;

#[derive(Debug, Clone)]
pub struct Conv2dNhwcSpec {
    pub c_in: usize,
    pub c_out: usize,
    pub kh: usize,
    pub kw: usize,
    pub w_bf16_off: usize,
    pub bias_f32_off: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct GroupNormSpec {
    pub channels: usize,
    pub num_groups: usize,
    pub eps: f32,
    pub w_f32_off: usize,
    pub b_f32_off: usize,
}

#[derive(Debug, Clone)]
struct VaeResBlockSpec {
    norm1: GroupNormSpec,
    conv1: Conv2dNhwcSpec,
    norm2: GroupNormSpec,
    conv2: Conv2dNhwcSpec,
    shortcut: Option<Conv2dNhwcSpec>,
}

#[derive(Debug, Clone)]
struct VaeAttnSpec {
    norm: GroupNormSpec,
    q: Conv2dNhwcSpec,
    k: Conv2dNhwcSpec,
    v: Conv2dNhwcSpec,
    proj_out: Conv2dNhwcSpec,
}

#[derive(Debug, Clone)]
struct VaeDownStage {
    blocks: Vec<VaeResBlockSpec>,
    attns: Vec<VaeAttnSpec>,
    downsample: Option<Conv2dNhwcSpec>,
}

#[derive(Debug, Clone)]
struct VaeUpStage {
    blocks: Vec<VaeResBlockSpec>,
    attns: Vec<VaeAttnSpec>,
    upsample: Option<Conv2dNhwcSpec>,
}

#[derive(Debug, Clone)]
struct VaeDecoderSpec {
    z_channels: usize,
    out_ch: usize,
    post_quant_conv: Option<Conv2dNhwcSpec>,
    conv_in: Conv2dNhwcSpec,
    mid_block1: VaeResBlockSpec,
    mid_attn1: VaeAttnSpec,
    mid_block2: VaeResBlockSpec,
    /// Ordered in execution order (`i_level = num_resolutions-1` down to `0`).
    up_stages: Vec<VaeUpStage>,
    norm_out: GroupNormSpec,
    conv_out: Conv2dNhwcSpec,
}

/// Bytes of `elems` BF16 values, rounded up to the scratch regions' alignment.
fn bf16_bytes(elems: usize) -> usize {
    (elems * 2 + 255) & !255
}

/// Bytes of device scratch a full-frame encode needs. Each is the largest over the layers,
/// taken at the resolution and width the layer runs at.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ScratchNeeds {
    /// One full activation: the largest input or output of any layer.
    act_bytes: usize,
    /// Attention's transposed values of one batch item.
    vt_bytes: usize,
    /// Attention's values, followed by one tile of scores.
    scores_bytes: usize,
    /// Attention's queries, and as much again for its keys.
    qk_bytes: usize,
}

impl ScratchNeeds {
    fn activation(&mut self, elems: usize) {
        self.act_bytes = self.act_bytes.max(bf16_bytes(elems));
    }

    /// `blk` on `n_hw` positions.
    fn block(&mut self, blk: &VaeResBlockSpec, n_hw: usize) {
        self.activation(n_hw * blk.conv1.c_in.max(blk.conv1.c_out).max(blk.conv2.c_out));
    }

    /// `attn` over `s` positions of each of `n` batch items.
    fn attention(&mut self, attn: &VaeAttnSpec, n: usize, s: usize) {
        let c = attn
            .q
            .c_out
            .max(attn.k.c_out)
            .max(attn.v.c_out)
            .max(attn.proj_out.c_out);
        self.activation(n * s * c.max(attn.norm.channels));
        self.vt_bytes = self.vt_bytes.max(bf16_bytes(s * c));
        self.scores_bytes = self
            .scores_bytes
            .max(bf16_bytes(n * s * c) + bf16_bytes(1024 * s));
        self.qk_bytes = self.qk_bytes.max(bf16_bytes(n * s * c));
    }
}

/// One of the three regions of a decode's scratch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Region(usize);

/// The device scratch of a full-frame decode: three regions that each hold one value at a
/// time, and room for an im2col tile.
///
/// A decode walks its layers twice with the same code. The first walk has no device: it
/// chooses a region for every value and records the choice and the value's bytes. The second
/// walk has the regions mapped and takes the recorded choices. So each region is as large as
/// the largest value the layers put in it, at the resolution and width each layer runs at.
#[derive(Debug)]
struct DecodeScratch {
    cap: [usize; 3],
    live: [usize; 3],
    held: [bool; 3],
    /// The region chosen for each value, in walk order.
    choices: Vec<usize>,
    /// The bytes live in each region during each convolution wider than 1x1, in walk order.
    during_convs: Vec<[usize; 3]>,
    next_choice: usize,
    /// Null during the sizing walk.
    base: *mut u8,
}

impl DecodeScratch {
    const TILE_BYTES: usize = (IM2COL_TILE_CAP_BYTES + 4096 + 255) & !255;

    fn sizing() -> Self {
        Self {
            cap: [0; 3],
            live: [0; 3],
            held: [false; 3],
            choices: Vec::new(),
            during_convs: Vec::new(),
            next_choice: 0,
            base: std::ptr::null_mut(),
        }
    }

    /// Ends the sizing walk: the regions are at `base`, and the next walk runs on them.
    fn map(&mut self, base: *mut u8) {
        self.live = [0; 3];
        self.held = [false; 3];
        self.next_choice = 0;
        self.base = base;
    }

    /// A free region for a value of `bytes`. The sizing walk takes the smallest free region
    /// that already holds it, or else grows the largest free one.
    fn take(&mut self, bytes: usize) -> Region {
        let r = if self.base.is_null() {
            let free = (0..3).filter(|&r| !self.held[r]);
            let r = free
                .clone()
                .filter(|&r| self.cap[r] >= bytes)
                .min_by_key(|&r| self.cap[r])
                .or_else(|| free.rev().max_by_key(|&r| self.cap[r]))
                .expect("a decode step holds at most three values");
            self.cap[r] = self.cap[r].max(bytes);
            self.choices.push(r);
            r
        } else {
            self.next_choice += 1;
            self.choices[self.next_choice - 1]
        };
        self.live[r] = bytes;
        self.held[r] = true;
        Region(r)
    }

    fn give(&mut self, region: Region) {
        self.live[region.0] = 0;
        self.held[region.0] = false;
    }

    fn offset(&self, region: Region) -> usize {
        self.cap[..region.0].iter().sum()
    }

    fn ptr(&self, region: Region) -> *mut c_void {
        self.base.wrapping_add(self.offset(region)) as *mut c_void
    }

    /// The region with room for an im2col tile behind what is live in it, if any.
    fn tile_host(&self, live: &[usize; 3]) -> Option<usize> {
        (0..3).find(|&r| self.cap[r] - live[r] >= Self::TILE_BYTES)
    }

    /// Whether some convolution finds no region with room behind what is live in it, so
    /// the tile needs memory of its own. Meaningful once the sizing walk is over.
    fn tile_is_own(&self) -> bool {
        self.during_convs
            .iter()
            .any(|live| self.tile_host(live).is_none())
    }

    /// Where a convolution wider than 1x1 puts its im2col tile.
    fn tile(&mut self) -> *mut c_void {
        if self.base.is_null() {
            self.during_convs.push(self.live);
            return std::ptr::null_mut();
        }
        let offset = match self.tile_host(&self.live) {
            Some(r) if !self.tile_is_own() => self.offset(Region(r)) + self.live[r],
            _ => self.cap.iter().sum(),
        };
        self.base.wrapping_add(offset) as *mut c_void
    }

    /// Bytes of the whole scratch. Meaningful once the sizing walk is over.
    fn bytes(&self) -> usize {
        let regions: usize = self.cap.iter().sum();
        regions
            + if self.tile_is_own() {
                Self::TILE_BYTES
            } else {
                0
            }
    }
}

/// What a decode does in place of storing one more activation. Each leaves every value the
/// decode computes the same.
#[derive(Clone, Copy)]
struct DecodeMethods {
    /// A group normalization whose input is not read again is written over that input.
    norm_in_place: bool,
    /// Whether the convolution after a 2x upsample, of `n` images to `h_out x w_out`, reads
    /// its input through the upsample without storing the upsampled activation.
    folds_upsample: fn(n: usize, h_out: usize, w_out: usize, conv: &Conv2dNhwcSpec) -> bool,
}

impl DecodeMethods {
    /// What the active kernel backend offers.
    fn of_backend() -> Self {
        let norm_in_place = unsafe {
            dk_groupnorm_silu_inplace_nhwc_bf16(
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0,
                0,
                0,
                0.0,
                0,
                std::ptr::null_mut(),
            )
        };
        Self {
            norm_in_place,
            folds_upsample: |n, h_out, w_out, conv| unsafe {
                dk_implicit_gemm_conv2d_takes_nhwc_bf16(
                    n as i32,
                    h_out as i32,
                    w_out as i32,
                    conv.c_in as i32,
                    conv.c_out as i32,
                    conv.kh as i32,
                    conv.kw as i32,
                )
            },
        }
    }
}

/// The device a decode's second walk runs on. The sizing walk has none.
struct DecodeDevice<'a> {
    backend: &'a CudaBackend,
    w_base: *const u8,
    z_dev: *const c_void,
    z_code: i32,
    out_dev: *mut c_void,
    out_code: i32,
}

/// One walk over a decoder's layers for `n` latents of `h_lat x w_lat`, in the order and at
/// the resolutions they run: the sizing walk when `dev` is `None`, else the decode itself.
struct DecodeWalk<'a> {
    scratch: &'a mut DecodeScratch,
    methods: DecodeMethods,
    dev: Option<&'a DecodeDevice<'a>>,
    n: usize,
}

impl DecodeWalk<'_> {
    /// A stride 1 convolution of `src` into a new region, which may add `resid`.
    unsafe fn conv(
        &mut self,
        spec: &Conv2dNhwcSpec,
        src: Region,
        resid: Option<Region>,
        h: usize,
        w: usize,
    ) -> Result<Region> {
        let dst = self.scratch.take(bf16_bytes(self.n * h * w * spec.c_out));
        let tile = if spec.kh * spec.kw > 1 {
            self.scratch.tile()
        } else {
            std::ptr::null_mut()
        };
        if let Some(dev) = self.dev {
            exec_conv2d_nhwc_bf16(
                dev.backend,
                spec,
                dev.w_base,
                self.scratch.ptr(src),
                tile,
                self.scratch.ptr(dst),
                resid.map_or(std::ptr::null(), |r| self.scratch.ptr(r) as *const c_void),
                if resid.is_some() { 1.0 } else { 0.0 },
                self.n,
                h,
                w,
                h,
                w,
                1,
                1,
                (spec.kh / 2) as i32,
                (spec.kw / 2) as i32,
            )?;
        }
        Ok(dst)
    }

    /// The group normalization and SiLU of `src` into a new region.
    unsafe fn norm(&mut self, spec: &GroupNormSpec, src: Region, hw: usize) -> Region {
        let dst = self.scratch.take(bf16_bytes(self.n * hw * spec.channels));
        if let Some(dev) = self.dev {
            exec_groupnorm_nhwc_bf16(
                dev.backend,
                spec,
                dev.w_base,
                self.scratch.ptr(src),
                self.scratch.ptr(dst),
                self.n,
                hw,
                true,
            );
        }
        dst
    }

    /// The group normalization and SiLU of `x`, which nothing reads again: written over `x`
    /// where the backend can, else into a new region that takes its place.
    unsafe fn norm_consuming(
        &mut self,
        spec: &GroupNormSpec,
        x: Region,
        hw: usize,
    ) -> Result<Region> {
        if !self.methods.norm_in_place {
            let dst = self.norm(spec, x, hw);
            self.scratch.give(x);
            return Ok(dst);
        }
        if let Some(dev) = self.dev {
            let done = dk_groupnorm_silu_inplace_nhwc_bf16(
                self.scratch.ptr(x),
                dev.w_base.add(spec.w_f32_off) as *const f32,
                dev.w_base.add(spec.b_f32_off) as *const f32,
                self.n as i32,
                hw as i32,
                spec.channels as i32,
                spec.num_groups as i32,
                spec.eps,
                1,
                dev.backend.compute_stream(),
            );
            if !done {
                bail!("AutoencoderKL: the kernel backend did not normalize in place");
            }
        }
        Ok(x)
    }

    /// `blk` on `x`, which it gives back, into a new region.
    unsafe fn block(
        &mut self,
        blk: &VaeResBlockSpec,
        x: Region,
        h: usize,
        w: usize,
    ) -> Result<Region> {
        let hw = h * w;
        let (normed, resid) = match &blk.shortcut {
            // Without a shortcut the input stays for the residual.
            None => (self.norm(&blk.norm1, x, hw), x),
            // A shortcut is the last to read the input when the norm is written over it.
            Some(sc) if self.methods.norm_in_place => {
                let resid = self.conv(sc, x, None, h, w)?;
                (self.norm_consuming(&blk.norm1, x, hw)?, resid)
            }
            Some(sc) => {
                let normed = self.norm(&blk.norm1, x, hw);
                let resid = self.conv(sc, x, None, h, w)?;
                self.scratch.give(x);
                (normed, resid)
            }
        };
        let mid = self.conv(&blk.conv1, normed, None, h, w)?;
        self.scratch.give(normed);
        let mid = self.norm_consuming(&blk.norm2, mid, hw)?;
        let out = self.conv(&blk.conv2, mid, Some(resid), h, w)?;
        self.scratch.give(mid);
        self.scratch.give(resid);
        Ok(out)
    }

    /// `attn` added to `x`. Its normalized input, which its output then replaces, takes one
    /// region; its transposed values, scores, queries and keys share the other.
    unsafe fn attention(
        &mut self,
        attn: &VaeAttnSpec,
        x: Region,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let mut need = ScratchNeeds::default();
        need.attention(attn, self.n, h * w);
        let normed = self.scratch.take(need.act_bytes);
        let operands = self
            .scratch
            .take(need.vt_bytes + need.scores_bytes + 2 * need.qk_bytes);
        if let Some(dev) = self.dev {
            let vt = self.scratch.ptr(operands) as *mut u8;
            let scores = vt.add(need.vt_bytes);
            let q = scores.add(need.scores_bytes);
            let k = q.add(need.qk_bytes);
            AutoencoderKlEngine::exec_attn(
                dev.backend,
                attn,
                dev.w_base,
                self.scratch.ptr(x),
                self.scratch.ptr(normed),
                q as *mut c_void,
                k as *mut c_void,
                vt as *mut c_void,
                scores as *mut c_void,
                self.n,
                h,
                w,
            )?;
        }
        self.scratch.give(normed);
        self.scratch.give(operands);
        Ok(())
    }

    /// The 2x nearest upsample of `x` to `h x w` and the convolution after it.
    unsafe fn upsample(
        &mut self,
        conv: &Conv2dNhwcSpec,
        x: Region,
        h: usize,
        w: usize,
    ) -> Result<Region> {
        if !(self.methods.folds_upsample)(self.n, h, w, conv) {
            let up = self.scratch.take(bf16_bytes(self.n * h * w * conv.c_in));
            if let Some(dev) = self.dev {
                dk_upsample2x_nearest_nhwc_bf16(
                    self.scratch.ptr(x),
                    self.scratch.ptr(up),
                    self.n as i32,
                    (h / 2) as i32,
                    (w / 2) as i32,
                    conv.c_in as i32,
                    dev.backend.compute_stream(),
                );
            }
            self.scratch.give(x);
            let out = self.conv(conv, up, None, h, w)?;
            self.scratch.give(up);
            return Ok(out);
        }
        let out = self.scratch.take(bf16_bytes(self.n * h * w * conv.c_out));
        if let Some(dev) = self.dev {
            let bias = conv
                .bias_f32_off
                .map_or(std::ptr::null(), |o| dev.w_base.add(o) as *const f32);
            let done = dk_implicit_gemm_conv2d_up2x_nhwc_bf16(
                self.scratch.ptr(x),
                dev.w_base.add(conv.w_bf16_off) as *const c_void,
                bias,
                std::ptr::null(),
                0.0,
                self.scratch.ptr(out),
                self.n as i32,
                conv.c_in as i32,
                conv.c_out as i32,
                h as i32,
                w as i32,
                conv.kh as i32,
                conv.kw as i32,
                (conv.kh / 2) as i32,
                (conv.kw / 2) as i32,
                dev.backend.compute_stream(),
            );
            if !done {
                bail!("AutoencoderKL: the kernel backend did not take the upsampled convolution it said it takes");
            }
        }
        self.scratch.give(x);
        Ok(out)
    }

    unsafe fn decode(&mut self, dec: &VaeDecoderSpec, h_lat: usize, w_lat: usize) -> Result<()> {
        let (mut h, mut w) = (h_lat, w_lat);
        let mut cur = self
            .scratch
            .take(bf16_bytes(self.n * h * w * dec.z_channels));
        if let Some(dev) = self.dev {
            dk_nchw_to_nhwc_bf16(
                dev.z_dev,
                self.scratch.ptr(cur),
                self.n as i32,
                dec.z_channels as i32,
                (h * w) as i32,
                dev.z_code,
                dev.backend.compute_stream(),
            );
        }
        for conv in dec.post_quant_conv.iter().chain([&dec.conv_in]) {
            let out = self.conv(conv, cur, None, h, w)?;
            self.scratch.give(cur);
            cur = out;
        }
        cur = self.block(&dec.mid_block1, cur, h, w)?;
        self.attention(&dec.mid_attn1, cur, h, w)?;
        cur = self.block(&dec.mid_block2, cur, h, w)?;
        for stage in &dec.up_stages {
            for (bi, blk) in stage.blocks.iter().enumerate() {
                cur = self.block(blk, cur, h, w)?;
                if let Some(attn) = stage.attns.get(bi) {
                    self.attention(attn, cur, h, w)?;
                }
            }
            if let Some(up_conv) = &stage.upsample {
                h *= 2;
                w *= 2;
                cur = self.upsample(up_conv, cur, h, w)?;
            }
        }
        cur = self.norm_consuming(&dec.norm_out, cur, h * w)?;
        let image = self.conv(&dec.conv_out, cur, None, h, w)?;
        self.scratch.give(cur);
        if let Some(dev) = self.dev {
            dk_nhwc_bf16_to_nchw(
                self.scratch.ptr(image),
                dev.out_dev,
                self.n as i32,
                dec.out_ch as i32,
                (h * w) as i32,
                dev.out_code,
                dev.backend.compute_stream(),
            );
        }
        self.scratch.give(image);
        Ok(())
    }
}

impl VaeDecoderSpec {
    /// The scratch for decoding `n` latents of `h_lat x w_lat` with `methods`, sized.
    fn sized_scratch(
        &self,
        methods: DecodeMethods,
        n: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<DecodeScratch> {
        let mut scratch = DecodeScratch::sizing();
        let mut walk = DecodeWalk {
            scratch: &mut scratch,
            methods,
            dev: None,
            n,
        };
        unsafe { walk.decode(self, h_lat, w_lat)? };
        Ok(scratch)
    }
}

#[derive(Debug, Clone)]
struct VaeEncoderSpec {
    in_channels: usize,
    z_channels: usize,
    double_z_channels: usize,
    conv_in: Conv2dNhwcSpec,
    down_stages: Vec<VaeDownStage>,
    mid_block1: VaeResBlockSpec,
    mid_attn1: VaeAttnSpec,
    mid_block2: VaeResBlockSpec,
    norm_out: GroupNormSpec,
    conv_out: Conv2dNhwcSpec,
    quant_conv: Option<Conv2dNhwcSpec>,
}

impl VaeEncoderSpec {
    /// What encoding `n` images of `h_img x w_img` needs, following the layers in the
    /// order and at the resolutions `AutoencoderKlEngine::encode_nchw_f32` runs them.
    /// Each downsample halves a side and drops its odd row or column.
    fn scratch_needs(&self, n: usize, h_img: usize, w_img: usize) -> ScratchNeeds {
        let mut need = ScratchNeeds::default();
        let (mut h, mut w) = (h_img, w_img);
        need.activation(n * h * w * self.in_channels.max(self.conv_in.c_out));
        for stage in &self.down_stages {
            for (bi, blk) in stage.blocks.iter().enumerate() {
                need.block(blk, n * h * w);
                if let Some(attn) = stage.attns.get(bi) {
                    need.attention(attn, n, h * w);
                }
            }
            if let Some(down_conv) = &stage.downsample {
                need.activation(n * h * w * down_conv.c_in);
                h /= 2;
                w /= 2;
                need.activation(n * h * w * down_conv.c_out);
            }
        }
        need.block(&self.mid_block1, n * h * w);
        need.attention(&self.mid_attn1, n, h * w);
        need.block(&self.mid_block2, n * h * w);
        let mut out_channels = self.norm_out.channels.max(self.conv_out.c_out);
        if let Some(qc) = &self.quant_conv {
            out_channels = out_channels.max(qc.c_out);
        }
        need.activation(n * h * w * out_channels.max(self.double_z_channels));
        need
    }
}

/// Packs a PyTorch Conv2d `[C_out, C_in, kH, kW]` (or Linear/1x1 `[C_out, C_in]`) into NHWC filter order
/// `[C_out, kH * kW * C_in]` in `BF16` + optional `F32` bias.
pub fn pack_conv2d_nhwc_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<Conv2dNhwcSpec> {
    let w_key = format!("{prefix}.weight");
    let meta = st.meta(&w_key)?;
    let (c_out, c_in, kh, kw) = match meta.shape.as_slice() {
        [co, ci, h, w] => (*co, *ci, *h, *w),
        [co, ci] => (*co, *ci, 1usize, 1usize),
        other => bail!("Unexpected Conv2d weight shape for {w_key}: {other:?}"),
    };

    let w_off = if kh == 1 && kw == 1 {
        let len = st.bf16_byte_len(&w_key)?;
        let (off, dst) = builder.alloc_aligned_slice(len);
        if !dst.is_empty() {
            st.write_bf16_into(&w_key, dst)?;
        }
        off
    } else {
        let k_area = kh * kw;
        let row_elems = k_area * c_in;
        let (off, dst_bytes) = builder.alloc_aligned_slice(c_out * row_elems * 2);
        // A sink that does not keep these bytes returns none to fill.
        if !dst_bytes.is_empty() {
            let src_bf16_bytes = st.read_bf16_bytes(&w_key)?;
            let src_raw: &[u8] = &src_bf16_bytes;
            let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_bytes);
            dst_u16
                .par_chunks_mut(row_elems)
                .enumerate()
                .for_each(|(co, dst_row)| {
                    let src_co = &src_raw[co * row_elems * 2..(co + 1) * row_elems * 2];
                    for ci in 0..c_in {
                        let src_ci = &src_co[ci * k_area * 2..(ci + 1) * k_area * 2];
                        for r in 0..kh {
                            for s in 0..kw {
                                let k_idx = r * kw + s;
                                let b0 = src_ci[k_idx * 2];
                                let b1 = src_ci[k_idx * 2 + 1];
                                dst_row[k_idx * c_in + ci] = u16::from_le_bytes([b0, b1]);
                            }
                        }
                    }
                });
        }
        off
    };

    let b_key = format!("{prefix}.bias");
    let bias_f32_off = if st.contains(&b_key) {
        Some(builder.push_made(c_out * 4, || {
            st.read_f32_vec(&b_key)
                .map(|b| bytemuck::cast_slice::<f32, u8>(&b).to_vec())
        })?)
    } else {
        None
    };

    Ok(Conv2dNhwcSpec {
        c_in,
        c_out,
        kh,
        kw,
        w_bf16_off: w_off,
        bias_f32_off,
    })
}

pub fn pack_groupnorm_f32(
    st: &SafetensorsFile,
    prefix: &str,
    num_groups: usize,
    eps: f32,
    builder: &mut impl BlobSink,
) -> Result<GroupNormSpec> {
    let channels = st.meta(&format!("{prefix}.weight"))?.numel();
    if channels % num_groups != 0 {
        bail!("GroupNorm {prefix}: channels {channels} not divisible by {num_groups}");
    }
    let mut push = |name: &str| {
        builder.push_made(channels * 4, || {
            st.read_f32_vec(&format!("{prefix}.{name}"))
                .map(|v| bytemuck::cast_slice::<f32, u8>(&v).to_vec())
        })
    };
    let w_f32_off = push("weight")?;
    let b_f32_off = push("bias")?;
    Ok(GroupNormSpec {
        channels,
        num_groups,
        eps,
        w_f32_off,
        b_f32_off,
    })
}

fn pack_vae_resblock(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<VaeResBlockSpec> {
    let norm1 = pack_groupnorm_f32(
        st,
        &format!("{prefix}.norm1"),
        VAE_GN_GROUPS,
        VAE_GN_EPS,
        builder,
    )?;
    let conv1 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv1"), builder)?;
    let norm2 = pack_groupnorm_f32(
        st,
        &format!("{prefix}.norm2"),
        VAE_GN_GROUPS,
        VAE_GN_EPS,
        builder,
    )?;
    let conv2 = pack_conv2d_nhwc_bf16(st, &format!("{prefix}.conv2"), builder)?;
    let shortcut = if st.contains(&format!("{prefix}.nin_shortcut.weight")) {
        Some(pack_conv2d_nhwc_bf16(
            st,
            &format!("{prefix}.nin_shortcut"),
            builder,
        )?)
    } else if st.contains(&format!("{prefix}.conv_shortcut.weight")) {
        Some(pack_conv2d_nhwc_bf16(
            st,
            &format!("{prefix}.conv_shortcut"),
            builder,
        )?)
    } else {
        None
    };
    Ok(VaeResBlockSpec {
        norm1,
        conv1,
        norm2,
        conv2,
        shortcut,
    })
}

fn pack_vae_attn(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<VaeAttnSpec> {
    if st.contains(&format!("{prefix}.group_norm.weight")) {
        Ok(VaeAttnSpec {
            norm: pack_groupnorm_f32(
                st,
                &format!("{prefix}.group_norm"),
                VAE_GN_GROUPS,
                VAE_GN_EPS,
                builder,
            )?,
            q: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.to_q"), builder)?,
            k: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.to_k"), builder)?,
            v: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.to_v"), builder)?,
            proj_out: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.to_out.0"), builder)?,
        })
    } else {
        Ok(VaeAttnSpec {
            norm: pack_groupnorm_f32(
                st,
                &format!("{prefix}.norm"),
                VAE_GN_GROUPS,
                VAE_GN_EPS,
                builder,
            )?,
            q: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.q"), builder)?,
            k: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.k"), builder)?,
            v: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.v"), builder)?,
            proj_out: pack_conv2d_nhwc_bf16(st, &format!("{prefix}.proj_out"), builder)?,
        })
    }
}

/// Optional `Flux.2` `2x2`-patchified BatchNorm (`bn.running_mean` & `bn.running_var` of len `128`, `eps = 1e-4`).
#[derive(Debug, Clone)]
pub struct PatchifiedBatchNorm2d {
    pub patch_size: usize,
    pub running_mean: Vec<f32>,
    pub running_std: Vec<f32>,
}

impl PatchifiedBatchNorm2d {
    pub fn patchify_and_normalize(
        &self,
        z_raw: &[f32], // [N, C_raw, H, W] (e.g. [N, 32, H/8, W/8])
        n: usize,
        c_raw: usize,
        h: usize,
        w: usize,
    ) -> Result<Vec<f32>> {
        let p = self.patch_size;
        if h % p != 0 || w % p != 0 {
            bail!("PatchifiedBatchNorm2d: ({h}, {w}) must be divisible by patch_size {p}");
        }
        let c_ext = c_raw * p * p;
        let hp = h / p;
        let wp = w / p;
        let mut out = vec![0.0f32; n * c_ext * hp * wp];
        for bi in 0..n {
            for ci in 0..c_raw {
                for py in 0..p {
                    for px in 0..p {
                        let co = (ci * p + py) * p + px;
                        let mean = self.running_mean[co];
                        let inv_std = 1.0f32 / self.running_std[co];
                        for iy in 0..hp {
                            for ix in 0..wp {
                                let v = z_raw
                                    [((bi * c_raw + ci) * h + (iy * p + py)) * w + (ix * p + px)];
                                out[((bi * c_ext + co) * hp + iy) * wp + ix] = (v - mean) * inv_std;
                            }
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    pub fn denormalize_and_unpatchify(
        &self,
        z_ext: &[f32], // [N, C_ext, H_p, W_p] (e.g. [N, 128, H/16, W/16])
        n: usize,
        c_raw: usize,
        hp: usize,
        wp: usize,
    ) -> Vec<f32> {
        let p = self.patch_size;
        let c_ext = c_raw * p * p;
        let h = hp * p;
        let w = wp * p;
        let mut out = vec![0.0f32; n * c_raw * h * w];
        for bi in 0..n {
            for ci in 0..c_raw {
                for py in 0..p {
                    for px in 0..p {
                        let co = (ci * p + py) * p + px;
                        let mean = self.running_mean[co];
                        let std = self.running_std[co];
                        for iy in 0..hp {
                            for ix in 0..wp {
                                let v = z_ext[((bi * c_ext + co) * hp + iy) * wp + ix] * std + mean;
                                out[((bi * c_raw + ci) * h + (iy * p + py)) * w + (ix * p + px)] =
                                    v;
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

/// Canonical latent scale/shift factors for 2D `AutoencoderKL` families (`z_lat = (z_raw - shift) * scale`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Vae2dScalingPreset {
    Raw,
    Sd15,
    Sdxl,
    Flux1,
    Sd35,
    Custom { scale: f32, shift: f32 },
}

impl Vae2dScalingPreset {
    pub fn scale_and_shift(self) -> (f32, f32) {
        match self {
            Self::Raw => (1.0, 0.0),
            Self::Sd15 => (0.18215, 0.0),
            Self::Sdxl => (0.13025, 0.0),
            Self::Flux1 => (0.3611, 0.1159),
            Self::Sd35 => (1.5305, 0.0609),
            Self::Custom { scale, shift } => (scale, shift),
        }
    }
}

fn detect_vae_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    if st.contains("decoder.conv_in.weight") {
        Ok("")
    } else if st.contains("first_stage_model.decoder.conv_in.weight") {
        Ok("first_stage_model.")
    } else {
        bail!("Checkpoint does not contain AutoencoderKL decoder.conv_in.weight")
    }
}

/// Executes any `Conv2dNhwcSpec` (`1x1` direct GEMM or `kH x kW` vectorized `im2col` + `cuBLASLt` GEMM)
/// with optional bias + scaled residual addition (`out = conv(x) + bias + resid_scale * resid`).
#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_conv2d_nhwc_bf16(
    backend: &CudaBackend,
    spec: &Conv2dNhwcSpec,
    blob_base: *const u8,
    x_bf16: *const c_void,
    im2col_buf: *mut c_void,
    out_bf16: *mut c_void,
    resid_bf16: *const c_void,
    resid_scale: f32,
    n: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    stride_h: usize,
    stride_w: usize,
    pad_top: i32,
    pad_left: i32,
) -> Result<()> {
    exec_conv2d_nhwc_bf16_hooked(
        backend,
        spec,
        blob_base,
        x_bf16,
        im2col_buf,
        out_bf16,
        resid_bf16,
        resid_scale,
        n,
        h_in,
        w_in,
        h_out,
        w_out,
        stride_h,
        stride_w,
        pad_top,
        pad_left,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_conv2d_nhwc_bf16_hooked(
    backend: &CudaBackend,
    spec: &Conv2dNhwcSpec,
    blob_base: *const u8,
    x_bf16: *const c_void,
    im2col_buf: *mut c_void,
    out_bf16: *mut c_void,
    resid_bf16: *const c_void,
    resid_scale: f32,
    n: usize,
    h_in: usize,
    w_in: usize,
    h_out: usize,
    w_out: usize,
    stride_h: usize,
    stride_w: usize,
    pad_top: i32,
    pad_left: i32,
    hook: Option<(
        &dinkster_nn::adapter_hooks::AdapterHookRuntime,
        usize,
        *mut c_void,
        usize,
    )>,
) -> Result<()> {
    let stream = backend.compute_stream();
    let m = n * h_out * w_out;
    let k = spec.kh * spec.kw * spec.c_in;
    let inplace_resid = !resid_bf16.is_null() && resid_bf16 == (out_bf16 as *const c_void);
    let gemm_beta = if inplace_resid { resid_scale } else { 0.0 };
    let w_ptr = blob_base.add(spec.w_bf16_off) as *const c_void;

    if spec.kh == 1
        && spec.kw == 1
        && stride_h == 1
        && stride_w == 1
        && pad_top == 0
        && pad_left == 0
    {
        backend.gemm_float_raw(
            x_bf16,
            w_ptr,
            std::ptr::null(),
            out_bf16,
            m,
            spec.c_out,
            k,
            DType::BF16,
            1.0,
            gemm_beta,
        )?;
        if let Some((rt, site_idx, hook_mid, b_lanes)) = hook {
            let bl = b_lanes.max(1).min(m.max(1));
            rt.exec_site_idx_bf16(
                site_idx,
                x_bf16,
                out_bf16,
                hook_mid,
                bl,
                m / bl,
                std::ptr::null(),
                false,
            )?;
        }
    } else {
        let max_tile_rows = ((IM2COL_TILE_CAP_BYTES / (k * 2).max(1)).max(256) & !255)
            .min(m)
            .max(1);
        let active_hook = hook.and_then(|(rt, sid, hm, bl)| {
            if rt.has_active_site_idx(sid) {
                Some((rt, sid, hm, bl.max(1).min(m.max(1))))
            } else {
                None
            }
        });

        if let Some((rt, site_idx, hook_mid, bl)) = active_hook {
            if max_tile_rows >= m {
                dk_im2col_2d_slice_nhwc_bf16(
                    x_bf16,
                    im2col_buf,
                    0,
                    m as i64,
                    h_in as i32,
                    w_in as i32,
                    spec.c_in as i32,
                    h_out as i32,
                    w_out as i32,
                    spec.kh as i32,
                    spec.kw as i32,
                    stride_h as i32,
                    stride_w as i32,
                    pad_top,
                    pad_left,
                    stream,
                );
                backend.gemm_float_raw(
                    im2col_buf as *const c_void,
                    w_ptr,
                    std::ptr::null(),
                    out_bf16,
                    m,
                    spec.c_out,
                    k,
                    DType::BF16,
                    1.0,
                    gemm_beta,
                )?;
                rt.exec_site_idx_bf16(
                    site_idx,
                    im2col_buf as *const c_void,
                    out_bf16,
                    hook_mid,
                    bl,
                    m / bl,
                    std::ptr::null(),
                    false,
                )?;
            } else {
                let lane_rows = m / bl;
                for lane in 0..bl {
                    let lane_base = lane * lane_rows;
                    let mut in_lane = 0usize;
                    while in_lane < lane_rows {
                        let take = (lane_rows - in_lane).min(max_tile_rows);
                        let row_off = lane_base + in_lane;
                        dk_im2col_2d_slice_nhwc_bf16(
                            x_bf16,
                            im2col_buf,
                            row_off as i64,
                            take as i64,
                            h_in as i32,
                            w_in as i32,
                            spec.c_in as i32,
                            h_out as i32,
                            w_out as i32,
                            spec.kh as i32,
                            spec.kw as i32,
                            stride_h as i32,
                            stride_w as i32,
                            pad_top,
                            pad_left,
                            stream,
                        );
                        let out_tile =
                            (out_bf16 as *mut u8).add(row_off * spec.c_out * 2) as *mut c_void;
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
                        rt.exec_site_idx_lane_offset_bf16(
                            site_idx,
                            im2col_buf as *const c_void,
                            out_tile,
                            hook_mid,
                            1,
                            lane,
                            take,
                            std::ptr::null(),
                            false,
                        )?;
                        in_lane += take;
                    }
                }
            }
        } else {
            let b_ptr = spec
                .bias_f32_off
                .map(|o| blob_base.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            if dinkster_kernels::dk_implicit_gemm_conv2d_nhwc_bf16(
                x_bf16,
                w_ptr,
                b_ptr,
                resid_bf16,
                resid_scale,
                out_bf16,
                n as i32,
                h_in as i32,
                w_in as i32,
                spec.c_in as i32,
                spec.c_out as i32,
                h_out as i32,
                w_out as i32,
                spec.kh as i32,
                spec.kw as i32,
                stride_h as i32,
                stride_w as i32,
                pad_top,
                pad_left,
                stream,
            ) {
                return Ok(());
            }

            let mut row_off = 0usize;
            while row_off < m {
                let take = (m - row_off).min(max_tile_rows);
                dk_im2col_2d_slice_nhwc_bf16(
                    x_bf16,
                    im2col_buf,
                    row_off as i64,
                    take as i64,
                    h_in as i32,
                    w_in as i32,
                    spec.c_in as i32,
                    h_out as i32,
                    w_out as i32,
                    spec.kh as i32,
                    spec.kw as i32,
                    stride_h as i32,
                    stride_w as i32,
                    pad_top,
                    pad_left,
                    stream,
                );
                let out_tile = (out_bf16 as *mut u8).add(row_off * spec.c_out * 2) as *mut c_void;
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
    }

    let post_resid = if inplace_resid {
        std::ptr::null()
    } else {
        resid_bf16
    };
    if spec.bias_f32_off.is_some() || !post_resid.is_null() {
        let b_ptr = spec
            .bias_f32_off
            .map(|o| blob_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        dk_bias_add_residual_bf16(
            out_bf16,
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

pub unsafe fn exec_groupnorm_nhwc_bf16(
    backend: &CudaBackend,
    spec: &GroupNormSpec,
    blob_base: *const u8,
    x_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: usize,
    hw: usize,
    apply_silu: bool,
) {
    dk_groupnorm_silu_nhwc_bf16(
        x_bf16,
        blob_base.add(spec.w_f32_off) as *const f32,
        blob_base.add(spec.b_f32_off) as *const f32,
        out_bf16,
        n as i32,
        hw as i32,
        spec.channels as i32,
        spec.num_groups as i32,
        spec.eps,
        i32::from(apply_silu),
        backend.compute_stream(),
    );
}

pub struct AutoencoderKlEngine {
    backend: Arc<CudaBackend>,
    weights: BlockStreamer,
    weight_bytes: usize,
    decoder: VaeDecoderSpec,
    encoder: Option<VaeEncoderSpec>,
    patchified_bn: Option<PatchifiedBatchNorm2d>,
    scratch: ManagedWorkspace,
}

impl AutoencoderKlEngine {
    pub fn host_weight_capacity(
        path: &Path,
        [n, h, w]: [usize; 3],
    ) -> Result<(usize, usize, usize, usize)> {
        let st = SafetensorsFile::open(path)?;
        let mut layout = WindowBlobSink::measure();
        let (decoder, _, bn) = Self::pack(&st, &mut layout)?;
        if bn.is_some() {
            bail!("Expected a VAE with unpatchified latents");
        }
        let scale = 1usize << decoder.up_stages.len().saturating_sub(1);
        // The caller owns the input. The decoded pixels and the destination
        // provided by the binding coexist until the copy finishes.
        let transient = [n, h, w, scale, scale, decoder.out_ch, 2, size_of::<f32>()]
            .into_iter()
            .try_fold(1usize, usize::checked_mul)
            .filter(|&bytes| bytes > 0)
            .context("Invalid decoder output shape")?;
        let (total, streamed, largest) = crate::host_layout::decoder_capacity(&[layout.next_offset()]);
        Ok((total, streamed, largest, transient))
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes() + self.scratch.mapped_bytes()
    }

    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.weights.host_weight_owners().map(|host| host as Arc<_>).collect()
    }

    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref()).with_context(|| {
            format!(
                "Failed to open AutoencoderKL weights {:?}",
                ckpt_path.as_ref()
            )
        })?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mut layout = WindowBlobSink::measure();
        Self::pack(st, &mut layout)?;
        let ((decoder, encoder, patchified_bn), weights, weight_bytes) =
            BlockStreamer::build_checkpoint_block(
                backend,
                st,
                "autoencoder_kl.weights",
                layout,
                |st, writer| Self::pack(st, writer),
            )?;
        Ok(Self {
            backend: Arc::clone(backend),
            weights,
            weight_bytes,
            decoder,
            encoder,
            patchified_bn,
            scratch: ManagedWorkspace::new(backend),
        })
    }

    fn pack(
        st: &SafetensorsFile,
        builder: &mut impl BlobSink,
    ) -> Result<(
        VaeDecoderSpec,
        Option<VaeEncoderSpec>,
        Option<PatchifiedBatchNorm2d>,
    )> {
        let pfx = detect_vae_prefix(st)?;
        let is_diffusers = st.contains(&format!("{pfx}decoder.up_blocks.0.resnets.0.conv1.weight"));

        let post_quant_conv = if st.contains(&format!("{pfx}post_quant_conv.weight")) {
            Some(pack_conv2d_nhwc_bf16(
                st,
                &format!("{pfx}post_quant_conv"),
                builder,
            )?)
        } else {
            None
        };
        let dec_conv_in = pack_conv2d_nhwc_bf16(st, &format!("{pfx}decoder.conv_in"), builder)?;
        let z_channels = dec_conv_in.c_in;

        let (dec_mid_b1, dec_mid_a1, dec_mid_b2, up_stages, dec_norm_out, num_levels) =
            if is_diffusers {
                let mb1 =
                    pack_vae_resblock(st, &format!("{pfx}decoder.mid_block.resnets.0"), builder)?;
                let ma1 =
                    pack_vae_attn(st, &format!("{pfx}decoder.mid_block.attentions.0"), builder)?;
                let mb2 =
                    pack_vae_resblock(st, &format!("{pfx}decoder.mid_block.resnets.1"), builder)?;

                let mut n_lvl = 0usize;
                while st.contains(&format!(
                    "{pfx}decoder.up_blocks.{n_lvl}.resnets.0.conv1.weight"
                )) {
                    n_lvl += 1;
                }
                if n_lvl == 0 {
                    bail!("AutoencoderKL (Diffusers): no decoder.up_blocks stages found");
                }
                // Diffusers `decoder.up_blocks.0..N-1` are already ordered in forward execution order!
                let mut stages = Vec::with_capacity(n_lvl);
                for lvl in 0..n_lvl {
                    let mut blocks = Vec::new();
                    let mut attns = Vec::new();
                    let mut bi = 0usize;
                    while st.contains(&format!(
                        "{pfx}decoder.up_blocks.{lvl}.resnets.{bi}.conv1.weight"
                    )) {
                        blocks.push(pack_vae_resblock(
                            st,
                            &format!("{pfx}decoder.up_blocks.{lvl}.resnets.{bi}"),
                            builder,
                        )?);
                        if st.contains(&format!(
                            "{pfx}decoder.up_blocks.{lvl}.attentions.{bi}.to_q.weight"
                        )) {
                            attns.push(pack_vae_attn(
                                st,
                                &format!("{pfx}decoder.up_blocks.{lvl}.attentions.{bi}"),
                                builder,
                            )?);
                        }
                        bi += 1;
                    }
                    let upsample = if st.contains(&format!(
                        "{pfx}decoder.up_blocks.{lvl}.upsamplers.0.conv.weight"
                    )) {
                        Some(pack_conv2d_nhwc_bf16(
                            st,
                            &format!("{pfx}decoder.up_blocks.{lvl}.upsamplers.0.conv"),
                            builder,
                        )?)
                    } else {
                        None
                    };
                    stages.push(VaeUpStage {
                        blocks,
                        attns,
                        upsample,
                    });
                }
                let norm_out = pack_groupnorm_f32(
                    st,
                    &format!("{pfx}decoder.conv_norm_out"),
                    VAE_GN_GROUPS,
                    VAE_GN_EPS,
                    builder,
                )?;
                (mb1, ma1, mb2, stages, norm_out, n_lvl)
            } else {
                let mb1 = pack_vae_resblock(st, &format!("{pfx}decoder.mid.block_1"), builder)?;
                let ma1 = pack_vae_attn(st, &format!("{pfx}decoder.mid.attn_1"), builder)?;
                let mb2 = pack_vae_resblock(st, &format!("{pfx}decoder.mid.block_2"), builder)?;

                let mut n_lvl = 0usize;
                while st.contains(&format!("{pfx}decoder.up.{n_lvl}.block.0.conv1.weight")) {
                    n_lvl += 1;
                }
                if n_lvl == 0 {
                    bail!("AutoencoderKL: no decoder.up stages found");
                }
                let mut stages = Vec::with_capacity(n_lvl);
                for lvl in (0..n_lvl).rev() {
                    let mut blocks = Vec::new();
                    let mut attns = Vec::new();
                    let mut bi = 0usize;
                    while st.contains(&format!("{pfx}decoder.up.{lvl}.block.{bi}.conv1.weight")) {
                        blocks.push(pack_vae_resblock(
                            st,
                            &format!("{pfx}decoder.up.{lvl}.block.{bi}"),
                            builder,
                        )?);
                        if st.contains(&format!("{pfx}decoder.up.{lvl}.attn.{bi}.q.weight")) {
                            attns.push(pack_vae_attn(
                                st,
                                &format!("{pfx}decoder.up.{lvl}.attn.{bi}"),
                                builder,
                            )?);
                        }
                        bi += 1;
                    }
                    let upsample =
                        if st.contains(&format!("{pfx}decoder.up.{lvl}.upsample.conv.weight")) {
                            Some(pack_conv2d_nhwc_bf16(
                                st,
                                &format!("{pfx}decoder.up.{lvl}.upsample.conv"),
                                builder,
                            )?)
                        } else {
                            None
                        };
                    stages.push(VaeUpStage {
                        blocks,
                        attns,
                        upsample,
                    });
                }
                let norm_out = pack_groupnorm_f32(
                    st,
                    &format!("{pfx}decoder.norm_out"),
                    VAE_GN_GROUPS,
                    VAE_GN_EPS,
                    builder,
                )?;
                (mb1, ma1, mb2, stages, norm_out, n_lvl)
            };
        let dec_conv_out = pack_conv2d_nhwc_bf16(st, &format!("{pfx}decoder.conv_out"), builder)?;
        let out_ch = dec_conv_out.c_out;

        let decoder = VaeDecoderSpec {
            z_channels,
            out_ch,
            post_quant_conv,
            conv_in: dec_conv_in,
            mid_block1: dec_mid_b1,
            mid_attn1: dec_mid_a1,
            mid_block2: dec_mid_b2,
            up_stages,
            norm_out: dec_norm_out,
            conv_out: dec_conv_out,
        };

        let encoder = if st.contains(&format!("{pfx}encoder.conv_in.weight")) {
            let enc_conv_in = pack_conv2d_nhwc_bf16(st, &format!("{pfx}encoder.conv_in"), builder)?;
            let in_channels = enc_conv_in.c_in;
            let mut down_stages = Vec::with_capacity(num_levels);
            if is_diffusers {
                for lvl in 0..num_levels {
                    let mut blocks = Vec::new();
                    let mut attns = Vec::new();
                    let mut bi = 0usize;
                    while st.contains(&format!(
                        "{pfx}encoder.down_blocks.{lvl}.resnets.{bi}.conv1.weight"
                    )) {
                        blocks.push(pack_vae_resblock(
                            st,
                            &format!("{pfx}encoder.down_blocks.{lvl}.resnets.{bi}"),
                            builder,
                        )?);
                        if st.contains(&format!(
                            "{pfx}encoder.down_blocks.{lvl}.attentions.{bi}.to_q.weight"
                        )) {
                            attns.push(pack_vae_attn(
                                st,
                                &format!("{pfx}encoder.down_blocks.{lvl}.attentions.{bi}"),
                                builder,
                            )?);
                        }
                        bi += 1;
                    }
                    let downsample = if st.contains(&format!(
                        "{pfx}encoder.down_blocks.{lvl}.downsamplers.0.conv.weight"
                    )) {
                        Some(pack_conv2d_nhwc_bf16(
                            st,
                            &format!("{pfx}encoder.down_blocks.{lvl}.downsamplers.0.conv"),
                            builder,
                        )?)
                    } else {
                        None
                    };
                    down_stages.push(VaeDownStage {
                        blocks,
                        attns,
                        downsample,
                    });
                }
            } else {
                for lvl in 0..num_levels {
                    let mut blocks = Vec::new();
                    let mut attns = Vec::new();
                    let mut bi = 0usize;
                    while st.contains(&format!("{pfx}encoder.down.{lvl}.block.{bi}.conv1.weight")) {
                        blocks.push(pack_vae_resblock(
                            st,
                            &format!("{pfx}encoder.down.{lvl}.block.{bi}"),
                            builder,
                        )?);
                        if st.contains(&format!("{pfx}encoder.down.{lvl}.attn.{bi}.q.weight")) {
                            attns.push(pack_vae_attn(
                                st,
                                &format!("{pfx}encoder.down.{lvl}.attn.{bi}"),
                                builder,
                            )?);
                        }
                        bi += 1;
                    }
                    let downsample = if st
                        .contains(&format!("{pfx}encoder.down.{lvl}.downsample.conv.weight"))
                    {
                        Some(pack_conv2d_nhwc_bf16(
                            st,
                            &format!("{pfx}encoder.down.{lvl}.downsample.conv"),
                            builder,
                        )?)
                    } else {
                        None
                    };
                    down_stages.push(VaeDownStage {
                        blocks,
                        attns,
                        downsample,
                    });
                }
            }
            let (enc_mid_b1, enc_mid_a1, enc_mid_b2, enc_norm_out) = if is_diffusers {
                (
                    pack_vae_resblock(st, &format!("{pfx}encoder.mid_block.resnets.0"), builder)?,
                    pack_vae_attn(st, &format!("{pfx}encoder.mid_block.attentions.0"), builder)?,
                    pack_vae_resblock(st, &format!("{pfx}encoder.mid_block.resnets.1"), builder)?,
                    pack_groupnorm_f32(
                        st,
                        &format!("{pfx}encoder.conv_norm_out"),
                        VAE_GN_GROUPS,
                        VAE_GN_EPS,
                        builder,
                    )?,
                )
            } else {
                (
                    pack_vae_resblock(st, &format!("{pfx}encoder.mid.block_1"), builder)?,
                    pack_vae_attn(st, &format!("{pfx}encoder.mid.attn_1"), builder)?,
                    pack_vae_resblock(st, &format!("{pfx}encoder.mid.block_2"), builder)?,
                    pack_groupnorm_f32(
                        st,
                        &format!("{pfx}encoder.norm_out"),
                        VAE_GN_GROUPS,
                        VAE_GN_EPS,
                        builder,
                    )?,
                )
            };
            let enc_conv_out =
                pack_conv2d_nhwc_bf16(st, &format!("{pfx}encoder.conv_out"), builder)?;
            let double_z_channels = enc_conv_out.c_out;
            let quant_conv = if st.contains(&format!("{pfx}quant_conv.weight")) {
                Some(pack_conv2d_nhwc_bf16(
                    st,
                    &format!("{pfx}quant_conv"),
                    builder,
                )?)
            } else {
                None
            };
            Some(VaeEncoderSpec {
                in_channels,
                z_channels,
                double_z_channels,
                conv_in: enc_conv_in,
                down_stages,
                mid_block1: enc_mid_b1,
                mid_attn1: enc_mid_a1,
                mid_block2: enc_mid_b2,
                norm_out: enc_norm_out,
                conv_out: enc_conv_out,
                quant_conv,
            })
        } else {
            None
        };

        let patchified_bn = if st.contains(&format!("{pfx}bn.running_mean"))
            && st.contains(&format!("{pfx}bn.running_var"))
        {
            let rm = st.read_f32_vec(&format!("{pfx}bn.running_mean"))?;
            let rv = st.read_f32_vec(&format!("{pfx}bn.running_var"))?;
            let patch_sq = rm.len() / z_channels.max(1);
            let patch_size = (patch_sq as f64).sqrt().round() as usize;
            if patch_size * patch_size * z_channels == rm.len() && rm.len() == rv.len() {
                let rs: Vec<f32> = rv.iter().map(|&v| (v + 1e-4f32).sqrt()).collect();
                Some(PatchifiedBatchNorm2d {
                    patch_size,
                    running_mean: rm,
                    running_std: rs,
                })
            } else {
                None
            }
        } else {
            None
        };

        Ok((decoder, encoder, patchified_bn))
    }

    /// Raw decoder `conv_in` channels (`4` for `SD1.5`/`SDXL`, `16` for `Flux.1`/`SD3.5`, `32` for `Flux.2`).
    pub fn z_channels(&self) -> usize {
        self.decoder.z_channels
    }

    /// External DiT latent channels (`128` for `Flux.2` `2x2`-patchified `bn` VAE, else `z_channels()`).
    pub fn external_z_channels(&self) -> usize {
        if let Some(bn) = &self.patchified_bn {
            self.decoder.z_channels * bn.patch_size * bn.patch_size
        } else {
            self.decoder.z_channels
        }
    }

    /// Spatial pixel-per-latent ratio (`16` for `Flux.2` `128ch` latents, `8` for `4ch`/`16ch` VAEs).
    pub fn external_spatial_scale(&self) -> usize {
        let base = 1usize << self.decoder.up_stages.len().saturating_sub(1);
        if let Some(bn) = &self.patchified_bn {
            base * bn.patch_size
        } else {
            base
        }
    }

    pub fn has_patchified_bn(&self) -> bool {
        self.patchified_bn.is_some()
    }

    pub fn out_channels(&self) -> usize {
        self.decoder.out_ch
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_resblock(
        backend: &CudaBackend,
        blk: &VaeResBlockSpec,
        w_base: *const u8,
        x_in: *const c_void,
        tmp_a: *mut c_void,
        tmp_b: *mut c_void,
        im2col: *mut c_void,
        out: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let hw = h * w;
        exec_groupnorm_nhwc_bf16(backend, &blk.norm1, w_base, x_in, tmp_a, n, hw, true);
        exec_conv2d_nhwc_bf16(
            backend,
            &blk.conv1,
            w_base,
            tmp_a,
            im2col,
            tmp_b,
            std::ptr::null(),
            0.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            1,
            1,
        )?;
        exec_groupnorm_nhwc_bf16(backend, &blk.norm2, w_base, tmp_b, tmp_a, n, hw, true);
        if let Some(sc) = &blk.shortcut {
            exec_conv2d_nhwc_bf16(
                backend,
                sc,
                w_base,
                x_in,
                im2col,
                tmp_b,
                std::ptr::null(),
                0.0,
                n,
                h,
                w,
                h,
                w,
                1,
                1,
                (sc.kh / 2) as i32,
                (sc.kw / 2) as i32,
            )?;
            exec_conv2d_nhwc_bf16(
                backend, &blk.conv2, w_base, tmp_a, im2col, out, tmp_b, 1.0, n, h, w, h, w, 1, 1,
                1, 1,
            )?;
        } else {
            exec_conv2d_nhwc_bf16(
                backend, &blk.conv2, w_base, tmp_a, im2col, out, x_in, 1.0, n, h, w, h, w, 1, 1, 1,
                1,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_attn(
        backend: &CudaBackend,
        attn: &VaeAttnSpec,
        w_base: *const u8,
        x_in_out: *mut c_void,
        norm_buf: *mut c_void,
        q_buf: *mut c_void,
        k_buf: *mut c_void,
        vt_buf: *mut c_void,
        scores_buf: *mut c_void,
        n: usize,
        h: usize,
        w: usize,
    ) -> Result<()> {
        let s = h * w;
        let c = attn.q.c_out;
        let stream = backend.compute_stream();

        exec_groupnorm_nhwc_bf16(backend, &attn.norm, w_base, x_in_out, norm_buf, n, s, false);
        exec_conv2d_nhwc_bf16(
            backend,
            &attn.q,
            w_base,
            norm_buf,
            std::ptr::null_mut(),
            q_buf,
            std::ptr::null(),
            0.0,
            n,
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
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
        )?;
        // Put V temporarily in `norm_buf` (`[n, s, c]`)
        exec_conv2d_nhwc_bf16(
            backend,
            &attn.v,
            w_base,
            norm_buf,
            std::ptr::null_mut(),
            scores_buf, // safe temp >= n*s*c*2
            std::ptr::null(),
            0.0,
            n,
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
        // Scores tile follows V inside scores_buf
        let v_total_bytes = ((n * s * c * 2) + 255) & !255;
        let tile_scores_ptr = (scores_buf as *mut u8).add(v_total_bytes) as *mut c_void;

        for b in 0..n {
            let b_off = b * s * c * 2;
            // Transpose V[b] [s, c] -> Vt [c, s] for coalesced Tensor-Core `probs @ V`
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
            &attn.proj_out,
            w_base,
            norm_buf,
            std::ptr::null_mut(),
            q_buf,
            std::ptr::null(),
            0.0,
            n,
            h,
            w,
            h,
            w,
            1,
            1,
            0,
            0,
        )?;
        dk_add_inplace_bf16(x_in_out, q_buf, (n * s * c) as i64, stream);
        Ok(())
    }

    /// Decodes GPU device-resident NCHW latent `z_dev` (`[n, z_channels, h_lat, w_lat]`) directly into
    /// GPU device-resident NCHW image `out_dev` (`[n, out_ch, h_lat * 8, w_lat * 8]`, values in `[-1, 1]`).
    #[allow(clippy::too_many_arguments)]
    pub fn decode_device(
        &mut self,
        z_dev: *const c_void,
        z_dtype: DType,
        out_dev: *mut c_void,
        out_dtype: DType,
        n: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        let result = self.decode_in_scratch(z_dev, z_dtype, out_dev, out_dtype, n, h_lat, w_lat);
        self.scratch.leave_idle();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_in_scratch(
        &mut self,
        z_dev: *const c_void,
        z_dtype: DType,
        out_dev: *mut c_void,
        out_dtype: DType,
        n: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<()> {
        let dtype_code = |dtype| match dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        let methods = DecodeMethods::of_backend();
        let mut scratch = self.decoder.sized_scratch(methods, n, h_lat, w_lat)?;

        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        self.scratch.fit(scratch.bytes())?;
        scratch.map(self.scratch.ptr_offset(0) as *mut u8);
        let dev = DecodeDevice {
            backend: &self.backend,
            w_base: weights[0] as *const u8,
            z_dev,
            z_code: dtype_code(z_dtype),
            out_dev,
            out_code: dtype_code(out_dtype),
        };
        let mut walk = DecodeWalk {
            scratch: &mut scratch,
            methods,
            dev: Some(&dev),
            n,
        };
        unsafe { walk.decode(&self.decoder, h_lat, w_lat) }
    }

    /// Decodes host `z_nchw` (`[n, z_channels, h_lat, w_lat]` raw space OR `[n, 128, h_p, w_p]`
    /// `Flux.2` `bn`-normalized `2x2`-patchified space) into host NCHW `F32` `[n, out_ch, H_px, W_px]`
    /// in `[-1, 1]` as one full frame. How much device memory is free decides where weights
    /// are and never what is decoded: blended tiles are a different image, so tiles are
    /// decoded only by `decode_nchw_tiled_f32`.
    pub fn decode_nchw_f32(
        &mut self,
        z_nchw: &[f32],
        n: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        if let Some(bn) = self.patchified_bn.clone() {
            let ext_c = self.decoder.z_channels * bn.patch_size * bn.patch_size;
            if z_nchw.len() == n * ext_c * h_lat * w_lat {
                let z_unpatched =
                    bn.denormalize_and_unpatchify(z_nchw, n, self.decoder.z_channels, h_lat, w_lat);
                return self.decode_nchw_raw_untiled_f32(
                    &z_unpatched,
                    n,
                    h_lat * bn.patch_size,
                    w_lat * bn.patch_size,
                );
            }
        }
        self.decode_nchw_raw_untiled_f32(z_nchw, n, h_lat, w_lat)
    }

    fn decode_nchw_raw_untiled_f32(
        &mut self,
        z_nchw: &[f32],
        n: usize,
        h_lat: usize,
        w_lat: usize,
    ) -> Result<Vec<f32>> {
        let z_ch = self.decoder.z_channels;
        if z_nchw.len() != n * z_ch * h_lat * w_lat {
            bail!(
                "AutoencoderKL::decode_nchw_f32 expected {} floats, got {}",
                n * z_ch * h_lat * w_lat,
                z_nchw.len()
            );
        }
        let scale = 1usize << self.decoder.up_stages.len().saturating_sub(1);
        let out_elems = n * self.decoder.out_ch * (h_lat * scale) * (w_lat * scale);

        let out_offset = std::mem::size_of_val(z_nchw).next_multiple_of(256);
        let mut io = ManagedWorkspace::with_bytes(&self.backend, out_offset + out_elems * 4)?;
        let mut out = vec![0.0f32; out_elems];
        let submission = io.submission();
        let stream = self.backend.compute_stream();
        submission.workspace.copy_from_host_async(0, bytemuck::cast_slice(z_nchw), stream)?;
        self.decode_device(
            submission.workspace.as_ptr(),
            DType::F32,
            submission.workspace.ptr_offset(out_offset),
            DType::F32,
            n,
            h_lat,
            w_lat,
        )?;
        submission.workspace.copy_to_host_async(out_offset, bytemuck::cast_slice_mut(&mut out), stream)?;
        submission.finish()?;
        Ok(out)
    }

    /// Explicit ComfyUI 3-pass aspect-jittered overlap-feathered tiled 2D decode
    /// (supports both raw `[n, z_ch, h_lat, w_lat]` and `Flux.2` `[n, 128, h_p, w_p]`).
    pub fn decode_nchw_tiled_f32(
        &mut self,
        z_nchw: &[f32],
        n: usize,
        h_lat: usize,
        w_lat: usize,
        tile_h: usize,
        tile_w: usize,
        overlap: usize,
    ) -> Result<Vec<f32>> {
        if let Some(bn) = self.patchified_bn.clone() {
            let ext_c = self.decoder.z_channels * bn.patch_size * bn.patch_size;
            if z_nchw.len() == n * ext_c * h_lat * w_lat {
                let z_unpatched =
                    bn.denormalize_and_unpatchify(z_nchw, n, self.decoder.z_channels, h_lat, w_lat);
                return self.decode_nchw_raw_tiled_f32(
                    &z_unpatched,
                    n,
                    h_lat * bn.patch_size,
                    w_lat * bn.patch_size,
                    tile_h * bn.patch_size,
                    tile_w * bn.patch_size,
                    overlap * bn.patch_size,
                );
            }
        }
        self.decode_nchw_raw_tiled_f32(z_nchw, n, h_lat, w_lat, tile_h, tile_w, overlap)
    }

    fn decode_nchw_raw_tiled_f32(
        &mut self,
        z_nchw: &[f32],
        n: usize,
        h_lat: usize,
        w_lat: usize,
        tile_h: usize,
        tile_w: usize,
        overlap: usize,
    ) -> Result<Vec<f32>> {
        let scale = 1usize << self.decoder.up_stages.len().saturating_sub(1);
        let z_ch = self.decoder.z_channels;
        let out_ch = self.decoder.out_ch;
        crate::tiled_nd::tiled_2d_3pass_f32(
            z_nchw,
            n,
            z_ch,
            h_lat,
            w_lat,
            out_ch,
            h_lat * scale,
            w_lat * scale,
            tile_h,
            tile_w,
            overlap,
            scale as f64,
            |tile_buf, tb, th, tw| {
                let out = self.decode_nchw_raw_untiled_f32(tile_buf, tb, th, tw)?;
                Ok((out, th * scale, tw * scale))
            },
        )
    }

    /// Encodes host NCHW image and returns `Flux.2` `[n, 128, H/16, W/16]` `bn`-normalized latents
    /// when `bn` is present, or raw `[n, z_channels, H/8, W/8]` posterior mode otherwise.
    pub fn encode_nchw_external_f32(
        &mut self,
        img_nchw: &[f32],
        n: usize,
        h_img: usize,
        w_img: usize,
    ) -> Result<Vec<f32>> {
        let raw = self.encode_nchw_f32(img_nchw, n, h_img, w_img)?;
        if let Some(bn) = &self.patchified_bn {
            let num_down = self
                .encoder
                .as_ref()
                .unwrap()
                .down_stages
                .len()
                .saturating_sub(1);
            let h_lat = h_img >> num_down;
            let w_lat = w_img >> num_down;
            return bn.patchify_and_normalize(&raw, n, self.decoder.z_channels, h_lat, w_lat);
        }
        Ok(raw)
    }

    /// Explicit ComfyUI 3-pass aspect-jittered overlap-feathered tiled 2D encode (`tile_px = 512, overlap_px = 64`).
    pub fn encode_nchw_tiled_f32(
        &mut self,
        img_nchw: &[f32],
        n: usize,
        h_img: usize,
        w_img: usize,
        tile_px_h: usize,
        tile_px_w: usize,
        overlap_px: usize,
        apply_patchified_bn: bool,
    ) -> Result<Vec<f32>> {
        let Some(enc) = self.encoder.clone() else {
            bail!("AutoencoderKL archive does not contain encoder weights");
        };
        let num_down = enc.down_stages.len().saturating_sub(1);
        let scale = 1usize << num_down;
        let h_lat = h_img / scale;
        let w_lat = w_img / scale;
        let th = ((tile_px_h / scale).max(8)) * scale;
        let tw = ((tile_px_w / scale).max(8)) * scale;
        let ov = ((overlap_px / scale).max(1)) * scale;
        let raw = crate::tiled_nd::tiled_2d_3pass_f32(
            img_nchw,
            n,
            enc.in_channels,
            h_img,
            w_img,
            enc.z_channels,
            h_lat,
            w_lat,
            th,
            tw,
            ov,
            1.0 / (scale as f64),
            |tile_buf, tb, tih, tiw| {
                let lat = self.encode_nchw_f32(tile_buf, tb, tih, tiw)?;
                Ok((lat, tih / scale, tiw / scale))
            },
        )?;
        if apply_patchified_bn {
            if let Some(bn) = &self.patchified_bn {
                return bn.patchify_and_normalize(&raw, n, enc.z_channels, h_lat, w_lat);
            }
        }
        Ok(raw)
    }

    /// Encodes host NCHW image `img_nchw` (`[n, 3, h_img, w_img]` in `[-1, 1]`) into posterior mode
    /// (`mean`, `[n, z_channels, h_img / 8, w_img / 8]`) matching ComfyUI `VAE.encode`.
    pub fn encode_nchw_f32(
        &mut self,
        img_nchw: &[f32],
        n: usize,
        h_img: usize,
        w_img: usize,
    ) -> Result<Vec<f32>> {
        let Some(enc) = self.encoder.clone() else {
            bail!("AutoencoderKL archive does not contain encoder weights");
        };
        if img_nchw.len() != n * enc.in_channels * h_img * w_img {
            bail!(
                "AutoencoderKL::encode_nchw_f32 expected {} floats, got {}",
                n * enc.in_channels * h_img * w_img,
                img_nchw.len()
            );
        }
        let max_hw = h_img * w_img;
        let num_down = enc.down_stages.len().saturating_sub(1);
        let h_lat = h_img >> num_down;
        let w_lat = w_img >> num_down;
        let lat_hw = h_lat * w_lat;
        let align = |x: usize| (x + 255) & !255;

        // Four full activations: a layer's input and output, and the two a residual
        // block keeps beside them. Attention puts its queries in the first of those two,
        // its transposed values and scores in the second, and its keys where the im2col
        // tile goes, so those regions also hold the widest attention of any stage.
        let need = enc.scratch_needs(n, h_img, w_img);
        let act_bytes = need.act_bytes;
        let im2col_bytes = align(IM2COL_TILE_CAP_BYTES + 4096).max(need.qk_bytes);
        let vt_bytes = need.vt_bytes;

        let off_cur = 0usize;
        let off_nxt = off_cur + act_bytes;
        let off_tmp1 = off_nxt + act_bytes;
        let off_tmp2 = off_tmp1 + act_bytes;
        let off_im2col = off_tmp2 + act_bytes.max(vt_bytes + need.scores_bytes);
        let off_input = off_im2col + im2col_bytes;
        let off_output = off_input + align(std::mem::size_of_val(img_nchw));
        let out_elems = n * enc.double_z_channels * lat_hw;

        // Pinned before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        self.scratch.fit(off_output + out_elems * 4)?;
        let mut full_moments = vec![0.0f32; out_elems];
        let submission = self.scratch.submission();
        let ws = &submission.workspace;
        let s_base = ws.ptr_offset(0) as *mut u8;
        let w_base = weights[0] as *const u8;
        let backend = Arc::clone(&self.backend);
        let stream = backend.compute_stream();

        ws.copy_from_host_async(off_input, bytemuck::cast_slice(img_nchw), stream)?;

        unsafe {
            let mut cur = s_base.add(off_cur) as *mut c_void;
            let mut nxt = s_base.add(off_nxt) as *mut c_void;
            let tmp1 = s_base.add(off_tmp1) as *mut c_void;
            let tmp2 = s_base.add(off_tmp2) as *mut c_void;
            let im2col = s_base.add(off_im2col) as *mut c_void;
            let vt_ptr = s_base.add(off_tmp2) as *mut c_void;
            let sc_ptr = s_base.add(off_tmp2 + vt_bytes) as *mut c_void;

            dk_nchw_to_nhwc_bf16(
                ws.ptr_offset(off_input),
                cur,
                n as i32,
                enc.in_channels as i32,
                max_hw as i32,
                0,
                stream,
            );
            exec_conv2d_nhwc_bf16(
                &backend,
                &enc.conv_in,
                w_base,
                cur,
                im2col,
                nxt,
                std::ptr::null(),
                0.0,
                n,
                h_img,
                w_img,
                h_img,
                w_img,
                1,
                1,
                1,
                1,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            let mut cur_h = h_img;
            let mut cur_w = w_img;
            for stg in &enc.down_stages {
                for (bi, blk) in stg.blocks.iter().enumerate() {
                    Self::exec_resblock(
                        &backend, blk, w_base, cur, tmp1, tmp2, im2col, nxt, n, cur_h, cur_w,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                    if let Some(at) = stg.attns.get(bi) {
                        Self::exec_attn(
                            &backend, at, w_base, cur, nxt, tmp1, im2col, vt_ptr, sc_ptr, n, cur_h,
                            cur_w,
                        )?;
                    }
                }
                if let Some(ds_conv) = &stg.downsample {
                    let next_h = cur_h / 2;
                    let next_w = cur_w / 2;
                    // AutoencoderKL asymmetric pad=(0, 1, 0, 1) -> pad_top=0, pad_left=0!
                    exec_conv2d_nhwc_bf16(
                        &backend,
                        ds_conv,
                        w_base,
                        cur,
                        im2col,
                        nxt,
                        std::ptr::null(),
                        0.0,
                        n,
                        cur_h,
                        cur_w,
                        next_h,
                        next_w,
                        2,
                        2,
                        0,
                        0,
                    )?;
                    std::mem::swap(&mut cur, &mut nxt);
                    cur_h = next_h;
                    cur_w = next_w;
                }
            }

            Self::exec_resblock(
                &backend,
                &enc.mid_block1,
                w_base,
                cur,
                tmp1,
                tmp2,
                im2col,
                nxt,
                n,
                cur_h,
                cur_w,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            Self::exec_attn(
                &backend,
                &enc.mid_attn1,
                w_base,
                cur,
                nxt,
                tmp1,
                im2col,
                vt_ptr,
                sc_ptr,
                n,
                cur_h,
                cur_w,
            )?;

            Self::exec_resblock(
                &backend,
                &enc.mid_block2,
                w_base,
                cur,
                tmp1,
                tmp2,
                im2col,
                nxt,
                n,
                cur_h,
                cur_w,
            )?;
            std::mem::swap(&mut cur, &mut nxt);

            exec_groupnorm_nhwc_bf16(&backend, &enc.norm_out, w_base, cur, nxt, n, lat_hw, true);
            exec_conv2d_nhwc_bf16(
                &backend,
                &enc.conv_out,
                w_base,
                nxt,
                im2col,
                cur,
                std::ptr::null(),
                0.0,
                n,
                cur_h,
                cur_w,
                cur_h,
                cur_w,
                1,
                1,
                1,
                1,
            )?;

            if let Some(qc) = &enc.quant_conv {
                exec_conv2d_nhwc_bf16(
                    &backend,
                    qc,
                    w_base,
                    cur,
                    im2col,
                    nxt,
                    std::ptr::null(),
                    0.0,
                    n,
                    cur_h,
                    cur_w,
                    cur_h,
                    cur_w,
                    1,
                    1,
                    0,
                    0,
                )?;
                std::mem::swap(&mut cur, &mut nxt);
            }

            dk_nhwc_bf16_to_nchw(
                cur,
                ws.ptr_offset(off_output),
                n as i32,
                enc.double_z_channels as i32,
                lat_hw as i32,
                0,
                stream,
            );
        }

        ws.copy_to_host_async(off_output, bytemuck::cast_slice_mut(&mut full_moments), stream)?;
        submission.finish()?;

        // Posterior mode = first `z_channels` of `[mean, logvar]` per batch item
        let mut mean_out = Vec::with_capacity(n * enc.z_channels * lat_hw);
        for b in 0..n {
            let b_start = b * enc.double_z_channels * lat_hw;
            mean_out.extend_from_slice(&full_moments[b_start..b_start + enc.z_channels * lat_hw]);
        }
        Ok(mean_out)
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "autoencoder_kl_vae",
            self.weight_bytes,
            scratch_estimate_bytes.max(self.scratch.mapped_bytes()),
            Vec::new(),
        )
    }
}

impl ParkableStage for AutoencoderKlEngine {
    fn stage_name(&self) -> &str {
        "autoencoder_kl_vae"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let freed = self.scratch.release()?;
        Ok(freed + self.weights.park_to_pinned_host()?)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

#[allow(dead_code)]
fn _assert_bf16_linked() -> bf16 {
    bf16::from_f32(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(c_in: usize, c_out: usize, k: usize) -> Conv2dNhwcSpec {
        Conv2dNhwcSpec {
            c_in,
            c_out,
            kh: k,
            kw: k,
            w_bf16_off: 0,
            bias_f32_off: None,
        }
    }

    fn norm(channels: usize) -> GroupNormSpec {
        GroupNormSpec {
            channels,
            num_groups: 32,
            eps: 1e-6,
            w_f32_off: 0,
            b_f32_off: 0,
        }
    }

    fn block(c_in: usize, c_out: usize, shortcut: Option<usize>) -> VaeResBlockSpec {
        VaeResBlockSpec {
            norm1: norm(c_in),
            conv1: conv(c_in, c_out, 3),
            norm2: norm(c_out),
            conv2: conv(c_out, c_out, 3),
            shortcut: shortcut.map(|k| conv(c_in, c_out, k)),
        }
    }

    fn attn(c: usize) -> VaeAttnSpec {
        VaeAttnSpec {
            norm: norm(c),
            q: conv(c, c, 1),
            k: conv(c, c, 1),
            v: conv(c, c, 1),
            proj_out: conv(c, c, 1),
        }
    }

    /// A decoder whose second stage, after one upsample, narrows 64 to 32 channels through a
    /// 1x1 shortcut, with or without attention there.
    fn decoder(stage_attention: bool) -> VaeDecoderSpec {
        VaeDecoderSpec {
            z_channels: 4,
            out_ch: 3,
            post_quant_conv: None,
            conv_in: conv(4, 64, 3),
            mid_block1: block(64, 64, None),
            mid_attn1: attn(64),
            mid_block2: block(64, 64, None),
            up_stages: vec![
                VaeUpStage {
                    blocks: vec![block(64, 64, None)],
                    attns: vec![],
                    upsample: Some(conv(64, 64, 3)),
                },
                VaeUpStage {
                    blocks: vec![block(64, 32, Some(1))],
                    attns: if stage_attention {
                        vec![attn(32)]
                    } else {
                        vec![]
                    },
                    upsample: None,
                },
            ],
            norm_out: norm(32),
            conv_out: conv(32, 3, 3),
        }
    }

    fn region_bytes(dec: &VaeDecoderSpec, compact: bool, n: usize) -> [usize; 3] {
        let methods = DecodeMethods {
            norm_in_place: compact,
            folds_upsample: if compact {
                |_, _, _, _| true
            } else {
                |_, _, _, _| false
            },
        };
        dec.sized_scratch(methods, n, 4, 4).unwrap().cap
    }

    #[test]
    fn decode_scratch_is_sized_where_each_layer_runs() {
        // 64 latents of 4x4: 16 positions each through the first stage, 64 after its
        // upsample, where 64 channels take 524288 bytes and 32 channels 262144. The mid
        // attention's operands at 16 positions take less than either.
        let dec = decoder(false);
        // Storing the upsampled activation, its convolution reads one activation of 64
        // channels and writes another, and the narrowing block then keeps its 32 channel
        // shortcut beside its input and that input's norm.
        let stored: usize = region_bytes(&dec, false, 64).iter().sum();
        assert_eq!(stored, 2 * 524288 + 262144);
        // Reading through the upsample and writing norms over their inputs, the widest
        // moment is the narrowing block's input beside its shortcut and its first
        // convolution's output.
        let compact: usize = region_bytes(&dec, true, 64).iter().sum();
        assert_eq!(compact, 524288 + 2 * 262144);

        // One latent, with attention in the second stage: it runs at 64 positions, not at
        // the latent's 16, so one region holds its transposed values (64 * 32 * 2 bytes),
        // its values and one tile of 1024 rows of scores, and its queries and keys.
        let operands = 4096 + (4096 + 1024 * 64 * 2) + 2 * 4096;
        for compact in [false, true] {
            let regions = region_bytes(&decoder(true), compact, 1);
            assert_eq!(regions.iter().max(), Some(&operands));
        }
    }

    /// An encoder that downsamples twice and has attention in its second stage, where it
    /// widens 32 to 64 channels.
    fn encoder() -> VaeEncoderSpec {
        VaeEncoderSpec {
            in_channels: 3,
            z_channels: 4,
            double_z_channels: 8,
            conv_in: conv(3, 32, 3),
            down_stages: vec![
                VaeDownStage {
                    blocks: vec![block(32, 32, None)],
                    attns: vec![],
                    downsample: Some(conv(32, 32, 3)),
                },
                VaeDownStage {
                    blocks: vec![block(32, 64, Some(1))],
                    attns: vec![attn(64)],
                    downsample: Some(conv(64, 64, 3)),
                },
                VaeDownStage {
                    blocks: vec![block(64, 64, None)],
                    attns: vec![],
                    downsample: None,
                },
            ],
            mid_block1: block(64, 64, None),
            mid_attn1: attn(64),
            mid_block2: block(64, 64, None),
            norm_out: norm(64),
            conv_out: conv(64, 8, 3),
            quant_conv: None,
        }
    }

    #[test]
    fn encode_scratch_is_sized_where_each_layer_runs() {
        // One 6x9 image: 54 positions, then 3x4 = 12 once the first downsample drops the
        // odd column, then 1x2 = 2 at the latent.
        let need = encoder().scratch_needs(1, 6, 9);
        // The first stage's 32 channels at 54 positions are the largest activation. 3456
        // bytes round up to the regions' 256.
        assert_eq!(need.act_bytes, 3584);
        // The second stage's attention runs at 12 positions: not at the latent's 2, and
        // not at the 13 a quarter of the image's area would give.
        assert_eq!(need.vt_bytes, 12 * 64 * 2);
        assert_eq!(need.qk_bytes, 12 * 64 * 2);
        assert_eq!(need.scores_bytes, 12 * 64 * 2 + 1024 * 12 * 2);
    }
}
