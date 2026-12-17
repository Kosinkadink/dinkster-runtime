//! Depth Anything V2 relative depth from a DINOv2 trunk and DPT decoder.

use crate::host_layout::{CheckpointHost, HostSpec};
use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, DType, HostRamPool, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_gelu_exact_bf16, dk_layer_norm_bf16, flash_attn_bf16_checked,
    EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::{
    exec_linear, pack_linear, BlobSink, BlockStreamer, LinearScratch, LinearSpec, WindowBlobSink,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionPreprocessorKind {
    DepthAnythingV2,
    DepthAnythingV3,
    MoGeV1,
    MoGeV2,
    BiRefNet,
    RtDetrV4,
    SdPoseWholebody,
    Sam31Multiplex,
    Sam3dBody,
}

impl VisionPreprocessorKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DepthAnythingV2 => "depth_anything_v2",
            Self::DepthAnythingV3 => "depth_anything_v3",
            Self::MoGeV1 => "moge_v1",
            Self::MoGeV2 => "moge_v2",
            Self::BiRefNet => "birefnet",
            Self::RtDetrV4 => "rt_detr_v4",
            Self::SdPoseWholebody => "sdpose_wholebody",
            Self::Sam31Multiplex => "sam3_1_multiplex",
            Self::Sam3dBody => "sam_3d_body",
        }
    }

    pub fn supported(st: &SafetensorsFile) -> Result<Self> {
        let kind = Self::detect(st)?;
        if kind != Self::DepthAnythingV2 {
            bail!("Unsupported native vision preprocessor: {}", kind.as_str());
        }
        Ok(kind)
    }

    pub fn detect(st: &SafetensorsFile) -> Result<Self> {
        if st.contains("model.diffusion_model.heatmap_head.final_layer.weight")
            || st.contains("heatmap_head.final_layer.weight")
        {
            return Ok(Self::SdPoseWholebody);
        }
        if st.contains("detector.backbone.vision_backbone.trunk.blocks.0.attn.qkv.weight") {
            return Ok(Self::Sam31Multiplex);
        }
        if st.contains("head_pose.proj.layers.1.weight")
            && st.contains("backbone.layer.0.attention.q_proj.weight")
        {
            return Ok(Self::Sam3dBody);
        }
        if st.contains("bb.layers.0.blocks.0.attn.relative_position_bias_table")
            && st.contains("squeeze_module.0.dec_att.conv1.weight")
        {
            return Ok(Self::BiRefNet);
        }
        if st.contains("backbone.stages.0.blocks.0.aggregation.0.conv.weight")
            && st.contains("encoder.pan_blocks.0.cv1.conv.weight")
        {
            return Ok(Self::RtDetrV4);
        }
        if st.contains("encoder.backbone.blocks.0.attn.qkv.weight")
            && st.contains("points_head.input_blocks.0.weight")
        {
            return Ok(Self::MoGeV2);
        }
        if (st.contains("backbone.encoder.layer.0.attention.attention.query.weight")
            || st.contains("backbone.blocks.0.attn.qkv.weight"))
            && st.contains("head.upsample_blocks.0.0.0.weight")
        {
            return Ok(Self::MoGeV1);
        }
        if st.contains("model.backbone.encoder.layer.0.attention.attention.query.weight")
            || st.contains("backbone.encoder.layer.0.attention.attention.query.weight")
        {
            return Ok(Self::DepthAnythingV3);
        }
        if st.contains("pretrained.blocks.0.attn.qkv.weight")
            && st.contains("depth_head.projects.0.weight")
        {
            return Ok(Self::DepthAnythingV2);
        }
        bail!(
            "Could not auto-detect vision preprocessor family from {}",
            st.path().display()
        )
    }
}

#[derive(Debug, Clone, Default)]
pub struct VisionPreprocessParams {
    /// Minimum short edge in pixels. Both dimensions align to 14-pixel patches; zero selects 280.
    pub target_size: usize,
}

#[derive(Debug, Clone)]
pub struct VisionPreprocessOutput {
    pub kind: VisionPreprocessorKind,
    pub primary_map: (Vec<f32>, Vec<usize>),
}

unsafe fn run_lin_bf16(
    backend: &CudaBackend,
    spec: &LinearSpec,
    base: *const u8,
    inp: *const c_void,
    out: *mut c_void,
    rows: usize,
    lscratch: &LinearScratch,
) -> Result<()> {
    exec_linear(
        backend,
        spec,
        base as *const c_void,
        inp,
        rows,
        DType::BF16,
        InputAct::None,
        std::ptr::null(),
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        out,
        lscratch,
    )
}

/// Converts 4D RGB `[B, H, W, C]` or `[B, C, H, W]` into NCHW `[B, 3, H, W]`.
fn normalize_input_to_nchw3(
    img: &[f32],
    shape: &[usize],
) -> Result<(Vec<f32>, usize, usize, usize)> {
    if shape.len() != 4 {
        bail!(
            "Expected 4D image shape [B, H, W, C] or [B, C, H, W], got {:?}",
            shape
        );
    }
    anyhow::ensure!(!shape.contains(&0), "Empty image dimensions: {shape:?}");
    let total: usize = shape.iter().copied().product();
    if img.len() != total {
        bail!("Image len {} != shape {:?} ({total})", img.len(), shape);
    }
    let b = shape[0];
    if (shape[3] == 3 || shape[3] == 4) && shape[1] > 4 && shape[2] > 4 {
        let (h, w, c) = (shape[1], shape[2], shape[3]);
        let mut out = vec![0.0f32; b * 3 * h * w];
        for bi in 0..b {
            for y in 0..h {
                for x in 0..w {
                    for ci in 0..3 {
                        out[((bi * 3 + ci) * h + y) * w + x] = img[((bi * h + y) * w + x) * c + ci];
                    }
                }
            }
        }
        Ok((out, b, h, w))
    } else if shape[1] == 3 || shape[1] == 4 {
        let (c, h, w) = (shape[1], shape[2], shape[3]);
        if c == 3 {
            Ok((img.to_vec(), b, h, w))
        } else {
            let mut out = vec![0.0f32; b * 3 * h * w];
            for bi in 0..b {
                out[bi * 3 * h * w..(bi + 1) * 3 * h * w]
                    .copy_from_slice(&img[bi * 4 * h * w..bi * 4 * h * w + 3 * h * w]);
            }
            Ok((out, b, h, w))
        }
    } else {
        bail!("Unsupported 4D RGB layout {:?}", shape);
    }
}

// DINO uses the non-antialiased cubic kernel with replicated borders. Its
// position grid uses a fractional scale even though the output size is integral.
fn resize_cubic(src: &[f32], ih: usize, iw: usize, oh: usize, ow: usize, offset: f32) -> Vec<f32> {
    if (ih, iw) == (oh, ow) {
        return src.to_vec();
    }
    let axis = |n: usize, m: usize| {
        let scale = n as f32 / (m as f32 + offset);
        (0..m)
            .map(|i| {
                let x = (i as f32 + 0.5) * scale - 0.5;
                [-1, 0, 1, 2].map(|delta| {
                    let j = x.floor() as isize + delta;
                    let t = (x - j as f32).abs();
                    let weight = if t < 1.0 {
                        (1.25 * t - 2.25) * t * t + 1.0
                    } else {
                        -0.75 * (((t - 5.0) * t + 8.0) * t - 4.0)
                    };
                    (j.clamp(0, n as isize - 1) as usize, weight)
                })
            })
            .collect::<Vec<_>>()
    };
    let ys = axis(ih, oh);
    let xs = axis(iw, ow);
    let mut dst = Vec::with_capacity(src.len() / (ih * iw) * oh * ow);
    for plane in src.chunks_exact(ih * iw) {
        for row in &ys {
            for col in &xs {
                let mut value = 0.0;
                for &(y, wy) in row {
                    let mut horizontal = 0.0;
                    for &(x, wx) in col {
                        horizontal += wx * plane[y * iw + x];
                    }
                    value += wy * horizontal;
                }
                dst.push(value);
            }
        }
    }
    dst
}

fn resize_bilinear_nchw(
    src: &[f32],
    b: usize,
    c: usize,
    ih: usize,
    iw: usize,
    oh: usize,
    ow: usize,
) -> Vec<f32> {
    if ih == oh && iw == ow {
        return src.to_vec();
    }
    let mut dst = vec![0.0f32; b * c * oh * ow];
    // The DPT fusion blocks and final depth resize both align corner pixels.
    let sy = (ih - 1) as f32 / (oh - 1).max(1) as f32;
    let sx = (iw - 1) as f32 / (ow - 1).max(1) as f32;
    for bi in 0..b {
        for ci in 0..c {
            let s_plane = &src[(bi * c + ci) * ih * iw..(bi * c + ci + 1) * ih * iw];
            let d_plane = &mut dst[(bi * c + ci) * oh * ow..(bi * c + ci + 1) * oh * ow];
            for oy in 0..oh {
                let fy = (oy as f32 * sy).min((ih - 1) as f32);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(ih - 1);
                let wy = fy - (y0 as f32);
                for ox in 0..ow {
                    let fx = (ox as f32 * sx).min((iw - 1) as f32);
                    let x0 = fx.floor() as usize;
                    let x1 = (x0 + 1).min(iw - 1);
                    let wx = fx - (x0 as f32);
                    let v00 = s_plane[y0 * iw + x0];
                    let v01 = s_plane[y0 * iw + x1];
                    let v10 = s_plane[y1 * iw + x0];
                    let v11 = s_plane[y1 * iw + x1];
                    d_plane[oy * ow + ox] = (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy)
                        + (v10 * (1.0 - wx) + v11 * wx) * wy;
                }
            }
        }
    }
    dst
}

fn imagenet_norm_nchw(x: &mut [f32], b: usize, h: usize, w: usize) {
    let mean = [0.485f32, 0.456, 0.406];
    let std = [0.229f32, 0.224, 0.225];
    let hw = h * w;
    for bi in 0..b {
        for ci in 0..3 {
            let plane = &mut x[(bi * 3 + ci) * hw..(bi * 3 + ci + 1) * hw];
            let m = mean[ci];
            let inv_s = 1.0 / std[ci];
            for v in plane {
                *v = (*v - m) * inv_s;
            }
        }
    }
}

#[derive(Clone)]
struct HostConv2d {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
    groups: usize,
}

impl HostConv2d {
    fn load(
        st: &SafetensorsFile,
        pfx: &str,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        groups: usize,
    ) -> Result<Self> {
        let wk = format!("{pfx}.weight");
        let meta = st.meta(&wk)?;
        let c_out = meta.shape[0];
        let c_in = meta.shape[1] * groups;
        let (kh, kw) = if meta.shape.len() == 4 {
            (meta.shape[2], meta.shape[3])
        } else {
            (1, 1)
        };
        let w = st.read_f32_vec(&wk)?;
        let bk = format!("{pfx}.bias");
        let b = if st.contains(&bk) {
            st.read_f32_vec(&bk)?
        } else {
            Vec::new()
        };
        Ok(Self {
            w,
            b,
            c_in,
            c_out,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            groups,
        })
    }

    fn forward(&self, x: &[f32], b: usize, h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let oh = (h + 2 * self.ph - self.kh) / self.sh + 1;
        let ow = (w + 2 * self.pw - self.kw) / self.sw + 1;
        let mut out = vec![0.0f32; b * self.c_out * oh * ow];
        let cin_g = self.c_in / self.groups;
        let cout_g = self.c_out / self.groups;
        for bi in 0..b {
            for g in 0..self.groups {
                for co in 0..cout_g {
                    let oc = g * cout_g + co;
                    let bv = self.b.get(oc).copied().unwrap_or_default();
                    for oy in 0..oh {
                        for ox in 0..ow {
                            let mut acc = bv;
                            for ci in 0..cin_g {
                                let ic = g * cin_g + ci;
                                for ky in 0..self.kh {
                                    let iy = (oy * self.sh + ky) as isize - self.ph as isize;
                                    if iy < 0 || iy >= h as isize {
                                        continue;
                                    }
                                    for kx in 0..self.kw {
                                        let ix = (ox * self.sw + kx) as isize - self.pw as isize;
                                        if ix < 0 || ix >= w as isize {
                                            continue;
                                        }
                                        let xv = x[((bi * self.c_in + ic) * h + iy as usize) * w
                                            + ix as usize];
                                        let wv = self.w
                                            [((oc * cin_g + ci) * self.kh + ky) * self.kw + kx];
                                        acc += xv * wv;
                                    }
                                }
                            }
                            out[((bi * self.c_out + oc) * oh + oy) * ow + ox] = acc;
                        }
                    }
                }
            }
        }
        (out, oh, ow)
    }
}

#[derive(Clone)]
struct HostConvTranspose2d {
    w: Vec<f32>, // [Cin, Cout, Kh, Kw]
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    ph: usize,
    pw: usize,
}

impl HostConvTranspose2d {
    fn load(
        st: &SafetensorsFile,
        pfx: &str,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
    ) -> Result<Self> {
        let wk = format!("{pfx}.weight");
        let meta = st.meta(&wk)?;
        let (c_in, c_out, kh, kw) = (meta.shape[0], meta.shape[1], meta.shape[2], meta.shape[3]);
        let w = st.read_f32_vec(&wk)?;
        let bk = format!("{pfx}.bias");
        let b = if st.contains(&bk) {
            st.read_f32_vec(&bk)?
        } else {
            Vec::new()
        };
        Ok(Self {
            w,
            b,
            c_in,
            c_out,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
        })
    }

    fn forward(&self, x: &[f32], b: usize, h: usize, w: usize) -> (Vec<f32>, usize, usize) {
        let oh = (h - 1) * self.sh + self.kh - 2 * self.ph;
        let ow = (w - 1) * self.sw + self.kw - 2 * self.pw;
        let mut out = vec![0.0f32; b * self.c_out * oh * ow];
        for bi in 0..b {
            for oc in 0..self.c_out {
                let bv = self.b.get(oc).copied().unwrap_or_default();
                out[(bi * self.c_out + oc) * oh * ow..(bi * self.c_out + oc + 1) * oh * ow]
                    .fill(bv);
            }
            for ic in 0..self.c_in {
                for iy in 0..h {
                    for ix in 0..w {
                        let xv = x[((bi * self.c_in + ic) * h + iy) * w + ix];
                        if xv == 0.0 {
                            continue;
                        }
                        for oc in 0..self.c_out {
                            let w_base = ((ic * self.c_out + oc) * self.kh) * self.kw;
                            for ky in 0..self.kh {
                                let oy = (iy * self.sh + ky) as isize - self.ph as isize;
                                if oy < 0 || oy >= oh as isize {
                                    continue;
                                }
                                for kx in 0..self.kw {
                                    let ox = (ix * self.sw + kx) as isize - self.pw as isize;
                                    if ox < 0 || ox >= ow as isize {
                                        continue;
                                    }
                                    out[((bi * self.c_out + oc) * oh + oy as usize) * ow
                                        + ox as usize] += xv * self.w[w_base + ky * self.kw + kx];
                                }
                            }
                        }
                    }
                }
            }
        }
        (out, oh, ow)
    }
}

struct VitFfnSpec {
    fc1: LinearSpec,
    fc2: LinearSpec,
}

struct VitBlockGpuSpec {
    norm1_w: usize,
    norm1_b: usize,
    qkv: LinearSpec,
    proj: LinearSpec,
    ls1: Option<usize>,
    norm2_w: usize,
    norm2_b: usize,
    ffn: VitFfnSpec,
    ls2: Option<usize>,
}

struct VitGpuTrunk {
    pub patch_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    patch_w: Vec<f32>, // [D, 3, P, P]
    patch_b: Vec<f32>,
    cls_token: Vec<f32>,
    pos_embed: Vec<f32>,
    pos_grid_hw: usize,
    blocks: Vec<VitBlockGpuSpec>,
    final_norm_w: usize,
    final_norm_b: usize,
}

impl VitGpuTrunk {
    fn pack_vector(st: &SafetensorsFile, key: &str, blob: &mut impl BlobSink) -> Result<usize> {
        let (offset, dst) = blob.alloc_aligned_slice(st.bf16_byte_len(key)?);
        if !dst.is_empty() {
            st.write_bf16_into(key, dst)?;
        }
        Ok(offset)
    }
    fn pack_ln(
        st: &SafetensorsFile,
        pfx: &str,
        blob: &mut impl BlobSink,
    ) -> Result<(usize, usize)> {
        Ok((
            Self::pack_vector(st, &format!("{pfx}.weight"), blob)?,
            Self::pack_vector(st, &format!("{pfx}.bias"), blob)?,
        ))
    }
    fn pack_blocks(
        st: &SafetensorsFile,
        blob: &mut impl BlobSink,
    ) -> Result<(Vec<VitBlockGpuSpec>, usize, usize)> {
        let root = "pretrained.";
        let mut blocks = Vec::new();
        let mut li = 0usize;
        loop {
            if st.contains(&format!("{root}blocks.{li}.attn.qkv.weight")) {
                let bp = format!("{root}blocks.{li}");
                let (norm1_w, norm1_b) = Self::pack_ln(st, &format!("{bp}.norm1"), blob)?;
                let (norm2_w, norm2_b) = Self::pack_ln(st, &format!("{bp}.norm2"), blob)?;
                let qkv = pack_linear(st, &format!("{bp}.attn.qkv"), DType::BF16, None, blob)?;
                let proj = pack_linear(st, &format!("{bp}.attn.proj"), DType::BF16, None, blob)?;
                let fc1 = pack_linear(st, &format!("{bp}.mlp.fc1"), DType::BF16, None, blob)?;
                let fc2 = pack_linear(st, &format!("{bp}.mlp.fc2"), DType::BF16, None, blob)?;
                let mut scale = |which: &str| -> Result<Option<usize>> {
                    let key = format!("{bp}.{which}.gamma");
                    st.contains(&key)
                        .then(|| Self::pack_vector(st, &key, blob))
                        .transpose()
                };
                let ls1 = scale("ls1")?;
                let ls2 = scale("ls2")?;
                blocks.push(VitBlockGpuSpec {
                    norm1_w,
                    norm1_b,
                    qkv,
                    proj,
                    ls1,
                    norm2_w,
                    norm2_b,
                    ffn: VitFfnSpec { fc1, fc2 },
                    ls2,
                });
            } else {
                break;
            }
            li += 1;
        }
        if blocks.is_empty() {
            bail!("No ViT blocks found under '{root}'");
        }

        let (final_norm_w, final_norm_b) = Self::pack_ln(st, "pretrained.norm", blob)?;
        Ok((blocks, final_norm_w, final_norm_b))
    }

    fn load_dino(st: &SafetensorsFile, blob: &mut impl BlobSink) -> Result<Self> {
        let root = "pretrained.";
        let pw_key = format!("{root}patch_embed.proj.weight");
        let p_sh = &st.meta(&pw_key)?.shape;
        anyhow::ensure!(
            matches!(p_sh.as_slice(), [384 | 768 | 1024, 3, 14, 14])
                && !st.contains("pretrained.register_tokens"),
            "Unsupported Depth Anything V2 patch embedding"
        );
        let (hidden_size, patch_size) = (p_sh[0], p_sh[2]);
        let patch_w = st.read_f32_vec(&pw_key)?;
        let patch_b = st.read_f32_vec(&format!("{root}patch_embed.proj.bias"))?;

        let cls_token = st.read_f32_vec("pretrained.cls_token")?;
        let pos_embed = st.read_f32_vec("pretrained.pos_embed")?;
        let pos_grid_hw = (pos_embed.len() / hidden_size).saturating_sub(1).isqrt();
        anyhow::ensure!(
            pos_grid_hw > 0
                && pos_embed.len() == (1 + pos_grid_hw * pos_grid_hw) * hidden_size
                && cls_token.len() == hidden_size
                && patch_b.len() == hidden_size,
            "Invalid DINOv2 embeddings"
        );

        let head_dim = 64usize;
        let num_heads = hidden_size / head_dim;

        let (blocks, final_norm_w, final_norm_b) = Self::pack_blocks(st, blob)?;
        let mlp_hidden = blocks[0].ffn.fc1.out_features;
        Ok(Self {
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            mlp_hidden,
            patch_w,
            patch_b,
            cls_token,
            pos_embed,
            pos_grid_hw,
            blocks,
            final_norm_w,
            final_norm_b,
        })
    }

    /// DPT consumes normalized patch features in NCHW order, without the class token.
    fn forward_taps(
        &self,
        backend: &Arc<CudaBackend>,
        w_base: *const u8,
        img_nchw: &[f32],
        b: usize,
        h: usize,
        w: usize,
        tap_layers: &[usize],
    ) -> Result<Vec<Vec<f32>>> {
        let p = self.patch_size;
        let gh = h / p;
        let gw = w / p;
        let n_patches = gh * gw;
        let seq = 1 + n_patches;
        let d = self.hidden_size;

        let g0 = self.pos_grid_hw;
        let mut src_nchw = vec![0.0f32; d * g0 * g0];
        for idx in 0..(g0 * g0) {
            for ci in 0..d {
                src_nchw[ci * g0 * g0 + idx] = self.pos_embed[d + idx * d + ci];
            }
        }
        let patch_pe = resize_cubic(&src_nchw, g0, g0, gh, gw, 0.1);

        // Patchify `[B, 3, H, W]` -> `[B, seq, D]` BF16:
        let mut x_bf16 = vec![bf16::from_f32(0.0); b * seq * d];
        for bi in 0..b {
            for ci in 0..d {
                x_bf16[bi * seq * d + ci] = bf16::from_f32(self.cls_token[ci] + self.pos_embed[ci]);
            }
            for py in 0..gh {
                for px in 0..gw {
                    let pi = py * gw + px;
                    let dst = &mut x_bf16[(bi * seq + 1 + pi) * d..(bi * seq + 1 + pi + 1) * d];
                    for oc in 0..d {
                        let mut s = self.patch_b[oc] + patch_pe[oc * n_patches + pi];
                        for ic in 0..3 {
                            let img_plane = &img_nchw[(bi * 3 + ic) * h * w..];
                            let w_plane = &self.patch_w[(oc * 3 + ic) * p * p..];
                            for ky in 0..p {
                                let row_i = &img_plane[(py * p + ky) * w + px * p..];
                                let row_w = &w_plane[ky * p..];
                                for kx in 0..p {
                                    s += row_i[kx] * row_w[kx];
                                }
                            }
                        }
                        dst[oc] = bf16::from_f32(s);
                    }
                }
            }
        }

        let align = |n: usize| (n + 255) & !255;
        let rows = b * seq;
        let x_bytes = align(rows * d * 2);
        let qkv_bytes = align(rows * 3 * d * 2);
        let ff_bytes = align(rows * 2 * self.mlp_hidden * 2);
        let qi8_bytes = align(rows * self.mlp_hidden.max(d));
        let rsc_bytes = align(rows * 4);
        let ci32_bytes = align(rows * self.mlp_hidden.max(3 * d) * 4);
        let act_bytes = align(self.mlp_hidden * self.mlp_hidden.max(d) * 2);

        let total =
            4 * x_bytes + qkv_bytes + ff_bytes + qi8_bytes + rsc_bytes + ci32_bytes + act_bytes;
        let sc_vmm = VmmAllocation::alloc(backend, total)?;
        let s_base = sc_vmm.as_ptr();
        let mut cur = 0usize;
        let mut take = |sz: usize| -> usize {
            let o = cur;
            cur += sz;
            o
        };
        let off_x = take(x_bytes);
        let off_norm = take(x_bytes);
        let off_attn = take(x_bytes);
        let off_tap = take(x_bytes);
        let off_qkv = take(qkv_bytes);
        let off_ff1 = take(ff_bytes);
        let off_qi8 = take(qi8_bytes);
        let off_rsc = take(rsc_bytes);
        let off_ci32 = take(ci32_bytes);
        let off_act = take(act_bytes);

        let stream = backend.compute_stream();
        sc_vmm.copy_from_host_async(off_x, bytemuck::cast_slice(&x_bf16), stream)?;

        let mut results = Vec::with_capacity(tap_layers.len());

        unsafe {
            let lscratch = LinearScratch {
                q_act_i8: s_base.add(off_qi8) as *mut i8,
                row_scales: s_base.add(off_rsc) as *mut f32,
                c_i32: s_base.add(off_ci32) as *mut i32,
                act_buf: s_base.add(off_act) as *mut c_void,
            };
            let px = s_base.add(off_x) as *mut c_void;
            let pnorm = s_base.add(off_norm) as *mut c_void;
            let pattn = s_base.add(off_attn) as *mut c_void;
            let pqkv = s_base.add(off_qkv) as *mut c_void;
            let pff1 = s_base.add(off_ff1) as *mut c_void;

            for (li, blk) in self.blocks.iter().enumerate() {
                dk_layer_norm_bf16(
                    px,
                    w_base.add(blk.norm1_w) as *const c_void,
                    w_base.add(blk.norm1_b) as *const c_void,
                    pnorm,
                    rows as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
                run_lin_bf16(backend, &blk.qkv, w_base, pnorm, pqkv, rows, &lscratch)?;
                flash_attn_bf16_checked(
                    pqkv,
                    (seq) * (3 * d),
                    3 * d,
                    pqkv.add(d * 2),
                    (seq) * (3 * d),
                    3 * d,
                    pqkv.add(2 * d * 2),
                    (seq) * (3 * d),
                    3 * d,
                    pattn,
                    b,
                    seq,
                    seq,
                    self.num_heads,
                    self.num_heads,
                    self.head_dim,
                    false,
                    stream,
                )?;
                run_lin_bf16(backend, &blk.proj, w_base, pattn, pnorm, rows, &lscratch)?;
                if let Some(ref ls) = blk.ls1 {
                    let pls = w_base.add(*ls) as *const c_void;
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        px,
                        pnorm,
                        ((rows) * (d)) as i64,
                        (d) as i64,
                        pls,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (rows) as i32,
                        (d) as i32,
                        stream,
                    );
                } else {
                    dk_add_inplace_bf16(px, pnorm, (rows * d) as i64, stream);
                }

                dk_layer_norm_bf16(
                    px,
                    w_base.add(blk.norm2_w) as *const c_void,
                    w_base.add(blk.norm2_b) as *const c_void,
                    pnorm,
                    rows as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
                let VitFfnSpec { fc1, fc2 } = &blk.ffn;
                run_lin_bf16(backend, fc1, w_base, pnorm, pff1, rows, &lscratch)?;
                dk_gelu_exact_bf16(pff1, pff1, (rows * fc1.out_features) as i64, stream);
                run_lin_bf16(backend, fc2, w_base, pff1, pnorm, rows, &lscratch)?;
                if let Some(ref ls) = blk.ls2 {
                    let pls = w_base.add(*ls) as *const c_void;
                    dinkster_kernels::dk_gated_residual_adaln_bf16(
                        px,
                        pnorm,
                        ((rows) * (d)) as i64,
                        (d) as i64,
                        pls,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        (rows) as i32,
                        (d) as i32,
                        stream,
                    );
                } else {
                    dk_add_inplace_bf16(px, pnorm, (rows * d) as i64, stream);
                }

                if tap_layers.contains(&li) {
                    let ptap = s_base.add(off_tap) as *mut c_void;
                    dk_layer_norm_bf16(
                        px,
                        w_base.add(self.final_norm_w) as *const c_void,
                        w_base.add(self.final_norm_b) as *const c_void,
                        ptap,
                        rows as i64,
                        d as i64,
                        1e-6,
                        stream,
                    );
                    let mut h_tap = vec![bf16::from_f32(0.0); rows * d];
                    sc_vmm.copy_to_host_async(
                        off_tap,
                        bytemuck::cast_slice_mut(&mut h_tap),
                        stream,
                    )?;
                    backend.sync_compute()?;

                    let mut patches_nchw = vec![0.0f32; b * d * n_patches];
                    for bi in 0..b {
                        for pi in 0..n_patches {
                            let row = &h_tap[(bi * seq + 1 + pi) * d..];
                            for ci in 0..d {
                                patches_nchw[(bi * d + ci) * n_patches + pi] = row[ci].to_f32();
                            }
                        }
                    }
                    results.push(patches_nchw);
                }
            }
        }
        Ok(results)
    }
}

// ============================================================================
// DPT RefineNet Pyramid Head (`Depth Anything v2`)
// ============================================================================

struct RefineNetUnit {
    rcu1: Option<(HostConv2d, HostConv2d)>,
    rcu2: (HostConv2d, HostConv2d),
    out_conv: HostConv2d,
}

impl RefineNetUnit {
    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let rcu1 = if st.contains(&format!("{pfx}.resConfUnit1.conv1.weight")) {
            Some((
                HostConv2d::load(st, &format!("{pfx}.resConfUnit1.conv1"), 1, 1, 1, 1, 1)?,
                HostConv2d::load(st, &format!("{pfx}.resConfUnit1.conv2"), 1, 1, 1, 1, 1)?,
            ))
        } else {
            None
        };
        let rcu2 = (
            HostConv2d::load(st, &format!("{pfx}.resConfUnit2.conv1"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}.resConfUnit2.conv2"), 1, 1, 1, 1, 1)?,
        );
        let out_conv = HostConv2d::load(st, &format!("{pfx}.out_conv"), 1, 1, 0, 0, 1)?;
        Ok(Self {
            rcu1,
            rcu2,
            out_conv,
        })
    }

    fn run_rcu(
        c1: &HostConv2d,
        c2: &HostConv2d,
        x: &[f32],
        b: usize,
        h: usize,
        w: usize,
    ) -> Vec<f32> {
        let xr: Vec<f32> = x.iter().map(|v| v.max(0.0)).collect();
        let (mut y, _, _) = c1.forward(&xr, b, h, w);
        for v in &mut y {
            *v = v.max(0.0);
        }
        let (mut y, _, _) = c2.forward(&y, b, h, w);
        for (yv, &xv) in y.iter_mut().zip(x.iter()) {
            *yv += xv;
        }
        y
    }

    fn forward(
        &self,
        high: &[f32],
        low_opt: Option<(&[f32], usize, usize)>,
        b: usize,
        c: usize,
        hh: usize,
        hw: usize,
        out_h: usize,
        out_w: usize,
    ) -> Vec<f32> {
        let mut out = high.to_vec();
        if let (Some((c1, c2)), Some((low, lh, lw))) = (&self.rcu1, low_opt) {
            let r = Self::run_rcu(c1, c2, low, b, lh, lw);
            let r_up = resize_bilinear_nchw(&r, b, c, lh, lw, hh, hw);
            for (o, &rv) in out.iter_mut().zip(r_up.iter()) {
                *o += rv;
            }
        }
        let out = Self::run_rcu(&self.rcu2.0, &self.rcu2.1, &out, b, hh, hw);
        let up = resize_bilinear_nchw(&out, b, c, hh, hw, out_h, out_w);
        self.out_conv.forward(&up, b, out_h, out_w).0
    }
}

struct DptHeadHost {
    projects: [HostConv2d; 4],
    resize_0: HostConvTranspose2d,
    resize_1: HostConvTranspose2d,
    resize_3: HostConv2d,
    layer_rn: [HostConv2d; 4],
    refinenet4: RefineNetUnit,
    refinenet3: RefineNetUnit,
    refinenet2: RefineNetUnit,
    refinenet1: RefineNetUnit,
    out_conv1: HostConv2d,
    out_conv2_0: HostConv2d,
    out_conv2_2: HostConv2d,
}

impl DptHeadHost {
    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let projects = [
            HostConv2d::load(st, &format!("{pfx}projects.0"), 1, 1, 0, 0, 1)?,
            HostConv2d::load(st, &format!("{pfx}projects.1"), 1, 1, 0, 0, 1)?,
            HostConv2d::load(st, &format!("{pfx}projects.2"), 1, 1, 0, 0, 1)?,
            HostConv2d::load(st, &format!("{pfx}projects.3"), 1, 1, 0, 0, 1)?,
        ];
        let resize_0 = HostConvTranspose2d::load(st, &format!("{pfx}resize_layers.0"), 4, 4, 0, 0)?;
        let resize_1 = HostConvTranspose2d::load(st, &format!("{pfx}resize_layers.1"), 2, 2, 0, 0)?;
        let resize_3 = HostConv2d::load(st, &format!("{pfx}resize_layers.3"), 2, 2, 1, 1, 1)?;
        let layer_rn = [
            HostConv2d::load(st, &format!("{pfx}scratch.layer1_rn"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}scratch.layer2_rn"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}scratch.layer3_rn"), 1, 1, 1, 1, 1)?,
            HostConv2d::load(st, &format!("{pfx}scratch.layer4_rn"), 1, 1, 1, 1, 1)?,
        ];
        let refinenet4 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet4"))?;
        let refinenet3 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet3"))?;
        let refinenet2 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet2"))?;
        let refinenet1 = RefineNetUnit::load(st, &format!("{pfx}scratch.refinenet1"))?;
        let out_conv1 = HostConv2d::load(st, &format!("{pfx}scratch.output_conv1"), 1, 1, 1, 1, 1)?;
        let out_conv2_0 =
            HostConv2d::load(st, &format!("{pfx}scratch.output_conv2.0"), 1, 1, 1, 1, 1)?;
        let out_conv2_2 =
            HostConv2d::load(st, &format!("{pfx}scratch.output_conv2.2"), 1, 1, 0, 0, 1)?;
        Ok(Self {
            projects,
            resize_0,
            resize_1,
            resize_3,
            layer_rn,
            refinenet4,
            refinenet3,
            refinenet2,
            refinenet1,
            out_conv1,
            out_conv2_0,
            out_conv2_2,
        })
    }

    fn forward(
        &self,
        taps: &[Vec<f32>],
        b: usize,
        gh: usize,
        gw: usize,
        patch_h: usize,
        patch_w: usize,
    ) -> Vec<f32> {
        let (p0, _, _) = self.projects[0].forward(&taps[0], b, gh, gw);
        let (r0, h0, w0) = self.resize_0.forward(&p0, b, gh, gw);
        let (l1, _, _) = self.layer_rn[0].forward(&r0, b, h0, w0);

        let (p1, _, _) = self.projects[1].forward(&taps[1], b, gh, gw);
        let (r1, h1, w1) = self.resize_1.forward(&p1, b, gh, gw);
        let (l2, _, _) = self.layer_rn[1].forward(&r1, b, h1, w1);

        let (p2, _, _) = self.projects[2].forward(&taps[2], b, gh, gw);
        let (l3, h2, w2) = self.layer_rn[2].forward(&p2, b, gh, gw);

        let (p3, _, _) = self.projects[3].forward(&taps[3], b, gh, gw);
        let (r3, h3, w3) = self.resize_3.forward(&p3, b, gh, gw);
        let (l4, _, _) = self.layer_rn[3].forward(&r3, b, h3, w3);

        let f_ch = self.layer_rn[0].c_out;
        let path4 = self.refinenet4.forward(&l4, None, b, f_ch, h3, w3, h2, w2);
        let path3 = self
            .refinenet3
            .forward(&path4, Some((&l3, h2, w2)), b, f_ch, h2, w2, h1, w1);
        let path2 = self
            .refinenet2
            .forward(&path3, Some((&l2, h1, w1)), b, f_ch, h1, w1, h0, w0);
        let path1 =
            self.refinenet1
                .forward(&path2, Some((&l1, h0, w0)), b, f_ch, h0, w0, h0 * 2, w0 * 2);

        let (c1_out, ch1, cw1) = self.out_conv1.forward(&path1, b, h0 * 2, w0 * 2);
        let up_feat =
            resize_bilinear_nchw(&c1_out, b, self.out_conv1.c_out, ch1, cw1, patch_h, patch_w);
        let (mut d0, _, _) = self.out_conv2_0.forward(&up_feat, b, patch_h, patch_w);
        for v in &mut d0 {
            *v = v.max(0.0);
        }
        let (mut depth_out, _, _) = self.out_conv2_2.forward(&d0, b, patch_h, patch_w);
        for v in &mut depth_out {
            *v = v.max(0.0);
        }
        depth_out
    }
}

struct DepthAnything {
    trunk: VitGpuTrunk,
    head: DptHeadHost,
    tap_layers: [usize; 4],
}

impl HostSpec for DepthAnything {
    fn load_host(st: &SafetensorsFile, holder: usize) -> Result<(Self, usize, usize)> {
        let mut host_bytes = 0;
        for key in st.tensor_names() {
            if key.starts_with("depth_head.")
                || key.starts_with("pretrained.patch_embed.proj.")
                || matches!(key, "pretrained.cls_token" | "pretrained.pos_embed")
            {
                host_bytes += st.meta(key)?.numel() * size_of::<f32>();
            }
        }
        HostRamPool::global().ensure_host_ram_budget(host_bytes, holder);
        let mut blob = WindowBlobSink::measure();
        let trunk = VitGpuTrunk::load_dino(st, &mut blob)?;
        let tap_layers = match trunk.blocks.len() {
            12 => [2, 5, 8, 11],
            24 => [4, 11, 17, 23],
            n => bail!("Unsupported Depth Anything V2 trunk with {n} blocks"),
        };
        let head = DptHeadHost::load(st, "depth_head.")?;
        anyhow::ensure!(
            head.projects.iter().all(|p| p.c_in == trunk.hidden_size)
                && head.out_conv2_2.c_out == 1,
            "Incompatible Depth Anything V2 decoder"
        );
        Ok((
            Self {
                trunk,
                head,
                tap_layers,
            },
            host_bytes,
            blob.next_offset(),
        ))
    }
}

pub struct VisionPreprocessorEngine {
    backend: Arc<CudaBackend>,
    pub kind: VisionPreprocessorKind,
    host: Arc<CheckpointHost<DepthAnything>>,
    weights: BlockStreamer,
}

impl VisionPreprocessorEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let kind = VisionPreprocessorKind::supported(st)?;
        static HOSTS: crate::HostRegistry<CheckpointHost<DepthAnything>> = OnceLock::new();
        let host = CheckpointHost::shared(&HOSTS, st.path())?;
        let layout = host.acquire()?;
        let (_, weights) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &host.source.canonical_path,
            "depth_anything_v2.weights",
            &[layout.weight_bytes],
            0,
            |st, _, writer| VitGpuTrunk::pack_blocks(st, writer).map(drop),
        )?;
        host.source.verify()?;
        Ok(Self {
            backend: backend.clone(),
            kind,
            host,
            weights,
        })
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
    }

    pub fn forward_image_f32(
        &mut self,
        image: &[f32],
        shape: &[usize],
        params: &VisionPreprocessParams,
    ) -> Result<VisionPreprocessOutput> {
        if self.is_parked() {
            self.resume_on_gpu(0)?;
        }
        let (img_nchw, b, orig_h, orig_w) = normalize_input_to_nchw3(image, shape)?;
        let layout = self.host.acquire()?;
        let weights = self.weights.hold_all()?;
        let w_base = weights[0] as *const u8;
        let DepthAnything {
            trunk,
            head,
            tap_layers,
        } = &layout.spec;
        let p = trunk.patch_size;
        let base_sz = if params.target_size > 0 {
            params.target_size
        } else {
            280
        };
        let scale = base_sz.max(p * 4) as f64 / orig_h.min(orig_w) as f64;
        let aligned = |n: usize| {
            let patches = (n as f64 * scale / p as f64).round_ties_even() as usize;
            patches.max(base_sz.div_ceil(p)) * p
        };
        let (ih, iw) = (aligned(orig_h), aligned(orig_w));
        let mut resized = resize_cubic(&img_nchw, orig_h, orig_w, ih, iw, 0.0);
        imagenet_norm_nchw(&mut resized, b, ih, iw);

        let taps = trunk.forward_taps(&self.backend, w_base, &resized, b, ih, iw, tap_layers)?;
        let depth = head.forward(&taps, b, ih / p, iw / p, ih, iw);
        let mut depth_orig = resize_bilinear_nchw(&depth, b, 1, ih, iw, orig_h, orig_w);
        for bi in 0..b {
            let sl = &mut depth_orig[bi * orig_h * orig_w..(bi + 1) * orig_h * orig_w];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in sl.iter() {
                mn = mn.min(v);
                mx = mx.max(v);
            }
            let span = (mx - mn).max(1e-6);
            for v in sl.iter_mut() {
                *v = (*v - mn) / span;
            }
        }
        Ok(VisionPreprocessOutput {
            kind: self.kind,
            primary_map: (depth_orig, vec![b, orig_h, orig_w, 1]),
        })
    }
}

impl ParkableStage for VisionPreprocessorEngine {
    fn stage_name(&self) -> &str {
        self.kind.as_str()
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }
    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        self.weights.park_to_pinned_host()
    }
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}
