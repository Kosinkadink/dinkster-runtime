//! Depth Anything V2 relative depth from a DINOv2 trunk and DPT decoder.

use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_gelu_exact_bf16, dk_layer_norm_bf16, flash_attn_bf16_checked,
    EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::ResidentWeights;
use dinkster_nn::{
    exec_linear, pack_linear, par_copy_bytes, BlobBuilder, LinearScratch, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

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
    /// Optional target internal inference resolution (multiple of patch size `14` or `16`; `0` = model default).
    pub target_size: usize,
}

#[derive(Debug, Clone)]
pub struct VisionPreprocessOutput {
    pub kind: VisionPreprocessorKind,
    pub primary_map: (Vec<f32>, Vec<usize>),
}

// ============================================================================
// Shared Image & GPU ViT Primitives
// ============================================================================

fn upload_blob(backend: &Arc<CudaBackend>, host: &[u8]) -> Result<ResidentWeights> {
    let alloc_len = host.len().max(4096);
    let vmm = ResidentWeights::alloc(backend, alloc_len)?;
    if !host.is_empty() {
        let chunk_cap = host.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < host.len() {
            let take = (host.len() - off).min(chunk_cap);
            par_copy_bytes(&mut pinned.as_mut_slice()[..take], &host[off..off + take]);
            vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    Ok(vmm)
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
    let sy = (ih as f32) / (oh as f32);
    let sx = (iw as f32) / (ow as f32);
    for bi in 0..b {
        for ci in 0..c {
            let s_plane = &src[(bi * c + ci) * ih * iw..(bi * c + ci + 1) * ih * iw];
            let d_plane = &mut dst[(bi * c + ci) * oh * ow..(bi * c + ci + 1) * oh * ow];
            for oy in 0..oh {
                let fy = ((oy as f32 + 0.5) * sy - 0.5).clamp(0.0, (ih - 1) as f32);
                let y0 = fy.floor() as usize;
                let y1 = (y0 + 1).min(ih - 1);
                let wy = fy - (y0 as f32);
                for ox in 0..ow {
                    let fx = ((ox as f32 + 0.5) * sx - 0.5).clamp(0.0, (iw - 1) as f32);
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
            vec![0.0; c_out]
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
                    let bv = self.b[oc];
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
            vec![0.0; c_out]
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
                let bv = self.b[oc];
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
    ls1: Option<Vec<bf16>>,
    norm2_w: usize,
    norm2_b: usize,
    ffn: VitFfnSpec,
    ls2: Option<Vec<bf16>>,
}

struct VitGpuTrunk {
    pub patch_size: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    pub num_prefix_tokens: usize,
    patch_w: Vec<f32>, // [D, 3, P, P]
    patch_b: Vec<f32>,
    cls_token: Option<Vec<f32>>,
    reg_tokens: Vec<f32>,
    pos_embed: Option<Vec<f32>>, // [1 + grid_h*grid_w, D] or [grid_h*grid_w, D]
    pos_has_cls: bool,
    pos_grid_hw: usize,
    blocks: Vec<VitBlockGpuSpec>,
    final_norm_w: Option<usize>,
    final_norm_b: Option<usize>,
}

impl VitGpuTrunk {
    fn pack_ln(st: &SafetensorsFile, pfx: &str, blob: &mut BlobBuilder) -> Result<(usize, usize)> {
        let w: Vec<bf16> = st
            .read_f32_vec(&format!("{pfx}.weight"))?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let b: Vec<bf16> = st
            .read_f32_vec(&format!("{pfx}.bias"))?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        Ok((blob.push_pod(&w), blob.push_pod(&b)))
    }

    fn load_dino(st: &SafetensorsFile, root: &str, blob: &mut BlobBuilder) -> Result<Self> {
        let pw_key = format!("{root}patch_embed.proj.weight");
        let pb_key = Some(format!("{root}patch_embed.proj.bias"));
        let p_sh = &st.meta(&pw_key)?.shape;
        let (hidden_size, patch_size) = (p_sh[0], p_sh[2]);
        let patch_w = st.read_f32_vec(&pw_key)?;
        let patch_b = match pb_key {
            Some(ref bk) if st.contains(bk) => st.read_f32_vec(bk)?,
            _ => vec![0.0; hidden_size],
        };

        let cls_token = if st.contains(&format!("{root}cls_token")) {
            Some(st.read_f32_vec(&format!("{root}cls_token"))?)
        } else if st.contains(&format!("{root}embeddings.cls_token")) {
            Some(st.read_f32_vec(&format!("{root}embeddings.cls_token"))?)
        } else {
            None
        };
        let reg_tokens = if st.contains(&format!("{root}register_tokens")) {
            st.read_f32_vec(&format!("{root}register_tokens"))?
        } else if st.contains(&format!("{root}embeddings.register_tokens")) {
            st.read_f32_vec(&format!("{root}embeddings.register_tokens"))?
        } else {
            Vec::new()
        };
        let num_reg = reg_tokens.len() / hidden_size;
        let num_prefix_tokens = usize::from(cls_token.is_some()) + num_reg;

        let pos_key = if st.contains(&format!("{root}pos_embed")) {
            Some(format!("{root}pos_embed"))
        } else if st.contains(&format!("{root}embeddings.position_embeddings")) {
            Some(format!("{root}embeddings.position_embeddings"))
        } else {
            None
        };
        let (pos_embed, pos_has_cls, pos_grid_hw) = if let Some(pk) = pos_key {
            let pe = st.read_f32_vec(&pk)?;
            let n_tok = pe.len() / hidden_size;
            let sq = (n_tok as f64).sqrt().round() as usize;
            if sq * sq == n_tok {
                (Some(pe), false, sq)
            } else {
                let sq1 = ((n_tok - 1) as f64).sqrt().round() as usize;
                (Some(pe), true, sq1)
            }
        } else {
            (None, false, 0)
        };

        let head_dim = 64usize;
        let num_heads = hidden_size / head_dim;

        let mut blocks = Vec::new();
        let mut mlp_hidden = hidden_size * 4;
        let mut li = 0usize;
        loop {
            if st.contains(&format!("{root}blocks.{li}.attn.qkv.weight")) {
                let bp = format!("{root}blocks.{li}");
                let (norm1_w, norm1_b) = Self::pack_ln(st, &format!("{bp}.norm1"), blob)?;
                let (norm2_w, norm2_b) = Self::pack_ln(st, &format!("{bp}.norm2"), blob)?;
                let qkv = pack_linear(st, &format!("{bp}.attn.qkv"), DType::BF16, None, blob)?;
                let proj = pack_linear(st, &format!("{bp}.attn.proj"), DType::BF16, None, blob)?;
                let fc1 = pack_linear(st, &format!("{bp}.mlp.fc1"), DType::BF16, None, blob)?;
                mlp_hidden = fc1.out_features;
                let fc2 = pack_linear(st, &format!("{bp}.mlp.fc2"), DType::BF16, None, blob)?;
                let ls1 = if st.contains(&format!("{bp}.ls1.gamma")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.ls1.gamma"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
                let ls2 = if st.contains(&format!("{bp}.ls2.gamma")) {
                    Some(
                        st.read_f32_vec(&format!("{bp}.ls2.gamma"))?
                            .into_iter()
                            .map(bf16::from_f32)
                            .collect(),
                    )
                } else {
                    None
                };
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

        let (final_norm_w, final_norm_b) = if st.contains(&format!("{root}norm.weight")) {
            let (w, b) = Self::pack_ln(st, &format!("{root}norm"), blob)?;
            (Some(w), Some(b))
        } else if st.contains(&format!("{root}layernorm.weight")) {
            let (w, b) = Self::pack_ln(st, &format!("{root}layernorm"), blob)?;
            (Some(w), Some(b))
        } else {
            (None, None)
        };

        Ok(Self {
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            mlp_hidden,
            num_prefix_tokens,
            patch_w,
            patch_b,
            cls_token,
            reg_tokens,
            pos_embed,
            pos_has_cls,
            pos_grid_hw,
            blocks,
            final_norm_w,
            final_norm_b,
        })
    }

    /// Runs the ViT trunk on normalized NCHW `[B, 3, H, W]` (`H, W` multiples of `patch_size`)
    /// and returns tapped intermediate layers `([B, gh*gw, D]` patch tokens + `[B, D]` cls token).
    fn forward_taps(
        &self,
        backend: &Arc<CudaBackend>,
        w_base: *const u8,
        img_nchw: &[f32],
        b: usize,
        h: usize,
        w: usize,
        tap_layers: &[usize],
        apply_final_norm_to_taps: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let p = self.patch_size;
        let gh = h / p;
        let gw = w / p;
        let n_patches = gh * gw;
        let seq = self.num_prefix_tokens + n_patches;
        let d = self.hidden_size;

        // Interpolate 2D `pos_embed` from `[pos_grid_hw, pos_grid_hw]` -> `[gh, gw]`:
        let (cls_pe, patch_pe) = if let Some(ref pe) = self.pos_embed {
            let start = if self.pos_has_cls { d } else { 0 };
            let c_pe = if self.pos_has_cls {
                pe[..d].to_vec()
            } else {
                vec![0.0; d]
            };
            let g0 = self.pos_grid_hw;
            let mut src_nchw = vec![0.0f32; d * g0 * g0];
            for idx in 0..(g0 * g0) {
                for ci in 0..d {
                    src_nchw[ci * g0 * g0 + idx] = pe[start + idx * d + ci];
                }
            }
            let rsz = resize_bilinear_nchw(&src_nchw, 1, d, g0, g0, gh, gw);
            let mut p_pe = vec![0.0f32; n_patches * d];
            for idx in 0..n_patches {
                for ci in 0..d {
                    p_pe[idx * d + ci] = rsz[ci * n_patches + idx];
                }
            }
            (c_pe, Some(p_pe))
        } else {
            (vec![0.0; d], None)
        };

        // Patchify `[B, 3, H, W]` -> `[B, seq, D]` BF16:
        let mut x_bf16 = vec![bf16::from_f32(0.0); b * seq * d];
        for bi in 0..b {
            let mut tok_pos = 0usize;
            if let Some(ref cls) = self.cls_token {
                for ci in 0..d {
                    x_bf16[(bi * seq + tok_pos) * d + ci] = bf16::from_f32(cls[ci] + cls_pe[ci]);
                }
                tok_pos += 1;
            }
            let n_reg = self.reg_tokens.len() / d;
            for ri in 0..n_reg {
                for ci in 0..d {
                    x_bf16[(bi * seq + tok_pos) * d + ci] =
                        bf16::from_f32(self.reg_tokens[ri * d + ci]);
                }
                tok_pos += 1;
            }
            for py in 0..gh {
                for px in 0..gw {
                    let pi = py * gw + px;
                    let pe_off = pi * d;
                    let dst = &mut x_bf16
                        [(bi * seq + tok_pos + pi) * d..(bi * seq + tok_pos + pi + 1) * d];
                    for oc in 0..d {
                        let mut s = self.patch_b[oc];
                        if let Some(ref ppe) = patch_pe {
                            s += ppe[pe_off + oc];
                        }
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
        let ls_bytes = align(d * 2);
        let qi8_bytes = align(rows * self.mlp_hidden.max(d));
        let rsc_bytes = align(rows * 4);
        let ci32_bytes = align(rows * self.mlp_hidden.max(3 * d) * 4);
        let act_bytes = align(self.mlp_hidden * self.mlp_hidden.max(d) * 2);

        let total = 4 * x_bytes
            + qkv_bytes
            + ff_bytes
            + ls_bytes
            + qi8_bytes
            + rsc_bytes
            + ci32_bytes
            + act_bytes;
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
        let off_ls = take(ls_bytes);
        let off_qi8 = take(qi8_bytes);
        let off_rsc = take(rsc_bytes);
        let off_ci32 = take(ci32_bytes);
        let off_act = take(act_bytes);

        let stream = backend.compute_stream();
        sc_vmm.copy_from_host_async(off_x, bytemuck::cast_slice(&x_bf16), stream)?;

        let mut results = Vec::with_capacity(tap_layers.len());
        let zeros_d = vec![bf16::from_f32(0.0); d];
        sc_vmm.copy_from_host_async(off_tap, bytemuck::cast_slice(&zeros_d), stream)?;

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
            let pls = s_base.add(off_ls) as *mut c_void;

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
                    sc_vmm.copy_from_host_async(off_ls, bytemuck::cast_slice(ls), stream)?;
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
                    sc_vmm.copy_from_host_async(off_ls, bytemuck::cast_slice(ls), stream)?;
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
                    let src_tap = if apply_final_norm_to_taps {
                        if let (Some(fnw), Some(fnb)) = (self.final_norm_w, self.final_norm_b) {
                            let ptap = s_base.add(off_tap) as *mut c_void;
                            dk_layer_norm_bf16(
                                px,
                                w_base.add(fnw) as *const c_void,
                                w_base.add(fnb) as *const c_void,
                                ptap,
                                rows as i64,
                                d as i64,
                                1e-6,
                                stream,
                            );
                            off_tap
                        } else {
                            off_x
                        }
                    } else {
                        off_x
                    };
                    let mut h_tap = vec![bf16::from_f32(0.0); rows * d];
                    sc_vmm.copy_to_host_async(
                        src_tap,
                        bytemuck::cast_slice_mut(&mut h_tap),
                        stream,
                    )?;
                    backend.sync_compute()?;

                    let mut patches_nchw = vec![0.0f32; b * d * n_patches];
                    let mut cls_out = vec![0.0f32; b * d];
                    for bi in 0..b {
                        if self.cls_token.is_some() {
                            for ci in 0..d {
                                cls_out[bi * d + ci] = h_tap[(bi * seq) * d + ci].to_f32();
                            }
                        }
                        for pi in 0..n_patches {
                            let row = &h_tap[(bi * seq + self.num_prefix_tokens + pi) * d..];
                            for ci in 0..d {
                                patches_nchw[(bi * d + ci) * n_patches + pi] = row[ci].to_f32();
                            }
                        }
                    }
                    results.push((patches_nchw, cls_out));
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
        taps: &[(Vec<f32>, Vec<f32>)],
        b: usize,
        gh: usize,
        gw: usize,
        patch_h: usize,
        patch_w: usize,
    ) -> Vec<f32> {
        let (p0, _, _) = self.projects[0].forward(&taps[0].0, b, gh, gw);
        let (r0, h0, w0) = self.resize_0.forward(&p0, b, gh, gw);
        let (l1, _, _) = self.layer_rn[0].forward(&r0, b, h0, w0);

        let (p1, _, _) = self.projects[1].forward(&taps[1].0, b, gh, gw);
        let (r1, h1, w1) = self.resize_1.forward(&p1, b, gh, gw);
        let (l2, _, _) = self.layer_rn[1].forward(&r1, b, h1, w1);

        let (p2, _, _) = self.projects[2].forward(&taps[2].0, b, gh, gw);
        let (l3, h2, w2) = self.layer_rn[2].forward(&p2, b, gh, gw);

        let (p3, _, _) = self.projects[3].forward(&taps[3].0, b, gh, gw);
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

pub struct VisionPreprocessorEngine {
    backend: Arc<CudaBackend>,
    pub kind: VisionPreprocessorKind,
    inner: DepthAnything,
    weights_vmm: Option<ResidentWeights>,
    parked: bool,
}

impl VisionPreprocessorEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let kind = VisionPreprocessorKind::supported(st)?;
        let mut blob = BlobBuilder::with_capacity(256 << 20);

        let trunk = VitGpuTrunk::load_dino(st, "pretrained.", &mut blob)?;
        let n_l = trunk.blocks.len();
        let tap_layers = match n_l {
            12 => [2, 5, 8, 11],
            24 => [4, 11, 17, 23],
            _ => bail!("Unsupported Depth Anything V2 trunk with {n_l} blocks"),
        };
        let head = DptHeadHost::load(st, "depth_head.")?;
        let inner = DepthAnything {
            trunk,
            head,
            tap_layers,
        };

        let host_bytes = blob.finish_vec();
        let weights_vmm = if !host_bytes.is_empty() {
            Some(upload_blob(backend, &host_bytes)?)
        } else {
            None
        };

        Ok(Self {
            backend: Arc::clone(backend),
            kind,
            inner,
            weights_vmm,
            parked: false,
        })
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        let own = self
            .weights_vmm
            .as_ref()
            .map(|v| v.mapped_bytes())
            .unwrap_or(0);
        own
    }

    pub fn forward_image_f32(
        &mut self,
        image: &[f32],
        shape: &[usize],
        params: &VisionPreprocessParams,
    ) -> Result<VisionPreprocessOutput> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        let (img_nchw, b, orig_h, orig_w) = normalize_input_to_nchw3(image, shape)?;
        let weights = self.weights_vmm.as_ref().map(|v| v.pin()).transpose()?;
        let w_base = weights
            .as_ref()
            .map(|v| v.as_ptr() as *const u8)
            .unwrap_or(std::ptr::null());

        let DepthAnything {
            trunk,
            head,
            tap_layers,
        } = &self.inner;
        let p = trunk.patch_size;
        let base_sz = if params.target_size > 0 {
            params.target_size
        } else {
            280 // fast multiple of 14 (`20x20` patches = 400 tokens -> full DPT RefineNet pyramid -> upsampled to `(orig_h, orig_w)`)
        };
        let ih = ((base_sz + p - 1) / p * p).max(p * 4);
        let iw = ((base_sz + p - 1) / p * p).max(p * 4);
        let mut resized = resize_bilinear_nchw(&img_nchw, b, 3, orig_h, orig_w, ih, iw);
        imagenet_norm_nchw(&mut resized, b, ih, iw);

        let taps =
            trunk.forward_taps(&self.backend, w_base, &resized, b, ih, iw, tap_layers, true)?;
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
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        if let Some(ref vmm) = self.weights_vmm {
            freed += vmm.park()?;
        }
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mut mapped = 0usize;
        if let Some(ref vmm) = self.weights_vmm {
            mapped += vmm.resume()?;
        }
        self.parked = false;
        Ok(mapped)
    }
}
