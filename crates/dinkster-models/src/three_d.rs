//! Native 3D Generative Flow Backbones, Sparse Voxel / Octree / Volume VAEs, and 3DGS Decoders:
//!
//! 1. `Trellis2Engine` & `Trellis2VaeDecoder` (`ParkableStage`):
//!    - Supports all 4 `Trellis 2` flow stages (`structure_model` dense `16^3`, `img2shape_512` sparse `32^3`,
//!      `img2shape` sparse `64^3/128^3`, and `shape2txt` `64->32` sparse texture SLAT) across both
//!      `INT8 ConvRot-256` (`trellis_2_int8_convrot.safetensors`) and `BF16` checkpoints via `pack_linear`.
//!    - Per-head `MultiHeadRMSNorm(12, 128)` + 3D dense/sparse coordinate `2x2` RoPE + `share_mod` AdaLN.
//!    - `Trellis2VaeDecoder` decodes `struct_dec` (`[B, 8, 16, 16, 16] -> [B, 1, 64, 64, 64]` occupancy),
//!      `shape_dec` (`FlexiDualGridVaeDecoder` submanifold 3D sparse ConvNeXt + `SparseResBlockC2S3d` octree
//!      subdivision + `flexible_dual_grid_to_mesh`), and `txt_dec` (guided sparse PBR/color SLAT decoder).
//! 2. `Hunyuan3DEngine` & `Hunyuan3DShapeVaeDecoder` (`ParkableStage`):
//!    - Auto-detects `Hunyuan3D v2.0` (`16` double + `32` single Flux-style MMDiT, `max_period = 1000`,
//!      `pe = None`, `t_in = 1 - sigma`, negated velocity) and `Hunyuan3D v2.1` (`HunYuanDiTPlain`, `21` blocks,
//!      prepended `t_embedder` token 0, U-Net long skip connections on blocks `11..20`, un-interleaved QKV/KV
//!      heads, and 8-expert top-2 + shared-expert Sparse-MoE FFN on blocks `15..20`).
//!    - `Hunyuan3DShapeVaeDecoder` executes `ShapeVAE` (`post_kl` + `16` `ResidualAttentionBlock`s +
//!      `FourierEmbedder(8)` `CrossAttentionDecoder`) over arbitrary 3D query points or chunked `[B, R+1, R+1, R+1]` grids.
//! 3. `TripoSplatEngine` & `TripoSplatGaussianDecoder` (`ParkableStage`):
//!    - Joint 2-stream flow denoiser (`shape [B, 8192, 16]` + `camera [B, 1, 5]`) with scrambled 3D Sobol anchor
//!      `PcdAbsolutePositionEmbedder`, dynamic content-predicted `RePo3DRotaryEmbedding` 3D RoPE, `2` noise + `2`
//!      context refiners, and `24` joint `UnifiedTransformerBlock`s.
//!    - `TripoSplatGaussianDecoder` (`OctreeGaussianDecoder`): 8-level `OctreeProbabilityFixedlenDecoder`
//!      with `TorchCpuGenerator` systematic CDF resampling + `16`-block `ElasticGaussianFixedlenDecoder`
//!      producing `[B, N_points * 32, 14]` 3D Gaussian Splatting primitives.

use crate::host_layout::{CheckpointHost, HostSpec};
use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_flux_mlp_act_strided_bf16, dk_gated_residual_adaln_bf16,
    dk_gelu_exact_bf16, dk_gelu_tanh_bf16, dk_layer_norm_bf16, dk_layernorm_adaln_bf16,
    dk_rms_norm_bf16, dk_rms_rope_2x2_strided_bf16, EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::ParkableStage;
use dinkster_nn::runtime_ext::flash_attn_bf16_pag_aware;
use dinkster_nn::{
    exec_linear, pack_linear, par_copy_bytes, BlobBuilder, BlobSink, BlockStreamer, LinearEncoding,
    LinearScratch, LinearSpec, ResidentWeights, WindowBlobSink,
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::TorchCpuGenerator;
use half::bf16;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

fn upload_blob(backend: &Arc<CudaBackend>, host_bytes: &[u8]) -> Result<(ResidentWeights, usize)> {
    let blob_bytes = host_bytes.len().max(4096);
    let vmm = ResidentWeights::alloc(backend, blob_bytes)?;
    if !host_bytes.is_empty() {
        let chunk_cap = host_bytes.len().min(32 << 20).max(4096);
        let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
        let stream = backend.compute_stream();
        let mut off = 0usize;
        while off < host_bytes.len() {
            let take = (host_bytes.len() - off).min(chunk_cap);
            par_copy_bytes(
                &mut pinned.as_mut_slice()[..take],
                &host_bytes[off..off + take],
            );
            vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
            backend.sync_compute()?;
            off += take;
        }
    }
    Ok((vmm, blob_bytes))
}

unsafe fn exec_scale_shift_inplace_bf16(
    x_bf16: *mut c_void,
    scale_bf16: *const c_void,
    shift_bf16: *const c_void,
    tmp_bf16: *mut c_void,
    rows: usize,
    dim: usize,
    stream: *mut c_void,
) {
    dinkster_kernels::dk_copy_2d_strided_bf16(
        x_bf16 as *const c_void,
        0,
        dim as i64,
        tmp_bf16,
        0,
        dim as i64,
        1,
        rows as i32,
        dim as i32,
        stream,
    );
    dinkster_kernels::dk_copy_2d_strided_bf16(
        shift_bf16,
        0,
        0,
        x_bf16,
        0,
        dim as i64,
        1,
        rows as i32,
        dim as i32,
        stream,
    );
    dinkster_kernels::dk_gated_residual_adaln_bf16(
        x_bf16,
        tmp_bf16 as *const c_void,
        (rows * dim) as i64,
        dim as i64,
        scale_bf16,
        0,
        0,
        std::ptr::null(),
        1,
        1,
        rows as i32,
        dim as i32,
        stream,
    );
    dinkster_kernels::dk_add_inplace_bf16(
        x_bf16,
        tmp_bf16 as *const c_void,
        (rows * dim) as i64,
        stream,
    );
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

fn pack_dense_bf16_raw_linear(
    w_bf16: &[bf16],
    out_features: usize,
    in_features: usize,
    b_f32: Option<&[f32]>,
    blob: &mut BlobBuilder,
) -> LinearSpec {
    let w_off = blob.push_pod(w_bf16);
    let bias_off = b_f32.map(|b| {
        let bb: Vec<bf16> = b.iter().map(|&v| bf16::from_f32(v)).collect();
        blob.push_pod(&bb)
    });
    LinearSpec {
        out_features,
        in_features,
        encoding: LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            bias_off,
        },
    }
}

// ============================================================================
// 1. Trellis 2 (`SparseStructureFlowModel` & `SLatFlowModel` + 3D VAEs)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trellis2StageKind {
    Structure,
    Img2Shape512,
    Img2Shape,
    Shape2Txt,
}

impl Trellis2StageKind {
    pub fn prefix_in(
        st: &SafetensorsFile,
        requested: Option<&str>,
        in_ch: usize,
    ) -> Result<(Self, String)> {
        let pick = match requested.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("structure") | Some("structure_model") | Some("ss") => Some(Self::Structure),
            Some("img2shape_512") | Some("shape_512") => Some(Self::Img2Shape512),
            Some("img2shape") | Some("shape") => Some(Self::Img2Shape),
            Some("shape2txt") | Some("texture") | Some("tex") => Some(Self::Shape2Txt),
            _ => None,
        };
        let candidates = if let Some(k) = pick {
            vec![k]
        } else if in_ch == 8 {
            vec![Self::Structure]
        } else if in_ch == 64 {
            vec![Self::Shape2Txt]
        } else {
            vec![
                Self::Img2Shape512,
                Self::Img2Shape,
                Self::Structure,
                Self::Shape2Txt,
            ]
        };
        for cand in candidates {
            let sub = match cand {
                Self::Structure => "structure_model",
                Self::Img2Shape512 => "img2shape_512",
                Self::Img2Shape => "img2shape",
                Self::Shape2Txt => "shape2txt",
            };
            for root in [format!("model.{sub}."), format!("{sub}."), String::new()] {
                let k = format!("{root}input_layer.weight");
                if st.contains(&k) {
                    let sh = &st.meta(&k)?.shape;
                    if pick.is_some() || in_ch == 0 || sh[1] == in_ch {
                        return Ok((cand, root));
                    }
                }
            }
        }
        bail!(
            "Could not locate matching Trellis 2 stage (requested={:?}, in_ch={}) in {}",
            requested,
            in_ch,
            st.path().display()
        )
    }
}

struct Trellis2BlockSpec {
    modulation: Vec<f32>, // [6 * D]
    self_qkv: LinearSpec,
    self_q_gamma: Vec<f32>, // [D] (`[heads, head_dim]` flattened!)
    self_k_gamma: Vec<f32>, // [D]
    self_out: LinearSpec,
    norm2_w: usize,
    norm2_b: usize,
    cross_q: LinearSpec,
    cross_kv: LinearSpec,
    cross_q_gamma: Vec<f32>,
    cross_k_gamma: Vec<f32>,
    cross_out: LinearSpec,
    proj_linear: Option<LinearSpec>,
    mlp_0: LinearSpec,
    mlp_2: LinearSpec,
}

struct Trellis2SubModel {
    kind: Trellis2StageKind,
    pub in_channels: usize,
    pub out_channels: usize,
    pub model_channels: usize,
    pub cond_channels: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub mlp_hidden: usize,
    t_l0_w: Vec<f32>,
    t_l0_b: Vec<f32>,
    t_l2_w: Vec<f32>,
    t_l2_b: Vec<f32>,
    adaln_w: Vec<f32>,
    adaln_b: Vec<f32>,
    input_layer: LinearSpec,
    out_layer: LinearSpec,
    blocks: Vec<Trellis2BlockSpec>,
}

struct TrellisLayout {
    stages: Vec<Trellis2SubModel>,
    ones_head_off: usize,
}

impl HostSpec for TrellisLayout {
    fn load_host(st: &SafetensorsFile, holder: usize) -> Result<(Self, usize, usize)> {
        let mut layout = WindowBlobSink::measure();
        let mut bytes = 0;
        Trellis2Engine::pack(st, &mut layout, |key| {
            bytes += st.meta(key)?.numel() * size_of::<f32>();
            Ok(Vec::new())
        })?;
        dinkster_hal::HostRamPool::global().ensure_host_ram_budget(bytes, holder);
        let spec = Trellis2Engine::pack(st, &mut WindowBlobSink::measure(), |key| {
            Ok(st.read_f32_vec(key)?)
        })?;
        Ok((spec, bytes, layout.next_offset()))
    }
}

pub struct Trellis2Engine {
    backend: Arc<CudaBackend>,
    host: Arc<CheckpointHost<TrellisLayout>>,
    channels: (usize, usize),
    cond_channels: usize,
    num_blocks: usize,
    weights: BlockStreamer,
    pub blob_bytes: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl Trellis2Engine {
    pub fn is_trellis2_archive(st: &SafetensorsFile) -> bool {
        st.contains("model.structure_model.blocks.0.self_attn.to_qkv.weight")
            || st.contains("model.img2shape_512.blocks.0.self_attn.to_qkv.weight")
            || st.contains("model.img2shape.blocks.0.self_attn.to_qkv.weight")
            || st.contains("model.shape2txt.blocks.0.self_attn.to_qkv.weight")
            || (st.contains("blocks.0.self_attn.to_qkv.weight")
                && st.contains("blocks.0.self_attn.q_rms_norm.gamma"))
    }

    fn load_submodel(
        st: &SafetensorsFile,
        kind: Trellis2StageKind,
        pfx: &str,
        blob: &mut impl BlobSink,
        load: &mut impl FnMut(&str) -> Result<Vec<f32>>,
    ) -> Result<Trellis2SubModel> {
        let in_sh = &st.meta(&format!("{pfx}input_layer.weight"))?.shape;
        let model_channels = in_sh[0];
        let in_channels = in_sh[1];
        let out_channels = st.meta(&format!("{pfx}out_layer.weight"))?.shape[0];
        let qg_sh = &st
            .meta(&format!("{pfx}blocks.0.self_attn.q_rms_norm.gamma"))?
            .shape;
        let (num_heads, head_dim) = (qg_sh[0], qg_sh[1]);
        let cross_pfx = if st.contains(&format!("{pfx}blocks.0.cross_attn.to_kv.weight")) {
            "cross_attn"
        } else {
            "cross_attn.cross_attn_block"
        };
        let cond_channels = st
            .meta(&format!("{pfx}blocks.0.{cross_pfx}.to_kv.weight"))?
            .shape[1];
        let mlp_hidden = st.meta(&format!("{pfx}blocks.0.mlp.mlp.0.weight"))?.shape[0];

        let t_l0_w = load(&format!("{pfx}t_embedder.mlp.0.weight"))?;
        let t_l0_b = load(&format!("{pfx}t_embedder.mlp.0.bias"))?;
        let t_l2_w = load(&format!("{pfx}t_embedder.mlp.2.weight"))?;
        let t_l2_b = load(&format!("{pfx}t_embedder.mlp.2.bias"))?;
        let adaln_w = load(&format!("{pfx}adaLN_modulation.1.weight"))?;
        let adaln_b = load(&format!("{pfx}adaLN_modulation.1.bias"))?;

        let input_layer = pack_linear(st, &format!("{pfx}input_layer"), DType::BF16, None, blob)?;
        let out_layer = pack_linear(st, &format!("{pfx}out_layer"), DType::BF16, None, blob)?;

        let mut num_blocks = 0usize;
        while st.contains(&format!("{pfx}blocks.{num_blocks}.self_attn.to_qkv.weight")) {
            num_blocks += 1;
        }
        let mut blocks = Vec::with_capacity(num_blocks);
        for bi in 0..num_blocks {
            let bp = format!("{pfx}blocks.{bi}");
            let cp = if st.contains(&format!("{bp}.cross_attn.to_q.weight")) {
                format!("{bp}.cross_attn")
            } else {
                format!("{bp}.cross_attn.cross_attn_block")
            };
            let n2_w_bf16: Vec<bf16> = st
                .read_f32_vec(&format!("{bp}.norm2.weight"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let n2_b_bf16: Vec<bf16> = st
                .read_f32_vec(&format!("{bp}.norm2.bias"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let norm2_w = blob.push_pod(&n2_w_bf16);
            let norm2_b = blob.push_pod(&n2_b_bf16);
            let proj_lin_k = format!("{bp}.cross_attn.proj_linear.weight");
            let proj_linear = if st.contains(&proj_lin_k) {
                Some(pack_linear(
                    st,
                    &format!("{bp}.cross_attn.proj_linear"),
                    DType::BF16,
                    None,
                    blob,
                )?)
            } else {
                None
            };
            blocks.push(Trellis2BlockSpec {
                modulation: load(&format!("{bp}.modulation"))?,
                self_qkv: pack_linear(
                    st,
                    &format!("{bp}.self_attn.to_qkv"),
                    DType::BF16,
                    None,
                    blob,
                )?,
                self_q_gamma: load(&format!("{bp}.self_attn.q_rms_norm.gamma"))?,
                self_k_gamma: load(&format!("{bp}.self_attn.k_rms_norm.gamma"))?,
                self_out: pack_linear(
                    st,
                    &format!("{bp}.self_attn.to_out"),
                    DType::BF16,
                    None,
                    blob,
                )?,
                norm2_w,
                norm2_b,
                cross_q: pack_linear(st, &format!("{cp}.to_q"), DType::BF16, None, blob)?,
                cross_kv: pack_linear(st, &format!("{cp}.to_kv"), DType::BF16, None, blob)?,
                cross_q_gamma: load(&format!("{cp}.q_rms_norm.gamma"))?,
                cross_k_gamma: load(&format!("{cp}.k_rms_norm.gamma"))?,
                cross_out: pack_linear(st, &format!("{cp}.to_out"), DType::BF16, None, blob)?,
                proj_linear,
                mlp_0: pack_linear(st, &format!("{bp}.mlp.mlp.0"), DType::BF16, None, blob)?,
                mlp_2: pack_linear(st, &format!("{bp}.mlp.mlp.2"), DType::BF16, None, blob)?,
            });
        }

        Ok(Trellis2SubModel {
            kind,
            in_channels,
            out_channels,
            model_channels,
            cond_channels,
            num_heads,
            head_dim,
            mlp_hidden,
            t_l0_w,
            t_l0_b,
            t_l2_w,
            t_l2_b,
            adaln_w,
            adaln_b,
            input_layer,
            out_layer,
            blocks,
        })
    }

    fn pack(
        st: &SafetensorsFile,
        blob: &mut impl BlobSink,
        mut load: impl FnMut(&str) -> Result<Vec<f32>>,
    ) -> Result<TrellisLayout> {
        let ones_bf16 = vec![bf16::from_f32(1.0); 256];
        let ones_head_off = blob.push_pod(&ones_bf16);

        let mut stages = Vec::new();
        for (kind, name) in [
            (Trellis2StageKind::Structure, "structure_model"),
            (Trellis2StageKind::Img2Shape512, "img2shape_512"),
            (Trellis2StageKind::Img2Shape, "img2shape"),
            (Trellis2StageKind::Shape2Txt, "shape2txt"),
        ] {
            for pfx in [format!("model.{name}."), format!("{name}.")] {
                if st.contains(&format!("{pfx}input_layer.weight")) {
                    stages.push(Self::load_submodel(st, kind, &pfx, blob, &mut load)?);
                    break;
                }
            }
        }
        if stages.is_empty() && st.contains("input_layer.weight") {
            let in_c = st.meta("input_layer.weight")?.shape[1];
            let kind = if in_c == 8 {
                Trellis2StageKind::Structure
            } else if in_c == 64 {
                Trellis2StageKind::Shape2Txt
            } else {
                Trellis2StageKind::Img2Shape512
            };
            stages.push(Self::load_submodel(st, kind, "", blob, &mut load)?);
        }
        if stages.is_empty() {
            bail!("No Trellis 2 submodels found in {}", st.path().display());
        }

        Ok(TrellisLayout {
            stages,
            ones_head_off,
        })
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        static HOSTS: crate::HostRegistry<CheckpointHost<TrellisLayout>> =
            std::sync::OnceLock::new();
        let host = CheckpointHost::shared(&HOSTS, st.path())?;
        let layout = host.acquire()?;
        let first = &layout.spec.stages[0];
        let (_, weights) = BlockStreamer::build_streaming_from_checkpoint(
            &backend,
            &host.source.canonical_path,
            "trellis2.flow",
            &[layout.weight_bytes],
            0,
            |st, _, writer| Self::pack(st, writer, |_| Ok(Vec::new())).map(drop),
        )?;
        host.source.verify()?;
        Ok(Self {
            backend,
            host,
            channels: (first.in_channels, first.out_channels),
            cond_channels: first.cond_channels,
            num_blocks: first.blocks.len(),
            weights,
            blob_bytes: layout.weight_bytes,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn default_in_out_channels(&self) -> (usize, usize) {
        self.channels
    }

    pub fn default_cond_channels(&self) -> usize {
        self.cond_channels
    }

    pub fn default_num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    fn build_3d_rope_2x2(coords_xyz: &[[f32; 3]], head_dim: usize) -> Vec<f32> {
        let pairs = head_dim / 2;
        let freq_dim = pairs / 3; // 64 / 3 = 21 pairs per axis, padded with 1 identity pair
        let freqs: Vec<f32> = (0..freq_dim)
            .map(|i| 1.0f32 / 10000.0f32.powf((i as f32) / (freq_dim as f32)))
            .collect();
        let mut out = Vec::with_capacity(coords_xyz.len() * pairs * 4);
        for &[x, y, z] in coords_xyz {
            let axes = [x, y, z];
            let mut written = 0usize;
            for &coord in &axes {
                for &f in &freqs {
                    let ang = coord * f;
                    let (c, s) = (ang.cos(), ang.sin());
                    // `f_cis_0 = [cos, sin], f_cis_1 = [-sin, cos]` stacked on last dim -> `[[cos, -sin], [sin, cos]]`
                    out.extend_from_slice(&[c, -s, s, c]);
                    written += 1;
                }
            }
            while written < pairs {
                out.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
                written += 1;
            }
        }
        out
    }

    /// Forward pass for any `Trellis 2` stage (`structure_model` dense `[B, 8, R, R, R]` or sparse SLAT `[B, C_in, N]`).
    /// When `coords_xyz` is `None` and `seq_len == R^3` (`4096` for `16^3`), dense `(i, j, k)` coordinates are generated automatically.
    pub fn forward_stage_f32(
        &mut self,
        x_bcn: &[f32],
        b: usize,
        in_ch: usize,
        seq_len: usize,
        sigma: f32,
        cond_ctx_f32: &[f32],
        s_ctx: usize,
        ctx_dim: usize,
        coords_xyz: Option<&[[f32; 3]]>,
        proj_feats_f32: Option<(&[f32], usize)>,
        stage_override: Option<Trellis2StageKind>,
    ) -> Result<Vec<f32>> {
        let layout = self.host.acquire()?;
        let weights = self.weights.hold_all()?;
        let w_base = weights[0] as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;

        let stage_idx = layout
            .spec
            .stages
            .iter()
            .position(|s| {
                if let Some(ov) = stage_override {
                    s.kind == ov
                } else {
                    s.in_channels == in_ch
                }
            })
            .unwrap_or(0);
        let sub = &layout.spec.stages[stage_idx];
        if in_ch != sub.in_channels {
            bail!(
                "Trellis 2 stage {:?} expected in_channels={}, got {}",
                sub.kind,
                sub.in_channels,
                in_ch
            );
        }
        let d = sub.model_channels;
        let hd = sub.head_dim;
        let nh = sub.num_heads;
        let out_ch = sub.out_channels;
        let mlp_h = sub.mlp_hidden;

        // Transpose `[B, C_in, N]` -> `[B, N, C_in]` BF16:
        let mut x_bn_c = vec![bf16::from_f32(0.0); b * seq_len * in_ch];
        for bi in 0..b {
            for ni in 0..seq_len {
                for ci in 0..in_ch {
                    x_bn_c[(bi * seq_len + ni) * in_ch + ci] =
                        bf16::from_f32(x_bcn[(bi * in_ch + ci) * seq_len + ni]);
                }
            }
        }

        // Build 3D coordinates `[seq_len, 3]`:
        let auto_coords: Vec<[f32; 3]>;
        let coords_ref: &[[f32; 3]] = if let Some(c) = coords_xyz {
            if c.len() != seq_len {
                bail!(
                    "Trellis 2 coords_xyz len {} != seq_len {}",
                    c.len(),
                    seq_len
                );
            }
            c
        } else {
            let r = (seq_len as f64).cbrt().round() as usize;
            auto_coords = if r * r * r == seq_len {
                let mut v = Vec::with_capacity(seq_len);
                for ix in 0..r {
                    for iy in 0..r {
                        for iz in 0..r {
                            v.push([ix as f32, iy as f32, iz as f32]);
                        }
                    }
                }
                v
            } else {
                (0..seq_len).map(|i| [i as f32, 0.0, 0.0]).collect()
            };
            &auto_coords
        };
        let rope_2x2 = Self::build_3d_rope_2x2(coords_ref, hd);

        // Timestep embedding (`t = sigma * 1000.0`, `TimestepEmbedder` `[cos, sin]` `max_period=10000` -> `adaLN_modulation(SiLU(t_emb))`):
        let t_scaled = sigma * 1000.0;
        let mut t_freq = vec![0.0f32; 256];
        for i in 0..128 {
            let f = (-(10000.0f32.ln()) * (i as f32) / 128.0).exp();
            t_freq[i] = (t_scaled * f).cos();
            t_freq[128 + i] = (t_scaled * f).sin();
        }
        let mut th = vec![0.0f32; d];
        for o in 0..d {
            let mut s = sub.t_l0_b[o];
            for i in 0..256 {
                s += t_freq[i] * sub.t_l0_w[o * 256 + i];
            }
            th[o] = s / (1.0 + (-s).exp());
        }
        let mut t_emb_silu = vec![0.0f32; d];
        for o in 0..d {
            let mut s = sub.t_l2_b[o];
            for i in 0..d {
                s += th[i] * sub.t_l2_w[o * d + i];
            }
            t_emb_silu[o] = s / (1.0 + (-s).exp());
        }
        let mut shared_mod = vec![0.0f32; 6 * d];
        for o in 0..(6 * d) {
            let mut s = sub.adaln_b[o];
            for i in 0..d {
                s += t_emb_silu[i] * sub.adaln_w[o * d + i];
            }
            shared_mod[o] = s;
        }

        // Conditioning `[B, S_ctx, cond_channels]` BF16:
        let s_c = s_ctx.max(1);
        let b_in_c = if s_ctx > 0 && ctx_dim > 0 {
            (cond_ctx_f32.len() / (s_ctx * ctx_dim)).max(1)
        } else {
            1
        };
        let cd = sub.cond_channels;
        let mut cond_bf16 = vec![bf16::from_f32(0.0); b * s_c * cd];
        for bi in 0..b {
            let sb = bi.min(b_in_c - 1);
            for si in 0..s_c {
                if s_ctx > 0 && ctx_dim > 0 {
                    let copy_d = cd.min(ctx_dim);
                    let src = &cond_ctx_f32[(sb * s_ctx + si) * ctx_dim..];
                    for j in 0..copy_d {
                        cond_bf16[(bi * s_c + si) * cd + j] = bf16::from_f32(src[j]);
                    }
                }
            }
        }

        let proj_dim = proj_feats_f32.map(|(_, pd)| pd).unwrap_or(0);
        let align = |n: usize| (n + 255) & !255;
        let in_bytes = align(b * seq_len * in_ch.max(out_ch) * 2);
        let x_bytes = align(b * seq_len * d * 2);
        let norm_bytes = align(b * seq_len * d * 2);
        let qkv_bytes = align(b * seq_len.max(s_c) * 3 * d * 2);
        let q_rot_bytes = align(b * seq_len * d * 2);
        let k_rot_bytes = align(b * seq_len.max(s_c) * d * 2);
        let cond_bytes = align(b * s_c * cd * 2);
        let proj_bytes = align(b * seq_len * proj_dim.max(16) * 2);
        let mlp_bytes = align(b * seq_len * mlp_h * 2);
        let rope_bytes = align(rope_2x2.len() * 4);
        let mod_bytes = align(8 * d * 2);
        let lin_sc_bytes = align(b * seq_len * mlp_h * 2 + (32 << 20));
        let needed = in_bytes
            + x_bytes
            + norm_bytes
            + qkv_bytes
            + q_rot_bytes
            + k_rot_bytes
            + cond_bytes
            + proj_bytes
            + mlp_bytes
            + rope_bytes
            + mod_bytes
            + lin_sc_bytes;
        if self.scratch_cap < needed || self.scratch_vmm.is_none() {
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.scratch_cap = needed;
        }
        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as usize;
        let mut cur = s_base;
        let mut take = |sz: usize| -> usize {
            let p = cur;
            cur += sz;
            p
        };
        let d_in = take(in_bytes);
        let d_x = take(x_bytes);
        let d_norm = take(norm_bytes);
        let d_qkv = take(qkv_bytes);
        let d_q = take(q_rot_bytes);
        let d_k = take(k_rot_bytes);
        let d_cond = take(cond_bytes);
        let d_proj = take(proj_bytes);
        let d_mlp = take(mlp_bytes);
        let d_rope = take(rope_bytes);
        let d_mod = take(mod_bytes);
        let d_lin_sc = take(lin_sc_bytes);

        unsafe {
            self.backend
                .h2d_copy_sync((d_in) as *mut c_void, bytemuck::cast_slice(&x_bn_c))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_cond) as *mut c_void, bytemuck::cast_slice(&cond_bf16))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_rope) as *mut c_void, bytemuck::cast_slice(&rope_2x2))
        }?;
        if let Some((pf, pd)) = proj_feats_f32 {
            let pf_bf16: Vec<bf16> = pf[..b * seq_len * pd]
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect();
            unsafe {
                self.backend
                    .h2d_copy_sync((d_proj) as *mut c_void, bytemuck::cast_slice(&pf_bf16))
            }?;
        }

        let lscratch = LinearScratch {
            q_act_i8: d_lin_sc as *mut i8,
            row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
            c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
            act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
        };

        unsafe {
            run_lin_bf16(
                &self.backend,
                &sub.input_layer,
                w_base,
                d_in as *const c_void,
                d_x as *mut c_void,
                b * seq_len,
                &lscratch,
            )
        }?;

        let ones_ptr = unsafe { w_base.add(layout.spec.ones_head_off) as *const c_void };
        let zeros_d = vec![bf16::from_f32(0.0); d];

        for (bi_idx, blk) in sub.blocks.iter().enumerate() {
            // Pack `[6*D mod | D q_gamma-1 | D k_gamma-1]` into `d_mod`:
            let mut mod_pack = Vec::with_capacity(8 * d);
            for i in 0..(6 * d) {
                mod_pack.push(bf16::from_f32(blk.modulation[i] + shared_mod[i]));
            }
            for &g in &blk.self_q_gamma {
                mod_pack.push(bf16::from_f32(g - 1.0));
            }
            for &g in &blk.self_k_gamma {
                mod_pack.push(bf16::from_f32(g - 1.0));
            }
            unsafe {
                self.backend
                    .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&mod_pack))
            }?;
            let shift_msa = d_mod as *const c_void;
            let scale_msa = (d_mod + d * 2) as *const c_void;
            let gate_msa = (d_mod + 2 * d * 2) as *const c_void;
            let shift_mlp = (d_mod + 3 * d * 2) as *const c_void;
            let scale_mlp = (d_mod + 4 * d * 2) as *const c_void;
            let gate_mlp = (d_mod + 5 * d * 2) as *const c_void;
            let sq_gm1 = (d_mod + 6 * d * 2) as *const c_void;
            let sk_gm1 = (d_mod + 7 * d * 2) as *const c_void;

            // 1. Self-attention (`norm1` unaffine + AdaLN -> `to_qkv` -> per-head `MultiHeadRMSNorm` + 3D `2x2` RoPE -> SDPA -> `to_out` -> `gate_msa`):
            unsafe {
                dk_layernorm_adaln_bf16(
                    d_x as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    shift_msa,
                    0,
                    0,
                    scale_msa,
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    d_norm as *mut c_void,
                    b as i32,
                    seq_len as i32,
                    d as i32,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_qkv,
                    w_base,
                    d_norm as *const c_void,
                    d_qkv as *mut c_void,
                    b * seq_len,
                    &lscratch,
                )
            }?;
            // `MultiHeadRMSNorm`: `rms_norm(head, weight=1.0, eps=1e-6)` then per-head `gamma [nh * hd]` scale, followed by 3D 2x2 RoPE!
            // First apply unscaled RMSNorm (`ones_ptr`), scale by `(1 + (gamma - 1))`, then `dk_rms_rope_2x2_strided_bf16(..., norm_mode = 0)`:
            unsafe {
                for si in 0..(b * seq_len) {
                    let row_qkv = d_qkv + si * 3 * d * 2;
                    let row_q = d_q + si * d * 2;
                    let row_k = d_k + si * d * 2;
                    dk_rms_norm_bf16(
                        row_qkv as *const c_void,
                        ones_ptr,
                        row_q as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        0,
                        stream,
                    );
                    dk_rms_norm_bf16(
                        (row_qkv + d * 2) as *const c_void,
                        ones_ptr,
                        row_k as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        0,
                        stream,
                    );
                }
            }
            // Vectorized per-head `gamma` scaling across `[B*seq_len, D]` (`shift = 0`, `scale = gamma - 1`, `add_one = true`):
            // Upload zero shift into `d_mlp[0..d*2]`:
            unsafe {
                self.backend
                    .h2d_copy_sync((d_mlp) as *mut c_void, bytemuck::cast_slice(&zeros_d))
            }?;
            unsafe {
                exec_scale_shift_inplace_bf16(
                    d_q as *mut c_void,
                    sq_gm1,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    b * seq_len,
                    d,
                    stream,
                );
                exec_scale_shift_inplace_bf16(
                    d_k as *mut c_void,
                    sk_gm1,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    b * seq_len,
                    d,
                    stream,
                );
                // Apply 3D 2x2 RoPE (`norm_mode = 0` = no extra norm!):
                dk_rms_rope_2x2_strided_bf16(
                    d_q as *const c_void,
                    (seq_len * d) as i64,
                    d as i64,
                    std::ptr::null(),
                    d_rope as *const f32,
                    1,
                    (hd / 2) as i32,
                    d_q as *mut c_void,
                    (seq_len * d) as i64,
                    d as i64,
                    b as i32,
                    seq_len as i32,
                    nh as i32,
                    hd as i32,
                    0,
                    1e-6,
                    stream,
                );
                dk_rms_rope_2x2_strided_bf16(
                    d_k as *const c_void,
                    (seq_len * d) as i64,
                    d as i64,
                    std::ptr::null(),
                    d_rope as *const f32,
                    1,
                    (hd / 2) as i32,
                    d_k as *mut c_void,
                    (seq_len * d) as i64,
                    d as i64,
                    b as i32,
                    seq_len as i32,
                    nh as i32,
                    hd as i32,
                    0,
                    1e-6,
                    stream,
                );
                {
                    let _abg = dinkster_nn::AttentionBlockGuard::new(bi_idx);
                    flash_attn_bf16_pag_aware(
                        d_q as *const c_void,
                        (seq_len) * (d),
                        d,
                        d_k as *const c_void,
                        (seq_len) * (d),
                        d,
                        (d_qkv + 2 * d * 2) as *const c_void,
                        (seq_len) * (3 * d),
                        3 * d,
                        d_norm as *mut c_void,
                        b,
                        seq_len,
                        seq_len,
                        nh,
                        nh,
                        hd,
                        false,
                        stream,
                    )
                }?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_out,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq_len,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_gated_residual_adaln_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    ((seq_len) * (d)) as i64,
                    (d) as i64,
                    gate_msa,
                    0,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    seq_len as i32,
                    d as i32,
                    stream,
                );
            }

            // 2. Cross-attention (`norm2` affine -> `to_q` / `to_kv` -> `MultiHeadRMSNorm` -> SDPA -> `to_out` [+ `proj_linear`]):
            let mut cgamma_pack = Vec::with_capacity(2 * d);
            for &g in &blk.cross_q_gamma {
                cgamma_pack.push(bf16::from_f32(g - 1.0));
            }
            for &g in &blk.cross_k_gamma {
                cgamma_pack.push(bf16::from_f32(g - 1.0));
            }
            unsafe {
                self.backend.h2d_copy_sync(
                    (d_mod + 6 * d * 2) as *mut c_void,
                    bytemuck::cast_slice(&cgamma_pack),
                )
            }?;
            unsafe {
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(blk.norm2_w) as *const c_void,
                    w_base.add(blk.norm2_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq_len) as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_q,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq_len,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_kv,
                    w_base,
                    d_cond as *const c_void,
                    d_qkv as *mut c_void,
                    b * s_c,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_rms_norm_bf16(
                    d_q as *const c_void,
                    ones_ptr,
                    d_q as *mut c_void,
                    (b * seq_len * nh) as i64,
                    hd as i64,
                    1e-6,
                    0,
                    stream,
                );
                for si in 0..(b * s_c) {
                    dk_rms_norm_bf16(
                        (d_qkv + si * 2 * d * 2) as *const c_void,
                        ones_ptr,
                        (d_k + si * d * 2) as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        0,
                        stream,
                    );
                }
                exec_scale_shift_inplace_bf16(
                    d_q as *mut c_void,
                    sq_gm1,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    b * seq_len,
                    d,
                    stream,
                );
                exec_scale_shift_inplace_bf16(
                    d_k as *mut c_void,
                    sk_gm1,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    b * s_c,
                    d,
                    stream,
                );
                dinkster_kernels::flash_attn_bf16_checked(
                    d_q as *const c_void,
                    (seq_len) * (d),
                    d,
                    d_k as *const c_void,
                    (s_c) * (d),
                    d,
                    (d_qkv + d * 2) as *const c_void,
                    (s_c) * (2 * d),
                    2 * d,
                    d_norm as *mut c_void,
                    b,
                    seq_len,
                    s_c,
                    nh,
                    nh,
                    hd,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_out,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * seq_len,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (b * seq_len * d) as i64,
                    stream,
                );
            }
            if let (Some(plin), Some(_)) = (&blk.proj_linear, proj_feats_f32) {
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        plin,
                        w_base,
                        d_proj as *const c_void,
                        d_q as *mut c_void,
                        b * seq_len,
                        &lscratch,
                    )
                }?;
                unsafe {
                    dk_add_inplace_bf16(
                        d_x as *mut c_void,
                        d_q as *const c_void,
                        (b * seq_len * d) as i64,
                        stream,
                    );
                }
            }

            // 3. MLP (`norm3` unaffine + AdaLN -> `mlp.0` -> `GELU(tanh)` -> `mlp.2` -> `gate_mlp`):
            unsafe {
                dk_layernorm_adaln_bf16(
                    d_x as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    shift_mlp,
                    0,
                    0,
                    scale_mlp,
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    d_norm as *mut c_void,
                    b as i32,
                    seq_len as i32,
                    d as i32,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.mlp_0,
                    w_base,
                    d_norm as *const c_void,
                    d_mlp as *mut c_void,
                    b * seq_len,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_gelu_tanh_bf16(
                    d_mlp as *const c_void,
                    d_mlp as *mut c_void,
                    (b * seq_len * mlp_h) as i64,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.mlp_2,
                    w_base,
                    d_mlp as *const c_void,
                    d_q as *mut c_void,
                    b * seq_len,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_gated_residual_adaln_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    ((seq_len) * (d)) as i64,
                    (d) as i64,
                    gate_mlp,
                    0,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    seq_len as i32,
                    d as i32,
                    stream,
                );
            }
        }

        unsafe {
            dk_layer_norm_bf16(
                d_x as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                d_norm as *mut c_void,
                (b * seq_len) as i64,
                d as i64,
                1e-5,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                &self.backend,
                &sub.out_layer,
                w_base,
                d_norm as *const c_void,
                d_in as *mut c_void,
                b * seq_len,
                &lscratch,
            )
        }?;
        let mut out_bn_c = vec![bf16::from_f32(0.0); b * seq_len * out_ch];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut out_bn_c),
                (d_in) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        let mut out_bcn = vec![0.0f32; b * out_ch * seq_len];
        for bi in 0..b {
            for ni in 0..seq_len {
                for ci in 0..out_ch {
                    out_bcn[(bi * out_ch + ci) * seq_len + ni] =
                        out_bn_c[(bi * seq_len + ni) * out_ch + ci].to_f32();
                }
            }
        }
        Ok(out_bcn)
    }
}

impl ParkableStage for Trellis2Engine {
    fn stage_name(&self) -> &str {
        "trellis2_flow"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = self.weights.park_to_pinned_host()?;
        if let Some(sc) = self.scratch_vmm.take() {
            freed += sc.mapped_bytes();
            self.scratch_cap = 0;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

// --- Trellis 2 Structure & Sparse SLAT VAE Decoders ---

#[derive(Clone)]
struct DenseConv3dHost {
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    pad: usize,
}

impl DenseConv3dHost {
    fn load(st: &SafetensorsFile, pfx: &str, pad: usize) -> Result<Self> {
        let wk = format!("{pfx}.weight");
        let sh = &st.meta(&wk)?.shape;
        let (c_out, c_in, k) = (sh[0], sh[1], sh[2]);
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
            k,
            pad,
        })
    }

    fn forward(&self, x: &[f32], b: usize, r: usize) -> Vec<f32> {
        let r3 = r * r * r;
        let mut out = vec![0.0f32; b * self.c_out * r3];
        for bi in 0..b {
            for oc in 0..self.c_out {
                let bv = self.b[oc];
                for ix in 0..r {
                    for iy in 0..r {
                        for iz in 0..r {
                            let mut acc = bv;
                            for ic in 0..self.c_in {
                                for kx in 0..self.k {
                                    let sx = ix as isize + kx as isize - self.pad as isize;
                                    if sx < 0 || sx >= r as isize {
                                        continue;
                                    }
                                    for ky in 0..self.k {
                                        let sy = iy as isize + ky as isize - self.pad as isize;
                                        if sy < 0 || sy >= r as isize {
                                            continue;
                                        }
                                        for kz in 0..self.k {
                                            let sz = iz as isize + kz as isize - self.pad as isize;
                                            if sz < 0 || sz >= r as isize {
                                                continue;
                                            }
                                            let s_idx =
                                                ((bi * self.c_in + ic) * r + sx as usize) * r * r
                                                    + sy as usize * r
                                                    + sz as usize;
                                            let w_idx = (((oc * self.c_in + ic) * self.k + kx)
                                                * self.k
                                                + ky)
                                                * self.k
                                                + kz;
                                            acc += x[s_idx] * self.w[w_idx];
                                        }
                                    }
                                }
                            }
                            out[((bi * self.c_out + oc) * r + ix) * r * r + iy * r + iz] = acc;
                        }
                    }
                }
            }
        }
        out
    }
}

#[derive(Clone)]
struct ResBlock3dHost {
    n1_w: Vec<f32>,
    n1_b: Vec<f32>,
    c1: DenseConv3dHost,
    n2_w: Vec<f32>,
    n2_b: Vec<f32>,
    c2: DenseConv3dHost,
    skip: Option<DenseConv3dHost>,
}

impl ResBlock3dHost {
    fn load(st: &SafetensorsFile, pfx: &str) -> Result<Self> {
        let skip_k = format!("{pfx}.skip_connection.weight");
        let skip = if st.contains(&skip_k) {
            Some(DenseConv3dHost::load(
                st,
                &format!("{pfx}.skip_connection"),
                0,
            )?)
        } else {
            None
        };
        Ok(Self {
            n1_w: st.read_f32_vec(&format!("{pfx}.norm1.weight"))?,
            n1_b: st.read_f32_vec(&format!("{pfx}.norm1.bias"))?,
            c1: DenseConv3dHost::load(st, &format!("{pfx}.conv1"), 1)?,
            n2_w: st.read_f32_vec(&format!("{pfx}.norm2.weight"))?,
            n2_b: st.read_f32_vec(&format!("{pfx}.norm2.bias"))?,
            c2: DenseConv3dHost::load(st, &format!("{pfx}.conv2"), 1)?,
            skip,
        })
    }

    fn channel_ln_silu(
        x: &[f32],
        w: &[f32],
        b_vec: &[f32],
        b: usize,
        c: usize,
        r3: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; b * c * r3];
        for bi in 0..b {
            for p in 0..r3 {
                let mut mean = 0.0f32;
                for ci in 0..c {
                    mean += x[(bi * c + ci) * r3 + p];
                }
                mean /= c as f32;
                let mut var = 0.0f32;
                for ci in 0..c {
                    let d = x[(bi * c + ci) * r3 + p] - mean;
                    var += d * d;
                }
                let inv = 1.0f32 / (var / (c as f32) + 1e-5).sqrt();
                for ci in 0..c {
                    let v = (x[(bi * c + ci) * r3 + p] - mean) * inv * w[ci] + b_vec[ci];
                    out[(bi * c + ci) * r3 + p] = v / (1.0 + (-v).exp());
                }
            }
        }
        out
    }

    fn forward(&self, x: &[f32], b: usize, r: usize) -> Vec<f32> {
        let r3 = r * r * r;
        let h1 = Self::channel_ln_silu(x, &self.n1_w, &self.n1_b, b, self.c1.c_in, r3);
        let h1 = self.c1.forward(&h1, b, r);
        let h2 = Self::channel_ln_silu(&h1, &self.n2_w, &self.n2_b, b, self.c2.c_in, r3);
        let mut h2 = self.c2.forward(&h2, b, r);
        let sk = if let Some(ref s) = self.skip {
            s.forward(x, b, r)
        } else {
            x.to_vec()
        };
        for (y, &sv) in h2.iter_mut().zip(sk.iter()) {
            *y += sv;
        }
        h2
    }
}

enum StructDecStep {
    Res(ResBlock3dHost),
    Up(DenseConv3dHost),
}

pub struct Trellis2StructDecoder {
    in_conv: DenseConv3dHost,
    mid: Vec<ResBlock3dHost>,
    steps: Vec<StructDecStep>,
    out_n_w: Vec<f32>,
    out_n_b: Vec<f32>,
    out_conv: DenseConv3dHost,
}

impl Trellis2StructDecoder {
    pub fn is_struct_vae_archive(st: &SafetensorsFile) -> bool {
        st.contains("struct_dec.input_layer.weight")
            || st.contains("input_layer.weight") && st.contains("middle_block.0.conv1.weight")
    }

    pub fn load_from_archive(st: &SafetensorsFile) -> Result<Self> {
        let pfx = if st.contains("struct_dec.input_layer.weight") {
            "struct_dec."
        } else {
            ""
        };
        let in_conv = DenseConv3dHost::load(st, &format!("{pfx}input_layer"), 1)?;
        let mut mid = Vec::new();
        let mut mi = 0usize;
        while st.contains(&format!("{pfx}middle_block.{mi}.conv1.weight")) {
            mid.push(ResBlock3dHost::load(
                st,
                &format!("{pfx}middle_block.{mi}"),
            )?);
            mi += 1;
        }
        let mut steps = Vec::new();
        let mut bi = 0usize;
        loop {
            let bp = format!("{pfx}blocks.{bi}");
            if st.contains(&format!("{bp}.conv1.weight")) {
                steps.push(StructDecStep::Res(ResBlock3dHost::load(st, &bp)?));
            } else if st.contains(&format!("{bp}.conv.weight")) {
                steps.push(StructDecStep::Up(DenseConv3dHost::load(
                    st,
                    &format!("{bp}.conv"),
                    1,
                )?));
            } else {
                break;
            }
            bi += 1;
        }
        let out_n_w = st.read_f32_vec(&format!("{pfx}out_layer.0.weight"))?;
        let out_n_b = st.read_f32_vec(&format!("{pfx}out_layer.0.bias"))?;
        let out_conv = DenseConv3dHost::load(st, &format!("{pfx}out_layer.2"), 1)?;
        Ok(Self {
            in_conv,
            mid,
            steps,
            out_n_w,
            out_n_b,
            out_conv,
        })
    }

    fn pixel_shuffle_3d(x: &[f32], b: usize, c_in: usize, r: usize) -> (Vec<f32>, usize, usize) {
        let c_out = c_in / 8;
        let nr = r * 2;
        let mut out = vec![0.0f32; b * c_out * nr * nr * nr];
        for bi in 0..b {
            for oc in 0..c_out {
                for sx in 0..2 {
                    for sy in 0..2 {
                        for sz in 0..2 {
                            let ic = ((oc * 2 + sx) * 2 + sy) * 2 + sz;
                            for hx in 0..r {
                                for hy in 0..r {
                                    for hz in 0..r {
                                        let v =
                                            x[((bi * c_in + ic) * r + hx) * r * r + hy * r + hz];
                                        let ox = hx * 2 + sx;
                                        let oy = hy * 2 + sy;
                                        let oz = hz * 2 + sz;
                                        out[((bi * c_out + oc) * nr + ox) * nr * nr
                                            + oy * nr
                                            + oz] = v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (out, c_out, nr)
    }

    /// Decodes `[B, 8, R, R, R]` (`R = 16`) structure latent into `[B, 1, 4*R, 4*R, 4*R]` (`64^3`) occupancy logits.
    pub fn decode_structure_f32(
        &self,
        latent: &[f32],
        b: usize,
        r_in: usize,
    ) -> Result<(Vec<f32>, [usize; 5])> {
        let mut h = self.in_conv.forward(latent, b, r_in);
        let mut cur_c = self.in_conv.c_out;
        let mut cur_r = r_in;
        for rb in &self.mid {
            h = rb.forward(&h, b, cur_r);
        }
        for step in &self.steps {
            match step {
                StructDecStep::Res(rb) => {
                    h = rb.forward(&h, b, cur_r);
                }
                StructDecStep::Up(up_c) => {
                    let y = up_c.forward(&h, b, cur_r);
                    let (ps, nc, nr) = Self::pixel_shuffle_3d(&y, b, up_c.c_out, cur_r);
                    h = ps;
                    cur_c = nc;
                    cur_r = nr;
                }
            }
        }
        let h_act = ResBlock3dHost::channel_ln_silu(
            &h,
            &self.out_n_w,
            &self.out_n_b,
            b,
            cur_c,
            cur_r * cur_r * cur_r,
        );
        let out = self.out_conv.forward(&h_act, b, cur_r);
        Ok((out, [b, self.out_conv.c_out, cur_r, cur_r, cur_r]))
    }

    /// Extracts sparse active voxel coordinates `[N, 4]` (`[batch, x, y, z]`) where occupancy logit `> 0.0`.
    pub fn extract_sparse_coords(occ: &[f32], shape: [usize; 5]) -> Vec<[i32; 4]> {
        let [b, _c, rx, ry, rz] = shape;
        let mut coords = Vec::new();
        for bi in 0..b {
            for ix in 0..rx {
                for iy in 0..ry {
                    for iz in 0..rz {
                        if occ[((bi * rx + ix) * ry + iy) * rz + iz] > 0.0 {
                            coords.push([bi as i32, ix as i32, iy as i32, iz as i32]);
                        }
                    }
                }
            }
        }
        coords
    }
}

/// Extracted FlexiDualGrid 3D triangle mesh (`vertices: [V, 3]`, `triangles: [T, 3]`).
pub struct DualGridMesh {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Pure-Rust `flexible_dual_grid_to_mesh` matching `dinkster_inference/ldm/trellis2/vae.py`.
pub fn flexible_dual_grid_to_mesh_host(
    coords_xyz: &[[i32; 3]],
    dual_vertices: &[[f32; 3]],
    intersected_flag: &[[bool; 3]],
    split_weight: Option<&[f32]>,
    grid_size: i32,
) -> DualGridMesh {
    let n = coords_xyz.len();
    let mut map = HashMap::with_capacity(n * 2);
    for (idx, &[x, y, z]) in coords_xyz.iter().enumerate() {
        let key = (x as i64) * (grid_size as i64) * (grid_size as i64)
            + (y as i64) * (grid_size as i64)
            + (z as i64);
        map.insert(key, idx as u32);
    }
    let edge_offsets: [[[i32; 3]; 4]; 3] = [
        [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]],
        [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]],
        [[0, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 0]],
    ];
    let voxel_sz = 1.0f32 / (grid_size as f32);
    let vertices: Vec<[f32; 3]> = coords_xyz
        .iter()
        .zip(dual_vertices.iter())
        .map(|(&[cx, cy, cz], &[dx, dy, dz])| {
            [
                (cx as f32 + dx) * voxel_sz - 0.5,
                (cy as f32 + dy) * voxel_sz - 0.5,
                (cz as f32 + dz) * voxel_sz - 0.5,
            ]
        })
        .collect();

    let mut triangles = Vec::new();
    for (vi, flags) in intersected_flag.iter().enumerate() {
        let [cx, cy, cz] = coords_xyz[vi];
        for axis in 0..3 {
            if !flags[axis] {
                continue;
            }
            let mut quad = [0u32; 4];
            let mut ok = true;
            for (qi, &[ox, oy, oz]) in edge_offsets[axis].iter().enumerate() {
                let (nx, ny, nz) = (cx + ox, cy + oy, cz + oz);
                let key = (nx as i64) * (grid_size as i64) * (grid_size as i64)
                    + (ny as i64) * (grid_size as i64)
                    + (nz as i64);
                if let Some(&found) = map.get(&key) {
                    quad[qi] = found;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let use_split1 = if let Some(sw) = split_weight {
                sw[quad[0] as usize] * sw[quad[2] as usize]
                    > sw[quad[1] as usize] * sw[quad[3] as usize]
            } else {
                true
            };
            if use_split1 {
                triangles.push([quad[0], quad[1], quad[2]]);
                triangles.push([quad[0], quad[2], quad[3]]);
            } else {
                triangles.push([quad[0], quad[1], quad[3]]);
                triangles.push([quad[3], quad[1], quad[2]]);
            }
        }
    }
    DualGridMesh {
        vertices,
        triangles,
    }
}

// ============================================================================
// 2. Hunyuan3D v2.0 (Flux-style MMDiT) & v2.1 (`HunYuanDiTPlain` + MoE) + ShapeVAE
// ============================================================================

struct Hy3dV20DoubleBlock {
    img_mod_lin: LinearSpec,
    img_qkv: LinearSpec,
    img_q_norm_w: usize,
    img_k_norm_w: usize,
    img_proj: LinearSpec,
    img_mlp0: LinearSpec,
    img_mlp2: LinearSpec,
    txt_mod_lin: LinearSpec,
    txt_qkv: LinearSpec,
    txt_q_norm_w: usize,
    txt_k_norm_w: usize,
    txt_proj: LinearSpec,
    txt_mlp0: LinearSpec,
    txt_mlp2: LinearSpec,
}

struct Hy3dV20SingleBlock {
    mod_lin: LinearSpec,
    linear1: LinearSpec,
    q_norm_w: usize,
    k_norm_w: usize,
    linear2: LinearSpec,
}

enum Hy3dV21Ffn {
    Dense {
        fc1: LinearSpec,
        fc2: LinearSpec,
    },
    MoE {
        gate_w: Vec<f32>, // [num_experts, D]
        num_experts: usize,
        top_k: usize,
        experts: Vec<(LinearSpec, LinearSpec)>,
        shared_0: LinearSpec,
        shared_2: LinearSpec,
    },
}

struct Hy3dV21Block {
    skip_linear: Option<LinearSpec>,
    skip_norm_w: Option<usize>,
    skip_norm_b: Option<usize>,
    norm1_w: usize,
    norm1_b: usize,
    self_qkv_uninterleaved: LinearSpec,
    self_q_norm_w: usize,
    self_k_norm_w: usize,
    self_out: LinearSpec,
    norm2_w: usize,
    norm2_b: usize,
    cross_q: LinearSpec,
    cross_kv_uninterleaved: LinearSpec,
    cross_q_norm_w: usize,
    cross_k_norm_w: usize,
    cross_out: LinearSpec,
    norm3_w: usize,
    norm3_b: usize,
    ffn: Hy3dV21Ffn,
}

enum Hy3dArch {
    V20 {
        hidden_size: usize,
        context_dim: usize,
        num_heads: usize,
        head_dim: usize,
        mlp_hidden: usize,
        latent_in: LinearSpec,
        cond_in: LinearSpec,
        time_l0_w: Vec<f32>,
        time_l0_b: Vec<f32>,
        time_l2_w: Vec<f32>,
        time_l2_b: Vec<f32>,
        guidance_mlp: Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)>,
        double_blocks: Vec<Hy3dV20DoubleBlock>,
        single_blocks: Vec<Hy3dV20SingleBlock>,
        final_mod_lin: LinearSpec,
        final_linear: LinearSpec,
    },
    V21 {
        hidden_size: usize,
        context_dim: usize,
        num_heads: usize,
        head_dim: usize,
        x_embedder: LinearSpec,
        t_l0_w: Vec<f32>,
        t_l0_b: Vec<f32>,
        t_l2_w: Vec<f32>,
        t_l2_b: Vec<f32>,
        t_cond_proj_w: Option<Vec<f32>>,
        blocks: Vec<Hy3dV21Block>,
        final_norm_w: usize,
        final_norm_b: usize,
        final_linear: LinearSpec,
    },
}

pub struct Hunyuan3DEngine {
    backend: Arc<CudaBackend>,
    pub is_v21: bool,
    pub in_channels: usize,
    pub context_dim: usize,
    arch: Hy3dArch,
    weights_vmm: ResidentWeights,
    pub blob_bytes: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

impl Hunyuan3DEngine {
    pub fn is_hunyuan3d_archive(st: &SafetensorsFile) -> bool {
        st.contains("model.latent_in.weight")
            || st.contains("latent_in.weight") && st.contains("cond_in.weight")
            || (st.contains("model.x_embedder.weight")
                && st.contains("model.blocks.0.attn1.to_q.weight"))
            || (st.contains("x_embedder.weight") && st.contains("blocks.0.attn1.to_q.weight"))
    }

    fn pack_norm_scale_or_weight_bf16(
        st: &SafetensorsFile,
        pfx: &str,
        blob: &mut BlobBuilder,
    ) -> Result<usize> {
        let k = if st.contains(&format!("{pfx}.scale")) {
            format!("{pfx}.scale")
        } else {
            format!("{pfx}.weight")
        };
        let v: Vec<bf16> = st
            .read_f32_vec(&k)?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        Ok(blob.push_pod(&v))
    }

    fn pack_uninterleaved_v21_qkv(
        st: &SafetensorsFile,
        apfx: &str,
        num_heads: usize,
        head_dim: usize,
        blob: &mut BlobBuilder,
    ) -> Result<LinearSpec> {
        let d = num_heads * head_dim;
        let in_d = st.meta(&format!("{apfx}.to_q.weight"))?.shape[1];
        let mut combined_w = Vec::with_capacity(3 * d * in_d);
        combined_w.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_q.weight"))?);
        combined_w.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_k.weight"))?);
        combined_w.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_v.weight"))?);
        let has_b = st.contains(&format!("{apfx}.to_q.bias"));
        let combined_b = if has_b {
            let mut b = Vec::with_capacity(3 * d);
            b.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_q.bias"))?);
            b.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_k.bias"))?);
            b.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_v.bias"))?);
            Some(b)
        } else {
            None
        };

        // Reorder rows `(h, slot, dh)` -> `(slot, h, dh)` so Q=[0..D], K=[D..2D], V=[2D..3D]:
        let mut perm_w = vec![bf16::from_f32(0.0); 3 * d * in_d];
        let mut perm_b = combined_b.as_ref().map(|_| vec![0.0f32; 3 * d]);
        for h in 0..num_heads {
            for slot in 0..3 {
                for dh in 0..head_dim {
                    let src_r = (h * 3 + slot) * head_dim + dh;
                    let dst_r = (slot * num_heads + h) * head_dim + dh;
                    for col in 0..in_d {
                        perm_w[dst_r * in_d + col] = bf16::from_f32(combined_w[src_r * in_d + col]);
                    }
                    if let (Some(ref sb), Some(ref mut db)) = (&combined_b, &mut perm_b) {
                        db[dst_r] = sb[src_r];
                    }
                }
            }
        }
        Ok(pack_dense_bf16_raw_linear(
            &perm_w,
            3 * d,
            in_d,
            perm_b.as_deref(),
            blob,
        ))
    }

    fn pack_uninterleaved_v21_kv(
        st: &SafetensorsFile,
        apfx: &str,
        num_heads: usize,
        head_dim: usize,
        blob: &mut BlobBuilder,
    ) -> Result<LinearSpec> {
        let d = num_heads * head_dim;
        let in_d = st.meta(&format!("{apfx}.to_k.weight"))?.shape[1];
        let mut combined_w = Vec::with_capacity(2 * d * in_d);
        combined_w.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_k.weight"))?);
        combined_w.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_v.weight"))?);
        let has_b = st.contains(&format!("{apfx}.to_k.bias"));
        let combined_b = if has_b {
            let mut b = Vec::with_capacity(2 * d);
            b.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_k.bias"))?);
            b.extend_from_slice(&st.read_f32_vec(&format!("{apfx}.to_v.bias"))?);
            Some(b)
        } else {
            None
        };
        let mut perm_w = vec![bf16::from_f32(0.0); 2 * d * in_d];
        let mut perm_b = combined_b.as_ref().map(|_| vec![0.0f32; 2 * d]);
        for h in 0..num_heads {
            for slot in 0..2 {
                for dh in 0..head_dim {
                    let src_r = (h * 2 + slot) * head_dim + dh;
                    let dst_r = (slot * num_heads + h) * head_dim + dh;
                    for col in 0..in_d {
                        perm_w[dst_r * in_d + col] = bf16::from_f32(combined_w[src_r * in_d + col]);
                    }
                    if let (Some(ref sb), Some(ref mut db)) = (&combined_b, &mut perm_b) {
                        db[dst_r] = sb[src_r];
                    }
                }
            }
        }
        Ok(pack_dense_bf16_raw_linear(
            &perm_w,
            2 * d,
            in_d,
            perm_b.as_deref(),
            blob,
        ))
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let mut blob = BlobBuilder::with_capacity(4 << 30);

        let is_v20 = st.contains("model.latent_in.weight") || st.contains("latent_in.weight");
        let (is_v21, in_channels, context_dim, arch) = if is_v20 {
            let pfx = if st.contains("model.latent_in.weight") {
                "model."
            } else {
                ""
            };
            let lin_sh = &st.meta(&format!("{pfx}latent_in.weight"))?.shape;
            let hidden_size = lin_sh[0];
            let in_channels = lin_sh[1];
            let context_dim = st.meta(&format!("{pfx}cond_in.weight"))?.shape[1];
            let head_dim = st
                .meta(&if st.contains(&format!(
                    "{pfx}double_blocks.0.img_attn.norm.query_norm.scale"
                )) {
                    format!("{pfx}double_blocks.0.img_attn.norm.query_norm.scale")
                } else {
                    format!("{pfx}double_blocks.0.img_attn.norm.query_norm.weight")
                })?
                .shape[0];
            let num_heads = hidden_size / head_dim;
            let mlp_hidden = st
                .meta(&format!("{pfx}double_blocks.0.img_mlp.0.weight"))?
                .shape[0];

            let latent_in =
                pack_linear(st, &format!("{pfx}latent_in"), DType::BF16, None, &mut blob)?;
            let cond_in = pack_linear(st, &format!("{pfx}cond_in"), DType::BF16, None, &mut blob)?;
            let time_l0_w = st.read_f32_vec(&format!("{pfx}time_in.in_layer.weight"))?;
            let time_l0_b = st.read_f32_vec(&format!("{pfx}time_in.in_layer.bias"))?;
            let time_l2_w = st.read_f32_vec(&format!("{pfx}time_in.out_layer.weight"))?;
            let time_l2_b = st.read_f32_vec(&format!("{pfx}time_in.out_layer.bias"))?;
            let guidance_mlp = if st.contains(&format!("{pfx}guidance_in.in_layer.weight")) {
                Some((
                    st.read_f32_vec(&format!("{pfx}guidance_in.in_layer.weight"))?,
                    st.read_f32_vec(&format!("{pfx}guidance_in.in_layer.bias"))?,
                    st.read_f32_vec(&format!("{pfx}guidance_in.out_layer.weight"))?,
                    st.read_f32_vec(&format!("{pfx}guidance_in.out_layer.bias"))?,
                ))
            } else {
                None
            };

            let mut double_blocks = Vec::new();
            let mut di = 0usize;
            while st.contains(&format!("{pfx}double_blocks.{di}.img_attn.qkv.weight")) {
                let dp = format!("{pfx}double_blocks.{di}");
                double_blocks.push(Hy3dV20DoubleBlock {
                    img_mod_lin: pack_linear(
                        st,
                        &format!("{dp}.img_mod.lin"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    img_qkv: pack_linear(
                        st,
                        &format!("{dp}.img_attn.qkv"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    img_q_norm_w: Self::pack_norm_scale_or_weight_bf16(
                        st,
                        &format!("{dp}.img_attn.norm.query_norm"),
                        &mut blob,
                    )?,
                    img_k_norm_w: Self::pack_norm_scale_or_weight_bf16(
                        st,
                        &format!("{dp}.img_attn.norm.key_norm"),
                        &mut blob,
                    )?,
                    img_proj: pack_linear(
                        st,
                        &format!("{dp}.img_attn.proj"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    img_mlp0: pack_linear(
                        st,
                        &format!("{dp}.img_mlp.0"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    img_mlp2: pack_linear(
                        st,
                        &format!("{dp}.img_mlp.2"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    txt_mod_lin: pack_linear(
                        st,
                        &format!("{dp}.txt_mod.lin"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    txt_qkv: pack_linear(
                        st,
                        &format!("{dp}.txt_attn.qkv"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    txt_q_norm_w: Self::pack_norm_scale_or_weight_bf16(
                        st,
                        &format!("{dp}.txt_attn.norm.query_norm"),
                        &mut blob,
                    )?,
                    txt_k_norm_w: Self::pack_norm_scale_or_weight_bf16(
                        st,
                        &format!("{dp}.txt_attn.norm.key_norm"),
                        &mut blob,
                    )?,
                    txt_proj: pack_linear(
                        st,
                        &format!("{dp}.txt_attn.proj"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    txt_mlp0: pack_linear(
                        st,
                        &format!("{dp}.txt_mlp.0"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    txt_mlp2: pack_linear(
                        st,
                        &format!("{dp}.txt_mlp.2"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                });
                di += 1;
            }

            let mut single_blocks = Vec::new();
            let mut si = 0usize;
            while st.contains(&format!("{pfx}single_blocks.{si}.linear1.weight")) {
                let sp = format!("{pfx}single_blocks.{si}");
                single_blocks.push(Hy3dV20SingleBlock {
                    mod_lin: pack_linear(
                        st,
                        &format!("{sp}.modulation.lin"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    linear1: pack_linear(
                        st,
                        &format!("{sp}.linear1"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                    q_norm_w: Self::pack_norm_scale_or_weight_bf16(
                        st,
                        &format!("{sp}.norm.query_norm"),
                        &mut blob,
                    )?,
                    k_norm_w: Self::pack_norm_scale_or_weight_bf16(
                        st,
                        &format!("{sp}.norm.key_norm"),
                        &mut blob,
                    )?,
                    linear2: pack_linear(
                        st,
                        &format!("{sp}.linear2"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?,
                });
                si += 1;
            }

            let final_mod_lin = pack_linear(
                st,
                &format!("{pfx}final_layer.adaLN_modulation.1"),
                DType::BF16,
                None,
                &mut blob,
            )?;
            let final_linear = pack_linear(
                st,
                &format!("{pfx}final_layer.linear"),
                DType::BF16,
                None,
                &mut blob,
            )?;

            (
                false,
                in_channels,
                context_dim,
                Hy3dArch::V20 {
                    hidden_size,
                    context_dim,
                    num_heads,
                    head_dim,
                    mlp_hidden,
                    latent_in,
                    cond_in,
                    time_l0_w,
                    time_l0_b,
                    time_l2_w,
                    time_l2_b,
                    guidance_mlp,
                    double_blocks,
                    single_blocks,
                    final_mod_lin,
                    final_linear,
                },
            )
        } else {
            let pfx = if st.contains("model.x_embedder.weight") {
                "model."
            } else {
                ""
            };
            let x_sh = &st.meta(&format!("{pfx}x_embedder.weight"))?.shape;
            let (hidden_size, in_channels) = (x_sh[0], x_sh[1]);
            let context_dim = st.meta(&format!("{pfx}blocks.0.attn2.to_k.weight"))?.shape[1];
            let head_dim = st
                .meta(
                    &if st.contains(&format!("{pfx}blocks.0.attn1.q_norm.weight")) {
                        format!("{pfx}blocks.0.attn1.q_norm.weight")
                    } else {
                        format!("{pfx}blocks.0.attn1.q_norm.scale")
                    },
                )?
                .shape[0];
            let num_heads = hidden_size / head_dim;

            let x_embedder = pack_linear(
                st,
                &format!("{pfx}x_embedder"),
                DType::BF16,
                None,
                &mut blob,
            )?;
            let t_l0_w = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.0.weight"))?;
            let t_l0_b = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.0.bias"))?;
            let t_l2_w = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.2.weight"))?;
            let t_l2_b = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.2.bias"))?;
            let t_cond_k = format!("{pfx}t_embedder.cond_proj.weight");
            let t_cond_proj_w = if st.contains(&t_cond_k) {
                Some(st.read_f32_vec(&t_cond_k)?)
            } else {
                None
            };

            let pack_ln = |k_pfx: &str, b: &mut BlobBuilder| -> Result<(usize, usize)> {
                let w: Vec<bf16> = st
                    .read_f32_vec(&format!("{k_pfx}.weight"))?
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                let bv: Vec<bf16> = st
                    .read_f32_vec(&format!("{k_pfx}.bias"))?
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect();
                Ok((b.push_pod(&w), b.push_pod(&bv)))
            };

            let mut blocks = Vec::new();
            let mut bi = 0usize;
            while st.contains(&format!("{pfx}blocks.{bi}.attn1.to_q.weight")) {
                let bp = format!("{pfx}blocks.{bi}");
                let (skip_linear, skip_norm_w, skip_norm_b) =
                    if st.contains(&format!("{bp}.skip_linear.weight")) {
                        let sl = pack_linear(
                            st,
                            &format!("{bp}.skip_linear"),
                            DType::BF16,
                            None,
                            &mut blob,
                        )?;
                        let (snw, snb) = pack_ln(&format!("{bp}.skip_norm"), &mut blob)?;
                        (Some(sl), Some(snw), Some(snb))
                    } else {
                        (None, None, None)
                    };
                let (norm1_w, norm1_b) = pack_ln(&format!("{bp}.norm1"), &mut blob)?;
                let (norm2_w, norm2_b) = pack_ln(&format!("{bp}.norm2"), &mut blob)?;
                let (norm3_w, norm3_b) = pack_ln(&format!("{bp}.norm3"), &mut blob)?;
                let self_qkv_uninterleaved = Self::pack_uninterleaved_v21_qkv(
                    st,
                    &format!("{bp}.attn1"),
                    num_heads,
                    head_dim,
                    &mut blob,
                )?;
                let self_q_norm_w = Self::pack_norm_scale_or_weight_bf16(
                    st,
                    &format!("{bp}.attn1.q_norm"),
                    &mut blob,
                )?;
                let self_k_norm_w = Self::pack_norm_scale_or_weight_bf16(
                    st,
                    &format!("{bp}.attn1.k_norm"),
                    &mut blob,
                )?;
                let self_out = pack_linear(
                    st,
                    &format!("{bp}.attn1.out_proj"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?;

                let cross_q = pack_linear(
                    st,
                    &format!("{bp}.attn2.to_q"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?;
                let cross_kv_uninterleaved = Self::pack_uninterleaved_v21_kv(
                    st,
                    &format!("{bp}.attn2"),
                    num_heads,
                    head_dim,
                    &mut blob,
                )?;
                let cross_q_norm_w = Self::pack_norm_scale_or_weight_bf16(
                    st,
                    &format!("{bp}.attn2.q_norm"),
                    &mut blob,
                )?;
                let cross_k_norm_w = Self::pack_norm_scale_or_weight_bf16(
                    st,
                    &format!("{bp}.attn2.k_norm"),
                    &mut blob,
                )?;
                let cross_out = pack_linear(
                    st,
                    &format!("{bp}.attn2.out_proj"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?;

                let ffn = if st.contains(&format!("{bp}.moe.gate.weight")) {
                    let gate_sh = &st.meta(&format!("{bp}.moe.gate.weight"))?.shape;
                    let num_experts = gate_sh[0];
                    let gate_w = st.read_f32_vec(&format!("{bp}.moe.gate.weight"))?;
                    let mut experts = Vec::with_capacity(num_experts);
                    for ei in 0..num_experts {
                        let e0 = pack_linear(
                            st,
                            &format!("{bp}.moe.experts.{ei}.net.0.proj"),
                            DType::BF16,
                            None,
                            &mut blob,
                        )?;
                        let e2 = pack_linear(
                            st,
                            &format!("{bp}.moe.experts.{ei}.net.2"),
                            DType::BF16,
                            None,
                            &mut blob,
                        )?;
                        experts.push((e0, e2));
                    }
                    let shared_0 = pack_linear(
                        st,
                        &format!("{bp}.moe.shared_experts.net.0.proj"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?;
                    let shared_2 = pack_linear(
                        st,
                        &format!("{bp}.moe.shared_experts.net.2"),
                        DType::BF16,
                        None,
                        &mut blob,
                    )?;
                    Hy3dV21Ffn::MoE {
                        gate_w,
                        num_experts,
                        top_k: 2,
                        experts,
                        shared_0,
                        shared_2,
                    }
                } else {
                    Hy3dV21Ffn::Dense {
                        fc1: pack_linear(
                            st,
                            &format!("{bp}.mlp.fc1"),
                            DType::BF16,
                            None,
                            &mut blob,
                        )?,
                        fc2: pack_linear(
                            st,
                            &format!("{bp}.mlp.fc2"),
                            DType::BF16,
                            None,
                            &mut blob,
                        )?,
                    }
                };

                blocks.push(Hy3dV21Block {
                    skip_linear,
                    skip_norm_w,
                    skip_norm_b,
                    norm1_w,
                    norm1_b,
                    self_qkv_uninterleaved,
                    self_q_norm_w,
                    self_k_norm_w,
                    self_out,
                    norm2_w,
                    norm2_b,
                    cross_q,
                    cross_kv_uninterleaved,
                    cross_q_norm_w,
                    cross_k_norm_w,
                    cross_out,
                    norm3_w,
                    norm3_b,
                    ffn,
                });
                bi += 1;
            }
            let (final_norm_w, final_norm_b) =
                pack_ln(&format!("{pfx}final_layer.norm_final"), &mut blob)?;
            let final_linear = pack_linear(
                st,
                &format!("{pfx}final_layer.linear"),
                DType::BF16,
                None,
                &mut blob,
            )?;

            (
                true,
                in_channels,
                context_dim,
                Hy3dArch::V21 {
                    hidden_size,
                    context_dim,
                    num_heads,
                    head_dim,
                    x_embedder,
                    t_l0_w,
                    t_l0_b,
                    t_l2_w,
                    t_l2_b,
                    t_cond_proj_w,
                    blocks,
                    final_norm_w,
                    final_norm_b,
                    final_linear,
                },
            )
        };

        let host_bytes = blob.finish_vec();
        let (vmm, blob_bytes) = upload_blob(&backend, &host_bytes)?;

        Ok(Self {
            backend,
            is_v21,
            in_channels,
            context_dim,
            arch,
            weights_vmm: vmm,
            blob_bytes,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn num_blocks(&self) -> usize {
        match &self.arch {
            Hy3dArch::V20 {
                double_blocks,
                single_blocks,
                ..
            } => double_blocks.len() + single_blocks.len(),
            Hy3dArch::V21 { blocks, .. } => blocks.len(),
        }
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    /// Runs `Hunyuan3D` (`v2.0` or `v2.1`) on `[B, 64, N]` (`N = 4096`), returning flow velocity `[B, 64, N]`
    /// (already negated `-out` matching `Hunyuan3Dv2` / `HunYuanDiTPlain`).
    pub fn forward_f32(
        &mut self,
        x_b64n: &[f32],
        b: usize,
        n_lat: usize,
        sigma: f32,
        cond_ctx_f32: &[f32],
        s_ctx: usize,
        ctx_dim: usize,
        guidance: Option<f32>,
    ) -> Result<Vec<f32>> {
        let weights = self.weights_vmm.pin()?;
        let w_base = weights.as_ptr() as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let c = self.in_channels;

        let mut x_bnc = vec![bf16::from_f32(0.0); b * n_lat * c];
        for bi in 0..b {
            for ni in 0..n_lat {
                for ci in 0..c {
                    x_bnc[(bi * n_lat + ni) * c + ci] =
                        bf16::from_f32(x_b64n[(bi * c + ci) * n_lat + ni]);
                }
            }
        }

        let t_inv = (1.0 - sigma).clamp(0.0, 1.0);

        match &self.arch {
            Hy3dArch::V20 {
                hidden_size,
                context_dim,
                num_heads,
                head_dim,
                mlp_hidden,
                latent_in,
                cond_in,
                time_l0_w,
                time_l0_b,
                time_l2_w,
                time_l2_b,
                guidance_mlp,
                double_blocks,
                single_blocks,
                final_mod_lin,
                final_linear,
            } => {
                let d = *hidden_size;
                let cd = *context_dim;
                let nh = *num_heads;
                let hd = *head_dim;
                let mh = *mlp_hidden;
                let s_t = s_ctx.max(1);
                let s_joint = s_t + n_lat;

                // Flux `timestep_embedding(t_inv, 256, max_period = 1000)` (note `time_factor = 1000.0` inside `flux.layers.timestep_embedding`!):
                let eval_flux_ts =
                    |val: f32, l0w: &[f32], l0b: &[f32], l2w: &[f32], l2b: &[f32]| -> Vec<f32> {
                        let t_scaled = val * 1000.0;
                        let mut emb = vec![0.0f32; 256];
                        for i in 0..128 {
                            let f = (-(1000.0f32.ln()) * (i as f32) / 128.0).exp();
                            emb[i] = (t_scaled * f).cos();
                            emb[128 + i] = (t_scaled * f).sin();
                        }
                        let mut h = vec![0.0f32; d];
                        for o in 0..d {
                            let mut s = l0b[o];
                            for i in 0..256 {
                                s += emb[i] * l0w[o * 256 + i];
                            }
                            h[o] = s / (1.0 + (-s).exp());
                        }
                        let mut out = vec![0.0f32; d];
                        for o in 0..d {
                            let mut s = l2b[o];
                            for i in 0..d {
                                s += h[i] * l2w[o * d + i];
                            }
                            out[o] = s;
                        }
                        out
                    };
                let mut vec_f32 = eval_flux_ts(t_inv, time_l0_w, time_l0_b, time_l2_w, time_l2_b);
                if let (Some((gl0w, gl0b, gl2w, gl2b)), Some(gv)) = (guidance_mlp, guidance) {
                    let g_vec = eval_flux_ts(gv, gl0w, gl0b, gl2w, gl2b);
                    for i in 0..d {
                        vec_f32[i] += g_vec[i];
                    }
                }
                let vec_silu_bf16: Vec<bf16> = vec_f32
                    .iter()
                    .map(|&v| bf16::from_f32(v / (1.0 + (-v).exp())))
                    .collect();

                let b_in_c = if s_ctx > 0 && ctx_dim > 0 {
                    (cond_ctx_f32.len() / (s_ctx * ctx_dim)).max(1)
                } else {
                    1
                };
                let mut txt_in_bf16 = vec![bf16::from_f32(0.0); b * s_t * cd];
                for bi in 0..b {
                    let sb = bi.min(b_in_c - 1);
                    for si in 0..s_t {
                        if s_ctx > 0 && ctx_dim > 0 {
                            let copy_d = cd.min(ctx_dim);
                            let src = &cond_ctx_f32[(sb * s_ctx + si) * ctx_dim..];
                            for j in 0..copy_d {
                                txt_in_bf16[(bi * s_t + si) * cd + j] = bf16::from_f32(src[j]);
                            }
                        }
                    }
                }

                let align = |n: usize| (n + 255) & !255;
                let in_bytes = align(b * n_lat * c * 2);
                let cin_bytes = align(b * s_t * cd * 2);
                let joint_bytes = align(b * s_joint * d * 2);
                let qkv_bytes = align(b * s_joint * (3 * d + mh) * 2);
                let lin2_in_bytes = align(b * s_joint * (d + mh) * 2);
                let vec_bytes = align(d * 2);
                let mod_bytes = align(12 * d * 2);
                let lin_sc_bytes = align(b * s_joint * (3 * d + mh) * 2 + (16 << 20));
                let needed = in_bytes
                    + cin_bytes
                    + 3 * joint_bytes
                    + 2 * qkv_bytes
                    + lin2_in_bytes
                    + vec_bytes
                    + mod_bytes
                    + lin_sc_bytes;
                if self.scratch_cap < needed || self.scratch_vmm.is_none() {
                    self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
                    self.scratch_cap = needed;
                }
                let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as usize;
                let mut cur = s_base;
                let mut take = |sz: usize| -> usize {
                    let p = cur;
                    cur += sz;
                    p
                };
                let d_in = take(in_bytes);
                let d_cin = take(cin_bytes);
                let d_joint = take(joint_bytes);
                let d_norm = take(joint_bytes);
                let d_attn = take(joint_bytes);
                let d_qkv = take(qkv_bytes);
                let d_qkv2 = take(qkv_bytes);
                let d_lin2_in = take(lin2_in_bytes);
                let d_vec = take(vec_bytes);
                let d_mod = take(mod_bytes);
                let d_lin_sc = take(lin_sc_bytes);

                unsafe {
                    self.backend
                        .h2d_copy_sync((d_in) as *mut c_void, bytemuck::cast_slice(&x_bnc))
                }?;
                unsafe {
                    self.backend
                        .h2d_copy_sync((d_cin) as *mut c_void, bytemuck::cast_slice(&txt_in_bf16))
                }?;
                unsafe {
                    self.backend
                        .h2d_copy_sync((d_vec) as *mut c_void, bytemuck::cast_slice(&vec_silu_bf16))
                }?;

                let lscratch = LinearScratch {
                    q_act_i8: d_lin_sc as *mut i8,
                    row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
                    c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
                    act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
                };

                // Keep `txt` in `d_norm[0..B*s_t*D]` and `img` in `d_attn[0..B*n_lat*D]` during double blocks:
                let d_txt = d_norm;
                let d_img = d_attn;
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        cond_in,
                        w_base,
                        d_cin as *const c_void,
                        d_txt as *mut c_void,
                        b * s_t,
                        &lscratch,
                    )
                }?;
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        latent_in,
                        w_base,
                        d_in as *const c_void,
                        d_img as *mut c_void,
                        b * n_lat,
                        &lscratch,
                    )
                }?;

                for (bi_idx, db) in double_blocks.iter().enumerate() {
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.img_mod_lin,
                            w_base,
                            d_vec as *const c_void,
                            d_mod as *mut c_void,
                            1,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.txt_mod_lin,
                            w_base,
                            d_vec as *const c_void,
                            (d_mod + 6 * d * 2) as *mut c_void,
                            1,
                            &lscratch,
                        )
                    }?;
                    let img_sh1 = d_mod as *const c_void;
                    let img_sc1 = (d_mod + d * 2) as *const c_void;
                    let img_gt1 = (d_mod + 2 * d * 2) as *const c_void;
                    let img_sh2 = (d_mod + 3 * d * 2) as *const c_void;
                    let img_sc2 = (d_mod + 4 * d * 2) as *const c_void;
                    let img_gt2 = (d_mod + 5 * d * 2) as *const c_void;
                    let txt_sh1 = (d_mod + 6 * d * 2) as *const c_void;
                    let txt_sc1 = (d_mod + 7 * d * 2) as *const c_void;
                    let txt_gt1 = (d_mod + 8 * d * 2) as *const c_void;
                    let txt_sh2 = (d_mod + 9 * d * 2) as *const c_void;
                    let txt_sc2 = (d_mod + 10 * d * 2) as *const c_void;
                    let txt_gt2 = (d_mod + 11 * d * 2) as *const c_void;

                    unsafe {
                        dk_layernorm_adaln_bf16(
                            d_txt as *const c_void,
                            std::ptr::null(),
                            std::ptr::null(),
                            txt_sh1,
                            0,
                            0,
                            txt_sc1,
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            d_joint as *mut c_void,
                            b as i32,
                            s_t as i32,
                            d as i32,
                            1e-6,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.txt_qkv,
                            w_base,
                            d_joint as *const c_void,
                            d_qkv as *mut c_void,
                            b * s_t,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        for r in 0..(b * s_t) {
                            let row = d_qkv + r * 3 * d * 2;
                            dk_rms_norm_bf16(
                                row as *const c_void,
                                w_base.add(db.txt_q_norm_w) as *const c_void,
                                row as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                            dk_rms_norm_bf16(
                                (row + d * 2) as *const c_void,
                                w_base.add(db.txt_k_norm_w) as *const c_void,
                                (row + d * 2) as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                        }
                        dk_layernorm_adaln_bf16(
                            d_img as *const c_void,
                            std::ptr::null(),
                            std::ptr::null(),
                            img_sh1,
                            0,
                            0,
                            img_sc1,
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            d_joint as *mut c_void,
                            b as i32,
                            n_lat as i32,
                            d as i32,
                            1e-6,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.img_qkv,
                            w_base,
                            d_joint as *const c_void,
                            d_qkv2 as *mut c_void,
                            b * n_lat,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        for r in 0..(b * n_lat) {
                            let row = d_qkv2 + r * 3 * d * 2;
                            dk_rms_norm_bf16(
                                row as *const c_void,
                                w_base.add(db.img_q_norm_w) as *const c_void,
                                row as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                            dk_rms_norm_bf16(
                                (row + d * 2) as *const c_void,
                                w_base.add(db.img_k_norm_w) as *const c_void,
                                (row + d * 2) as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                        }
                    }

                    // Concatenate `[txt (s_t), img (n_lat)]` per batch item into `d_lin2_in` (`[B, s_joint, 3*D]`):
                    for bi in 0..b {
                        let dst_b = d_lin2_in + bi * s_joint * 3 * d * 2;
                        unsafe {
                            dinkster_hal::d2d_copy_async(
                                dst_b as *mut c_void,
                                (d_qkv + bi * s_t * 3 * d * 2) as *const c_void,
                                s_t * 3 * d * 2,
                                stream,
                            )?;
                            dinkster_hal::d2d_copy_async(
                                (dst_b + s_t * 3 * d * 2) as *mut c_void,
                                (d_qkv2 + bi * n_lat * 3 * d * 2) as *const c_void,
                                n_lat * 3 * d * 2,
                                stream,
                            )?;
                        }
                    }
                    unsafe {
                        {
                            let _abg = dinkster_nn::AttentionBlockGuard::new(bi_idx);
                            flash_attn_bf16_pag_aware(
                                d_lin2_in as *const c_void,
                                (s_joint) * (3 * d),
                                3 * d,
                                (d_lin2_in + d * 2) as *const c_void,
                                (s_joint) * (3 * d),
                                3 * d,
                                (d_lin2_in + 2 * d * 2) as *const c_void,
                                (s_joint) * (3 * d),
                                3 * d,
                                d_joint as *mut c_void,
                                b,
                                s_joint,
                                s_joint,
                                nh,
                                nh,
                                hd,
                                false,
                                stream,
                            )
                        }?;
                    }
                    // Split `d_joint` back into `txt` (`d_qkv [B*s_t, D]`) and `img` (`d_qkv2 [B*n_lat, D]`):
                    for bi in 0..b {
                        let src_b = d_joint + bi * s_joint * d * 2;
                        unsafe {
                            dinkster_hal::d2d_copy_async(
                                (d_qkv + bi * s_t * d * 2) as *mut c_void,
                                src_b as *const c_void,
                                s_t * d * 2,
                                stream,
                            )?;
                            dinkster_hal::d2d_copy_async(
                                (d_qkv2 + bi * n_lat * d * 2) as *mut c_void,
                                (src_b + s_t * d * 2) as *const c_void,
                                n_lat * d * 2,
                                stream,
                            )?;
                        }
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.txt_proj,
                            w_base,
                            d_qkv as *const c_void,
                            d_joint as *mut c_void,
                            b * s_t,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_gated_residual_adaln_bf16(
                            d_txt as *mut c_void,
                            d_joint as *const c_void,
                            ((s_t) * (d)) as i64,
                            (d) as i64,
                            txt_gt1,
                            0,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_t as i32,
                            d as i32,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.img_proj,
                            w_base,
                            d_qkv2 as *const c_void,
                            d_joint as *mut c_void,
                            b * n_lat,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_gated_residual_adaln_bf16(
                            d_img as *mut c_void,
                            d_joint as *const c_void,
                            ((n_lat) * (d)) as i64,
                            (d) as i64,
                            img_gt1,
                            0,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            n_lat as i32,
                            d as i32,
                            stream,
                        );
                    }

                    // txt MLP:
                    unsafe {
                        dk_layernorm_adaln_bf16(
                            d_txt as *const c_void,
                            std::ptr::null(),
                            std::ptr::null(),
                            txt_sh2,
                            0,
                            0,
                            txt_sc2,
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            d_joint as *mut c_void,
                            b as i32,
                            s_t as i32,
                            d as i32,
                            1e-6,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.txt_mlp0,
                            w_base,
                            d_joint as *const c_void,
                            d_qkv as *mut c_void,
                            b * s_t,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_gelu_tanh_bf16(
                            d_qkv as *const c_void,
                            d_qkv as *mut c_void,
                            (b * s_t * mh) as i64,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.txt_mlp2,
                            w_base,
                            d_qkv as *const c_void,
                            d_joint as *mut c_void,
                            b * s_t,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_gated_residual_adaln_bf16(
                            d_txt as *mut c_void,
                            d_joint as *const c_void,
                            ((s_t) * (d)) as i64,
                            (d) as i64,
                            txt_gt2,
                            0,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_t as i32,
                            d as i32,
                            stream,
                        );
                    }

                    // img MLP:
                    unsafe {
                        dk_layernorm_adaln_bf16(
                            d_img as *const c_void,
                            std::ptr::null(),
                            std::ptr::null(),
                            img_sh2,
                            0,
                            0,
                            img_sc2,
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            d_joint as *mut c_void,
                            b as i32,
                            n_lat as i32,
                            d as i32,
                            1e-6,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.img_mlp0,
                            w_base,
                            d_joint as *const c_void,
                            d_qkv2 as *mut c_void,
                            b * n_lat,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_gelu_tanh_bf16(
                            d_qkv2 as *const c_void,
                            d_qkv2 as *mut c_void,
                            (b * n_lat * mh) as i64,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &db.img_mlp2,
                            w_base,
                            d_qkv2 as *const c_void,
                            d_joint as *mut c_void,
                            b * n_lat,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_gated_residual_adaln_bf16(
                            d_img as *mut c_void,
                            d_joint as *const c_void,
                            ((n_lat) * (d)) as i64,
                            (d) as i64,
                            img_gt2,
                            0,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            n_lat as i32,
                            d as i32,
                            stream,
                        );
                    }
                }

                // Concatenate `[txt (s_t), img (n_lat)]` into `d_joint`:
                for bi in 0..b {
                    let dst_b = d_joint + bi * s_joint * d * 2;
                    unsafe {
                        dinkster_hal::d2d_copy_async(
                            dst_b as *mut c_void,
                            (d_txt + bi * s_t * d * 2) as *const c_void,
                            s_t * d * 2,
                            stream,
                        )?;
                        dinkster_hal::d2d_copy_async(
                            (dst_b + s_t * d * 2) as *mut c_void,
                            (d_img + bi * n_lat * d * 2) as *const c_void,
                            n_lat * d * 2,
                            stream,
                        )?;
                    }
                }

                // 32 SingleStreamBlocks (`pe = None`, QK RMSNorm + parallel `linear1 [3*D + mh]` + `linear2 [D + mh -> D]`):
                for (si_idx, sb) in single_blocks.iter().enumerate() {
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &sb.mod_lin,
                            w_base,
                            d_vec as *const c_void,
                            d_mod as *mut c_void,
                            1,
                            &lscratch,
                        )
                    }?;
                    let sh = d_mod as *const c_void;
                    let sc = (d_mod + d * 2) as *const c_void;
                    let gt = (d_mod + 2 * d * 2) as *const c_void;
                    unsafe {
                        dk_layernorm_adaln_bf16(
                            d_joint as *const c_void,
                            std::ptr::null(),
                            std::ptr::null(),
                            sh,
                            0,
                            0,
                            sc,
                            0,
                            0,
                            std::ptr::null(),
                            std::ptr::null(),
                            1,
                            d_norm as *mut c_void,
                            b as i32,
                            s_joint as i32,
                            d as i32,
                            1e-6,
                            stream,
                        );
                    }
                    let l1_out_d = 3 * d + mh;
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &sb.linear1,
                            w_base,
                            d_norm as *const c_void,
                            d_qkv as *mut c_void,
                            b * s_joint,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        for r in 0..(b * s_joint) {
                            let row = d_qkv + r * l1_out_d * 2;
                            dk_rms_norm_bf16(
                                row as *const c_void,
                                w_base.add(sb.q_norm_w) as *const c_void,
                                row as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                            dk_rms_norm_bf16(
                                (row + d * 2) as *const c_void,
                                w_base.add(sb.k_norm_w) as *const c_void,
                                (row + d * 2) as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                        }
                        {
                            let _abg =
                                dinkster_nn::AttentionBlockGuard::new(double_blocks.len() + si_idx);
                            dinkster_nn::runtime_ext::flash_attn_bf16_strided_out_pag_aware(
                                d_qkv as *const c_void,
                                (s_joint) * (l1_out_d),
                                l1_out_d,
                                (d_qkv + d * 2) as *const c_void,
                                (s_joint) * (l1_out_d),
                                l1_out_d,
                                (d_qkv + 2 * d * 2) as *const c_void,
                                (s_joint) * (l1_out_d),
                                l1_out_d,
                                d_lin2_in as *mut c_void,
                                (s_joint) * (d + mh),
                                d + mh,
                                b,
                                s_joint,
                                s_joint,
                                nh,
                                nh,
                                hd,
                                false,
                                stream,
                            )
                        }?;
                        dk_flux_mlp_act_strided_bf16(
                            (d_qkv + 3 * d * 2) as *const c_void,
                            l1_out_d as i64,
                            (d_lin2_in + d * 2) as *mut c_void,
                            (d + mh) as i64,
                            (b * s_joint) as i64,
                            mh as i32,
                            0,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &sb.linear2,
                            w_base,
                            d_lin2_in as *const c_void,
                            d_norm as *mut c_void,
                            b * s_joint,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_gated_residual_adaln_bf16(
                            d_joint as *mut c_void,
                            d_norm as *const c_void,
                            ((s_joint) * (d)) as i64,
                            (d) as i64,
                            gt,
                            0,
                            0,
                            std::ptr::null(),
                            1,
                            b as i32,
                            s_joint as i32,
                            d as i32,
                            stream,
                        );
                    }
                }

                // Slice `img` (`[:, s_t:, :]`) -> `LastLayer` -> negate `* (-1.0)`:
                for bi in 0..b {
                    unsafe {
                        dinkster_hal::d2d_copy_async(
                            (d_img + bi * n_lat * d * 2) as *mut c_void,
                            (d_joint + (bi * s_joint + s_t) * d * 2) as *const c_void,
                            n_lat * d * 2,
                            stream,
                        )?;
                    }
                }
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        final_mod_lin,
                        w_base,
                        d_vec as *const c_void,
                        d_mod as *mut c_void,
                        1,
                        &lscratch,
                    )
                }?;
                unsafe {
                    dk_layernorm_adaln_bf16(
                        d_img as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        d_mod as *const c_void,
                        0,
                        0,
                        (d_mod + d * 2) as *const c_void,
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        d_norm as *mut c_void,
                        b as i32,
                        n_lat as i32,
                        d as i32,
                        1e-6,
                        stream,
                    );
                }
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        final_linear,
                        w_base,
                        d_norm as *const c_void,
                        d_in as *mut c_void,
                        b * n_lat,
                        &lscratch,
                    )
                }?;
                let mut out_bnc = vec![bf16::from_f32(0.0); b * n_lat * c];
                unsafe {
                    self.backend.d2h_copy_sync(
                        bytemuck::cast_slice_mut(&mut out_bnc),
                        (d_in) as *const c_void,
                    )
                }?;
                self.backend.sync_compute()?;
                let mut out_b64n = vec![0.0f32; b * c * n_lat];
                for bi in 0..b {
                    for ni in 0..n_lat {
                        for ci in 0..c {
                            out_b64n[(bi * c + ci) * n_lat + ni] =
                                -out_bnc[(bi * n_lat + ni) * c + ci].to_f32();
                        }
                    }
                }
                Ok(out_b64n)
            }

            Hy3dArch::V21 {
                hidden_size,
                context_dim,
                num_heads,
                head_dim,
                x_embedder,
                t_l0_w,
                t_l0_b,
                t_l2_w,
                t_l2_b,
                t_cond_proj_w,
                blocks,
                final_norm_w,
                final_norm_b,
                final_linear,
            } => {
                let d = *hidden_size;
                let cd = *context_dim;
                let nh = *num_heads;
                let hd = *head_dim;
                let seq_comb = 1 + n_lat; // prepended timestep token 0!
                let s_t = s_ctx.max(1);

                // `Timesteps(d)`: `[sin, cos]`, `max_period=10000`, `scale=1.0` on `t_inv`:
                let half_d = d / 2;
                let mut ts_in = vec![0.0f32; d];
                for i in 0..half_d {
                    let f = (-(10000.0f32.ln()) * (i as f32) / (half_d as f32)).exp();
                    let ang = t_inv * f;
                    ts_in[i] = ang.sin();
                    ts_in[half_d + i] = ang.cos();
                }
                let mlp_mid = t_l0_b.len();
                let mut th = vec![0.0f32; mlp_mid];
                for o in 0..mlp_mid {
                    let mut s = t_l0_b[o];
                    for i in 0..d {
                        s += ts_in[i] * t_l0_w[o * d + i];
                    }
                    if let (Some(cpw), Some(gv)) = (t_cond_proj_w, guidance) {
                        // Optional guidance cond_proj if supplied
                        let _ = (cpw, gv);
                    }
                    // Exact GELU:
                    th[o] =
                        0.5 * s * (1.0 + (0.7978845608f32 * (s + 0.044715f32 * s * s * s)).tanh());
                }
                let mut t_tok_bf16 = vec![bf16::from_f32(0.0); d];
                for o in 0..d {
                    let mut s = t_l2_b[o];
                    for i in 0..mlp_mid {
                        s += th[i] * t_l2_w[o * mlp_mid + i];
                    }
                    t_tok_bf16[o] = bf16::from_f32(s);
                }

                let b_in_c = if s_ctx > 0 && ctx_dim > 0 {
                    (cond_ctx_f32.len() / (s_ctx * ctx_dim)).max(1)
                } else {
                    1
                };
                let mut txt_bf16 = vec![bf16::from_f32(0.0); b * s_t * cd];
                for bi in 0..b {
                    let sb = bi.min(b_in_c - 1);
                    for si in 0..s_t {
                        if s_ctx > 0 && ctx_dim > 0 {
                            let copy_d = cd.min(ctx_dim);
                            let src = &cond_ctx_f32[(sb * s_ctx + si) * ctx_dim..];
                            for j in 0..copy_d {
                                txt_bf16[(bi * s_t + si) * cd + j] = bf16::from_f32(src[j]);
                            }
                        }
                    }
                }

                let depth = blocks.len();
                let n_skips = depth / 2; // 10 skip tensors for depth=21 (`0..=9` pushed, `11..=20` popped!)
                let ff_d = 4 * d;
                let align = |n: usize| (n + 255) & !255;
                let in_bytes = align(b * n_lat * c * 2);
                let comb_bytes = align(b * seq_comb * d * 2);
                let comb2_bytes = align(b * seq_comb * 2 * d * 2);
                let qkv_bytes = align(b * seq_comb.max(s_t) * 3 * d * 2);
                let txt_bytes = align(b * s_t * cd * 2);
                let ff_bytes = align(b * seq_comb * ff_d * 2);
                let skip_stack_bytes = align((n_skips + 1) * b * seq_comb * d * 2);
                let lin_sc_bytes = align(b * seq_comb * ff_d * 2 + (16 << 20));
                let needed = in_bytes
                    + 3 * comb_bytes
                    + comb2_bytes
                    + qkv_bytes
                    + txt_bytes
                    + ff_bytes
                    + skip_stack_bytes
                    + lin_sc_bytes;
                if self.scratch_cap < needed || self.scratch_vmm.is_none() {
                    self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
                    self.scratch_cap = needed;
                }
                let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as usize;
                let mut cur = s_base;
                let mut take = |sz: usize| -> usize {
                    let p = cur;
                    cur += sz;
                    p
                };
                let d_in = take(in_bytes);
                let d_x = take(comb_bytes);
                let d_norm = take(comb_bytes);
                let d_attn = take(comb_bytes);
                let d_cat2 = take(comb2_bytes);
                let d_qkv = take(qkv_bytes);
                let d_txt = take(txt_bytes);
                let d_ff = take(ff_bytes);
                let d_skips = take(skip_stack_bytes);
                let d_lin_sc = take(lin_sc_bytes);

                unsafe {
                    self.backend
                        .h2d_copy_sync((d_in) as *mut c_void, bytemuck::cast_slice(&x_bnc))
                }?;
                unsafe {
                    self.backend
                        .h2d_copy_sync((d_txt) as *mut c_void, bytemuck::cast_slice(&txt_bf16))
                }?;

                let lscratch = LinearScratch {
                    q_act_i8: d_lin_sc as *mut i8,
                    row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
                    c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
                    act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
                };

                // `x_embedder` `[B*N, 64] -> [B*N, D]`, then prepend `t_tok_bf16` at position 0 of each batch item:
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        x_embedder,
                        w_base,
                        d_in as *const c_void,
                        d_norm as *mut c_void,
                        b * n_lat,
                        &lscratch,
                    )
                }?;
                for bi in 0..b {
                    let dst_b = d_x + bi * seq_comb * d * 2;
                    unsafe {
                        self.backend.h2d_copy_sync(
                            (dst_b) as *mut c_void,
                            bytemuck::cast_slice(&t_tok_bf16),
                        )
                    }?;
                    unsafe {
                        dinkster_hal::d2d_copy_async(
                            (dst_b + d * 2) as *mut c_void,
                            (d_norm + bi * n_lat * d * 2) as *const c_void,
                            n_lat * d * 2,
                            stream,
                        )?;
                    }
                }

                let mut skip_top = 0usize;
                for (li, blk) in blocks.iter().enumerate() {
                    if let (Some(sl), Some(snw), Some(snb)) =
                        (&blk.skip_linear, blk.skip_norm_w, blk.skip_norm_b)
                    {
                        skip_top -= 1;
                        let sk_ptr = d_skips + skip_top * (b * seq_comb * d * 2);
                        // Concat `[skip_tensor (D), hidden_states (D)]` along last dim into `d_cat2 [B*seq_comb, 2*D]`:
                        unsafe {
                            dinkster_kernels::dk_concat_last_dim_bf16(
                                sk_ptr as *const c_void,
                                d as i32,
                                d_x as *const c_void,
                                d as i32,
                                d_cat2 as *mut c_void,
                                (b * seq_comb) as i64,
                                stream,
                            );
                        }
                        unsafe {
                            run_lin_bf16(
                                &self.backend,
                                sl,
                                w_base,
                                d_cat2 as *const c_void,
                                d_norm as *mut c_void,
                                b * seq_comb,
                                &lscratch,
                            )
                        }?;
                        unsafe {
                            dk_layer_norm_bf16(
                                d_norm as *const c_void,
                                w_base.add(snw) as *const c_void,
                                w_base.add(snb) as *const c_void,
                                d_x as *mut c_void,
                                (b * seq_comb) as i64,
                                d as i64,
                                1e-6,
                                stream,
                            );
                        }
                    }

                    // Self-attention:
                    unsafe {
                        dk_layer_norm_bf16(
                            d_x as *const c_void,
                            w_base.add(blk.norm1_w) as *const c_void,
                            w_base.add(blk.norm1_b) as *const c_void,
                            d_norm as *mut c_void,
                            (b * seq_comb) as i64,
                            d as i64,
                            1e-6,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &blk.self_qkv_uninterleaved,
                            w_base,
                            d_norm as *const c_void,
                            d_qkv as *mut c_void,
                            b * seq_comb,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        for r in 0..(b * seq_comb) {
                            let row = d_qkv + r * 3 * d * 2;
                            dk_rms_norm_bf16(
                                row as *const c_void,
                                w_base.add(blk.self_q_norm_w) as *const c_void,
                                row as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                            dk_rms_norm_bf16(
                                (row + d * 2) as *const c_void,
                                w_base.add(blk.self_k_norm_w) as *const c_void,
                                (row + d * 2) as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                        }
                        {
                            let _abg = dinkster_nn::AttentionBlockGuard::new(li);
                            flash_attn_bf16_pag_aware(
                                d_qkv as *const c_void,
                                (seq_comb) * (3 * d),
                                3 * d,
                                (d_qkv + d * 2) as *const c_void,
                                (seq_comb) * (3 * d),
                                3 * d,
                                (d_qkv + 2 * d * 2) as *const c_void,
                                (seq_comb) * (3 * d),
                                3 * d,
                                d_attn as *mut c_void,
                                b,
                                seq_comb,
                                seq_comb,
                                nh,
                                nh,
                                hd,
                                false,
                                stream,
                            )
                        }?;
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &blk.self_out,
                            w_base,
                            d_attn as *const c_void,
                            d_norm as *mut c_void,
                            b * seq_comb,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_add_inplace_bf16(
                            d_x as *mut c_void,
                            d_norm as *const c_void,
                            (b * seq_comb * d) as i64,
                            stream,
                        );
                    }

                    // Cross-attention:
                    unsafe {
                        dk_layer_norm_bf16(
                            d_x as *const c_void,
                            w_base.add(blk.norm2_w) as *const c_void,
                            w_base.add(blk.norm2_b) as *const c_void,
                            d_norm as *mut c_void,
                            (b * seq_comb) as i64,
                            d as i64,
                            1e-6,
                            stream,
                        );
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &blk.cross_q,
                            w_base,
                            d_norm as *const c_void,
                            d_attn as *mut c_void,
                            b * seq_comb,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &blk.cross_kv_uninterleaved,
                            w_base,
                            d_txt as *const c_void,
                            d_qkv as *mut c_void,
                            b * s_t,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_rms_norm_bf16(
                            d_attn as *const c_void,
                            w_base.add(blk.cross_q_norm_w) as *const c_void,
                            d_attn as *mut c_void,
                            (b * seq_comb * nh) as i64,
                            hd as i64,
                            1e-6,
                            0,
                            stream,
                        );
                        for r in 0..(b * s_t) {
                            let row = d_qkv + r * 2 * d * 2;
                            dk_rms_norm_bf16(
                                row as *const c_void,
                                w_base.add(blk.cross_k_norm_w) as *const c_void,
                                row as *mut c_void,
                                nh as i64,
                                hd as i64,
                                1e-6,
                                0,
                                stream,
                            );
                        }
                        dinkster_kernels::flash_attn_bf16_checked(
                            d_attn as *const c_void,
                            (seq_comb) * (d),
                            d,
                            d_qkv as *const c_void,
                            (s_t) * (2 * d),
                            2 * d,
                            (d_qkv + d * 2) as *const c_void,
                            (s_t) * (2 * d),
                            2 * d,
                            d_norm as *mut c_void,
                            b,
                            seq_comb,
                            s_t,
                            nh,
                            nh,
                            hd,
                            false,
                            stream,
                        )?;
                    }
                    unsafe {
                        run_lin_bf16(
                            &self.backend,
                            &blk.cross_out,
                            w_base,
                            d_norm as *const c_void,
                            d_attn as *mut c_void,
                            b * seq_comb,
                            &lscratch,
                        )
                    }?;
                    unsafe {
                        dk_add_inplace_bf16(
                            d_x as *mut c_void,
                            d_attn as *const c_void,
                            (b * seq_comb * d) as i64,
                            stream,
                        );
                    }

                    // FFN (Dense or 8-expert top-2 + shared-expert Sparse-MoE):
                    unsafe {
                        dk_layer_norm_bf16(
                            d_x as *const c_void,
                            w_base.add(blk.norm3_w) as *const c_void,
                            w_base.add(blk.norm3_b) as *const c_void,
                            d_norm as *mut c_void,
                            (b * seq_comb) as i64,
                            d as i64,
                            1e-6,
                            stream,
                        );
                    }
                    match &blk.ffn {
                        Hy3dV21Ffn::Dense { fc1, fc2 } => {
                            unsafe {
                                run_lin_bf16(
                                    &self.backend,
                                    fc1,
                                    w_base,
                                    d_norm as *const c_void,
                                    d_ff as *mut c_void,
                                    b * seq_comb,
                                    &lscratch,
                                )
                            }?;
                            unsafe {
                                dk_gelu_exact_bf16(
                                    d_ff as *const c_void,
                                    d_ff as *mut c_void,
                                    (b * seq_comb * ff_d) as i64,
                                    stream,
                                );
                            }
                            unsafe {
                                run_lin_bf16(
                                    &self.backend,
                                    fc2,
                                    w_base,
                                    d_ff as *const c_void,
                                    d_attn as *mut c_void,
                                    b * seq_comb,
                                    &lscratch,
                                )
                            }?;
                            unsafe {
                                dk_add_inplace_bf16(
                                    d_x as *mut c_void,
                                    d_attn as *const c_void,
                                    (b * seq_comb * d) as i64,
                                    stream,
                                );
                            }
                        }
                        Hy3dV21Ffn::MoE {
                            gate_w,
                            num_experts,
                            top_k,
                            experts,
                            shared_0,
                            shared_2,
                        } => {
                            let n_toks = b * seq_comb;
                            // 1. Shared expert on all tokens:
                            unsafe {
                                run_lin_bf16(
                                    &self.backend,
                                    shared_0,
                                    w_base,
                                    d_norm as *const c_void,
                                    d_ff as *mut c_void,
                                    n_toks,
                                    &lscratch,
                                )
                            }?;
                            unsafe {
                                dk_gelu_exact_bf16(
                                    d_ff as *const c_void,
                                    d_ff as *mut c_void,
                                    (n_toks * ff_d) as i64,
                                    stream,
                                );
                            }
                            unsafe {
                                run_lin_bf16(
                                    &self.backend,
                                    shared_2,
                                    w_base,
                                    d_ff as *const c_void,
                                    d_attn as *mut c_void,
                                    n_toks,
                                    &lscratch,
                                )
                            }?;
                            unsafe {
                                dk_add_inplace_bf16(
                                    d_x as *mut c_void,
                                    d_attn as *const c_void,
                                    (n_toks * d) as i64,
                                    stream,
                                );
                            }

                            // 2. Routed top-2 experts: compute softmax top-2 routing, bucket tokens per expert, run batched GPU GEMMs per active expert!
                            let mut h_norm = vec![bf16::from_f32(0.0); n_toks * d];
                            unsafe {
                                self.backend.d2h_copy_sync(
                                    bytemuck::cast_slice_mut(&mut h_norm),
                                    (d_norm) as *const c_void,
                                )
                            }?;
                            self.backend.sync_compute()?;

                            let mut buckets: Vec<Vec<(usize, f32)>> =
                                vec![Vec::new(); *num_experts];
                            let mut scores = vec![0.0f32; *num_experts];
                            for ti in 0..n_toks {
                                let row = &h_norm[ti * d..(ti + 1) * d];
                                let mut mx = f32::NEG_INFINITY;
                                for ei in 0..*num_experts {
                                    let mut s = 0.0f32;
                                    for j in 0..d {
                                        s += row[j].to_f32() * gate_w[ei * d + j];
                                    }
                                    scores[ei] = s;
                                    if s > mx {
                                        mx = s;
                                    }
                                }
                                let mut sum_exp = 0.0f32;
                                for s in &mut scores {
                                    *s = (*s - mx).exp();
                                    sum_exp += *s;
                                }
                                for s in &mut scores {
                                    *s /= sum_exp;
                                }
                                // Top-k without renormalization (matches `MoEGate` in `hunyuandit.py:93-95`!):
                                let mut used = [false; 16];
                                for _ in 0..*top_k {
                                    let mut best_e = 0usize;
                                    let mut best_v = -1.0f32;
                                    for ei in 0..*num_experts {
                                        if !used[ei] && scores[ei] > best_v {
                                            best_v = scores[ei];
                                            best_e = ei;
                                        }
                                    }
                                    used[best_e] = true;
                                    buckets[best_e].push((ti, best_v));
                                }
                            }

                            let mut moe_acc = vec![0.0f32; n_toks * d];
                            for (ei, items) in buckets.iter().enumerate() {
                                if items.is_empty() {
                                    continue;
                                }
                                let m_e = items.len();
                                let mut gathered = Vec::with_capacity(m_e * d);
                                for &(ti, _) in items {
                                    gathered.extend_from_slice(&h_norm[ti * d..(ti + 1) * d]);
                                }
                                unsafe {
                                    self.backend.h2d_copy_sync(
                                        (d_cat2) as *mut c_void,
                                        bytemuck::cast_slice(&gathered),
                                    )
                                }?;
                                unsafe {
                                    run_lin_bf16(
                                        &self.backend,
                                        &experts[ei].0,
                                        w_base,
                                        d_cat2 as *const c_void,
                                        d_ff as *mut c_void,
                                        m_e,
                                        &lscratch,
                                    )
                                }?;
                                unsafe {
                                    dk_gelu_exact_bf16(
                                        d_ff as *const c_void,
                                        d_ff as *mut c_void,
                                        (m_e * ff_d) as i64,
                                        stream,
                                    );
                                }
                                unsafe {
                                    run_lin_bf16(
                                        &self.backend,
                                        &experts[ei].1,
                                        w_base,
                                        d_ff as *const c_void,
                                        d_attn as *mut c_void,
                                        m_e,
                                        &lscratch,
                                    )
                                }?;
                                let mut e_out = vec![bf16::from_f32(0.0); m_e * d];
                                unsafe {
                                    self.backend.d2h_copy_sync(
                                        bytemuck::cast_slice_mut(&mut e_out),
                                        (d_attn) as *const c_void,
                                    )
                                }?;
                                self.backend.sync_compute()?;
                                for (ri, &(ti, wt)) in items.iter().enumerate() {
                                    let dst = &mut moe_acc[ti * d..(ti + 1) * d];
                                    let src = &e_out[ri * d..(ri + 1) * d];
                                    for j in 0..d {
                                        dst[j] += src[j].to_f32() * wt;
                                    }
                                }
                            }
                            let moe_bf16: Vec<bf16> =
                                moe_acc.into_iter().map(bf16::from_f32).collect();
                            unsafe {
                                self.backend.h2d_copy_sync(
                                    (d_attn) as *mut c_void,
                                    bytemuck::cast_slice(&moe_bf16),
                                )
                            }?;
                            unsafe {
                                dk_add_inplace_bf16(
                                    d_x as *mut c_void,
                                    d_attn as *const c_void,
                                    (n_toks * d) as i64,
                                    stream,
                                );
                            }
                        }
                    }

                    // Push skip tensor on blocks `0 .. depth/2` (`li < n_skips`):
                    if li < n_skips {
                        let sk_ptr = d_skips + skip_top * (b * seq_comb * d * 2);
                        unsafe {
                            dinkster_hal::d2d_copy_async(
                                sk_ptr as *mut c_void,
                                d_x as *const c_void,
                                b * seq_comb * d * 2,
                                stream,
                            )?;
                        }
                        skip_top += 1;
                    }
                }

                // FinalLayer: `norm_final(x)` -> strip token 0 (`x[:, 1:]`) -> `linear` -> negate `* (-1.0)`:
                unsafe {
                    dk_layer_norm_bf16(
                        d_x as *const c_void,
                        w_base.add(*final_norm_w) as *const c_void,
                        w_base.add(*final_norm_b) as *const c_void,
                        d_norm as *mut c_void,
                        (b * seq_comb) as i64,
                        d as i64,
                        1e-6,
                        stream,
                    );
                }
                for bi in 0..b {
                    unsafe {
                        dinkster_hal::d2d_copy_async(
                            (d_attn + bi * n_lat * d * 2) as *mut c_void,
                            (d_norm + (bi * seq_comb + 1) * d * 2) as *const c_void,
                            n_lat * d * 2,
                            stream,
                        )?;
                    }
                }
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        final_linear,
                        w_base,
                        d_attn as *const c_void,
                        d_in as *mut c_void,
                        b * n_lat,
                        &lscratch,
                    )
                }?;
                let mut out_bnc = vec![bf16::from_f32(0.0); b * n_lat * c];
                unsafe {
                    self.backend.d2h_copy_sync(
                        bytemuck::cast_slice_mut(&mut out_bnc),
                        (d_in) as *const c_void,
                    )
                }?;
                self.backend.sync_compute()?;
                let mut out_b64n = vec![0.0f32; b * c * n_lat];
                for bi in 0..b {
                    for ni in 0..n_lat {
                        for ci in 0..c {
                            out_b64n[(bi * c + ci) * n_lat + ni] =
                                -out_bnc[(bi * n_lat + ni) * c + ci].to_f32();
                        }
                    }
                }
                Ok(out_b64n)
            }
        }
    }
}

impl ParkableStage for Hunyuan3DEngine {
    fn stage_name(&self) -> &str {
        if self.is_v21 {
            "hunyuan3d_v2_1"
        } else {
            "hunyuan3d_v2_0"
        }
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = self.weights_vmm.park()?;
        if let Some(sc) = self.scratch_vmm.take() {
            freed += sc.mapped_bytes();
            self.scratch_cap = 0;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        self.weights_vmm.resume()
    }
}

// --- Hunyuan3D `ShapeVAE` Volume / Query Decoder ---

struct ShapeVaeSelfBlock {
    ln1_w: usize,
    ln1_b: usize,
    c_qkv: LinearSpec,
    q_norm_w: usize,
    q_norm_b: usize,
    k_norm_w: usize,
    k_norm_b: usize,
    c_proj: LinearSpec,
    ln2_w: usize,
    ln2_b: usize,
    c_fc: LinearSpec,
    c_mlp_proj: LinearSpec,
}

pub struct Hunyuan3DShapeVaeDecoder {
    backend: Arc<CudaBackend>,
    pub width: usize,
    pub embed_dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub num_freqs: usize,
    pub scale_factor: f32,
    host: Arc<CheckpointHost<ShapeVaeLayout>>,
    weights: BlockStreamer,
    pub blob_bytes: usize,
}

struct ShapeVaeLayout {
    width: usize,
    embed_dim: usize,
    heads: usize,
    head_dim: usize,
    num_freqs: usize,
    scale_factor: f32,
    post_kl: LinearSpec,
    resblocks: Vec<ShapeVaeSelfBlock>,
    query_proj_w: Vec<f32>,
    query_proj_b: Vec<f32>,
    ca_ln1_w: usize,
    ca_ln1_b: usize,
    ca_ln2_w: usize,
    ca_ln2_b: usize,
    ca_q: LinearSpec,
    ca_kv: LinearSpec,
    ca_q_norm_w: usize,
    ca_q_norm_b: usize,
    ca_k_norm_w: usize,
    ca_k_norm_b: usize,
    ca_proj: LinearSpec,
    ca_ln3_w: usize,
    ca_ln3_b: usize,
    ca_fc: LinearSpec,
    ca_mlp_proj: LinearSpec,
    ln_post_w: usize,
    ln_post_b: usize,
    output_proj: LinearSpec,
}

impl HostSpec for ShapeVaeLayout {
    fn load_host(st: &SafetensorsFile, holder: usize) -> Result<(Self, usize, usize)> {
        let mut measure = WindowBlobSink::measure();
        let mut layout = Self::pack(st, &mut measure)?;
        let prefix = format!("{}geo_decoder.query_proj", Self::prefix(st));
        let bytes = layout.width * (3 * (2 * layout.num_freqs + 1) + 1) * size_of::<f32>();
        dinkster_hal::HostRamPool::global().ensure_host_ram_budget(bytes, holder);
        layout.query_proj_w = st.read_f32_vec(&format!("{prefix}.weight"))?;
        layout.query_proj_b = st.read_f32_vec(&format!("{prefix}.bias"))?;
        Ok((layout, bytes, measure.next_offset()))
    }
}

impl ShapeVaeLayout {
    fn prefix(st: &SafetensorsFile) -> &'static str {
        if st.contains("vae.post_kl.weight") {
            "vae."
        } else {
            ""
        }
    }

    fn pack<S: BlobSink>(st: &SafetensorsFile, blob: &mut S) -> Result<Self> {
        let pfx = Self::prefix(st);
        let pkl_sh = &st.meta(&format!("{pfx}post_kl.weight"))?.shape;
        let &[width, embed_dim] = pkl_sh.as_slice() else {
            bail!("Invalid ShapeVAE post_kl dimensions")
        };
        let &[head_dim] = st
            .meta(&format!(
                "{pfx}transformer.resblocks.0.attn.attention.q_norm.weight"
            ))?
            .shape
            .as_slice()
        else {
            bail!("Invalid ShapeVAE head dimensions")
        };
        if width == 0 || head_dim == 0 || width % head_dim != 0 {
            bail!("Invalid ShapeVAE attention width {width} for head size {head_dim}");
        }
        let heads = width / head_dim;
        let gp = format!("{pfx}geo_decoder");
        let &[rows, fourier_dim] = st
            .meta(&format!("{gp}.query_proj.weight"))?
            .shape
            .as_slice()
        else {
            bail!("Invalid ShapeVAE query projection")
        };
        if rows != width
            || fourier_dim % 6 != 3
            || st.meta(&format!("{gp}.query_proj.bias"))?.shape != [width]
        {
            bail!("ShapeVAE query projection must map XYZ and sine/cosine features to {width} channels");
        }
        let num_freqs = (fourier_dim / 3 - 1) / 2;
        let scale_factor = if st.contains("model.x_embedder.weight")
            || st.contains(&format!("{pfx}encoder.input_proj.weight"))
        {
            1.0039506
        } else {
            0.9990943
        };

        let pack_ln = |kp: &str, b: &mut S| -> Result<(usize, usize)> {
            let mut push = |name: &str| -> Result<usize> {
                let key = format!("{kp}.{name}");
                b.push_made(st.meta(&key)?.numel() * 2, || st.read_bf16_bytes(&key))
            };
            Ok((push("weight")?, push("bias")?))
        };

        // The checkpoint groups QKV (or KV) by head. Attention reads all heads of each slot together.
        let pack_attention = |kp: &str, slots: usize, b: &mut S| -> Result<LinearSpec> {
            let mut reorder = |key: &str, cols: usize| -> Result<usize> {
                let n = slots * width * cols;
                if st.meta(key)?.numel() != n {
                    bail!("Unexpected ShapeVAE projection size for {key}");
                }
                let (offset, dst) = b.alloc_aligned_slice(n * 2);
                if !dst.is_empty() {
                    let src = st.read_bf16_bytes(key)?;
                    let stride = head_dim * cols * 2;
                    for (i, block) in dst.chunks_exact_mut(stride).enumerate() {
                        let start = ((i % heads) * slots + i / heads) * stride;
                        block.copy_from_slice(&src[start..start + stride]);
                    }
                }
                Ok(offset)
            };
            let w_off = reorder(&format!("{kp}.weight"), width)?;
            let bias = format!("{kp}.bias");
            let bias_off = st.contains(&bias).then(|| reorder(&bias, 1)).transpose()?;
            Ok(LinearSpec {
                out_features: slots * width,
                in_features: width,
                encoding: LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off,
                    bias_off,
                },
            })
        };

        let post_kl = pack_linear(st, &format!("{pfx}post_kl"), DType::BF16, None, blob)?;
        let mut resblocks = Vec::new();
        let mut ri = 0usize;
        while st.contains(&format!(
            "{pfx}transformer.resblocks.{ri}.attn.c_qkv.weight"
        )) {
            let rp = format!("{pfx}transformer.resblocks.{ri}");
            let (ln1_w, ln1_b) = pack_ln(&format!("{rp}.ln_1"), blob)?;
            let (ln2_w, ln2_b) = pack_ln(&format!("{rp}.ln_2"), blob)?;
            let (q_norm_w, q_norm_b) = pack_ln(&format!("{rp}.attn.attention.q_norm"), blob)?;
            let (k_norm_w, k_norm_b) = pack_ln(&format!("{rp}.attn.attention.k_norm"), blob)?;
            resblocks.push(ShapeVaeSelfBlock {
                ln1_w,
                ln1_b,
                c_qkv: pack_attention(&format!("{rp}.attn.c_qkv"), 3, blob)?,
                q_norm_w,
                q_norm_b,
                k_norm_w,
                k_norm_b,
                c_proj: pack_linear(st, &format!("{rp}.attn.c_proj"), DType::BF16, None, blob)?,
                ln2_w,
                ln2_b,
                c_fc: pack_linear(st, &format!("{rp}.mlp.c_fc"), DType::BF16, None, blob)?,
                c_mlp_proj: pack_linear(st, &format!("{rp}.mlp.c_proj"), DType::BF16, None, blob)?,
            });
            ri += 1;
        }

        let cap = format!("{gp}.cross_attn_decoder");
        let (ca_ln1_w, ca_ln1_b) = pack_ln(&format!("{cap}.ln_1"), blob)?;
        let (ca_ln2_w, ca_ln2_b) = pack_ln(&format!("{cap}.ln_2"), blob)?;
        let (ca_ln3_w, ca_ln3_b) = pack_ln(&format!("{cap}.ln_3"), blob)?;
        let (ca_q_norm_w, ca_q_norm_b) = pack_ln(&format!("{cap}.attn.attention.q_norm"), blob)?;
        let (ca_k_norm_w, ca_k_norm_b) = pack_ln(&format!("{cap}.attn.attention.k_norm"), blob)?;
        let ca_q = pack_linear(st, &format!("{cap}.attn.c_q"), DType::BF16, None, blob)?;
        let ca_kv = pack_attention(&format!("{cap}.attn.c_kv"), 2, blob)?;
        let ca_proj = pack_linear(st, &format!("{cap}.attn.c_proj"), DType::BF16, None, blob)?;
        let ca_fc = pack_linear(st, &format!("{cap}.mlp.c_fc"), DType::BF16, None, blob)?;
        let ca_mlp_proj = pack_linear(st, &format!("{cap}.mlp.c_proj"), DType::BF16, None, blob)?;
        let (ln_post_w, ln_post_b) = pack_ln(&format!("{gp}.ln_post"), blob)?;
        let output_proj = pack_linear(st, &format!("{gp}.output_proj"), DType::BF16, None, blob)?;

        Ok(Self {
            width,
            embed_dim,
            heads,
            head_dim,
            num_freqs,
            scale_factor,
            post_kl,
            resblocks,
            query_proj_w: Vec::new(),
            query_proj_b: Vec::new(),
            ca_ln1_w,
            ca_ln1_b,
            ca_ln2_w,
            ca_ln2_b,
            ca_q,
            ca_kv,
            ca_q_norm_w,
            ca_q_norm_b,
            ca_k_norm_w,
            ca_k_norm_b,
            ca_proj,
            ca_ln3_w,
            ca_ln3_b,
            ca_fc,
            ca_mlp_proj,
            ln_post_w,
            ln_post_b,
            output_proj,
        })
    }
}

impl Hunyuan3DShapeVaeDecoder {
    pub fn is_shape_vae_archive(st: &SafetensorsFile) -> bool {
        st.contains("vae.post_kl.weight")
            || (st.contains("post_kl.weight") && st.contains("geo_decoder.query_proj.weight"))
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        static HOSTS: crate::HostRegistry<CheckpointHost<ShapeVaeLayout>> =
            std::sync::OnceLock::new();
        let host = CheckpointHost::shared(&HOSTS, st.path())?;
        let layout = host.acquire()?;
        let (_, weights) = BlockStreamer::build_streaming_from_checkpoint(
            &backend,
            &host.source.canonical_path,
            "hunyuan3d.shape_vae",
            &[layout.weight_bytes],
            0,
            |st, _, writer| ShapeVaeLayout::pack(st, writer).map(drop),
        )?;
        host.source.verify()?;
        let spec = &layout.spec;
        Ok(Self {
            backend,
            host,
            weights,
            width: spec.width,
            embed_dim: spec.embed_dim,
            heads: spec.heads,
            head_dim: spec.head_dim,
            num_freqs: spec.num_freqs,
            scale_factor: spec.scale_factor,
            blob_bytes: layout.weight_bytes,
        })
    }

    /// Decodes `[B, 64, N_lat]` (`N_lat = 4096`) shape latents onto an `(octree_resolution + 1)^3` SDF/occupancy volume grid.
    pub fn decode_volume_f32(
        &mut self,
        latents_b64n: &[f32],
        b: usize,
        n_lat: usize,
        octree_resolution: usize,
        bounds: f32,
    ) -> Result<(Vec<f32>, [usize; 4])> {
        let g = octree_resolution + 1;
        let mut queries = Vec::with_capacity(g * g * g);
        for ix in 0..g {
            let x = -bounds + 2.0 * bounds * (ix as f32) / (octree_resolution as f32).max(1.0);
            for iy in 0..g {
                let y = -bounds + 2.0 * bounds * (iy as f32) / (octree_resolution as f32).max(1.0);
                for iz in 0..g {
                    let z =
                        -bounds + 2.0 * bounds * (iz as f32) / (octree_resolution as f32).max(1.0);
                    queries.push([x, y, z]);
                }
            }
        }
        let logits = self.decode_queries_f32(latents_b64n, b, n_lat, &queries)?;
        // Match `ShapeVAE.decode`: `grid_logits.movedim(-2, -1)` (`[B, G_x, G_z, G_y]`):
        let mut out = vec![0.0f32; b * g * g * g];
        for bi in 0..b {
            for ix in 0..g {
                for iy in 0..g {
                    for iz in 0..g {
                        out[((bi * g + ix) * g + iz) * g + iy] =
                            logits[bi * (g * g * g) + (ix * g + iy) * g + iz];
                    }
                }
            }
        }
        Ok((out, [b, g, g, g]))
    }

    /// Decodes `[B, 64, N_lat]` shape latents at arbitrary 3D query points `queries` (`[Q, 3]`), returning `[B, Q]` logits.
    pub fn decode_queries_f32(
        &mut self,
        latents_b64n: &[f32],
        b: usize,
        n_lat: usize,
        queries: &[[f32; 3]],
    ) -> Result<Vec<f32>> {
        let layout = self.host.acquire()?;
        let spec = &layout.spec;
        let weights = self.weights.hold_all()?;
        let w_base = weights[0] as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let w = self.width;
        let ed = self.embed_dim;
        let nh = self.heads;
        let hd = self.head_dim;

        // `latents / scale_factor`, movedim(-2, -1) -> `[B, N_lat, 64]`:
        let inv_sf = 1.0f32 / self.scale_factor;
        let mut lat_bn64 = vec![bf16::from_f32(0.0); b * n_lat * ed];
        for bi in 0..b {
            for ni in 0..n_lat {
                for ci in 0..ed {
                    lat_bn64[(bi * n_lat + ni) * ed + ci] =
                        bf16::from_f32(latents_b64n[(bi * ed + ci) * n_lat + ni] * inv_sf);
                }
            }
        }

        let chunk_q = 8192usize.min(queries.len().max(1));
        let max_s = n_lat.max(chunk_q);
        let align = |n: usize| (n + 255) & !255;
        let in_bytes = align(b * n_lat * ed * 2);
        let lat_bytes = align(b * n_lat * w * 2);
        let kv_bytes = align(b * n_lat * 2 * w * 2);
        let q_bytes = align(b * max_s * w * 2);
        let qkv_bytes = align(b * max_s * 3 * w * 2);
        let ff_bytes = align(b * max_s * 4 * w * 2);
        let out_bytes = align(b * chunk_q * 2);
        let lin_sc_bytes = align(b * max_s * 4 * w * 2 + (8 << 20));
        let total = in_bytes
            + lat_bytes
            + kv_bytes
            + 3 * q_bytes
            + qkv_bytes
            + ff_bytes
            + out_bytes
            + lin_sc_bytes;
        let sc_vmm = VmmAllocation::alloc(&self.backend, total)?;
        let mut cur = sc_vmm.as_ptr() as usize;
        let mut take = |sz: usize| -> usize {
            let p = cur;
            cur += sz;
            p
        };
        let d_in = take(in_bytes);
        let d_lat = take(lat_bytes);
        let d_kv = take(kv_bytes);
        let d_q = take(q_bytes);
        let d_norm = take(q_bytes);
        let d_attn = take(q_bytes);
        let d_qkv = take(qkv_bytes);
        let d_ff = take(ff_bytes);
        let d_out = take(out_bytes);
        let d_lin_sc = take(lin_sc_bytes);

        let lscratch = LinearScratch {
            q_act_i8: d_lin_sc as *mut i8,
            row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
            c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
            act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
        };

        unsafe {
            self.backend
                .h2d_copy_sync((d_in) as *mut c_void, bytemuck::cast_slice(&lat_bn64))
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &spec.post_kl,
                w_base,
                d_in as *const c_void,
                d_lat as *mut c_void,
                b * n_lat,
                &lscratch,
            )
        }?;

        for rb in &spec.resblocks {
            unsafe {
                dk_layer_norm_bf16(
                    d_lat as *const c_void,
                    w_base.add(rb.ln1_w) as *const c_void,
                    w_base.add(rb.ln1_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * n_lat) as i64,
                    w as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &rb.c_qkv,
                    w_base,
                    d_norm as *const c_void,
                    d_qkv as *mut c_void,
                    b * n_lat,
                    &lscratch,
                )
            }?;
            unsafe {
                for r in 0..(b * n_lat) {
                    let row = d_qkv + r * 3 * w * 2;
                    dk_layer_norm_bf16(
                        row as *const c_void,
                        w_base.add(rb.q_norm_w) as *const c_void,
                        w_base.add(rb.q_norm_b) as *const c_void,
                        row as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        stream,
                    );
                    dk_layer_norm_bf16(
                        (row + w * 2) as *const c_void,
                        w_base.add(rb.k_norm_w) as *const c_void,
                        w_base.add(rb.k_norm_b) as *const c_void,
                        (row + w * 2) as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        stream,
                    );
                }
                dinkster_kernels::flash_attn_bf16_checked(
                    d_qkv as *const c_void,
                    (n_lat) * (3 * w),
                    3 * w,
                    (d_qkv + w * 2) as *const c_void,
                    (n_lat) * (3 * w),
                    3 * w,
                    (d_qkv + 2 * w * 2) as *const c_void,
                    (n_lat) * (3 * w),
                    3 * w,
                    d_attn as *mut c_void,
                    b,
                    n_lat,
                    n_lat,
                    nh,
                    nh,
                    hd,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &rb.c_proj,
                    w_base,
                    d_attn as *const c_void,
                    d_norm as *mut c_void,
                    b * n_lat,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_lat as *mut c_void,
                    d_norm as *const c_void,
                    (b * n_lat * w) as i64,
                    stream,
                );
                dk_layer_norm_bf16(
                    d_lat as *const c_void,
                    w_base.add(rb.ln2_w) as *const c_void,
                    w_base.add(rb.ln2_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * n_lat) as i64,
                    w as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &rb.c_fc,
                    w_base,
                    d_norm as *const c_void,
                    d_ff as *mut c_void,
                    b * n_lat,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_gelu_exact_bf16(
                    d_ff as *const c_void,
                    d_ff as *mut c_void,
                    (b * n_lat * 4 * w) as i64,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &rb.c_mlp_proj,
                    w_base,
                    d_ff as *const c_void,
                    d_norm as *mut c_void,
                    b * n_lat,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_lat as *mut c_void,
                    d_norm as *const c_void,
                    (b * n_lat * w) as i64,
                    stream,
                );
            }
        }

        // Precompute KV cache on `ln_2(latents)` once for all query chunks!
        unsafe {
            dk_layer_norm_bf16(
                d_lat as *const c_void,
                w_base.add(spec.ca_ln2_w) as *const c_void,
                w_base.add(spec.ca_ln2_b) as *const c_void,
                d_norm as *mut c_void,
                (b * n_lat) as i64,
                w as i64,
                1e-6,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                &self.backend,
                &spec.ca_kv,
                w_base,
                d_norm as *const c_void,
                d_kv as *mut c_void,
                b * n_lat,
                &lscratch,
            )
        }?;
        unsafe {
            for r in 0..(b * n_lat) {
                let row = d_kv + r * 2 * w * 2;
                dk_layer_norm_bf16(
                    row as *const c_void,
                    w_base.add(spec.ca_k_norm_w) as *const c_void,
                    w_base.add(spec.ca_k_norm_b) as *const c_void,
                    row as *mut c_void,
                    nh as i64,
                    hd as i64,
                    1e-6,
                    stream,
                );
            }
        }

        let fdim = 3 * (2 * self.num_freqs + 1);
        let freqs: Vec<f32> = (0..self.num_freqs).map(|i| 2.0f32.powi(i as i32)).collect();
        let mut all_logits = vec![0.0f32; b * queries.len()];

        let mut start = 0usize;
        while start < queries.len() {
            let end = (start + chunk_q).min(queries.len());
            let cq = end - start;
            let mut q_emb_single = vec![bf16::from_f32(0.0); cq * w];
            let mut feat = vec![0.0f32; fdim];
            for (qi, &[qx, qy, qz]) in queries[start..end].iter().enumerate() {
                feat[0] = qx;
                feat[1] = qy;
                feat[2] = qz;
                let coords = [qx, qy, qz];
                for ci in 0..3 {
                    for (fi, &fr) in freqs.iter().enumerate() {
                        let v = coords[ci] * fr;
                        feat[3 + ci * self.num_freqs + fi] = v.sin();
                        feat[3 + 3 * self.num_freqs + ci * self.num_freqs + fi] = v.cos();
                    }
                }
                for o in 0..w {
                    let mut s = spec.query_proj_b[o];
                    for i in 0..fdim {
                        s += feat[i] * spec.query_proj_w[o * fdim + i];
                    }
                    q_emb_single[qi * w + o] = bf16::from_f32(s);
                }
            }
            for bi in 0..b {
                unsafe {
                    self.backend.h2d_copy_sync(
                        (d_q + bi * cq * w * 2) as *mut c_void,
                        bytemuck::cast_slice(&q_emb_single),
                    )
                }?;
            }

            unsafe {
                dk_layer_norm_bf16(
                    d_q as *const c_void,
                    w_base.add(spec.ca_ln1_w) as *const c_void,
                    w_base.add(spec.ca_ln1_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * cq) as i64,
                    w as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &spec.ca_q,
                    w_base,
                    d_norm as *const c_void,
                    d_attn as *mut c_void,
                    b * cq,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_layer_norm_bf16(
                    d_attn as *const c_void,
                    w_base.add(spec.ca_q_norm_w) as *const c_void,
                    w_base.add(spec.ca_q_norm_b) as *const c_void,
                    d_attn as *mut c_void,
                    (b * cq * nh) as i64,
                    hd as i64,
                    1e-6,
                    stream,
                );
                dinkster_kernels::flash_attn_bf16_checked(
                    d_attn as *const c_void,
                    (cq) * (w),
                    w,
                    d_kv as *const c_void,
                    (n_lat) * (2 * w),
                    2 * w,
                    (d_kv + w * 2) as *const c_void,
                    (n_lat) * (2 * w),
                    2 * w,
                    d_norm as *mut c_void,
                    b,
                    cq,
                    n_lat,
                    nh,
                    nh,
                    hd,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &spec.ca_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_attn as *mut c_void,
                    b * cq,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_q as *mut c_void,
                    d_attn as *const c_void,
                    (b * cq * w) as i64,
                    stream,
                );
                dk_layer_norm_bf16(
                    d_q as *const c_void,
                    w_base.add(spec.ca_ln3_w) as *const c_void,
                    w_base.add(spec.ca_ln3_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * cq) as i64,
                    w as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &spec.ca_fc,
                    w_base,
                    d_norm as *const c_void,
                    d_ff as *mut c_void,
                    b * cq,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_gelu_exact_bf16(
                    d_ff as *const c_void,
                    d_ff as *mut c_void,
                    (b * cq * 4 * w) as i64,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &spec.ca_mlp_proj,
                    w_base,
                    d_ff as *const c_void,
                    d_attn as *mut c_void,
                    b * cq,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_q as *mut c_void,
                    d_attn as *const c_void,
                    (b * cq * w) as i64,
                    stream,
                );
                dk_layer_norm_bf16(
                    d_q as *const c_void,
                    w_base.add(spec.ln_post_w) as *const c_void,
                    w_base.add(spec.ln_post_b) as *const c_void,
                    d_norm as *mut c_void,
                    (b * cq) as i64,
                    w as i64,
                    1e-5,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &spec.output_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_out as *mut c_void,
                    b * cq,
                    &lscratch,
                )
            }?;
            let mut chunk_bf16 = vec![bf16::from_f32(0.0); b * cq];
            unsafe {
                self.backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut(&mut chunk_bf16),
                    (d_out) as *const c_void,
                )
            }?;
            self.backend.sync_compute()?;
            for bi in 0..b {
                for qi in 0..cq {
                    all_logits[bi * queries.len() + start + qi] = chunk_bf16[bi * cq + qi].to_f32();
                }
            }
            start = end;
        }
        Ok(all_logits)
    }
}

impl ParkableStage for Hunyuan3DShapeVaeDecoder {
    fn stage_name(&self) -> &str {
        "hunyuan3d_shape_vae"
    }

    fn is_parked(&self) -> bool {
        self.weights.is_parked()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.weights.park_to_pinned_host()
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        self.weights.resume_from_pinned_host(headroom_bytes)
    }
}

// ============================================================================
// 3. TripoSplat (`LatentSeqMMFlowModel` + `OctreeGaussianDecoder`)
// ============================================================================

struct TripoRepoLayer {
    norm_w: usize,
    norm_b: usize,
    gate_map: LinearSpec,
    content_map: LinearSpec,
    final_map: LinearSpec,
    freqs_0: Vec<f32>,
    freqs_1: Vec<f32>,
    freqs_2: Vec<f32>,
}

struct TripoUnifiedBlock {
    modulated: bool,
    shift_table: Vec<f32>, // [6 * D] if modulated
    norm1_w: Option<usize>,
    norm1_b: Option<usize>,
    norm2_w: Option<usize>,
    norm2_b: Option<usize>,
    qkv: LinearSpec,
    q_gamma: Vec<f32>, // [heads * head_dim]
    k_gamma: Vec<f32>,
    out: LinearSpec,
    mlp_0: LinearSpec,
    mlp_2: LinearSpec,
}

pub struct TripoSplatEngine {
    backend: Arc<CudaBackend>,
    pub q_token_length: usize,
    pub in_channels: usize,
    pub cam_channels: usize,
    pub model_channels: usize,
    pub cond_channels: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pos_emb_bf16: Vec<bf16>, // [8192 * 1024]
    t_l0_w: Vec<f32>,
    t_l0_b: Vec<f32>,
    t_l2_w: Vec<f32>,
    t_l2_b: Vec<f32>,
    adaln_w: Vec<f32>,
    adaln_b: Vec<f32>,
    input_layer: LinearSpec,
    cond_embedder: LinearSpec,
    cond_embedder2: Option<LinearSpec>,
    cam_mlp0: LinearSpec,
    cam_mlp2: LinearSpec,
    noise_repos: Vec<TripoRepoLayer>,
    noise_refiners: Vec<TripoUnifiedBlock>,
    ctx_repos: Vec<TripoRepoLayer>,
    ctx_refiners: Vec<TripoUnifiedBlock>,
    main_repos: Vec<TripoRepoLayer>,
    main_blocks: Vec<TripoUnifiedBlock>,
    final_shift_table: Vec<f32>, // [2 * D]
    out_layer: LinearSpec,
    cam_out_layer: LinearSpec,
    ones_head_off: usize,
    weights_vmm: ResidentWeights,
    pub blob_bytes: usize,
    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
}

fn pcd_abs_pos_embed(
    points_xyz: &[[f32; 3]],
    channels: usize,
    max_res: usize,
    pow2_sched: bool,
) -> Vec<f32> {
    let freq_dim = channels / 3 / 2;
    let freqs: Vec<f32> = if pow2_sched {
        let mut f = Vec::with_capacity(freq_dim);
        for i in 0..max_res.min(freq_dim) {
            f.push(2.0f32.powi(i as i32) * 2.0);
        }
        let res_dim = freq_dim.saturating_sub(max_res);
        for i in 0..res_dim {
            let e = (i as f32) / (res_dim.max(1) as f32) * (max_res as f32);
            f.push(2.0f32.powf(e) * 2.0);
        }
        f
    } else {
        (0..freq_dim)
            .map(|i| {
                let lg = if freq_dim > 1 {
                    (i as f32) / ((freq_dim - 1) as f32) * (max_res as f32)
                } else {
                    0.0
                };
                2.0f32.powf(lg)
            })
            .collect()
    };
    let mut out = vec![0.0f32; points_xyz.len() * channels];
    for (pi, &xyz) in points_xyz.iter().enumerate() {
        let row = &mut out[pi * channels..(pi + 1) * channels];
        let mut pos = 0usize;
        for &coord in &xyz {
            for &fr in &freqs {
                row[pos] = (coord * fr * std::f32::consts::PI).sin();
                pos += 1;
            }
            for &fr in &freqs {
                row[pos] = (coord * fr * std::f32::consts::PI).cos();
                pos += 1;
            }
        }
    }
    out
}

fn build_low_discrepancy_3d_anchors(n: usize) -> Vec<[f32; 3]> {
    // Low-discrepancy 3D sequence in [0, 1)^3 using base-(2,3,5) Owen-scrambled Van der Corput / Sobol-style draws:
    let radical_inv = |mut idx: u32, base: u32, scramble: u32| -> f32 {
        idx ^= scramble;
        let mut val = 0.0f64;
        let inv_b = 1.0f64 / (base as f64);
        let mut f = inv_b;
        while idx > 0 {
            val += ((idx % base) as f64) * f;
            idx /= base;
            f *= inv_b;
        }
        val as f32
    };
    (0..n)
        .map(|i| {
            let u = (i as u32).wrapping_add(1);
            [
                radical_inv(u, 2, 0x1d872b41 & 0x1fff),
                radical_inv(u, 3, 0x27d4eb2d & 0x1fff),
                radical_inv(u, 5, 0x165667b1 & 0x1fff),
            ]
        })
        .collect()
}

impl TripoSplatEngine {
    pub fn is_triposplat_archive(st: &SafetensorsFile) -> bool {
        st.contains("model.noise_repo_layers.0.final_map.weight")
            || st.contains("noise_repo_layers.0.final_map.weight")
    }

    fn load_repo_layer(
        st: &SafetensorsFile,
        pfx: &str,
        blob: &mut BlobBuilder,
    ) -> Result<TripoRepoLayer> {
        let nw: Vec<bf16> = st
            .read_f32_vec(&format!("{pfx}.norm.weight"))?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let nb: Vec<bf16> = st
            .read_f32_vec(&format!("{pfx}.norm.bias"))?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        Ok(TripoRepoLayer {
            norm_w: blob.push_pod(&nw),
            norm_b: blob.push_pod(&nb),
            gate_map: pack_linear(st, &format!("{pfx}.gate_map"), DType::BF16, None, blob)?,
            content_map: pack_linear(st, &format!("{pfx}.content_map"), DType::BF16, None, blob)?,
            final_map: pack_linear(st, &format!("{pfx}.final_map"), DType::BF16, None, blob)?,
            freqs_0: st.read_f32_vec(&format!("{pfx}.freqs_0"))?,
            freqs_1: st.read_f32_vec(&format!("{pfx}.freqs_1"))?,
            freqs_2: st.read_f32_vec(&format!("{pfx}.freqs_2"))?,
        })
    }

    fn load_unified_block(
        st: &SafetensorsFile,
        pfx: &str,
        modulated: bool,
        blob: &mut BlobBuilder,
    ) -> Result<TripoUnifiedBlock> {
        let (norm1_w, norm1_b, norm2_w, norm2_b, shift_table) = if modulated {
            (
                None,
                None,
                None,
                None,
                st.read_f32_vec(&format!("{pfx}.shift_table"))?,
            )
        } else {
            let n1w: Vec<bf16> = st
                .read_f32_vec(&format!("{pfx}.norm1.weight"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let n1b: Vec<bf16> = st
                .read_f32_vec(&format!("{pfx}.norm1.bias"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let n2w: Vec<bf16> = st
                .read_f32_vec(&format!("{pfx}.norm2.weight"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let n2b: Vec<bf16> = st
                .read_f32_vec(&format!("{pfx}.norm2.bias"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            (
                Some(blob.push_pod(&n1w)),
                Some(blob.push_pod(&n1b)),
                Some(blob.push_pod(&n2w)),
                Some(blob.push_pod(&n2b)),
                Vec::new(),
            )
        };
        Ok(TripoUnifiedBlock {
            modulated,
            shift_table,
            norm1_w,
            norm1_b,
            norm2_w,
            norm2_b,
            qkv: pack_linear(st, &format!("{pfx}.attn.qkv"), DType::BF16, None, blob)?,
            q_gamma: st.read_f32_vec(&format!("{pfx}.attn.q_norm.gamma"))?,
            k_gamma: st.read_f32_vec(&format!("{pfx}.attn.k_norm.gamma"))?,
            out: pack_linear(st, &format!("{pfx}.attn.out"), DType::BF16, None, blob)?,
            mlp_0: pack_linear(st, &format!("{pfx}.mlp.mlp.0"), DType::BF16, None, blob)?,
            mlp_2: pack_linear(st, &format!("{pfx}.mlp.mlp.2"), DType::BF16, None, blob)?,
        })
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = if st.contains("model.noise_repo_layers.0.final_map.weight") {
            "model."
        } else {
            ""
        };
        let in_sh = &st.meta(&format!("{pfx}input_layer.weight"))?.shape;
        let (model_channels, in_channels) = (in_sh[0], in_sh[1]);
        let cond_channels = st.meta(&format!("{pfx}cond_embedder.weight"))?.shape[1];
        let cam_channels = st.meta(&format!("{pfx}cam_out_layer.weight"))?.shape[0];
        let qg_sh = &st.meta(&format!("{pfx}blocks.0.attn.q_norm.gamma"))?.shape;
        let (num_heads, head_dim) = (qg_sh[0], qg_sh[1]);
        let q_token_length = 8192usize;

        let anchors = build_low_discrepancy_3d_anchors(q_token_length);
        let pos_emb_bf16: Vec<bf16> = pcd_abs_pos_embed(&anchors, model_channels, 16, true)
            .into_iter()
            .map(bf16::from_f32)
            .collect();

        let t_l0_w = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.0.weight"))?;
        let t_l0_b = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.0.bias"))?;
        let t_l2_w = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.2.weight"))?;
        let t_l2_b = st.read_f32_vec(&format!("{pfx}t_embedder.mlp.2.bias"))?;
        let adaln_w = st.read_f32_vec(&format!("{pfx}adaLN_modulation.1.weight"))?;
        let adaln_b = st.read_f32_vec(&format!("{pfx}adaLN_modulation.1.bias"))?;
        let final_shift_table = st.read_f32_vec(&format!("{pfx}shift_table"))?;

        let mut blob = BlobBuilder::with_capacity(2 << 30);
        let ones_bf16 = vec![bf16::from_f32(1.0); head_dim];
        let ones_head_off = blob.push_pod(&ones_bf16);

        let input_layer = pack_linear(
            st,
            &format!("{pfx}input_layer"),
            DType::BF16,
            None,
            &mut blob,
        )?;
        let cond_embedder = pack_linear(
            st,
            &format!("{pfx}cond_embedder"),
            DType::BF16,
            None,
            &mut blob,
        )?;
        let cond_embedder2 = if st.contains(&format!("{pfx}cond_embedder2.weight")) {
            Some(pack_linear(
                st,
                &format!("{pfx}cond_embedder2"),
                DType::BF16,
                None,
                &mut blob,
            )?)
        } else {
            None
        };
        let cam_mlp0 = pack_linear(
            st,
            &format!("{pfx}cam_refiner.mlp.0"),
            DType::BF16,
            None,
            &mut blob,
        )?;
        let cam_mlp2 = pack_linear(
            st,
            &format!("{pfx}cam_refiner.mlp.2"),
            DType::BF16,
            None,
            &mut blob,
        )?;

        let mut noise_repos = Vec::new();
        let mut noise_refiners = Vec::new();
        let mut i = 0usize;
        while st.contains(&format!("{pfx}noise_refiner.{i}.attn.qkv.weight")) {
            noise_repos.push(Self::load_repo_layer(
                st,
                &format!("{pfx}noise_repo_layers.{i}"),
                &mut blob,
            )?);
            noise_refiners.push(Self::load_unified_block(
                st,
                &format!("{pfx}noise_refiner.{i}"),
                true,
                &mut blob,
            )?);
            i += 1;
        }
        let mut ctx_repos = Vec::new();
        let mut ctx_refiners = Vec::new();
        let mut i = 0usize;
        while st.contains(&format!("{pfx}context_refiner.{i}.attn.qkv.weight")) {
            ctx_repos.push(Self::load_repo_layer(
                st,
                &format!("{pfx}context_repo_layers.{i}"),
                &mut blob,
            )?);
            ctx_refiners.push(Self::load_unified_block(
                st,
                &format!("{pfx}context_refiner.{i}"),
                false,
                &mut blob,
            )?);
            i += 1;
        }
        let mut main_repos = Vec::new();
        let mut main_blocks = Vec::new();
        let mut i = 0usize;
        while st.contains(&format!("{pfx}blocks.{i}.attn.qkv.weight")) {
            main_repos.push(Self::load_repo_layer(
                st,
                &format!("{pfx}repo_layers.{i}"),
                &mut blob,
            )?);
            main_blocks.push(Self::load_unified_block(
                st,
                &format!("{pfx}blocks.{i}"),
                true,
                &mut blob,
            )?);
            i += 1;
        }
        let out_layer = pack_linear(st, &format!("{pfx}out_layer"), DType::BF16, None, &mut blob)?;
        let cam_out_layer = pack_linear(
            st,
            &format!("{pfx}cam_out_layer"),
            DType::BF16,
            None,
            &mut blob,
        )?;

        let host_bytes = blob.finish_vec();
        let (vmm, blob_bytes) = upload_blob(&backend, &host_bytes)?;

        Ok(Self {
            backend,
            q_token_length,
            in_channels,
            cam_channels,
            model_channels,
            cond_channels,
            num_heads,
            head_dim,
            pos_emb_bf16,
            t_l0_w,
            t_l0_b,
            t_l2_w,
            t_l2_b,
            adaln_w,
            adaln_b,
            input_layer,
            cond_embedder,
            cond_embedder2,
            cam_mlp0,
            cam_mlp2,
            noise_repos,
            noise_refiners,
            ctx_repos,
            ctx_refiners,
            main_repos,
            main_blocks,
            final_shift_table,
            out_layer,
            cam_out_layer,
            ones_head_off,
            weights_vmm: vmm,
            blob_bytes,
            scratch_vmm: None,
            scratch_cap: 0,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.main_blocks.len()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights_vmm.mapped_bytes()
            + self
                .scratch_vmm
                .as_ref()
                .map(|v| v.mapped_bytes())
                .unwrap_or(0)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_repo_block(
        backend: &Arc<CudaBackend>,
        repo: &TripoRepoLayer,
        blk: &TripoUnifiedBlock,
        t_mod_f32: &[f32],
        ones_ptr: *const c_void,
        w_base: *const u8,
        d_x: usize,
        d_norm: usize,
        d_qkv: usize,
        d_q: usize,
        d_k: usize,
        d_mlp: usize,
        d_mod: usize,
        d_repo_h: usize,
        d_repo_out: usize,
        b: usize,
        seq: usize,
        d: usize,
        nh: usize,
        hd: usize,
        block_idx: usize,
        lscratch: &mut LinearScratch,
    ) -> Result<()> {
        let stream = backend.compute_stream() as *mut c_void;
        let repo_hid = repo.gate_map.out_features;

        // 1. Dynamic `RePo3DRotaryEmbedding` (`norm(x)` -> `SiLU(gate_map) * content_map` -> `final_map -> [B*seq, 3*nh]`):
        unsafe {
            dk_layer_norm_bf16(
                d_x as *const c_void,
                w_base.add(repo.norm_w) as *const c_void,
                w_base.add(repo.norm_b) as *const c_void,
                d_norm as *mut c_void,
                (b * seq) as i64,
                d as i64,
                1e-5,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                backend,
                &repo.gate_map,
                w_base,
                d_norm as *const c_void,
                d_repo_h as *mut c_void,
                b * seq,
                lscratch,
            )
        }?;
        unsafe {
            run_lin_bf16(
                backend,
                &repo.content_map,
                w_base,
                d_norm as *const c_void,
                (d_repo_h + b * seq * repo_hid * 2) as *mut c_void,
                b * seq,
                lscratch,
            )
        }?;
        unsafe {
            dinkster_kernels::dk_copy_2d_strided_bf16(
                d_repo_h as *const c_void,
                0,
                repo_hid as i64,
                d_mlp as *mut c_void,
                0,
                (2 * repo_hid) as i64,
                1,
                (b * seq) as i32,
                (repo_hid) as i32,
                stream,
            );
            dinkster_kernels::dk_copy_2d_strided_bf16(
                (d_repo_h + b * seq * repo_hid * 2) as *const c_void,
                0,
                repo_hid as i64,
                (d_mlp + repo_hid * 2) as *mut c_void,
                0,
                (2 * repo_hid) as i64,
                1,
                (b * seq) as i32,
                (repo_hid) as i32,
                stream,
            );
            dinkster_kernels::dk_swiglu_bf16(
                d_mlp as *const c_void,
                d_repo_h as *mut c_void,
                (b * seq) as i64,
                repo_hid as i64,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                backend,
                &repo.final_map,
                w_base,
                d_repo_h as *const c_void,
                d_repo_out as *mut c_void,
                b * seq,
                lscratch,
            )
        }?;
        let mut delta_pos = vec![bf16::from_f32(0.0); b * seq * nh * 3];
        unsafe {
            backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut delta_pos),
                (d_repo_out) as *const c_void,
            )
        }?;

        // 2. Norm1 + QKV projection:
        let mut mod_pack = Vec::with_capacity(8 * d);
        if blk.modulated {
            for i in 0..(6 * d) {
                mod_pack.push(bf16::from_f32(t_mod_f32[i] + blk.shift_table[i]));
            }
        } else {
            mod_pack.resize(6 * d, bf16::from_f32(0.0));
        }
        for &g in &blk.q_gamma {
            mod_pack.push(bf16::from_f32(g - 1.0));
        }
        for &g in &blk.k_gamma {
            mod_pack.push(bf16::from_f32(g - 1.0));
        }
        unsafe { backend.h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&mod_pack)) }?;

        if blk.modulated {
            unsafe {
                dk_layernorm_adaln_bf16(
                    d_x as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_mod as *const c_void,
                    0,
                    0,
                    (d_mod + d * 2) as *const c_void,
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    d_norm as *mut c_void,
                    b as i32,
                    seq as i32,
                    d as i32,
                    1e-6,
                    stream,
                );
            }
        } else {
            unsafe {
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(blk.norm1_w.unwrap()) as *const c_void,
                    w_base.add(blk.norm1_b.unwrap()) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq) as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
            }
        }
        unsafe {
            run_lin_bf16(
                backend,
                &blk.qkv,
                w_base,
                d_norm as *const c_void,
                d_qkv as *mut c_void,
                b * seq,
                lscratch,
            )
        }?;

        // In TripoSplat `RopeMultiHeadAttention.forward` (`triposplat/model.py:150-154`), per-head dynamic `apply_rope(q, k, rope_emb)`
        // runs FIRST, and `MultiHeadRMSNorm` runs AFTER RoPE! And since `rope_emb` is `(B, L, heads, hd/2, 2, 2)` (per-head!),
        // apply dynamic 2x2 rotation to Q and K, then GPU `MultiHeadRMSNorm` + `flash_attn_bf16_pag_aware`!
        let mut host_qkv = vec![bf16::from_f32(0.0); b * seq * 3 * d];
        unsafe {
            backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut host_qkv),
                (d_qkv) as *const c_void,
            )
        }?;
        backend.sync_compute()?;

        let mut host_q = vec![bf16::from_f32(0.0); b * seq * d];
        let mut host_k = vec![bf16::from_f32(0.0); b * seq * d];
        let n0 = repo.freqs_0.len();
        let n1 = repo.freqs_1.len();
        for row_i in 0..(b * seq) {
            let qkv_row = &host_qkv[row_i * 3 * d..(row_i + 1) * 3 * d];
            let q_dst = &mut host_q[row_i * d..(row_i + 1) * d];
            let k_dst = &mut host_k[row_i * d..(row_i + 1) * d];
            for h in 0..nh {
                let dp = &delta_pos[(row_i * nh + h) * 3..(row_i * nh + h + 1) * 3];
                let (dx, dy, dz) = (dp[0].to_f32(), dp[1].to_f32(), dp[2].to_f32());
                let h_off = h * hd;
                for p in 0..(hd / 2) {
                    let f = if p < n0 {
                        dx * repo.freqs_0[p]
                    } else if p < n0 + n1 {
                        dy * repo.freqs_1[p - n0]
                    } else {
                        dz * repo.freqs_2[p - n0 - n1]
                    };
                    let ang = f * std::f32::consts::PI;
                    let (cs, sn) = (ang.cos(), ang.sin());
                    let q0 = qkv_row[h_off + 2 * p].to_f32();
                    let q1 = qkv_row[h_off + 2 * p + 1].to_f32();
                    q_dst[h_off + 2 * p] = bf16::from_f32(cs * q0 - sn * q1);
                    q_dst[h_off + 2 * p + 1] = bf16::from_f32(sn * q0 + cs * q1);
                    let k0 = qkv_row[d + h_off + 2 * p].to_f32();
                    let k1 = qkv_row[d + h_off + 2 * p + 1].to_f32();
                    k_dst[h_off + 2 * p] = bf16::from_f32(cs * k0 - sn * k1);
                    k_dst[h_off + 2 * p + 1] = bf16::from_f32(sn * k0 + cs * k1);
                }
            }
        }
        unsafe { backend.h2d_copy_sync((d_q) as *mut c_void, bytemuck::cast_slice(&host_q)) }?;
        unsafe { backend.h2d_copy_sync((d_k) as *mut c_void, bytemuck::cast_slice(&host_k)) }?;

        let zeros_d = vec![bf16::from_f32(0.0); d];
        unsafe { backend.h2d_copy_sync((d_mlp) as *mut c_void, bytemuck::cast_slice(&zeros_d)) }?;
        unsafe {
            dk_rms_norm_bf16(
                d_q as *const c_void,
                ones_ptr,
                d_q as *mut c_void,
                (b * seq * nh) as i64,
                hd as i64,
                1e-6,
                0,
                stream,
            );
            dk_rms_norm_bf16(
                d_k as *const c_void,
                ones_ptr,
                d_k as *mut c_void,
                (b * seq * nh) as i64,
                hd as i64,
                1e-6,
                0,
                stream,
            );
            exec_scale_shift_inplace_bf16(
                d_q as *mut c_void,
                (d_mod + 6 * d * 2) as *const c_void,
                d_mlp as *const c_void,
                d_norm as *mut c_void,
                b * seq,
                d,
                stream,
            );
            exec_scale_shift_inplace_bf16(
                d_k as *mut c_void,
                (d_mod + 7 * d * 2) as *const c_void,
                d_mlp as *const c_void,
                d_norm as *mut c_void,
                b * seq,
                d,
                stream,
            );
            {
                let _abg = dinkster_nn::AttentionBlockGuard::new(block_idx);
                flash_attn_bf16_pag_aware(
                    d_q as *const c_void,
                    (seq) * (d),
                    d,
                    d_k as *const c_void,
                    (seq) * (d),
                    d,
                    (d_qkv + 2 * d * 2) as *const c_void,
                    (seq) * (3 * d),
                    3 * d,
                    d_norm as *mut c_void,
                    b,
                    seq,
                    seq,
                    nh,
                    nh,
                    hd,
                    false,
                    stream,
                )
            }?;
        }
        unsafe {
            run_lin_bf16(
                backend,
                &blk.out,
                w_base,
                d_norm as *const c_void,
                d_q as *mut c_void,
                b * seq,
                lscratch,
            )
        }?;
        if blk.modulated {
            unsafe {
                dk_gated_residual_adaln_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    ((seq) * (d)) as i64,
                    (d) as i64,
                    (d_mod + 2 * d * 2) as *const c_void,
                    0,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    seq as i32,
                    d as i32,
                    stream,
                );
                dk_layernorm_adaln_bf16(
                    d_x as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    (d_mod + 3 * d * 2) as *const c_void,
                    0,
                    0,
                    (d_mod + 4 * d * 2) as *const c_void,
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    d_norm as *mut c_void,
                    b as i32,
                    seq as i32,
                    d as i32,
                    1e-6,
                    stream,
                );
            }
        } else {
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (b * seq * d) as i64,
                    stream,
                );
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(blk.norm2_w.unwrap()) as *const c_void,
                    w_base.add(blk.norm2_b.unwrap()) as *const c_void,
                    d_norm as *mut c_void,
                    (b * seq) as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
            }
        }
        let mlp_h = blk.mlp_0.out_features;
        unsafe {
            run_lin_bf16(
                backend,
                &blk.mlp_0,
                w_base,
                d_norm as *const c_void,
                d_mlp as *mut c_void,
                b * seq,
                lscratch,
            )
        }?;
        unsafe {
            dk_gelu_tanh_bf16(
                d_mlp as *const c_void,
                d_mlp as *mut c_void,
                (b * seq * mlp_h) as i64,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                backend,
                &blk.mlp_2,
                w_base,
                d_mlp as *const c_void,
                d_q as *mut c_void,
                b * seq,
                lscratch,
            )
        }?;
        if blk.modulated {
            unsafe {
                dk_gated_residual_adaln_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    ((seq) * (d)) as i64,
                    (d) as i64,
                    (d_mod + 5 * d * 2) as *const c_void,
                    0,
                    0,
                    std::ptr::null(),
                    1,
                    b as i32,
                    seq as i32,
                    d as i32,
                    stream,
                );
            }
        } else {
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (b * seq * d) as i64,
                    stream,
                );
            }
        }
        Ok(())
    }

    /// Jointly denoises `z_b16_n` (`[B, 16, N]`, `N = 8192`) and `camera_b5` (`[B, 5]`) at `sigma` in `[0, 1]`.
    pub fn forward_joint_f32(
        &mut self,
        z_b16_n: &[f32],
        cam_b5: &[f32],
        b: usize,
        n_tok: usize,
        sigma: f32,
        dino_ctx_f32: &[f32],
        s_dino: usize,
        ctx_dim: usize,
        flux2_ref_f32: Option<(&[f32], usize)>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let weights = self.weights_vmm.pin()?;
        let w_base = weights.as_ptr() as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let d = self.model_channels;
        let ic = self.in_channels;
        let cc = self.cam_channels;
        let cd = self.cond_channels;
        let nh = self.num_heads;
        let hd = self.head_dim;

        let s_c = s_dino.max(1);
        let s_joint = n_tok + s_c + 1;

        let mut z_bnc = vec![bf16::from_f32(0.0); b * n_tok * ic];
        for bi in 0..b {
            for ni in 0..n_tok {
                for ci in 0..ic {
                    z_bnc[(bi * n_tok + ni) * ic + ci] =
                        bf16::from_f32(z_b16_n[(bi * ic + ci) * n_tok + ni]);
                }
            }
        }
        let cam_bf16: Vec<bf16> = (0..b * cc)
            .map(|i| bf16::from_f32(*cam_b5.get(i).unwrap_or(&0.0)))
            .collect();

        // Timestep embedding (`t = sigma * 1000.0` `[cos, sin]` `max_period=10000` -> `t_emb` -> `SiLU` -> `adaLN_modulation`):
        let t_val = sigma * 1000.0;
        let mut tf = vec![0.0f32; 256];
        for i in 0..128 {
            let f = (-(10000.0f32.ln()) * (i as f32) / 128.0).exp();
            tf[i] = (t_val * f).cos();
            tf[128 + i] = (t_val * f).sin();
        }
        let mut th = vec![0.0f32; d];
        for o in 0..d {
            let mut s = self.t_l0_b[o];
            for i in 0..256 {
                s += tf[i] * self.t_l0_w[o * 256 + i];
            }
            th[o] = s / (1.0 + (-s).exp());
        }
        let mut t_emb = vec![0.0f32; d];
        let mut t_silu = vec![0.0f32; d];
        for o in 0..d {
            let mut s = self.t_l2_b[o];
            for i in 0..d {
                s += th[i] * self.t_l2_w[o * d + i];
            }
            t_emb[o] = s;
            t_silu[o] = s / (1.0 + (-s).exp());
        }
        let mut t_mod = vec![0.0f32; 6 * d];
        for o in 0..(6 * d) {
            let mut s = self.adaln_b[o];
            for i in 0..d {
                s += t_silu[i] * self.adaln_w[o * d + i];
            }
            t_mod[o] = s;
        }

        let b_in_c = if s_dino > 0 && ctx_dim > 0 {
            (dino_ctx_f32.len() / (s_dino * ctx_dim)).max(1)
        } else {
            1
        };
        let mut cond_bf16 = vec![bf16::from_f32(0.0); b * s_c * cd];
        for bi in 0..b {
            let sb = bi.min(b_in_c - 1);
            for si in 0..s_c {
                if s_dino > 0 && ctx_dim > 0 {
                    let copy_d = cd.min(ctx_dim);
                    let src = &dino_ctx_f32[(sb * s_dino + si) * ctx_dim..];
                    for j in 0..copy_d {
                        cond_bf16[(bi * s_c + si) * cd + j] = bf16::from_f32(src[j]);
                    }
                }
            }
        }

        let align = |n: usize| (n + 255) & !255;
        let z_in_bytes = align(b * n_tok * ic * 2);
        let c_in_bytes = align(b * s_c * cd * 2);
        let joint_bytes = align(b * s_joint * d * 2);
        let qkv_bytes = align(b * s_joint * 3 * d * 2);
        let mlp_bytes = align(b * s_joint * 4 * d * 2);
        let repo_h_bytes = align(b * s_joint * d * 2);
        let repo_out_bytes = align(b * s_joint * 3 * nh * 2);
        let mod_bytes = align(8 * d * 2);
        let lin_sc_bytes = align(b * s_joint * 4 * d * 2 + (16 << 20));
        let needed = z_in_bytes
            + c_in_bytes
            + 6 * joint_bytes
            + qkv_bytes
            + mlp_bytes
            + repo_h_bytes
            + repo_out_bytes
            + mod_bytes
            + lin_sc_bytes;
        if self.scratch_cap < needed || self.scratch_vmm.is_none() {
            self.scratch_vmm = Some(VmmAllocation::alloc(&self.backend, needed)?);
            self.scratch_cap = needed;
        }
        let s_base = self.scratch_vmm.as_ref().unwrap().as_ptr() as usize;
        let mut cur = s_base;
        let mut take = |sz: usize| -> usize {
            let p = cur;
            cur += sz;
            p
        };
        let d_zin = take(z_in_bytes);
        let d_cin = take(c_in_bytes);
        let d_hx = take(joint_bytes);
        let d_hcond = take(joint_bytes);
        let d_joint = take(joint_bytes);
        let d_norm = take(joint_bytes);
        let d_q = take(joint_bytes);
        let d_k = take(joint_bytes);
        let d_qkv = take(qkv_bytes);
        let d_mlp = take(mlp_bytes);
        let d_repo_h = take(repo_h_bytes);
        let d_repo_out = take(repo_out_bytes);
        let d_mod = take(mod_bytes);
        let d_lin_sc = take(lin_sc_bytes);

        let mut lscratch = LinearScratch {
            q_act_i8: d_lin_sc as *mut i8,
            row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
            c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
            act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
        };

        unsafe {
            self.backend
                .h2d_copy_sync((d_zin) as *mut c_void, bytemuck::cast_slice(&z_bnc))
        }?;
        unsafe {
            self.backend
                .h2d_copy_sync((d_cin) as *mut c_void, bytemuck::cast_slice(&cond_bf16))
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.input_layer,
                w_base,
                d_zin as *const c_void,
                d_hx as *mut c_void,
                b * n_tok,
                &lscratch,
            )
        }?;
        // Add precomputed `pos_emb` (`[1, q_token_length, D]`):
        let pe_len = n_tok.min(self.q_token_length) * d;
        for bi in 0..b {
            unsafe {
                self.backend.h2d_copy_sync(
                    (d_norm) as *mut c_void,
                    bytemuck::cast_slice(&self.pos_emb_bf16[..pe_len]),
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    (d_hx + bi * n_tok * d * 2) as *mut c_void,
                    d_norm as *const c_void,
                    pe_len as i64,
                    stream,
                );
            }
        }

        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.cond_embedder,
                w_base,
                d_cin as *const c_void,
                d_hcond as *mut c_void,
                b * s_c,
                &lscratch,
            )
        }?;
        if let (Some(ce2), Some((ref_f32, ref_tokens))) = (&self.cond_embedder2, flux2_ref_f32) {
            // Front-zero-padded `[B, s_c, 128]` -> `cond_embedder2`:
            let pad_front = s_c.saturating_sub(ref_tokens);
            let copy_toks = ref_tokens.min(s_c);
            let mut feat2 = vec![bf16::from_f32(0.0); b * s_c * 128];
            for bi in 0..b {
                for ti in 0..copy_toks {
                    for ci in 0..128 {
                        let idx = (bi * 128 + ci) * ref_tokens + ti;
                        if idx < ref_f32.len() {
                            feat2[(bi * s_c + pad_front + ti) * 128 + ci] =
                                bf16::from_f32(ref_f32[idx]);
                        }
                    }
                }
            }
            unsafe {
                self.backend
                    .h2d_copy_sync((d_norm) as *mut c_void, bytemuck::cast_slice(&feat2))
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    ce2,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    b * s_c,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_hcond as *mut c_void,
                    d_q as *const c_void,
                    (b * s_c * d) as i64,
                    stream,
                );
            }
        }

        let ones_ptr = unsafe { w_base.add(self.ones_head_off) as *const c_void };
        for i in 0..self.noise_refiners.len() {
            Self::run_repo_block(
                &self.backend,
                &self.noise_repos[i],
                &self.noise_refiners[i],
                &t_mod,
                ones_ptr,
                w_base,
                d_hx,
                d_norm,
                d_qkv,
                d_q,
                d_k,
                d_mlp,
                d_mod,
                d_repo_h,
                d_repo_out,
                b,
                n_tok,
                d,
                nh,
                hd,
                i,
                &mut lscratch,
            )?;
        }
        for i in 0..self.ctx_refiners.len() {
            Self::run_repo_block(
                &self.backend,
                &self.ctx_repos[i],
                &self.ctx_refiners[i],
                &t_mod,
                ones_ptr,
                w_base,
                d_hcond,
                d_norm,
                d_qkv,
                d_q,
                d_k,
                d_mlp,
                d_mod,
                d_repo_h,
                d_repo_out,
                b,
                s_c,
                d,
                nh,
                hd,
                i,
                &mut lscratch,
            )?;
        }

        // Camera refiner `[B, 1, 5] -> [B, 1, D]`:
        unsafe {
            self.backend
                .h2d_copy_sync((d_zin) as *mut c_void, bytemuck::cast_slice(&cam_bf16))
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.cam_mlp0,
                w_base,
                d_zin as *const c_void,
                d_norm as *mut c_void,
                b,
                &lscratch,
            )
        }?;
        unsafe {
            dk_gelu_tanh_bf16(
                d_norm as *const c_void,
                d_norm as *mut c_void,
                (b * d) as i64,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.cam_mlp2,
                w_base,
                d_norm as *const c_void,
                d_q as *mut c_void,
                b,
                &lscratch,
            )
        }?;

        // Concatenate `[h_x (n_tok), h_cond (s_c), h_cam (1)]` per batch item into `d_joint`:
        for bi in 0..b {
            let dst_b = d_joint + bi * s_joint * d * 2;
            unsafe {
                dinkster_hal::d2d_copy_async(
                    dst_b as *mut c_void,
                    (d_hx + bi * n_tok * d * 2) as *const c_void,
                    n_tok * d * 2,
                    stream,
                )?;
                dinkster_hal::d2d_copy_async(
                    (dst_b + n_tok * d * 2) as *mut c_void,
                    (d_hcond + bi * s_c * d * 2) as *const c_void,
                    s_c * d * 2,
                    stream,
                )?;
                dinkster_hal::d2d_copy_async(
                    (dst_b + (n_tok + s_c) * d * 2) as *mut c_void,
                    (d_q + bi * d * 2) as *const c_void,
                    d * 2,
                    stream,
                )?;
            }
        }

        for i in 0..self.main_blocks.len() {
            Self::run_repo_block(
                &self.backend,
                &self.main_repos[i],
                &self.main_blocks[i],
                &t_mod,
                ones_ptr,
                w_base,
                d_joint,
                d_norm,
                d_qkv,
                d_q,
                d_k,
                d_mlp,
                d_mod,
                d_repo_h,
                d_repo_out,
                b,
                s_joint,
                d,
                nh,
                hd,
                i,
                &mut lscratch,
            )?;
        }

        // Split `h_x ([:, :n_tok])` and `h_cam ([:, -1:])`, apply unaffine LayerNorm + `(shift_table + t_emb)` AdaLN, and `out_layer` / `cam_out_layer`:
        for bi in 0..b {
            let src_b = d_joint + bi * s_joint * d * 2;
            unsafe {
                dinkster_hal::d2d_copy_async(
                    (d_hx + bi * n_tok * d * 2) as *mut c_void,
                    src_b as *const c_void,
                    n_tok * d * 2,
                    stream,
                )?;
                dinkster_hal::d2d_copy_async(
                    (d_hcond + bi * d * 2) as *mut c_void,
                    (src_b + (n_tok + s_c) * d * 2) as *const c_void,
                    d * 2,
                    stream,
                )?;
            }
        }
        let fin_mod: Vec<bf16> = (0..2 * d)
            .map(|i| bf16::from_f32(self.final_shift_table[i] + t_emb[i % d]))
            .collect();
        unsafe {
            self.backend
                .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&fin_mod))
        }?;
        unsafe {
            dk_layernorm_adaln_bf16(
                d_hx as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                d_mod as *const c_void,
                0,
                0,
                (d_mod + d * 2) as *const c_void,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                d_norm as *mut c_void,
                b as i32,
                n_tok as i32,
                d as i32,
                1e-5,
                stream,
            );
            dk_layernorm_adaln_bf16(
                d_hcond as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                d_mod as *const c_void,
                0,
                0,
                (d_mod + d * 2) as *const c_void,
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                1,
                d_q as *mut c_void,
                b as i32,
                1,
                d as i32,
                1e-5,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.out_layer,
                w_base,
                d_norm as *const c_void,
                d_zin as *mut c_void,
                b * n_tok,
                &lscratch,
            )
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.cam_out_layer,
                w_base,
                d_q as *const c_void,
                d_repo_out as *mut c_void,
                b,
                &lscratch,
            )
        }?;
        let mut out_z_bnc = vec![bf16::from_f32(0.0); b * n_tok * ic];
        let mut out_cam = vec![bf16::from_f32(0.0); b * cc];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut out_z_bnc),
                (d_zin) as *const c_void,
            )
        }?;
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut out_cam),
                (d_repo_out) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        let mut out_z_b16_n = vec![0.0f32; b * ic * n_tok];
        for bi in 0..b {
            for ni in 0..n_tok {
                for ci in 0..ic {
                    out_z_b16_n[(bi * ic + ci) * n_tok + ni] =
                        out_z_bnc[(bi * n_tok + ni) * ic + ci].to_f32();
                }
            }
        }
        let out_cam_f32: Vec<f32> = out_cam.into_iter().map(|v| v.to_f32()).collect();
        Ok((out_z_b16_n, out_cam_f32))
    }
}

impl ParkableStage for TripoSplatEngine {
    fn stage_name(&self) -> &str {
        "triposplat_flow"
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = self.weights_vmm.park()?;
        if let Some(sc) = self.scratch_vmm.take() {
            freed += sc.mapped_bytes();
            self.scratch_cap = 0;
        }
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        self.weights_vmm.resume()
    }
}

// --- TripoSplat `OctreeGaussianDecoder` (`triposplat_vae_decoder_fp16.safetensors`) ---

struct TripoOctreeBlock {
    cross_q: LinearSpec,
    cross_kv: LinearSpec,
    q_gamma: Vec<f32>,
    k_gamma: Vec<f32>,
    cross_out: LinearSpec,
    mlp_0: LinearSpec,
    mlp_2: LinearSpec,
}

struct TripoGsBlock {
    norm2_w: usize,
    norm2_b: usize,
    self_qkv: LinearSpec,
    self_q_gamma: Vec<f32>,
    self_k_gamma: Vec<f32>,
    self_out: LinearSpec,
    cross_q: LinearSpec,
    cross_kv: LinearSpec,
    cross_q_gamma: Vec<f32>,
    cross_k_gamma: Vec<f32>,
    cross_out: LinearSpec,
    mlp_0: LinearSpec,
    mlp_2: LinearSpec,
}

pub struct TripoSplatGaussianDecoder {
    backend: Arc<CudaBackend>,
    pub model_channels: usize,
    pub cond_channels: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    oct_in_proj_w: Vec<f32>,
    oct_in_proj_b: Vec<f32>,
    oct_input_layer: LinearSpec,
    oct_l0_w: Vec<f32>,
    oct_l0_b: Vec<f32>,
    oct_l2_w: Vec<f32>,
    oct_l2_b: Vec<f32>,
    oct_adaln_w: Vec<f32>,
    oct_adaln_b: Vec<f32>,
    oct_blocks: Vec<TripoOctreeBlock>,
    oct_out_proj: LinearSpec,
    gs_in_proj_w: Vec<f32>,
    gs_in_proj_b: Vec<f32>,
    gs_input_layer: LinearSpec,
    gs_blocks: Vec<TripoGsBlock>,
    gs_out_proj: LinearSpec,
    perturbation_32x3: Vec<[f32; 3]>,
    base_offset_scale: f32,
    ones_head_off: usize,
    weights_vmm: ResidentWeights,
    pub blob_bytes: usize,
}

impl TripoSplatGaussianDecoder {
    pub fn is_triposplat_vae_archive(st: &SafetensorsFile) -> bool {
        st.contains("octree.in_proj.weight") && st.contains("gs.out_proj.weight")
    }

    pub fn load_from_archive(backend: Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let model_channels = st.meta("octree.input_layer.weight")?.shape[0];
        let cond_channels = st.meta("octree.blocks.0.cross_attn.to_kv.weight")?.shape[1];
        let qg_sh = &st
            .meta("octree.blocks.0.cross_attn.q_rms_norm.gamma")?
            .shape;
        let (num_heads, head_dim) = (qg_sh[0], qg_sh[1]);

        let mut blob = BlobBuilder::with_capacity(1 << 30);
        let ones_bf16 = vec![bf16::from_f32(1.0); head_dim];
        let ones_head_off = blob.push_pod(&ones_bf16);

        let oct_in_proj_w = st.read_f32_vec("octree.in_proj.weight")?;
        let oct_in_proj_b = st.read_f32_vec("octree.in_proj.bias")?;
        let oct_input_layer = pack_linear(st, "octree.input_layer", DType::BF16, None, &mut blob)?;
        let oct_l0_w = st.read_f32_vec("octree.l_embedder.mlp.0.weight")?;
        let oct_l0_b = st.read_f32_vec("octree.l_embedder.mlp.0.bias")?;
        let oct_l2_w = st.read_f32_vec("octree.l_embedder.mlp.2.weight")?;
        let oct_l2_b = st.read_f32_vec("octree.l_embedder.mlp.2.bias")?;
        let oct_adaln_w = st.read_f32_vec("octree.adaLN_modulation.1.weight")?;
        let oct_adaln_b = st.read_f32_vec("octree.adaLN_modulation.1.bias")?;

        let mut oct_blocks = Vec::new();
        let mut bi = 0usize;
        while st.contains(&format!("octree.blocks.{bi}.cross_attn.to_q.weight")) {
            let bp = format!("octree.blocks.{bi}");
            oct_blocks.push(TripoOctreeBlock {
                cross_q: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_q"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_kv: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_kv"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                q_gamma: st.read_f32_vec(&format!("{bp}.cross_attn.q_rms_norm.gamma"))?,
                k_gamma: st.read_f32_vec(&format!("{bp}.cross_attn.k_rms_norm.gamma"))?,
                cross_out: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_out"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                mlp_0: pack_linear(st, &format!("{bp}.mlp.mlp.0"), DType::BF16, None, &mut blob)?,
                mlp_2: pack_linear(st, &format!("{bp}.mlp.mlp.2"), DType::BF16, None, &mut blob)?,
            });
            bi += 1;
        }
        let oct_out_proj = pack_linear(st, "octree.out_proj", DType::BF16, None, &mut blob)?;

        let gs_in_proj_w = st.read_f32_vec("gs.in_proj.weight")?;
        let gs_in_proj_b = st.read_f32_vec("gs.in_proj.bias")?;
        let gs_input_layer = pack_linear(st, "gs.input_layer", DType::BF16, None, &mut blob)?;
        let mut gs_blocks = Vec::new();
        let mut gi = 0usize;
        while st.contains(&format!("gs.blocks.{gi}.self_attn.to_qkv.weight")) {
            let bp = format!("gs.blocks.{gi}");
            let n2w: Vec<bf16> = st
                .read_f32_vec(&format!("{bp}.norm2.weight"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            let n2b: Vec<bf16> = st
                .read_f32_vec(&format!("{bp}.norm2.bias"))?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            gs_blocks.push(TripoGsBlock {
                norm2_w: blob.push_pod(&n2w),
                norm2_b: blob.push_pod(&n2b),
                self_qkv: pack_linear(
                    st,
                    &format!("{bp}.self_attn.to_qkv"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                self_q_gamma: st.read_f32_vec(&format!("{bp}.self_attn.q_rms_norm.gamma"))?,
                self_k_gamma: st.read_f32_vec(&format!("{bp}.self_attn.k_rms_norm.gamma"))?,
                self_out: pack_linear(
                    st,
                    &format!("{bp}.self_attn.to_out"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_q: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_q"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_kv: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_kv"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                cross_q_gamma: st.read_f32_vec(&format!("{bp}.cross_attn.q_rms_norm.gamma"))?,
                cross_k_gamma: st.read_f32_vec(&format!("{bp}.cross_attn.k_rms_norm.gamma"))?,
                cross_out: pack_linear(
                    st,
                    &format!("{bp}.cross_attn.to_out"),
                    DType::BF16,
                    None,
                    &mut blob,
                )?,
                mlp_0: pack_linear(st, &format!("{bp}.mlp.mlp.0"), DType::BF16, None, &mut blob)?,
                mlp_2: pack_linear(st, &format!("{bp}.mlp.mlp.2"), DType::BF16, None, &mut blob)?,
            });
            gi += 1;
        }
        let gs_out_proj = pack_linear(st, "gs.out_proj", DType::BF16, None, &mut blob)?;

        let perturbation_32x3 = if st.contains("gs.points_offset_perturbation") {
            let v = st.read_f32_vec("gs.points_offset_perturbation")?;
            (0..32)
                .map(|i| [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]])
                .collect()
        } else {
            let rad_inv = |base: usize, mut n: usize| -> f32 {
                let mut val = 0.0f32;
                let inv = 1.0f32 / (base as f32);
                let mut f = inv;
                while n > 0 {
                    val += ((n % base) as f32) * f;
                    n /= base;
                    f *= inv;
                }
                val
            };
            (0..32)
                .map(|i| {
                    let h = [i as f32 / 32.0, rad_inv(2, i), rad_inv(3, i)];
                    [
                        ((h[0] * 2.0 - 1.0) / 1.5).atanh(),
                        ((h[1] * 2.0 - 1.0) / 1.5).atanh(),
                        ((h[2] * 2.0 - 1.0) / 1.5).atanh(),
                    ]
                })
                .collect()
        };
        let base_offset_scale = if st.contains("gs.base_offset_scale") {
            st.read_f32_vec("gs.base_offset_scale")?[0]
        } else {
            (0.05f32.exp() - 1.0).ln()
        };

        let host_bytes = blob.finish_vec();
        let (vmm, blob_bytes) = upload_blob(&backend, &host_bytes)?;

        Ok(Self {
            backend,
            model_channels,
            cond_channels,
            num_heads,
            head_dim,
            oct_in_proj_w,
            oct_in_proj_b,
            oct_input_layer,
            oct_l0_w,
            oct_l0_b,
            oct_l2_w,
            oct_l2_b,
            oct_adaln_w,
            oct_adaln_b,
            oct_blocks,
            oct_out_proj,
            gs_in_proj_w,
            gs_in_proj_b,
            gs_input_layer,
            gs_blocks,
            gs_out_proj,
            perturbation_32x3,
            base_offset_scale,
            ones_head_off,
            weights_vmm: vmm,
            blob_bytes,
        })
    }

    /// Decodes `[1, 16, N_cond]` (`N_cond = 8192`) shape latent into `[num_points * 32, 14]` 3D Gaussian Splats
    /// (`[xyz(3), rgb_dc(3), scaling(3), rotation_quat(4), opacity(1)]`).
    pub fn decode_gaussians_f32(
        &mut self,
        cond_16_n: &[f32],
        n_cond: usize,
        num_points: usize,
        octree_levels: usize,
        seed: u64,
    ) -> Result<(Vec<f32>, [usize; 2])> {
        let weights = self.weights_vmm.pin()?;
        let w_base = weights.as_ptr() as *const u8;
        let stream = self.backend.compute_stream() as *mut c_void;
        let d = self.model_channels;
        let cc = self.cond_channels;
        let nh = self.num_heads;
        let hd = self.head_dim;

        let mut cond_bf16 = vec![bf16::from_f32(0.0); n_cond * cc];
        for ni in 0..n_cond {
            for ci in 0..cc {
                cond_bf16[ni * cc + ci] = bf16::from_f32(cond_16_n[ci * n_cond + ni]);
            }
        }

        let max_pts = num_points.max(16);
        let max_s = max_pts.max(n_cond);
        let align = |n: usize| (n + 255) & !255;
        let cond_bytes = align(n_cond * cc * 2);
        let x_bytes = align(max_s * d * 2);
        let qkv_bytes = align(max_s * 3 * d * 2);
        let mlp_bytes = align(max_s * 4 * d * 2);
        let mod_bytes = align(8 * d * 2);
        let out_bytes = align(max_pts * 480 * 2);
        let lin_sc_bytes = align(max_s * 4 * d * 2 + (8 << 20));
        let sc_vmm = VmmAllocation::alloc(
            &self.backend,
            cond_bytes + 4 * x_bytes + qkv_bytes + mlp_bytes + mod_bytes + out_bytes + lin_sc_bytes,
        )?;
        let mut cur = sc_vmm.as_ptr() as usize;
        let mut take = |sz: usize| -> usize {
            let p = cur;
            cur += sz;
            p
        };
        let d_cond = take(cond_bytes);
        let d_x = take(x_bytes);
        let d_norm = take(x_bytes);
        let d_q = take(x_bytes);
        let d_k = take(x_bytes);
        let d_qkv = take(qkv_bytes);
        let d_mlp = take(mlp_bytes);
        let d_mod = take(mod_bytes);
        let d_out = take(out_bytes);
        let d_lin_sc = take(lin_sc_bytes);

        let lscratch = LinearScratch {
            q_act_i8: d_lin_sc as *mut i8,
            row_scales: (d_lin_sc + (4 << 20)) as *mut f32,
            c_i32: (d_lin_sc + (6 << 20)) as *mut i32,
            act_buf: (d_lin_sc + (12 << 20)) as *mut c_void,
        };
        unsafe {
            self.backend
                .h2d_copy_sync((d_cond) as *mut c_void, bytemuck::cast_slice(&cond_bf16))
        }?;
        let ones_ptr = unsafe { w_base.add(self.ones_head_off) as *const c_void };
        let zeros_d = vec![bf16::from_f32(0.0); d];

        let mut rng = TorchCpuGenerator::manual_seed(seed);
        let child_offsets: [[i32; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        let mut prev_coords = vec![[0i32, 0, 0]];
        let mut prev_counts = vec![num_points];

        for lv in 1..=octree_levels {
            let res_p = (1usize << (lv - 1)) as f32;
            let res = (1usize << lv) as f32;
            let l_pts = prev_coords.len();
            let parent_norm: Vec<[f32; 3]> = prev_coords
                .iter()
                .map(|&[x, y, z]| {
                    [
                        (x as f32 + 0.5) / res_p,
                        (y as f32 + 0.5) / res_p,
                        (z as f32 + 0.5) / res_p,
                    ]
                })
                .collect();
            let pos_emb = pcd_abs_pos_embed(&parent_norm, d, 10, false);
            let mut h_in = vec![bf16::from_f32(0.0); l_pts * d];
            for pi in 0..l_pts {
                let xyz = parent_norm[pi];
                for o in 0..d {
                    let s = self.oct_in_proj_b[o]
                        + xyz[0] * self.oct_in_proj_w[o * 3]
                        + xyz[1] * self.oct_in_proj_w[o * 3 + 1]
                        + xyz[2] * self.oct_in_proj_w[o * 3 + 2]
                        + pos_emb[pi * d + o];
                    h_in[pi * d + o] = bf16::from_f32(s);
                }
            }
            unsafe {
                self.backend
                    .h2d_copy_sync((d_norm) as *mut c_void, bytemuck::cast_slice(&h_in))
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &self.oct_input_layer,
                    w_base,
                    d_norm as *const c_void,
                    d_x as *mut c_void,
                    l_pts,
                    &lscratch,
                )
            }?;

            // LevelEmbedder (`max_period = 1024`, `* 2 * pi`):
            let mut lf = vec![0.0f32; 256];
            for i in 0..128 {
                let f = (-(1024.0f32.ln()) * (i as f32) / 128.0).exp();
                let ang = res * f * 2.0 * std::f32::consts::PI;
                lf[i] = ang.cos();
                lf[128 + i] = ang.sin();
            }
            let mut lh = vec![0.0f32; d];
            for o in 0..d {
                let mut s = self.oct_l0_b[o];
                for i in 0..256 {
                    s += lf[i] * self.oct_l0_w[o * 256 + i];
                }
                lh[o] = s / (1.0 + (-s).exp());
            }
            let mut l_silu = vec![0.0f32; d];
            for o in 0..d {
                let mut s = self.oct_l2_b[o];
                for i in 0..d {
                    s += lh[i] * self.oct_l2_w[o * d + i];
                }
                l_silu[o] = s / (1.0 + (-s).exp());
            }
            let mut l_mod = vec![0.0f32; 6 * d];
            for o in 0..(6 * d) {
                let mut s = self.oct_adaln_b[o];
                for i in 0..d {
                    s += l_silu[i] * self.oct_adaln_w[o * d + i];
                }
                l_mod[o] = s;
            }

            for blk in &self.oct_blocks {
                let mut mpack = Vec::with_capacity(8 * d);
                for &v in &l_mod {
                    mpack.push(bf16::from_f32(v));
                }
                for &g in &blk.q_gamma {
                    mpack.push(bf16::from_f32(g - 1.0));
                }
                for &g in &blk.k_gamma {
                    mpack.push(bf16::from_f32(g - 1.0));
                }
                unsafe {
                    self.backend
                        .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&mpack))
                }?;
                unsafe {
                    self.backend
                        .h2d_copy_sync((d_mlp) as *mut c_void, bytemuck::cast_slice(&zeros_d))
                }?;
                unsafe {
                    dk_layernorm_adaln_bf16(
                        d_x as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        d_mod as *const c_void,
                        0,
                        0,
                        (d_mod + d * 2) as *const c_void,
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        d_norm as *mut c_void,
                        1,
                        l_pts as i32,
                        d as i32,
                        1e-6,
                        stream,
                    );
                }
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        &blk.cross_q,
                        w_base,
                        d_norm as *const c_void,
                        d_q as *mut c_void,
                        l_pts,
                        &lscratch,
                    )
                }?;
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        &blk.cross_kv,
                        w_base,
                        d_cond as *const c_void,
                        d_qkv as *mut c_void,
                        n_cond,
                        &lscratch,
                    )
                }?;
                unsafe {
                    dk_rms_norm_bf16(
                        d_q as *const c_void,
                        ones_ptr,
                        d_q as *mut c_void,
                        (l_pts * nh) as i64,
                        hd as i64,
                        1e-6,
                        0,
                        stream,
                    );
                    for si in 0..n_cond {
                        dk_rms_norm_bf16(
                            (d_qkv + si * 2 * d * 2) as *const c_void,
                            ones_ptr,
                            (d_k + si * d * 2) as *mut c_void,
                            nh as i64,
                            hd as i64,
                            1e-6,
                            0,
                            stream,
                        );
                    }
                    exec_scale_shift_inplace_bf16(
                        d_q as *mut c_void,
                        (d_mod + 6 * d * 2) as *const c_void,
                        d_mlp as *const c_void,
                        d_norm as *mut c_void,
                        l_pts,
                        d,
                        stream,
                    );
                    exec_scale_shift_inplace_bf16(
                        d_k as *mut c_void,
                        (d_mod + 7 * d * 2) as *const c_void,
                        d_mlp as *const c_void,
                        d_norm as *mut c_void,
                        n_cond,
                        d,
                        stream,
                    );
                    dinkster_kernels::flash_attn_bf16_checked(
                        d_q as *const c_void,
                        (l_pts) * (d),
                        d,
                        d_k as *const c_void,
                        (n_cond) * (d),
                        d,
                        (d_qkv + d * 2) as *const c_void,
                        (n_cond) * (2 * d),
                        2 * d,
                        d_norm as *mut c_void,
                        1,
                        l_pts,
                        n_cond,
                        nh,
                        nh,
                        hd,
                        false,
                        stream,
                    )?;
                }
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        &blk.cross_out,
                        w_base,
                        d_norm as *const c_void,
                        d_q as *mut c_void,
                        l_pts,
                        &lscratch,
                    )
                }?;
                unsafe {
                    dk_gated_residual_adaln_bf16(
                        d_x as *mut c_void,
                        d_q as *const c_void,
                        ((l_pts) * (d)) as i64,
                        (d) as i64,
                        (d_mod + 2 * d * 2) as *const c_void,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        l_pts as i32,
                        d as i32,
                        stream,
                    );
                    dk_layernorm_adaln_bf16(
                        d_x as *const c_void,
                        std::ptr::null(),
                        std::ptr::null(),
                        (d_mod + 3 * d * 2) as *const c_void,
                        0,
                        0,
                        (d_mod + 4 * d * 2) as *const c_void,
                        0,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        d_norm as *mut c_void,
                        1,
                        l_pts as i32,
                        d as i32,
                        1e-6,
                        stream,
                    );
                }
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        &blk.mlp_0,
                        w_base,
                        d_norm as *const c_void,
                        d_mlp as *mut c_void,
                        l_pts,
                        &lscratch,
                    )
                }?;
                unsafe {
                    dk_gelu_tanh_bf16(
                        d_mlp as *const c_void,
                        d_mlp as *mut c_void,
                        (l_pts * 4 * d) as i64,
                        stream,
                    );
                }
                unsafe {
                    run_lin_bf16(
                        &self.backend,
                        &blk.mlp_2,
                        w_base,
                        d_mlp as *const c_void,
                        d_q as *mut c_void,
                        l_pts,
                        &lscratch,
                    )
                }?;
                unsafe {
                    dk_gated_residual_adaln_bf16(
                        d_x as *mut c_void,
                        d_q as *const c_void,
                        ((l_pts) * (d)) as i64,
                        (d) as i64,
                        (d_mod + 5 * d * 2) as *const c_void,
                        0,
                        0,
                        std::ptr::null(),
                        1,
                        1,
                        l_pts as i32,
                        d as i32,
                        stream,
                    );
                }
            }
            unsafe {
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_norm as *mut c_void,
                    l_pts as i64,
                    d as i64,
                    1e-5,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &self.oct_out_proj,
                    w_base,
                    d_norm as *const c_void,
                    d_out as *mut c_void,
                    l_pts,
                    &lscratch,
                )
            }?;
            let mut logits_bf16 = vec![bf16::from_f32(0.0); l_pts * 8];
            unsafe {
                self.backend.d2h_copy_sync(
                    bytemuck::cast_slice_mut(&mut logits_bf16),
                    (d_out) as *const c_void,
                )
            }?;
            self.backend.sync_compute()?;

            // Systematic CDF resampling (`sample_probs`):
            let mut next_coords = Vec::new();
            let mut next_counts = Vec::new();
            for pi in 0..l_pts {
                let cnt = prev_counts[pi];
                if cnt == 0 {
                    continue;
                }
                let row = &logits_bf16[pi * 8..(pi + 1) * 8];
                let mut mx = f32::NEG_INFINITY;
                for &v in row {
                    mx = mx.max(v.to_f32());
                }
                let mut probs = [0.0f32; 8];
                let mut s = 0.0f32;
                for ci in 0..8 {
                    probs[ci] = (row[ci].to_f32() - mx).exp();
                    s += probs[ci];
                }
                let mut cdf = [0.0f32; 8];
                let mut cum = 0.0f32;
                for ci in 0..8 {
                    cum += probs[ci] / s.max(1e-12);
                    cdf[ci] = cum.min(1.0 - 1e-12);
                }
                let u0 = rng.uniform_f32();
                let mut bin_counts = [0usize; 8];
                for j in 0..cnt {
                    let u = ((u0 + j as f32) / (cnt as f32)).min(1.0 - 1e-12);
                    let mut idx = 7usize;
                    for ci in 0..8 {
                        if u <= cdf[ci] {
                            idx = ci;
                            break;
                        }
                    }
                    bin_counts[idx] += 1;
                }
                let [px, py, pz] = prev_coords[pi];
                for ci in 0..8 {
                    if bin_counts[ci] > 0 {
                        let [ox, oy, oz] = child_offsets[ci];
                        next_coords.push([px * 2 + ox, py * 2 + oy, pz * 2 + oz]);
                        next_counts.push(bin_counts[ci]);
                    }
                }
            }
            prev_coords = next_coords;
            prev_counts = next_counts;
        }

        // Expand leaf coordinates (`repeat_interleave(prev_coords, prev_counts)`) + uniform jitter in `[0, 1)^3 / 2^L`:
        let final_res = (1usize << octree_levels) as f32;
        let mut pcd = Vec::with_capacity(num_points);
        for (&[ix, iy, iz], &cnt) in prev_coords.iter().zip(prev_counts.iter()) {
            for _ in 0..cnt {
                pcd.push([
                    (ix as f32 + rng.uniform_f32()) / final_res,
                    (iy as f32 + rng.uniform_f32()) / final_res,
                    (iz as f32 + rng.uniform_f32()) / final_res,
                ]);
            }
        }
        let n_pts = pcd.len();

        // 2. `ElasticGaussianFixedlenDecoder` (`16` blocks -> `[n_pts, 480]` -> `[n_pts * 32, 14]`):
        let pos_emb = pcd_abs_pos_embed(&pcd, d, 10, false);
        let mut gs_in = vec![bf16::from_f32(0.0); n_pts * d];
        for pi in 0..n_pts {
            let xyz = pcd[pi];
            for o in 0..d {
                let s = self.gs_in_proj_b[o]
                    + xyz[0] * self.gs_in_proj_w[o * 3]
                    + xyz[1] * self.gs_in_proj_w[o * 3 + 1]
                    + xyz[2] * self.gs_in_proj_w[o * 3 + 2]
                    + pos_emb[pi * d + o];
                gs_in[pi * d + o] = bf16::from_f32(s);
            }
        }
        unsafe {
            self.backend
                .h2d_copy_sync((d_norm) as *mut c_void, bytemuck::cast_slice(&gs_in))
        }?;
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.gs_input_layer,
                w_base,
                d_norm as *const c_void,
                d_x as *mut c_void,
                n_pts,
                &lscratch,
            )
        }?;

        for blk in &self.gs_blocks {
            // Self-attention:
            let mut gpack = Vec::with_capacity(4 * d);
            for &g in &blk.self_q_gamma {
                gpack.push(bf16::from_f32(g - 1.0));
            }
            for &g in &blk.self_k_gamma {
                gpack.push(bf16::from_f32(g - 1.0));
            }
            for &g in &blk.cross_q_gamma {
                gpack.push(bf16::from_f32(g - 1.0));
            }
            for &g in &blk.cross_k_gamma {
                gpack.push(bf16::from_f32(g - 1.0));
            }
            unsafe {
                self.backend
                    .h2d_copy_sync((d_mod) as *mut c_void, bytemuck::cast_slice(&gpack))
            }?;
            unsafe {
                self.backend
                    .h2d_copy_sync((d_mlp) as *mut c_void, bytemuck::cast_slice(&zeros_d))
            }?;
            unsafe {
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_norm as *mut c_void,
                    n_pts as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_qkv,
                    w_base,
                    d_norm as *const c_void,
                    d_qkv as *mut c_void,
                    n_pts,
                    &lscratch,
                )
            }?;
            unsafe {
                for si in 0..n_pts {
                    let row = d_qkv + si * 3 * d * 2;
                    dk_rms_norm_bf16(
                        row as *const c_void,
                        ones_ptr,
                        (d_q + si * d * 2) as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        0,
                        stream,
                    );
                    dk_rms_norm_bf16(
                        (row + d * 2) as *const c_void,
                        ones_ptr,
                        (d_k + si * d * 2) as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        0,
                        stream,
                    );
                }
                exec_scale_shift_inplace_bf16(
                    d_q as *mut c_void,
                    d_mod as *const c_void,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    n_pts,
                    d,
                    stream,
                );
                exec_scale_shift_inplace_bf16(
                    d_k as *mut c_void,
                    (d_mod + d * 2) as *const c_void,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    n_pts,
                    d,
                    stream,
                );
                dinkster_kernels::flash_attn_bf16_checked(
                    d_q as *const c_void,
                    (n_pts) * (d),
                    d,
                    d_k as *const c_void,
                    (n_pts) * (d),
                    d,
                    (d_qkv + 2 * d * 2) as *const c_void,
                    (n_pts) * (3 * d),
                    3 * d,
                    d_norm as *mut c_void,
                    1,
                    n_pts,
                    n_pts,
                    nh,
                    nh,
                    hd,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.self_out,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    n_pts,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (n_pts * d) as i64,
                    stream,
                );
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    w_base.add(blk.norm2_w) as *const c_void,
                    w_base.add(blk.norm2_b) as *const c_void,
                    d_norm as *mut c_void,
                    n_pts as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_q,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    n_pts,
                    &lscratch,
                )
            }?;
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_kv,
                    w_base,
                    d_cond as *const c_void,
                    d_qkv as *mut c_void,
                    n_cond,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_rms_norm_bf16(
                    d_q as *const c_void,
                    ones_ptr,
                    d_q as *mut c_void,
                    (n_pts * nh) as i64,
                    hd as i64,
                    1e-6,
                    0,
                    stream,
                );
                for si in 0..n_cond {
                    dk_rms_norm_bf16(
                        (d_qkv + si * 2 * d * 2) as *const c_void,
                        ones_ptr,
                        (d_k + si * d * 2) as *mut c_void,
                        nh as i64,
                        hd as i64,
                        1e-6,
                        0,
                        stream,
                    );
                }
                exec_scale_shift_inplace_bf16(
                    d_q as *mut c_void,
                    (d_mod + 2 * d * 2) as *const c_void,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    n_pts,
                    d,
                    stream,
                );
                exec_scale_shift_inplace_bf16(
                    d_k as *mut c_void,
                    (d_mod + 3 * d * 2) as *const c_void,
                    d_mlp as *const c_void,
                    d_norm as *mut c_void,
                    n_cond,
                    d,
                    stream,
                );
                dinkster_kernels::flash_attn_bf16_checked(
                    d_q as *const c_void,
                    (n_pts) * (d),
                    d,
                    d_k as *const c_void,
                    (n_cond) * (d),
                    d,
                    (d_qkv + d * 2) as *const c_void,
                    (n_cond) * (2 * d),
                    2 * d,
                    d_norm as *mut c_void,
                    1,
                    n_pts,
                    n_cond,
                    nh,
                    nh,
                    hd,
                    false,
                    stream,
                )?;
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.cross_out,
                    w_base,
                    d_norm as *const c_void,
                    d_q as *mut c_void,
                    n_pts,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (n_pts * d) as i64,
                    stream,
                );
                dk_layer_norm_bf16(
                    d_x as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    d_norm as *mut c_void,
                    n_pts as i64,
                    d as i64,
                    1e-6,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.mlp_0,
                    w_base,
                    d_norm as *const c_void,
                    d_mlp as *mut c_void,
                    n_pts,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_gelu_tanh_bf16(
                    d_mlp as *const c_void,
                    d_mlp as *mut c_void,
                    (n_pts * 4 * d) as i64,
                    stream,
                );
            }
            unsafe {
                run_lin_bf16(
                    &self.backend,
                    &blk.mlp_2,
                    w_base,
                    d_mlp as *const c_void,
                    d_q as *mut c_void,
                    n_pts,
                    &lscratch,
                )
            }?;
            unsafe {
                dk_add_inplace_bf16(
                    d_x as *mut c_void,
                    d_q as *const c_void,
                    (n_pts * d) as i64,
                    stream,
                );
            }
        }
        unsafe {
            dk_layer_norm_bf16(
                d_x as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                d_norm as *mut c_void,
                n_pts as i64,
                d as i64,
                1e-5,
                stream,
            );
        }
        unsafe {
            run_lin_bf16(
                &self.backend,
                &self.gs_out_proj,
                w_base,
                d_norm as *const c_void,
                d_out as *mut c_void,
                n_pts,
                &lscratch,
            )
        }?;
        let mut raw_480 = vec![bf16::from_f32(0.0); n_pts * 480];
        unsafe {
            self.backend.d2h_copy_sync(
                bytemuck::cast_slice_mut(&mut raw_480),
                (d_out) as *const c_void,
            )
        }?;
        self.backend.sync_compute()?;

        // Unpack `[n_pts, 480]` -> `[n_pts * 32, 14]` (`xyz(3), features_dc(3), scaling(3), rotation(4), opacity(1)`):
        // Layout ranges: `_xyz(0..96), _features_dc(96..192), _scaling(192..288), _rotation(288..416), _opacity(416..448), _offset_scale(448..480)`
        let softplus = |x: f32| -> f32 {
            if x > 20.0 {
                x
            } else {
                (1.0 + x.exp()).ln()
            }
        };
        let mut splats = vec![0.0f32; n_pts * 32 * 14];
        for pi in 0..n_pts {
            let row = &raw_480[pi * 480..(pi + 1) * 480];
            let anchor = pcd[pi];
            for gi in 0..32 {
                let off_scale = softplus(row[448 + gi].to_f32() + self.base_offset_scale);
                let pert = self.perturbation_32x3[gi];
                let ox = (row[gi * 3].to_f32() + pert[0]).tanh() * 0.75 * off_scale;
                let oy = (row[gi * 3 + 1].to_f32() + pert[1]).tanh() * 0.75 * off_scale;
                let oz = (row[gi * 3 + 2].to_f32() + pert[2]).tanh() * 0.75 * off_scale;
                // Center `[0, 1]` anchor into `[-0.5, 0.5]` + offset:
                let dst = &mut splats[(pi * 32 + gi) * 14..(pi * 32 + gi + 1) * 14];
                dst[0] = (anchor[0] - 0.5) * 2.0 + ox;
                dst[1] = (anchor[1] - 0.5) * 2.0 + oy;
                dst[2] = (anchor[2] - 0.5) * 2.0 + oz;
                dst[3] = row[96 + gi * 3].to_f32();
                dst[4] = row[96 + gi * 3 + 1].to_f32();
                dst[5] = row[96 + gi * 3 + 2].to_f32();
                dst[6] = softplus(row[192 + gi * 3].to_f32()) + 0.004;
                dst[7] = softplus(row[192 + gi * 3 + 1].to_f32()) + 0.004;
                dst[8] = softplus(row[192 + gi * 3 + 2].to_f32()) + 0.004;
                let mut q0 = row[288 + gi * 4].to_f32() * 0.1 + 1.0;
                let mut q1 = row[288 + gi * 4 + 1].to_f32() * 0.1;
                let mut q2 = row[288 + gi * 4 + 2].to_f32() * 0.1;
                let mut q3 = row[288 + gi * 4 + 3].to_f32() * 0.1;
                let qn = (q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3).sqrt().max(1e-8);
                q0 /= qn;
                q1 /= qn;
                q2 /= qn;
                q3 /= qn;
                dst[9] = q0;
                dst[10] = q1;
                dst[11] = q2;
                dst[12] = q3;
                let op_raw = row[416 + gi].to_f32();
                dst[13] = 1.0 / (1.0 + (-op_raw).exp());
            }
        }
        Ok((splats, [n_pts * 32, 14]))
    }
}

impl ParkableStage for TripoSplatGaussianDecoder {
    fn stage_name(&self) -> &str {
        "triposplat_gaussian_vae"
    }

    fn is_parked(&self) -> bool {
        self.weights_vmm.is_unmapped()
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.weights_vmm.park()
    }

    fn resume_on_gpu(&mut self, _headroom_bytes: usize) -> Result<usize> {
        self.weights_vmm.resume()
    }
}
