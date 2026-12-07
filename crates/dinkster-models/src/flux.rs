//! Unified Hybrid MMDiT Engine (`FluxEngine`: `Flux.1-dev`, `Flux.1-schnell`, `Flux.2-Klein`)
//! Built on `BlockStreamer` (96 GiB full VMM residency + 24 GiB / 8 GiB async DMA streaming + per-block `CudaGraph`s),
//! ComfyUI's unified `[B, S, D/2, 2, 2]` `EmbedND` RoPE (`dk_rms_rope_2x2_strided_bf16`),
//! fused `dk_layernorm_adaln_bf16` + `dk_gated_residual_adaln_bf16`, and zero-copy strided `SingleStreamBlock`
//! `[attn | mlp_act]` fusion (eliminating 13+ GB of `torch.split` / `torch.cat` HBM traffic per step!).

use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_copy_2d_strided_bf16, dk_flux_mlp_act_strided_bf16, dk_gated_residual_adaln_bf16,
    dk_layernorm_adaln_bf16, dk_patchify_3d_to_bf16, dk_rms_norm_bf16,
    dk_rms_rope_2x2_strided_bf16, dk_silu_bf16, dk_unpatchify_3d_from_bf16,
    flash_attn_bf16_checked, flash_attn_bf16_strided_out_checked, EpilogueMode, InputAct,
};
use dinkster_nn::{
    exec_linear, pack_combined_linears, pack_linear, par_copy_bytes, BlobBuilder, BlobSink,
    BlockStreamer, LinearEncoding, LinearScratch, LinearSpec, SliceBlobWriter,
};
use dinkster_safetensors::SafetensorsFile;
use half::bf16;
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

const FLUX_LN_EPS: f32 = 1e-6;
const FLUX_QK_RMS_EPS: f32 = f32::EPSILON;

// ============================================================================
// Unified ComfyUI `EmbedND` `[num_tokens, D/2, 2, 2]` RoPE Table Builder
// (`comfy/ldm/flux/math.py:rope` + `comfy/ldm/flux/layers.py:EmbedND`)
// Shared across `Flux.1`, `Flux.2`, `Chroma`, `Wan 2.1`, and `Wan 2.2`!
// ============================================================================

pub fn build_comfy_embed_nd_2x2_f32(
    ids: &[f32], // [num_tokens * axes_dim.len()]
    num_tokens: usize,
    axes_dim: &[usize],
    theta: f64,
) -> Vec<f32> {
    let n_axes = axes_dim.len();
    assert_eq!(ids.len(), num_tokens * n_axes);
    let total_pairs: usize = axes_dim.iter().map(|&d| d / 2).sum();

    let mut axis_omegas: Vec<Vec<f64>> = Vec::with_capacity(n_axes);
    for &dim in axes_dim {
        assert!(dim % 2 == 0, "RoPE axis dim {dim} must be even");
        let pairs = dim / 2;
        let mut om = Vec::with_capacity(pairs);
        for k in 0..pairs {
            let scale = (2 * k) as f64 / (dim as f64);
            om.push(1.0 / theta.powf(scale));
        }
        axis_omegas.push(om);
    }

    let mut out = vec![0.0f32; num_tokens * total_pairs * 4];
    for t in 0..num_tokens {
        let pos_row = &ids[t * n_axes..(t + 1) * n_axes];
        let dst_tok = &mut out[t * total_pairs * 4..(t + 1) * total_pairs * 4];
        let mut p_cursor = 0usize;
        for (ax, omegas) in axis_omegas.iter().enumerate() {
            let pos = pos_row[ax] as f64;
            for &omega in omegas {
                let ang = pos * omega;
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                let base = p_cursor * 4;
                dst_tok[base] = c;
                dst_tok[base + 1] = -s;
                dst_tok[base + 2] = s;
                dst_tok[base + 3] = c;
                p_cursor += 1;
            }
        }
    }
    out
}

/// Sinusoidal timestep embedding (`comfy/ldm/flux/layers.py:timestep_embedding`, `time_factor = 1000.0`, `[cos, sin]`).
pub fn build_flux_timestep_embedding_bf16(timesteps: &[f32], dim: usize, time_factor: f32) -> Vec<bf16> {
    let half = dim / 2;
    let ln_max = (10000.0f32).ln();
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        freqs.push((-ln_max * (i as f32) / (half as f32)).exp());
    }
    let mut out = Vec::with_capacity(timesteps.len() * dim);
    for &t_raw in timesteps {
        let t = t_raw * time_factor;
        for &f in &freqs {
            out.push(bf16::from_f32((t * f).cos()));
        }
        for &f in &freqs {
            out.push(bf16::from_f32((t * f).sin()));
        }
        if dim % 2 == 1 {
            out.push(bf16::from_f32(0.0));
        }
    }
    out
}

fn pack_rmsnorm_weight_bf16(
    st: &SafetensorsFile,
    prefix: &str,
    builder: &mut impl BlobSink,
) -> Result<usize> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scale");
    let key = if st.contains(&w_key) {
        w_key
    } else if st.contains(&s_key) {
        s_key
    } else {
        bail!("Missing RMSNorm weight/scale at {prefix}");
    };
    Ok(builder.push_aligned(&st.read_bf16_bytes(&key)?))
}

#[derive(Debug, Clone)]
struct MlpEmbedderSpec {
    in_layer: LinearSpec,
    out_layer: LinearSpec,
}

#[derive(Debug, Clone)]
enum FluxMlpSpec {
    Standard {
        fc1: LinearSpec,
        fc2: LinearSpec,
        mlp_hidden_dim: usize,
        act_type: i32, // 0 = GELU_tanh, 1 = SiLUActivation
    },
    Yak {
        gate_up: LinearSpec, // [2 * mlp_hidden_dim, hidden] (`[up; gate]` or `[gate; up]`)
        down: LinearSpec,
        mlp_hidden_dim: usize,
    },
}

#[derive(Debug, Clone)]
struct DoubleBlockSpec {
    img_mod: Option<LinearSpec>, // [6 * hidden, hidden] when !global_modulation
    txt_mod: Option<LinearSpec>,
    img_qkv: LinearSpec,
    img_q_norm_off: usize,
    img_k_norm_off: usize,
    img_proj: LinearSpec,
    img_mlp: FluxMlpSpec,
    txt_qkv: LinearSpec,
    txt_q_norm_off: usize,
    txt_k_norm_off: usize,
    txt_proj: LinearSpec,
    txt_mlp: FluxMlpSpec,
}

#[derive(Debug, Clone)]
struct SingleBlockSpec {
    modulation: Option<LinearSpec>, // [3 * hidden, hidden] when !global_modulation
    linear1: LinearSpec,            // [3 * hidden + mlp_in_dim, hidden]
    linear2: LinearSpec,            // [hidden, hidden + mlp_hidden_dim]
    q_norm_off: usize,
    k_norm_off: usize,
    mlp_hidden_dim: usize,
    act_type: i32, // 0 = GELU_tanh, 1 = SiLUActivation, 2 = Yak
}

#[derive(Debug, Clone)]
enum FluxBlockSpec {
    Double(DoubleBlockSpec),
    Single(SingleBlockSpec),
}

fn detect_flux_prefix(st: &SafetensorsFile) -> Result<&'static str> {
    for cand in ["model.diffusion_model.", "diffusion_model.", ""] {
        if st.contains(&format!("{cand}img_in.weight"))
            && st.contains(&format!("{cand}double_blocks.0.img_attn.proj.weight"))
        {
            return Ok(cand);
        }
    }
    bail!("Checkpoint does not match Flux MMDiT architecture (missing img_in / double_blocks.0)")
}

fn pack_flux_mlp(
    st: &SafetensorsFile,
    prefix: &str,
    mlp_silu_act: bool,
    yak_mlp: bool,
    builder: &mut impl BlobSink,
) -> Result<FluxMlpSpec> {
    if yak_mlp {
        let gate_up = pack_combined_linears(
            st,
            &[&format!("{prefix}.up_proj"), &format!("{prefix}.gate_proj")],
            DType::BF16,
            builder,
        )?;
        let down = pack_linear(st, &format!("{prefix}.down_proj"), DType::BF16, None, builder)?;
        let mlp_hidden_dim = down.in_features;
        Ok(FluxMlpSpec::Yak {
            gate_up,
            down,
            mlp_hidden_dim,
        })
    } else {
        let fc1 = pack_linear(st, &format!("{prefix}.0"), DType::BF16, None, builder)?;
        let fc2 = pack_linear(st, &format!("{prefix}.2"), DType::BF16, None, builder)?;
        let mlp_hidden_dim = fc2.in_features;
        Ok(FluxMlpSpec::Standard {
            fc1,
            fc2,
            mlp_hidden_dim,
            act_type: i32::from(mlp_silu_act),
        })
    }
}

fn pack_double_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    global_modulation: bool,
    mlp_silu_act: bool,
    yak_mlp: bool,
    builder: &mut impl BlobSink,
) -> Result<DoubleBlockSpec> {
    let bp = format!("{pfx}double_blocks.{idx}");
    let img_mod = if global_modulation {
        None
    } else {
        Some(pack_linear(st, &format!("{bp}.img_mod.lin"), DType::BF16, None, builder)?)
    };
    let txt_mod = if global_modulation {
        None
    } else {
        Some(pack_linear(st, &format!("{bp}.txt_mod.lin"), DType::BF16, None, builder)?)
    };
    let img_qkv = pack_linear(st, &format!("{bp}.img_attn.qkv"), DType::BF16, None, builder)?;
    let img_q_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.img_attn.norm.query_norm"), builder)?;
    let img_k_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.img_attn.norm.key_norm"), builder)?;
    let img_proj = pack_linear(st, &format!("{bp}.img_attn.proj"), DType::BF16, None, builder)?;
    let img_mlp = pack_flux_mlp(st, &format!("{bp}.img_mlp"), mlp_silu_act, yak_mlp, builder)?;

    let txt_qkv = pack_linear(st, &format!("{bp}.txt_attn.qkv"), DType::BF16, None, builder)?;
    let txt_q_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.txt_attn.norm.query_norm"), builder)?;
    let txt_k_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.txt_attn.norm.key_norm"), builder)?;
    let txt_proj = pack_linear(st, &format!("{bp}.txt_attn.proj"), DType::BF16, None, builder)?;
    let txt_mlp = pack_flux_mlp(st, &format!("{bp}.txt_mlp"), mlp_silu_act, yak_mlp, builder)?;

    Ok(DoubleBlockSpec {
        img_mod,
        txt_mod,
        img_qkv,
        img_q_norm_off,
        img_k_norm_off,
        img_proj,
        img_mlp,
        txt_qkv,
        txt_q_norm_off,
        txt_k_norm_off,
        txt_proj,
        txt_mlp,
    })
}

fn pack_single_block(
    st: &SafetensorsFile,
    pfx: &str,
    idx: usize,
    hidden_size: usize,
    global_modulation: bool,
    mlp_silu_act: bool,
    yak_mlp: bool,
    builder: &mut impl BlobSink,
) -> Result<SingleBlockSpec> {
    let bp = format!("{pfx}single_blocks.{idx}");
    let modulation = if global_modulation {
        None
    } else {
        Some(pack_linear(st, &format!("{bp}.modulation.lin"), DType::BF16, None, builder)?)
    };
    let linear1 = pack_linear(st, &format!("{bp}.linear1"), DType::BF16, None, builder)?;
    let linear2 = pack_linear(st, &format!("{bp}.linear2"), DType::BF16, None, builder)?;
    let q_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.norm.query_norm"), builder)?;
    let k_norm_off = pack_rmsnorm_weight_bf16(st, &format!("{bp}.norm.key_norm"), builder)?;
    let mlp_hidden_dim = linear2.in_features.saturating_sub(hidden_size);
    let act_type = if yak_mlp {
        2
    } else if mlp_silu_act {
        1
    } else {
        0
    };
    Ok(SingleBlockSpec {
        modulation,
        linear1,
        linear2,
        q_norm_off,
        k_norm_off,
        mlp_hidden_dim,
        act_type,
    })
}

pub struct FluxEngine {
    backend: Arc<CudaBackend>,
    stem_head_vmm: VmmAllocation,
    in_channels: usize,
    out_channels: usize,
    patch_size: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    context_in_dim: usize,
    vec_in_dim: Option<usize>,
    guidance_embed: bool,
    global_modulation: bool,
    axes_dim: Vec<usize>,
    theta: f64,
    txt_ids_dims: Vec<usize>,
    depth_double: usize,
    depth_single: usize,
    max_mlp_in_dim: usize,
    max_mlp_hidden_dim: usize,
    has_int8: bool,

    img_in: LinearSpec,
    txt_norm_off: Option<usize>,
    txt_in: LinearSpec,
    time_in: MlpEmbedderSpec,
    vector_in: Option<MlpEmbedderSpec>,
    guidance_in: Option<MlpEmbedderSpec>,
    global_double_mod_img: Option<LinearSpec>,
    global_double_mod_txt: Option<LinearSpec>,
    global_single_mod: Option<LinearSpec>,
    final_adaln: LinearSpec,
    final_linear: LinearSpec,

    blocks: Vec<FluxBlockSpec>,
    streamer: BlockStreamer,

    // Cached RoPE table on GPU for `(h_len, w_len, s_txt)`
    pe_vmm: Option<VmmAllocation>,
    pe_key: (usize, usize, usize),

    scratch_vmm: Option<VmmAllocation>,
    scratch_cap: usize,
    warmed_sigs: HashSet<u64>,
}

impl FluxEngine {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open Flux checkpoint {:?}", ckpt_path.as_ref()))?;
        Self::from_archive(backend, &st)
    }

    pub fn from_archive(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        let pfx = detect_flux_prefix(st)?;
        let is_flux2 = st.contains(&format!("{pfx}double_stream_modulation_img.lin.weight"));

        let (axes_dim, theta, patch_size, global_modulation, mlp_silu_act, txt_ids_dims) = if is_flux2 {
            (vec![32usize, 32, 32, 32], 2000.0, 1usize, true, true, vec![3usize])
        } else {
            (vec![16usize, 56, 56], 10000.0, 2usize, false, false, Vec::new())
        };
        let yak_mlp = st.contains(&format!("{pfx}double_blocks.0.img_mlp.gate_proj.weight"));
        let has_txt_norm = st.contains(&format!("{pfx}txt_norm.weight"))
            || st.contains(&format!("{pfx}txt_norm.scale"));
        let txt_ids_dims = if yak_mlp && has_txt_norm {
            vec![1usize, 2]
        } else {
            txt_ids_dims
        };

        let mut stem_builder = BlobBuilder::with_capacity(128 << 20);
        let img_in = pack_linear(st, &format!("{pfx}img_in"), DType::BF16, None, &mut stem_builder)?;
        let hidden_size = img_in.out_features;
        let in_channels = img_in.in_features / (patch_size * patch_size);
        let head_dim: usize = axes_dim.iter().sum();
        let num_heads = hidden_size / head_dim;

        let txt_norm_off = if has_txt_norm {
            Some(pack_rmsnorm_weight_bf16(st, &format!("{pfx}txt_norm"), &mut stem_builder)?)
        } else {
            None
        };
        let txt_in = pack_linear(st, &format!("{pfx}txt_in"), DType::BF16, None, &mut stem_builder)?;
        let context_in_dim = txt_in.in_features;

        let time_in = MlpEmbedderSpec {
            in_layer: pack_linear(st, &format!("{pfx}time_in.in_layer"), DType::BF16, None, &mut stem_builder)?,
            out_layer: pack_linear(st, &format!("{pfx}time_in.out_layer"), DType::BF16, None, &mut stem_builder)?,
        };
        let (vec_in_dim, vector_in) = if st.contains(&format!("{pfx}vector_in.in_layer.weight")) {
            let il = pack_linear(st, &format!("{pfx}vector_in.in_layer"), DType::BF16, None, &mut stem_builder)?;
            let ol = pack_linear(st, &format!("{pfx}vector_in.out_layer"), DType::BF16, None, &mut stem_builder)?;
            (Some(il.in_features), Some(MlpEmbedderSpec { in_layer: il, out_layer: ol }))
        } else {
            (None, None)
        };
        let guidance_embed = st.contains(&format!("{pfx}guidance_in.in_layer.weight"));
        let guidance_in = if guidance_embed {
            Some(MlpEmbedderSpec {
                in_layer: pack_linear(st, &format!("{pfx}guidance_in.in_layer"), DType::BF16, None, &mut stem_builder)?,
                out_layer: pack_linear(st, &format!("{pfx}guidance_in.out_layer"), DType::BF16, None, &mut stem_builder)?,
            })
        } else {
            None
        };

        let (global_double_mod_img, global_double_mod_txt, global_single_mod) = if global_modulation {
            (
                Some(pack_linear(st, &format!("{pfx}double_stream_modulation_img.lin"), DType::BF16, None, &mut stem_builder)?),
                Some(pack_linear(st, &format!("{pfx}double_stream_modulation_txt.lin"), DType::BF16, None, &mut stem_builder)?),
                Some(pack_linear(st, &format!("{pfx}single_stream_modulation.lin"), DType::BF16, None, &mut stem_builder)?),
            )
        } else {
            (None, None, None)
        };

        let final_adaln = pack_linear(
            st,
            &format!("{pfx}final_layer.adaLN_modulation.1"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let final_linear = pack_linear(
            st,
            &format!("{pfx}final_layer.linear"),
            DType::BF16,
            None,
            &mut stem_builder,
        )?;
        let out_channels = final_linear.out_features / (patch_size * patch_size);

        let stem_vec = stem_builder.finish_vec();
        let stem_head_vmm = VmmAllocation::alloc(backend, stem_vec.len())?;
        {
            let chunk_cap = stem_vec.len().min(32 << 20).max(4096);
            let mut pinned = PinnedHostBuffer::alloc(chunk_cap)?;
            let stream = backend.compute_stream();
            let mut off = 0usize;
            while off < stem_vec.len() {
                let take = (stem_vec.len() - off).min(chunk_cap);
                par_copy_bytes(&mut pinned.as_mut_slice()[..take], &stem_vec[off..off + take]);
                stem_head_vmm.copy_from_host_async(off, &pinned.as_slice()[..take], stream)?;
                backend.sync_compute()?;
                off += take;
            }
        }

        let mut depth_double = 0usize;
        while st.contains(&format!("{pfx}double_blocks.{depth_double}.img_attn.proj.weight")) {
            depth_double += 1;
        }
        let mut depth_single = 0usize;
        while st.contains(&format!("{pfx}single_blocks.{depth_single}.linear2.weight")) {
            depth_single += 1;
        }
        let total_blocks = depth_double + depth_single;
        if total_blocks == 0 {
            bail!("Flux checkpoint has 0 double/single blocks");
        }

        // Exact per-block byte capacities from checkpoint tensor metadata (eliminates SingleStreamBlock VMM over-padding!)
        let est_double_bytes = if depth_double > 0 {
            let mod_elems = if global_modulation { 0 } else { 12 * hidden_size * hidden_size };
            let attn_elems = 8 * hidden_size * hidden_size;
            let mlp_elems = if yak_mlp {
                let gu = st.meta(&format!("{pfx}double_blocks.0.img_mlp.gate_proj.weight"))?;
                let dn = st.meta(&format!("{pfx}double_blocks.0.img_mlp.down_proj.weight"))?;
                2 * (2 * gu.shape[0] * gu.shape[1] + dn.shape[0] * dn.shape[1])
            } else {
                let f1 = st.meta(&format!("{pfx}double_blocks.0.img_mlp.0.weight"))?;
                let f2 = st.meta(&format!("{pfx}double_blocks.0.img_mlp.2.weight"))?;
                2 * (f1.shape[0] * f1.shape[1] + f2.shape[0] * f2.shape[1])
            };
            (mod_elems + attn_elems + mlp_elems) * 2 + (4 << 20)
        } else {
            4 << 20
        };
        let est_single_bytes = if depth_single > 0 {
            let mod_elems = if global_modulation { 0 } else { 3 * hidden_size * hidden_size };
            let l1 = st.meta(&format!("{pfx}single_blocks.0.linear1.weight"))?;
            let l2 = st.meta(&format!("{pfx}single_blocks.0.linear2.weight"))?;
            (mod_elems + l1.shape[0] * l1.shape[1] + l2.shape[0] * l2.shape[1]) * 2 + (4 << 20)
        } else {
            4 << 20
        };
        let mut block_caps = Vec::with_capacity(total_blocks);
        for idx in 0..total_blocks {
            block_caps.push(if idx < depth_double {
                est_double_bytes
            } else {
                est_single_bytes
            });
        }
        // Reserve activation headroom (1.25 GiB if budget >= 4 GiB, else 25% of budget)
        let headroom = (1280 << 20).min(backend.vram_budget_bytes() / 3);

        let (blocks, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |idx, writer: &mut SliceBlobWriter<'_>| {
                if idx < depth_double {
                    Ok(FluxBlockSpec::Double(pack_double_block(
                        st,
                        pfx,
                        idx,
                        global_modulation,
                        mlp_silu_act,
                        yak_mlp,
                        writer,
                    )?))
                } else {
                    Ok(FluxBlockSpec::Single(pack_single_block(
                        st,
                        pfx,
                        idx - depth_double,
                        hidden_size,
                        global_modulation,
                        mlp_silu_act,
                        yak_mlp,
                        writer,
                    )?))
                }
            },
            |idx| {
                let cap_hint = if idx < depth_double {
                    est_double_bytes
                } else {
                    est_single_bytes
                };
                let mut b = BlobBuilder::with_capacity(cap_hint);
                let sp = if idx < depth_double {
                    FluxBlockSpec::Double(pack_double_block(
                        st,
                        pfx,
                        idx,
                        global_modulation,
                        mlp_silu_act,
                        yak_mlp,
                        &mut b,
                    )?)
                } else {
                    FluxBlockSpec::Single(pack_single_block(
                        st,
                        pfx,
                        idx - depth_double,
                        hidden_size,
                        global_modulation,
                        mlp_silu_act,
                        yak_mlp,
                        &mut b,
                    )?)
                };
                Ok((sp, b.finish_vec()))
            },
        )?;

        let mut max_mlp_in_dim = hidden_size * 4;
        let mut max_mlp_hidden_dim = hidden_size * 4;
        let mut has_int8 = false;
        let check_int8 = |ls: &LinearSpec| matches!(ls.encoding, LinearEncoding::Int8ConvRot { .. });
        for blk in &blocks {
            match blk {
                FluxBlockSpec::Double(db) => {
                    has_int8 |= check_int8(&db.img_qkv) || check_int8(&db.img_proj);
                    match &db.img_mlp {
                        FluxMlpSpec::Standard {
                            fc1,
                            mlp_hidden_dim,
                            ..
                        } => {
                            max_mlp_in_dim = max_mlp_in_dim.max(fc1.out_features);
                            max_mlp_hidden_dim = max_mlp_hidden_dim.max(*mlp_hidden_dim);
                        }
                        FluxMlpSpec::Yak {
                            gate_up,
                            mlp_hidden_dim,
                            ..
                        } => {
                            max_mlp_in_dim = max_mlp_in_dim.max(gate_up.out_features);
                            max_mlp_hidden_dim = max_mlp_hidden_dim.max(*mlp_hidden_dim);
                        }
                    }
                }
                FluxBlockSpec::Single(sb) => {
                    has_int8 |= check_int8(&sb.linear1) || check_int8(&sb.linear2);
                    max_mlp_in_dim = max_mlp_in_dim.max(sb.linear1.out_features.saturating_sub(3 * hidden_size));
                    max_mlp_hidden_dim = max_mlp_hidden_dim.max(sb.mlp_hidden_dim);
                }
            }
        }

        Ok(Self {
            backend: Arc::clone(backend),
            stem_head_vmm,
            in_channels,
            out_channels,
            patch_size,
            hidden_size,
            num_heads,
            head_dim,
            context_in_dim,
            vec_in_dim,
            guidance_embed,
            global_modulation,
            axes_dim,
            theta,
            txt_ids_dims,
            depth_double,
            depth_single,
            max_mlp_in_dim,
            max_mlp_hidden_dim,
            has_int8,
            img_in,
            txt_norm_off,
            txt_in,
            time_in,
            vector_in,
            guidance_in,
            global_double_mod_img,
            global_double_mod_txt,
            global_single_mod,
            final_adaln,
            final_linear,
            blocks,
            streamer,
            pe_vmm: None,
            pe_key: (0, 0, 0),
            scratch_vmm: None,
            scratch_cap: 0,
            warmed_sigs: HashSet::new(),
        })
    }

    pub fn in_channels(&self) -> usize {
        self.in_channels
    }

    pub fn out_channels(&self) -> usize {
        self.out_channels
    }

    pub fn patch_size(&self) -> usize {
        self.patch_size
    }

    pub fn context_in_dim(&self) -> usize {
        self.context_in_dim
    }

    pub fn vec_in_dim(&self) -> Option<usize> {
        self.vec_in_dim
    }

    pub fn has_guidance_embed(&self) -> bool {
        self.guidance_embed
    }

    pub fn num_resident_blocks(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn total_blocks(&self) -> usize {
        self.depth_double + self.depth_single
    }

    fn ensure_pe_table(&mut self, h_len: usize, w_len: usize, s_txt: usize) -> Result<*const f32> {
        if self.pe_key == (h_len, w_len, s_txt) && self.pe_vmm.is_some() {
            return Ok(self.pe_vmm.as_ref().unwrap().as_ptr() as *const f32);
        }
        let n_axes = self.axes_dim.len();
        let s_img = h_len * w_len;
        let s_tot = s_txt + s_img;
        let mut ids = vec![0.0f32; s_tot * n_axes];

        // 1. `txt_ids`: zeros except `txt_ids_dims` (`[3]` in Flux.2 -> `0 .. s_txt-1`)
        for &ax in &self.txt_ids_dims {
            if ax < n_axes {
                for t in 0..s_txt {
                    ids[t * n_axes + ax] = t as f32;
                }
            }
        }
        // 2. `img_ids`: axis 0 = 0, axis 1 = `0 .. h_len-1`, axis 2 = `0 .. w_len-1` (`flux/model.py:338-342`)
        for hp in 0..h_len {
            for wp in 0..w_len {
                let row = s_txt + hp * w_len + wp;
                if n_axes > 1 {
                    ids[row * n_axes + 1] = hp as f32;
                }
                if n_axes > 2 {
                    ids[row * n_axes + 2] = wp as f32;
                }
            }
        }

        let pe_f32 = build_comfy_embed_nd_2x2_f32(&ids, s_tot, &self.axes_dim, self.theta);
        let vmm = VmmAllocation::alloc(&self.backend, pe_f32.len() * 4)?;
        vmm.copy_from_host_async(0, bytemuck::cast_slice(&pe_f32), self.backend.compute_stream())?;
        self.backend.sync_compute()?;
        let ptr = vmm.as_ptr() as *const f32;
        self.pe_vmm = Some(vmm);
        self.pe_key = (h_len, w_len, s_txt);
        Ok(ptr)
    }

    fn ensure_scratch(&mut self, needed: usize) -> Result<*mut u8> {
        let aligned = (needed + 4095) & !4095;
        if self.scratch_cap < aligned {
            self.warmed_sigs.clear();
            self.scratch_vmm = None;
            let alloc = VmmAllocation::alloc(&self.backend, aligned)?;
            self.scratch_cap = aligned;
            self.scratch_vmm = Some(alloc);
        }
        Ok(self.scratch_vmm.as_ref().unwrap().as_ptr() as *mut u8)
    }

    unsafe fn run_mlp_embedder(
        backend: &CudaBackend,
        spec: &MlpEmbedderSpec,
        stem_base: *const c_void,
        in_bf16: *const c_void,
        tmp_bf16: *mut c_void,
        out_bf16: *mut c_void,
        add_to_out: bool,
        b: usize,
        lscratch: &LinearScratch,
    ) -> Result<()> {
        exec_linear(
            backend,
            &spec.in_layer,
            stem_base,
            in_bf16,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            tmp_bf16,
            lscratch,
        )?;
        dk_silu_bf16(
            tmp_bf16,
            tmp_bf16,
            (b * spec.in_layer.out_features) as i64,
            backend.compute_stream(),
        );
        exec_linear(
            backend,
            &spec.out_layer,
            stem_base,
            tmp_bf16,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            if add_to_out {
                EpilogueMode::AddResidual
            } else {
                EpilogueMode::None
            },
            if add_to_out {
                out_bf16
            } else {
                std::ptr::null_mut()
            },
            std::ptr::null(),
            std::ptr::null(),
            out_bf16,
            lscratch,
        )
    }

    /// Zero-copy GPU device-pointer forward pass for `Flux.1-dev`, `Flux.1-schnell`, and `Flux.2-Klein`.
    /// - `x_dev`: `[b, in_channels, h_orig, w_orig]` in `x_dtype`
    /// - `timesteps_host`: `[b]` (`ModelSamplingFlux` `sigma` in `[0..1]`)
    /// - `context_bf16_dev`: `[b, s_txt, context_in_dim]` (`BF16`)
    /// - `y_bf16_dev`: optional `[b, vec_in_dim]` (`BF16`, null if unused -> zeroed automatically!)
    /// - `guidance_host`: optional `[b]` (e.g. `&[3.5]` for `Flux.1-dev`, `None` for `Flux.1-schnell`)
    /// - `out_dev`: `[b, out_channels, h_orig, w_orig]` in `out_dtype`
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn forward_device(
        &mut self,
        x_dev: *const c_void,
        x_dtype: DType,
        timesteps_host: &[f32],
        context_bf16_dev: *const c_void,
        s_txt: usize,
        y_bf16_dev: *const c_void,
        guidance_host: Option<&[f32]>,
        out_dev: *mut c_void,
        out_dtype: DType,
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<()> {
        let p = self.patch_size;
        let h_len = (h_orig + (p / 2)) / p;
        let w_len = (w_orig + (p / 2)) / p;
        let s_img = h_len * w_len;
        let s_tot = s_txt + s_img;
        let d = self.hidden_size;
        let rot_pairs = self.head_dim / 2;

        let pe_ptr = self.ensure_pe_table(h_len, w_len, s_txt)?;
        let align = |v: usize| (v + 255) & !255;

        let max_rows = b * s_tot;
        let lin1_width = 3 * d + self.max_mlp_in_dim;
        let lin2_in_width = d + self.max_mlp_hidden_dim;

        let mut cur = 0usize;
        let off_joint_x = cur;
        cur += align(b * s_tot * d * 2);
        let off_txt_sep = cur;
        cur += if b > 1 { align(b * s_txt * d * 2) } else { 0 };
        let off_img_sep = cur;
        cur += if b > 1 { align(b * s_img * d * 2) } else { 0 };

        let off_patch_in = cur;
        cur += align(b * s_img * self.img_in.in_features * 2);
        let off_vec = cur;
        cur += align(b * d * 2);
        let off_silu_vec = cur;
        cur += align(b * d * 2);
        let off_t_sin = cur;
        cur += align(b * 256 * 2);
        let off_g_sin = cur;
        cur += align(b * 256 * 2);
        let off_y_zero = cur;
        cur += align(b * self.vec_in_dim.unwrap_or(256) * 2);

        let off_mod_img = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_txt = cur;
        cur += align(b * 6 * d * 2);
        let off_mod_single = cur;
        cur += align(b * 3 * d * 2);

        let off_norm_buf = cur;
        cur += align(max_rows * d * 2);
        let off_lin1_out = cur; // [max_rows, 3*d + max_mlp_in_dim] (also serves as qkv / mlp_fc1!)
        cur += align(max_rows * lin1_width * 2);
        let off_cat_buf = cur; // [max_rows, d + max_mlp_hidden_dim] (also serves as attn_out / mlp_act!)
        cur += align(max_rows * lin2_in_width * 2);
        let off_joint_q = cur;
        cur += align(max_rows * d * 2);
        let off_joint_k = cur;
        cur += align(max_rows * d * 2);
        let off_joint_v = cur;
        cur += align(max_rows * d * 2);
        let off_proj_out = cur;
        cur += align(max_rows * self.final_linear.out_features.max(d) * 2);

        // `LinearScratch` (allocated compactly when BF16, full INT8 workspace if `has_int8`!)
        let max_k = lin2_in_width.max(self.context_in_dim);
        let max_n = lin1_width;
        let off_q_i8 = cur;
        cur += if self.has_int8 { align(max_rows * max_k) } else { 4096 };
        let off_row_sc = cur;
        cur += if self.has_int8 { align(max_rows * 4) } else { 4096 };
        let off_c_i32 = cur;
        cur += if self.has_int8 { align((max_rows * max_n * 4).max(32 << 20)) } else { 4096 };
        let off_act_buf = cur;
        cur += align(max_rows * max_k.max(d) * 2);

        let s_base = self.ensure_scratch(cur)?;
        let stem_base = self.stem_head_vmm.as_ptr();
        let stream = self.backend.compute_stream();

        let lscratch = LinearScratch {
            q_act_i8: s_base.add(off_q_i8) as *mut i8,
            row_scales: s_base.add(off_row_sc) as *mut f32,
            c_i32: s_base.add(off_c_i32) as *mut i32,
            act_buf: s_base.add(off_act_buf) as *mut c_void,
        };

        // 1. Patchify `x_dev` `[B, C_in, 1, H, W]` -> `patch_in` `[B, S_img, C_in * P * P]` -> `img_in`!
        let in_code = match x_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_patchify_3d_to_bf16(
            x_dev,
            s_base.add(off_patch_in) as *mut c_void,
            b as i32,
            self.in_channels as i32,
            1,
            h_orig as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            in_code,
            stream,
        );

        // For `b == 1`, `txt_buf` and `img_buf` live directly inside `joint_x` (`[S_txt; S_img]`, zero transition copy!)
        let txt_buf = if b == 1 {
            s_base.add(off_joint_x) as *mut c_void
        } else {
            s_base.add(off_txt_sep) as *mut c_void
        };
        let img_buf = if b == 1 {
            s_base.add(off_joint_x + s_txt * d * 2) as *mut c_void
        } else {
            s_base.add(off_img_sep) as *mut c_void
        };

        exec_linear(
            &self.backend,
            &self.img_in,
            stem_base,
            s_base.add(off_patch_in) as *const c_void,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            img_buf,
            &lscratch,
        )?;

        // 2. `txt_norm` (optional) + `txt_in`
        let txt_src = if let Some(tn_off) = self.txt_norm_off {
            dk_rms_norm_bf16(
                context_bf16_dev,
                (stem_base as *const u8).add(tn_off) as *const c_void,
                s_base.add(off_norm_buf) as *mut c_void,
                (b * s_txt) as i64,
                self.context_in_dim as i64,
                FLUX_QK_RMS_EPS,
                0,
                stream,
            );
            s_base.add(off_norm_buf) as *const c_void
        } else {
            context_bf16_dev
        };
        exec_linear(
            &self.backend,
            &self.txt_in,
            stem_base,
            txt_src,
            b * s_txt,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            txt_buf,
            &lscratch,
        )?;

        // 3. `vec = time_in(t_sin) + guidance_in(g_sin) + vector_in(y)` -> `silu_vec = silu(vec)`
        let mut t_vec = Vec::with_capacity(b);
        for bi in 0..b {
            t_vec.push(timesteps_host[bi.min(timesteps_host.len() - 1)]);
        }
        let t_sin_bf16 = build_flux_timestep_embedding_bf16(&t_vec, 256, 1000.0);
        self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
            off_t_sin,
            bytemuck::cast_slice(&t_sin_bf16),
            stream,
        )?;
        Self::run_mlp_embedder(
            &self.backend,
            &self.time_in,
            stem_base,
            s_base.add(off_t_sin) as *const c_void,
            s_base.add(off_silu_vec) as *mut c_void,
            s_base.add(off_vec) as *mut c_void,
            false,
            b,
            &lscratch,
        )?;

        if let (Some(g_spec), Some(g_slice)) = (&self.guidance_in, guidance_host) {
            if !g_slice.is_empty() {
                let mut gv = Vec::with_capacity(b);
                for bi in 0..b {
                    gv.push(g_slice[bi.min(g_slice.len() - 1)]);
                }
                let g_sin_bf16 = build_flux_timestep_embedding_bf16(&gv, 256, 1000.0);
                self.scratch_vmm.as_ref().unwrap().copy_from_host_async(
                    off_g_sin,
                    bytemuck::cast_slice(&g_sin_bf16),
                    stream,
                )?;
                Self::run_mlp_embedder(
                    &self.backend,
                    g_spec,
                    stem_base,
                    s_base.add(off_g_sin) as *const c_void,
                    s_base.add(off_silu_vec) as *mut c_void,
                    s_base.add(off_vec) as *mut c_void,
                    true,
                    b,
                    &lscratch,
                )?;
            }
        }

        if let (Some(v_spec), Some(v_dim)) = (&self.vector_in, self.vec_in_dim) {
            let y_eff = if y_bf16_dev.is_null() {
                dinkster_hal::memset_async(
                    s_base.add(off_y_zero) as *mut c_void,
                    0,
                    b * v_dim * 2,
                    stream,
                )?;
                s_base.add(off_y_zero) as *const c_void
            } else {
                y_bf16_dev
            };
            Self::run_mlp_embedder(
                &self.backend,
                v_spec,
                stem_base,
                y_eff,
                s_base.add(off_silu_vec) as *mut c_void,
                s_base.add(off_vec) as *mut c_void,
                true,
                b,
                &lscratch,
            )?;
        }

        // Precompute `silu(vec)` ONCE for all 57 blocks + `final_layer`!
        dk_silu_bf16(
            s_base.add(off_vec) as *const c_void,
            s_base.add(off_silu_vec) as *mut c_void,
            (b * d) as i64,
            stream,
        );

        // If `global_modulation` (Flux.2), compute shared modulations once outside the block loop!
        if self.global_modulation {
            if let Some(gm_i) = &self.global_double_mod_img {
                exec_linear(
                    &self.backend,
                    gm_i,
                    stem_base,
                    s_base.add(off_silu_vec) as *const c_void,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_mod_img) as *mut c_void,
                    &lscratch,
                )?;
            }
            if let Some(gm_t) = &self.global_double_mod_txt {
                exec_linear(
                    &self.backend,
                    gm_t,
                    stem_base,
                    s_base.add(off_silu_vec) as *const c_void,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_mod_txt) as *mut c_void,
                    &lscratch,
                )?;
            }
            if let Some(gm_s) = &self.global_single_mod {
                exec_linear(
                    &self.backend,
                    gm_s,
                    stem_base,
                    s_base.add(off_silu_vec) as *const c_void,
                    b,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    s_base.add(off_mod_single) as *mut c_void,
                    &lscratch,
                )?;
            }
        }

        // 4. Stream / Replay all `depth_double + depth_single` blocks on `BlockStreamer`!
        let sig = ((b as u64) << 44)
            | ((s_txt as u64) << 28)
            | ((h_len as u64) << 14)
            | (w_len as u64);
        let graph_sig = if self.warmed_sigs.contains(&sig) {
            Some(sig)
        } else {
            None
        };

        let blocks_ref = &self.blocks;
        let depth_double = self.depth_double;
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        let pe_txt_ptr = pe_ptr;
        let pe_img_ptr = pe_ptr.add(s_txt * rot_pairs * 4);

        let joint_x_ptr = s_base.add(off_joint_x) as *mut c_void;
        let silu_vec_ptr = s_base.add(off_silu_vec) as *const c_void;
        let mod_img_ptr = s_base.add(off_mod_img);
        let mod_txt_ptr = s_base.add(off_mod_txt);
        let mod_single_ptr = s_base.add(off_mod_single);
        let norm_buf_ptr = s_base.add(off_norm_buf) as *mut c_void;
        let lin1_out_ptr = s_base.add(off_lin1_out);
        let cat_buf_ptr = s_base.add(off_cat_buf);
        let joint_q_ptr = s_base.add(off_joint_q);
        let joint_k_ptr = s_base.add(off_joint_k);
        let joint_v_ptr = s_base.add(off_joint_v);
        let proj_out_ptr = s_base.add(off_proj_out) as *mut c_void;

        self.streamer.run_all(graph_sig, |block_idx, blk_gpu_ptr, be| {
            let b_stream = be.compute_stream();
            let blk_u8 = blk_gpu_ptr as *const u8;

            if block_idx == depth_double && b > 1 {
                // Pack `txt_buf` `[B, S_txt, D]` and `img_buf` `[B, S_img, D]` into `joint_x` `[B, S_tot, D]`
                dk_copy_2d_strided_bf16(
                    txt_buf,
                    (s_txt * d) as i64,
                    d as i64,
                    joint_x_ptr,
                    (s_tot * d) as i64,
                    d as i64,
                    b as i32,
                    s_txt as i32,
                    d as i32,
                    b_stream,
                );
                dk_copy_2d_strided_bf16(
                    img_buf,
                    (s_img * d) as i64,
                    d as i64,
                    (joint_x_ptr as *mut u8).add(s_txt * d * 2) as *mut c_void,
                    (s_tot * d) as i64,
                    d as i64,
                    b as i32,
                    s_img as i32,
                    d as i32,
                    b_stream,
                );
            }

            match &blocks_ref[block_idx] {
                FluxBlockSpec::Double(db) => {
                    if let Some(im_spec) = &db.img_mod {
                        exec_linear(
                            be,
                            im_spec,
                            blk_gpu_ptr,
                            silu_vec_ptr,
                            b,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            mod_img_ptr as *mut c_void,
                            &lscratch,
                        )?;
                    }
                    if let Some(tm_spec) = &db.txt_mod {
                        exec_linear(
                            be,
                            tm_spec,
                            blk_gpu_ptr,
                            silu_vec_ptr,
                            b,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            mod_txt_ptr as *mut c_void,
                            &lscratch,
                        )?;
                    }

                    // `mod` layout per batch item: `[shift1, scale1, gate1, shift2, scale2, gate2]` (stride = `6 * d`)
                    let mod6_b_stride = (6 * d) as i64;
                    let img_sh1 = mod_img_ptr as *const c_void;
                    let img_sc1 = mod_img_ptr.add(d * 2) as *const c_void;
                    let img_gt1 = mod_img_ptr.add(2 * d * 2) as *const c_void;
                    let img_sh2 = mod_img_ptr.add(3 * d * 2) as *const c_void;
                    let img_sc2 = mod_img_ptr.add(4 * d * 2) as *const c_void;
                    let img_gt2 = mod_img_ptr.add(5 * d * 2) as *const c_void;

                    let txt_sh1 = mod_txt_ptr as *const c_void;
                    let txt_sc1 = mod_txt_ptr.add(d * 2) as *const c_void;
                    let txt_gt1 = mod_txt_ptr.add(2 * d * 2) as *const c_void;
                    let txt_sh2 = mod_txt_ptr.add(3 * d * 2) as *const c_void;
                    let txt_sc2 = mod_txt_ptr.add(4 * d * 2) as *const c_void;
                    let txt_gt2 = mod_txt_ptr.add(5 * d * 2) as *const c_void;

                    // 1a. Image QKV -> scatter directly into `joint_{q,k,v}[:, s_txt..s_tot]`!
                    dk_layernorm_adaln_bf16(
                        img_buf,
                        std::ptr::null(),
                        std::ptr::null(),
                        img_sh1,
                        mod6_b_stride,
                        0,
                        img_sc1,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_buf_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        FLUX_LN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.img_qkv,
                        blk_gpu_ptr,
                        norm_buf_ptr,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        lin1_out_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    let qkv_s_stride = (3 * d) as i64;
                    let img_qkv_b_stride = (s_img * 3 * d) as i64;
                    let joint_b_stride = (s_tot * d) as i64;
                    let img_joint_byte_off = s_txt * d * 2;

                    dk_rms_rope_2x2_strided_bf16(
                        lin1_out_ptr as *const c_void,
                        img_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(db.img_q_norm_off) as *const c_void,
                        pe_img_ptr,
                        1,
                        rot_pairs as i32,
                        joint_q_ptr.add(img_joint_byte_off) as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );
                    dk_rms_rope_2x2_strided_bf16(
                        lin1_out_ptr.add(d * 2) as *const c_void,
                        img_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(db.img_k_norm_off) as *const c_void,
                        pe_img_ptr,
                        1,
                        rot_pairs as i32,
                        joint_k_ptr.add(img_joint_byte_off) as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );
                    dk_copy_2d_strided_bf16(
                        lin1_out_ptr.add(2 * d * 2) as *const c_void,
                        img_qkv_b_stride,
                        qkv_s_stride,
                        joint_v_ptr.add(img_joint_byte_off) as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );

                    // 1b. Text QKV -> scatter directly into `joint_{q,k,v}[:, 0..s_txt]`!
                    dk_layernorm_adaln_bf16(
                        txt_buf,
                        std::ptr::null(),
                        std::ptr::null(),
                        txt_sh1,
                        mod6_b_stride,
                        0,
                        txt_sc1,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_buf_ptr,
                        b as i32,
                        s_txt as i32,
                        d as i32,
                        FLUX_LN_EPS,
                        b_stream,
                    );
                    exec_linear(
                        be,
                        &db.txt_qkv,
                        blk_gpu_ptr,
                        norm_buf_ptr,
                        b * s_txt,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        lin1_out_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    let txt_qkv_b_stride = (s_txt * 3 * d) as i64;
                    dk_rms_rope_2x2_strided_bf16(
                        lin1_out_ptr as *const c_void,
                        txt_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(db.txt_q_norm_off) as *const c_void,
                        pe_txt_ptr,
                        1,
                        rot_pairs as i32,
                        joint_q_ptr as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_txt as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );
                    dk_rms_rope_2x2_strided_bf16(
                        lin1_out_ptr.add(d * 2) as *const c_void,
                        txt_qkv_b_stride,
                        qkv_s_stride,
                        blk_u8.add(db.txt_k_norm_off) as *const c_void,
                        pe_txt_ptr,
                        1,
                        rot_pairs as i32,
                        joint_k_ptr as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_txt as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );
                    dk_copy_2d_strided_bf16(
                        lin1_out_ptr.add(2 * d * 2) as *const c_void,
                        txt_qkv_b_stride,
                        qkv_s_stride,
                        joint_v_ptr as *mut c_void,
                        joint_b_stride,
                        d as i64,
                        b as i32,
                        s_txt as i32,
                        d as i32,
                        b_stream,
                    );

                    // 1c. Joint CuTe FlashAttention-2 `[B, S_txt + S_img, H, head_dim]`!
                    flash_attn_bf16_checked(
                        joint_q_ptr as *const c_void,
                        s_tot * d,
                        d,
                        joint_k_ptr as *const c_void,
                        s_tot * d,
                        d,
                        joint_v_ptr as *const c_void,
                        s_tot * d,
                        d,
                        cat_buf_ptr as *mut c_void,
                        b,
                        s_tot,
                        s_tot,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;

                    // 1d. Split `txt_attn` & `img_attn` (zero-copy pointers when `b == 1`!) -> proj + gated residual
                    let (txt_attn_src, img_attn_src) = if b == 1 {
                        (
                            cat_buf_ptr as *const c_void,
                            cat_buf_ptr.add(img_joint_byte_off) as *const c_void,
                        )
                    } else {
                        dk_copy_2d_strided_bf16(
                            cat_buf_ptr as *const c_void,
                            joint_b_stride,
                            d as i64,
                            joint_q_ptr as *mut c_void,
                            (s_txt * d) as i64,
                            d as i64,
                            b as i32,
                            s_txt as i32,
                            d as i32,
                            b_stream,
                        );
                        dk_copy_2d_strided_bf16(
                            cat_buf_ptr.add(img_joint_byte_off) as *const c_void,
                            joint_b_stride,
                            d as i64,
                            joint_k_ptr as *mut c_void,
                            (s_img * d) as i64,
                            d as i64,
                            b as i32,
                            s_img as i32,
                            d as i32,
                            b_stream,
                        );
                        (joint_q_ptr as *const c_void, joint_k_ptr as *const c_void)
                    };

                    // Image & Text attention projections consume `cat_buf_ptr` FIRST, freeing `cat_buf_ptr` (`[max_rows, d + max_mlp_hidden]`)
                    // to serve cleanly as `act_mid_buf` for both `img_mlp` and `txt_mlp`!
                    exec_linear(
                        be,
                        &db.img_proj,
                        blk_gpu_ptr,
                        img_attn_src,
                        b * s_img,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        proj_out_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        img_buf,
                        proj_out_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        img_gt1,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );

                    exec_linear(
                        be,
                        &db.txt_proj,
                        blk_gpu_ptr,
                        txt_attn_src,
                        b * s_txt,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        proj_out_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        txt_buf,
                        proj_out_ptr,
                        (s_txt * d) as i64,
                        d as i64,
                        txt_gt1,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_txt as i32,
                        d as i32,
                        b_stream,
                    );

                    // Image MLP
                    dk_layernorm_adaln_bf16(
                        img_buf,
                        std::ptr::null(),
                        std::ptr::null(),
                        img_sh2,
                        mod6_b_stride,
                        0,
                        img_sc2,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_buf_ptr,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        FLUX_LN_EPS,
                        b_stream,
                    );
                    Self::exec_flux_mlp(
                        be,
                        &db.img_mlp,
                        blk_gpu_ptr,
                        norm_buf_ptr,
                        lin1_out_ptr as *mut c_void,
                        cat_buf_ptr as *mut c_void,
                        proj_out_ptr,
                        b * s_img,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        img_buf,
                        proj_out_ptr,
                        (s_img * d) as i64,
                        d as i64,
                        img_gt2,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_img as i32,
                        d as i32,
                        b_stream,
                    );

                    // Text MLP
                    dk_layernorm_adaln_bf16(
                        txt_buf,
                        std::ptr::null(),
                        std::ptr::null(),
                        txt_sh2,
                        mod6_b_stride,
                        0,
                        txt_sc2,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_buf_ptr,
                        b as i32,
                        s_txt as i32,
                        d as i32,
                        FLUX_LN_EPS,
                        b_stream,
                    );
                    Self::exec_flux_mlp(
                        be,
                        &db.txt_mlp,
                        blk_gpu_ptr,
                        norm_buf_ptr,
                        lin1_out_ptr as *mut c_void,
                        cat_buf_ptr as *mut c_void,
                        proj_out_ptr,
                        b * s_txt,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        txt_buf,
                        proj_out_ptr,
                        (s_txt * d) as i64,
                        d as i64,
                        txt_gt2,
                        mod6_b_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_txt as i32,
                        d as i32,
                        b_stream,
                    );
                    Ok(())
                }
                FluxBlockSpec::Single(sb) => {
                    if let Some(sm_spec) = &sb.modulation {
                        exec_linear(
                            be,
                            sm_spec,
                            blk_gpu_ptr,
                            silu_vec_ptr,
                            b,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            1e-6,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            mod_single_ptr as *mut c_void,
                            &lscratch,
                        )?;
                    }
                    let mod3_b_stride = (3 * d) as i64;
                    let s_sh = mod_single_ptr as *const c_void;
                    let s_sc = mod_single_ptr.add(d * 2) as *const c_void;
                    let s_gt = mod_single_ptr.add(2 * d * 2) as *const c_void;

                    dk_layernorm_adaln_bf16(
                        joint_x_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        s_sh,
                        mod3_b_stride,
                        0,
                        s_sc,
                        mod3_b_stride,
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                        1,
                        norm_buf_ptr,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        FLUX_LN_EPS,
                        b_stream,
                    );

                    // `linear1` -> `[B, S_tot, 3*d + mlp_in_dim]`
                    exec_linear(
                        be,
                        &sb.linear1,
                        blk_gpu_ptr,
                        norm_buf_ptr,
                        b * s_tot,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        lin1_out_ptr as *mut c_void,
                        &lscratch,
                    )?;
                    let l1_s_stride = sb.linear1.out_features;
                    let l1_b_stride = s_tot * l1_s_stride;
                    let cat_s_stride = d + sb.mlp_hidden_dim;
                    let cat_b_stride = s_tot * cat_s_stride;

                    // Strided Q & K RMSNorm + 2x2 RoPE directly from `lin1_out`!
                    dk_rms_rope_2x2_strided_bf16(
                        lin1_out_ptr as *const c_void,
                        l1_b_stride as i64,
                        l1_s_stride as i64,
                        blk_u8.add(sb.q_norm_off) as *const c_void,
                        pe_txt_ptr,
                        1,
                        rot_pairs as i32,
                        joint_q_ptr as *mut c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        b as i32,
                        s_tot as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );
                    dk_rms_rope_2x2_strided_bf16(
                        lin1_out_ptr.add(d * 2) as *const c_void,
                        l1_b_stride as i64,
                        l1_s_stride as i64,
                        blk_u8.add(sb.k_norm_off) as *const c_void,
                        pe_txt_ptr,
                        1,
                        rot_pairs as i32,
                        joint_k_ptr as *mut c_void,
                        (s_tot * d) as i64,
                        d as i64,
                        b as i32,
                        s_tot as i32,
                        num_heads as i32,
                        head_dim as i32,
                        1,
                        FLUX_QK_RMS_EPS,
                        b_stream,
                    );

                    // CuTe FA2 reads `V` strided directly from `lin1_out + 2*d` AND writes `attn`
                    // strided directly into `cat_buf[:, :, 0..d]` (ZERO `torch.split` AND ZERO `torch.cat`!)
                    flash_attn_bf16_strided_out_checked(
                        joint_q_ptr as *const c_void,
                        s_tot * d,
                        d,
                        joint_k_ptr as *const c_void,
                        s_tot * d,
                        d,
                        lin1_out_ptr.add(2 * d * 2) as *const c_void,
                        l1_b_stride,
                        l1_s_stride,
                        cat_buf_ptr as *mut c_void,
                        cat_b_stride,
                        cat_s_stride,
                        b,
                        s_tot,
                        s_tot,
                        num_heads,
                        num_heads,
                        head_dim,
                        false,
                        b_stream,
                    )?;

                    // Strided MLP activation reads `lin1_out + 3*d` and writes directly into `cat_buf[:, :, d..d+mlp_hidden]`!
                    dk_flux_mlp_act_strided_bf16(
                        lin1_out_ptr.add(3 * d * 2) as *const c_void,
                        l1_s_stride as i64,
                        cat_buf_ptr.add(d * 2) as *mut c_void,
                        cat_s_stride as i64,
                        (b * s_tot) as i64,
                        sb.mlp_hidden_dim as i32,
                        sb.act_type,
                        b_stream,
                    );

                    exec_linear(
                        be,
                        &sb.linear2,
                        blk_gpu_ptr,
                        cat_buf_ptr as *const c_void,
                        b * s_tot,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        proj_out_ptr,
                        &lscratch,
                    )?;
                    dk_gated_residual_adaln_bf16(
                        joint_x_ptr,
                        proj_out_ptr,
                        (s_tot * d) as i64,
                        d as i64,
                        s_gt,
                        mod3_b_stride,
                        0,
                        std::ptr::null(),
                        1,
                        b as i32,
                        s_tot as i32,
                        d as i32,
                        b_stream,
                    );
                    Ok(())
                }
            }
        })?;

        self.warmed_sigs.insert(sig);

        // 5. Extract `img = joint_x[:, s_txt:, :]` -> `final_layer` -> `unpatchify`!
        let final_img_src = if b == 1 {
            s_base.add(off_joint_x + s_txt * d * 2) as *const c_void
        } else {
            dk_copy_2d_strided_bf16(
                s_base.add(off_joint_x + s_txt * d * 2) as *const c_void,
                (s_tot * d) as i64,
                d as i64,
                s_base.add(off_img_sep) as *mut c_void,
                (s_img * d) as i64,
                d as i64,
                b as i32,
                s_img as i32,
                d as i32,
                stream,
            );
            s_base.add(off_img_sep) as *const c_void
        };

        // `final_layer`: `shift, scale = adaLN_modulation(silu(vec)).chunk(2, dim=-1)`
        exec_linear(
            &self.backend,
            &self.final_adaln,
            stem_base,
            silu_vec_ptr,
            b,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mod_single_ptr as *mut c_void,
            &lscratch,
        )?;
        dk_layernorm_adaln_bf16(
            final_img_src,
            std::ptr::null(),
            std::ptr::null(),
            mod_single_ptr as *const c_void,
            (2 * d) as i64,
            0,
            mod_single_ptr.add(d * 2) as *const c_void,
            (2 * d) as i64,
            0,
            std::ptr::null(),
            std::ptr::null(),
            1,
            norm_buf_ptr,
            b as i32,
            s_img as i32,
            d as i32,
            FLUX_LN_EPS,
            stream,
        );
        exec_linear(
            &self.backend,
            &self.final_linear,
            stem_base,
            norm_buf_ptr,
            b * s_img,
            DType::BF16,
            InputAct::None,
            std::ptr::null(),
            1e-6,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            proj_out_ptr,
            &lscratch,
        )?;

        let out_code = match out_dtype {
            DType::BF16 => 1,
            DType::F16 => 2,
            _ => 0,
        };
        dk_unpatchify_3d_from_bf16(
            proj_out_ptr,
            (s_img * self.final_linear.out_features) as i64,
            out_dev,
            b as i32,
            self.out_channels as i32,
            1,
            h_orig as i32,
            w_orig as i32,
            1,
            p as i32,
            p as i32,
            0, // Flux `(c, ph, pw)` order
            out_code,
            stream,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_flux_mlp(
        be: &CudaBackend,
        mlp: &FluxMlpSpec,
        blk_gpu_ptr: *const c_void,
        x_in: *const c_void,
        fc1_buf: *mut c_void,
        act_mid_buf: *mut c_void,
        out_buf: *mut c_void,
        rows: usize,
        lscratch: &LinearScratch,
    ) -> Result<()> {
        match mlp {
            FluxMlpSpec::Standard {
                fc1,
                fc2,
                mlp_hidden_dim,
                act_type,
            } => {
                exec_linear(
                    be,
                    fc1,
                    blk_gpu_ptr,
                    x_in,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    fc1_buf,
                    lscratch,
                )?;
                if *act_type == 0 {
                    // Fused InputAct::GeluTanh directly inside `exec_linear` (incl. INT8 convrot64!)
                    exec_linear(
                        be,
                        fc2,
                        blk_gpu_ptr,
                        fc1_buf,
                        rows,
                        DType::BF16,
                        InputAct::GeluTanh,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        out_buf,
                        lscratch,
                    )
                } else {
                    dk_flux_mlp_act_strided_bf16(
                        fc1_buf,
                        fc1.out_features as i64,
                        act_mid_buf,
                        *mlp_hidden_dim as i64,
                        rows as i64,
                        *mlp_hidden_dim as i32,
                        *act_type,
                        be.compute_stream(),
                    );
                    exec_linear(
                        be,
                        fc2,
                        blk_gpu_ptr,
                        act_mid_buf,
                        rows,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        out_buf,
                        lscratch,
                    )
                }
            }
            FluxMlpSpec::Yak {
                gate_up,
                down,
                mlp_hidden_dim,
            } => {
                exec_linear(
                    be,
                    gate_up,
                    blk_gpu_ptr,
                    x_in,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    fc1_buf,
                    lscratch,
                )?;
                dk_flux_mlp_act_strided_bf16(
                    fc1_buf,
                    gate_up.out_features as i64,
                    act_mid_buf,
                    *mlp_hidden_dim as i64,
                    rows as i64,
                    *mlp_hidden_dim as i32,
                    2,
                    be.compute_stream(),
                );
                exec_linear(
                    be,
                    down,
                    blk_gpu_ptr,
                    act_mid_buf,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    1e-6,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    out_buf,
                    lscratch,
                )
            }
        }
    }

    /// Host convenience method for CLI / Rust tests.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_host_f32(
        &mut self,
        x_nchw: &[f32],
        timesteps: &[f32],
        context_f32: &[f32],
        s_txt: usize,
        y_f32: Option<&[f32]>,
        guidance: Option<&[f32]>,
        b: usize,
        h_orig: usize,
        w_orig: usize,
    ) -> Result<Vec<f32>> {
        let stream = self.backend.compute_stream();
        let x_vmm = VmmAllocation::alloc(&self.backend, x_nchw.len() * 4)?;
        x_vmm.copy_from_host_async(0, bytemuck::cast_slice(x_nchw), stream)?;

        let ctx_bf16: Vec<bf16> = context_f32.iter().map(|&v| bf16::from_f32(v)).collect();
        let ctx_vmm = VmmAllocation::alloc(&self.backend, ctx_bf16.len() * 2)?;
        ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;

        let y_vmm_opt = if let Some(ys) = y_f32 {
            let yb: Vec<bf16> = ys.iter().map(|&v| bf16::from_f32(v)).collect();
            let yv = VmmAllocation::alloc(&self.backend, yb.len() * 2)?;
            yv.copy_from_host_async(0, bytemuck::cast_slice(&yb), stream)?;
            Some(yv)
        } else {
            None
        };
        let y_ptr = y_vmm_opt
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null());

        let out_elems = b * self.out_channels * h_orig * w_orig;
        let out_vmm = VmmAllocation::alloc(&self.backend, out_elems * 4)?;

        unsafe {
            self.forward_device(
                x_vmm.as_ptr(),
                DType::F32,
                timesteps,
                ctx_vmm.as_ptr(),
                s_txt,
                y_ptr,
                guidance,
                out_vmm.ptr_offset(0),
                DType::F32,
                b,
                h_orig,
                w_orig,
            )?;
        }

        let mut out = vec![0.0f32; out_elems];
        out_vmm.copy_to_host_async(0, bytemuck::cast_slice_mut(&mut out), stream)?;
        self.backend.sync_compute()?;
        Ok(out)
    }
}
