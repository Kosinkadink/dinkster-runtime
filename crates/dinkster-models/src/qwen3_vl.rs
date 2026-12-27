//! Qwen3 and Qwen3-VL text conditioning. `Qwen3VlPrefixCache` retains the hidden
//! states, keys and values of a shared prompt prefix so only its suffix needs encoding.

use anyhow::{bail, Context, Result};
use dinkster_hal::multigpu::{MultiGpuCommClique, RankPassGuard, RankRendezvous};
use dinkster_hal::{BackendKind, ComputeBackend, CudaBackend, DType, ManagedWorkspace};
use dinkster_kernels::{
    dk_add_inplace_bf16, dk_add_inplace_f32, dk_cast_bf16_to_f32, dk_cast_f16_to_f32,
    dk_cast_f32_to_f16, dk_kv_cache_write_prefill_bf16, dk_qk_rms_rope_split_half_bf16,
    dk_qk_rms_rope_split_half_f32_w16, flash_attn_bf16_checked, flash_attn_f16_checked,
    EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::{
    estimate_sharded_linear_bytes, exec_linear, exec_linear_row_tp, prewarm_linear_row_tp,
    linear_f32_acts_scratch_bytes, linear_runs_over_f32_activations, p2p_handoff_bf16_activation,
    pack_linear_sharded, prewarm_linear, ProjectionGroup,
    BlobSink, BlockStreamer, ExecutionContext, LinearScratch, LinearShardMode, LinearSpec,
    TpShardConfig,
};
use dinkster_safetensors::{QuantSpec, SafetensorsFile};
use half::{bf16, f16};
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

const RMS_EPS: f32 = 1e-6;
const PAD_TOKEN_ID: i64 = 151643;

pub struct MiniMaxTokenizer {
    inner: Tokenizer,
}

impl MiniMaxTokenizer {
    pub fn from_file(tokenizer_json: impl AsRef<Path>) -> Result<Self> {
        let inner = Tokenizer::from_file(tokenizer_json.as_ref()).map_err(|e| {
            anyhow::anyhow!(
                "Failed to load tokenizer {}: {e}",
                tokenizer_json.as_ref().display()
            )
        })?;
        Ok(Self { inner })
    }

    /// Encodes raw T2VA / T2I prompt without chat template (matching `MiniMaxH3Tokenizer.tokenize_with_weights`).
    pub fn encode_t2va(&self, prompt: &str) -> Result<(Vec<i64>, Vec<i64>)> {
        let mut ids: Vec<i64> = if prompt.is_empty() {
            vec![PAD_TOKEN_ID]
        } else {
            let enc = self
                .inner
                .encode(prompt, false)
                .map_err(|e| anyhow::anyhow!("Tokenizer encode failed: {e}"))?;
            enc.get_ids().iter().map(|&u| u as i64).collect()
        };
        if ids.is_empty() {
            ids.push(PAD_TOKEN_ID);
        }
        let tags = vec![1i64; ids.len()];
        Ok((ids, tags))
    }
}

#[derive(Debug, Clone)]
pub struct QwenEncoderArch {
    pub key_prefix: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub has_qk_norm: bool,
    pub rope_theta: f32,
    /// Multiply FP8 weights as BF16 without rounding the activations to FP8, as ComfyUI
    /// does unless its FP8 matrix option is on.
    pub full_precision_fp8: bool,
}

fn block_projections(st: &SafetensorsFile, pfx: &str, hidden: usize) -> Result<(ProjectionGroup, ProjectionGroup)> {
    let qkv = ProjectionGroup::resolve(st, &format!("{pfx}.self_attn"), "qkv_proj",
        &["q_proj", "k_proj", "v_proj"], "o_proj", hidden)?;
    let gate_up = ProjectionGroup::resolve(st, &format!("{pfx}.mlp"), "gate_up_proj",
        &["gate_proj", "up_proj"], "down_proj", hidden)?;
    Ok((qkv, gate_up))
}

impl QwenEncoderArch {
    pub fn detect(st: &SafetensorsFile) -> Result<Self> {
        let key_prefix = if st.contains("model.embed_tokens.weight") {
            "model.".to_string()
        } else if st.contains("language_model.model.embed_tokens.weight") {
            "language_model.model.".to_string()
        } else if st.contains("embed_tokens.weight") {
            String::new()
        } else {
            bail!(
                "Could not find `embed_tokens.weight` in {}",
                st.path().display()
            );
        };
        let (vocab_size, hidden_size) =
            st.linear_logical_shape(&format!("{key_prefix}embed_tokens"))?;
        let layers = format!("{key_prefix}layers.");
        let num_layers = st.tensor_names().filter_map(|key| {
            key.strip_prefix(&layers)?.split_once('.')?.0.parse::<usize>().ok()
        }).max().and_then(|i| i.checked_add(1)).context("No encoder layers")?;
        let (qkv, gate_up) = block_projections(st, &format!("{layers}0"), hidden_size)?;
        let (q_dim, kv_dim) = (qkv.widths()[0], qkv.widths()[1]);
        let intermediate_size = gate_up.widths()[0];
        for i in 1..num_layers {
            let (attn, mlp) = block_projections(st, &format!("{layers}{i}"), hidden_size)?;
            if attn.widths() != qkv.widths() || mlp.widths() != gate_up.widths() {
                bail!("Inconsistent encoder dimensions at {layers}{i}");
            }
        }
        let qn_key = format!("{key_prefix}layers.0.self_attn.q_norm.weight");
        let has_qk_norm = st.contains(&qn_key);
        let head_dim = if has_qk_norm {
            *st.meta(&qn_key)?.shape.first().context("Missing query head width")?
        } else {
            128
        };
        if head_dim == 0 || kv_dim % head_dim != 0 || q_dim % kv_dim != 0 {
            bail!("Invalid attention widths: query {q_dim}, key/value {kv_dim}, head {head_dim}");
        }
        let num_q_heads = q_dim / head_dim;
        let num_kv_heads = kv_dim / head_dim;
        let has_visual = st.contains("model.visual.patch_embed.proj.weight")
            || st.contains("visual.patch_embed.proj.weight")
            || num_layers == 50;
        // Qwen3-VL rotates with a base of five million. Qwen2.5-VL, which has no norm on its
        // queries and keys, keeps the base of the text models.
        let rope_theta = if has_visual && has_qk_norm { 5_000_000.0 } else { 1_000_000.0 };
        Ok(Self {
            key_prefix,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_q_heads,
            num_kv_heads,
            head_dim,
            has_qk_norm,
            rope_theta,
            full_precision_fp8: false,
        })
    }

    /// Checks that `ranks` tensor parallel ranks can each take an equal share of the
    /// query heads, the key heads and the MLP width.
    pub fn ensure_divides_among(&self, ranks: usize) -> Result<()> {
        let divided = [self.num_q_heads, self.num_kv_heads, self.intermediate_size];
        if divided.iter().any(|size| size % ranks != 0) {
            bail!(
                "Tensor parallel over {ranks} devices divides the encoder's {} query heads, \
                 {} key heads and MLP width of {} by {ranks}, and one of them does not \
                 divide. Give it a number of devices that divides all three, or ask for pp",
                self.num_q_heads,
                self.num_kv_heads,
                self.intermediate_size
            );
        }
        Ok(())
    }
}

#[derive(Clone)]
struct QwenBlockSpec {
    in_norm_off: usize,
    post_norm_off: usize,
    q_norm_off: Option<usize>,
    k_norm_off: Option<usize>,
    qkv: LinearSpec,
    o_proj: LinearSpec,
    gate_up: LinearSpec,
    down_proj: LinearSpec,
}

impl QwenBlockSpec {
    /// The epsilon of the RMS norm over each head of the queries and keys. Zero for a
    /// model that has no such norm, which leaves the heads as the projection made them.
    fn qk_norm_eps(&self) -> f32 {
        if self.q_norm_off.is_some() {
            RMS_EPS
        } else {
            0.0
        }
    }
}

pub struct TextEncodeOutput {
    pub token_ids: Vec<i64>,
    pub token_tags: Vec<i64>,
    pub hidden_states: Vec<f32>, // [1, seq_len, hidden_size]
    pub seq_len: usize,
}

#[inline]
fn decode_fp8_e4m3_byte(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 0 {
        sign * (man as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && man == 7 {
        0.0f32
    } else {
        let val = (1.0f32 + (man as f32) * 0.125f32) * 2.0f32.powi(exp - 7);
        sign * val
    }
}

/// The embedding of every token as the checkpoint's table decodes it.
fn gather_embeddings_f32(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    token_ids: &[i64],
) -> Result<Vec<f32>> {
    let prefix = format!("{}embed_tokens", arch.key_prefix);
    let w_key = format!("{prefix}.weight");
    let seq_len = token_ids.len();
    let d = arch.hidden_size;
    let mut out = vec![0.0f32; seq_len * d];

    match st.module_quant_spec(&prefix)? {
        QuantSpec::Unquantized(DType::BF16) => {
            let raw = st.bytes(&w_key)?;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let row = &raw[idx * d * 2..(idx + 1) * d * 2];
                for (j, c) in row.chunks_exact(2).enumerate() {
                    out[i * d + j] = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                }
            }
        }
        QuantSpec::Unquantized(DType::F32) => {
            let raw = st.bytes(&w_key)?;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let row = &raw[idx * d * 4..(idx + 1) * d * 4];
                for (j, c) in row.chunks_exact(4).enumerate() {
                    out[i * d + j] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        }
        QuantSpec::Unquantized(DType::F16) => {
            let raw = st.bytes(&w_key)?;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let row = &raw[idx * d * 2..(idx + 1) * d * 2];
                for (j, c) in row.chunks_exact(2).enumerate() {
                    out[i * d + j] = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                }
            }
        }
        QuantSpec::Float8E4M3 { .. } => {
            let raw = st.bytes(&w_key)?;
            let sc_key = format!("{prefix}.weight_scale");
            let scales = if st.contains(&sc_key) {
                st.read_f32_vec(&sc_key)?
            } else {
                vec![1.0f32]
            };
            let scalar = scales.len() == 1;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let sc = if scalar { scales[0] } else { scales[idx] };
                let row = &raw[idx * d..(idx + 1) * d];
                for j in 0..d {
                    out[i * d + j] = decode_fp8_e4m3_byte(row[j]) * sc;
                }
            }
        }
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&w_key)?;
            let sc_bytes = st.bytes(&format!("{prefix}.weight_scale"))?;
            let scalar = sc_bytes.len() == 4;
            let read_scale = |idx: usize| -> f32 {
                let off = if scalar { 0 } else { idx * 4 };
                f32::from_le_bytes([
                    sc_bytes[off],
                    sc_bytes[off + 1],
                    sc_bytes[off + 2],
                    sc_bytes[off + 3],
                ])
            };
            out.par_chunks_mut(d)
                .zip(token_ids.par_iter())
                .for_each(|(dst_row, &tok)| {
                    let idx = (tok as usize).min(arch.vocab_size - 1);
                    let sc = read_scale(idx);
                    let row_q = &raw_q[idx * d..(idx + 1) * d];
                    if convrot_groupsize == 256 && d % 256 == 0 {
                        let mut grp = [0.0f32; 256];
                        let mut nxt = [0.0f32; 256];
                        for g in 0..(d / 256) {
                            for t in 0..256 {
                                grp[t] = (row_q[g * 256 + t] as i8 as f32) * sc;
                            }
                            for stride in [1usize, 4, 16, 64] {
                                for t in 0..256 {
                                    let q = (t / stride) & 3;
                                    let base = t - q * stride;
                                    nxt[t] = (grp[base]
                                        + grp[base + stride]
                                        + grp[base + 2 * stride]
                                        + grp[base + 3 * stride])
                                        - 2.0 * grp[base + (3 - q) * stride];
                                }
                                grp = nxt;
                            }
                            for t in 0..256 {
                                dst_row[g * 256 + t] = grp[t] * 0.0625;
                            }
                        }
                    } else {
                        for j in 0..d {
                            dst_row[j] = (row_q[j] as i8 as f32) * sc;
                        }
                    }
                });
        }
        // The other encodings have no decoder of single rows; their table is read as BF16.
        _ => {
            let all_bf16 = st.read_bf16_bytes(&w_key)?;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let row = &all_bf16[idx * d * 2..(idx + 1) * d * 2];
                for (j, c) in row.chunks_exact(2).enumerate() {
                    out[i * d + j] = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                }
            }
        }
    }
    Ok(out)
}

/// `gather_embeddings_f32` rounded to BF16.
fn gather_embeddings_bf16(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    token_ids: &[i64],
) -> Result<Vec<u8>> {
    Ok(crate::qwen3_vl_vision::to_bf16_bytes(&gather_embeddings_f32(
        st, arch, token_ids,
    )?))
}

fn build_rope_tables_1d_range(
    start_pos: usize,
    seq_len: usize,
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let pairs = head_dim / 2;
    let mut inv_freq = vec![0.0f32; pairs];
    for p in 0..pairs {
        let exp = (2 * p) as f64 / (head_dim as f64);
        inv_freq[p] = (1.0f64 / (rope_theta as f64).powf(exp)) as f32;
    }
    let mut cos_tab = vec![0.0f32; seq_len * pairs];
    let mut sin_tab = vec![0.0f32; seq_len * pairs];
    for s in 0..seq_len {
        let pos = (start_pos + s) as f32;
        for p in 0..pairs {
            let ang = pos * inv_freq[p];
            cos_tab[s * pairs + p] = ang.cos();
            sin_tab[s * pairs + p] = ang.sin();
        }
    }
    (cos_tab, sin_tab)
}

/// The embeddings of one image or frame pair in a prompt, as the vision tower returns them.
/// They replace the `rows * cols` token embeddings from `index` on.
#[derive(Debug, Clone)]
pub struct VisionSpan {
    pub index: usize,
    /// The image's grid after patch merging.
    pub rows: usize,
    pub cols: usize,
    /// `[rows * cols, hidden_size]`.
    pub merged: Vec<f32>,
    /// One `[rows * cols, hidden_size]` per DeepStack merger; entry `i` is added to the
    /// image's positions after layer `i`.
    pub deepstack: Vec<Vec<f32>>,
}

impl VisionSpan {
    fn size(&self) -> usize {
        self.rows * self.cols
    }
}

/// Rotary pairs that turn by time, row and column position in a prompt with images.
const MROPE_SECTIONS: [usize; 3] = [24, 20, 20];

/// Time, row and column position of every token of a prompt of `seq_len` tokens with the
/// images `spans`, in prompt order: text counts on in all three, an image keeps one time
/// position and counts its rows and columns, and the text after it continues past the
/// larger side of the image.
fn mrope_positions(seq_len: usize, spans: &[VisionSpan]) -> [Vec<f32>; 3] {
    let mut pos: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.0f32; seq_len]);
    let mut offset = 0i64;
    for (n, e) in spans.iter().enumerate() {
        let start = e.index;
        let end = start + e.size();
        if n == 0 {
            for axis in &mut pos {
                for (i, p) in axis[..start].iter_mut().enumerate() {
                    *p = i as f32;
                }
            }
        }
        let len_max = e.rows.max(e.cols) as i64;
        let after = start as i64 + len_max + offset;
        for axis in &mut pos {
            for (i, p) in axis[end..].iter_mut().enumerate() {
                *p = (after + i as i64) as f32;
            }
        }
        let first = start as i64 + offset;
        for i in 0..e.size() {
            pos[0][start + i] = first as f32;
            pos[1][start + i] = (first + (i / e.cols) as i64) as f32;
            pos[2][start + i] = (first + (i % e.cols) as i64) as f32;
        }
        offset += len_max - e.size() as i64;
    }
    pos
}

/// Rotary tables for a prompt with images: every pair turns by the time position, except
/// that among the first `3 * MROPE_SECTIONS[1]` pairs every third from the second turns by
/// the row, and among the first `3 * MROPE_SECTIONS[2]` every third from the third by the
/// column.
fn build_mrope_tables(
    seq_len: usize,
    spans: &[VisionSpan],
    head_dim: usize,
    rope_theta: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let pairs = head_dim / 2;
    if MROPE_SECTIONS.iter().sum::<usize>() != pairs {
        bail!(
            "a prompt with images needs a head of {} rotary pairs, this encoder has {pairs}",
            MROPE_SECTIONS.iter().sum::<usize>()
        );
    }
    let pos = mrope_positions(seq_len, spans);
    let axis_of = |p: usize| match p % 3 {
        1 if p < 3 * MROPE_SECTIONS[1] => 1,
        2 if p < 3 * MROPE_SECTIONS[2] => 2,
        _ => 0,
    };
    let mut cos_tab = vec![0.0f32; seq_len * pairs];
    let mut sin_tab = vec![0.0f32; seq_len * pairs];
    for p in 0..pairs {
        let exp = (2 * p) as f64 / (head_dim as f64);
        let inv_freq = (1.0f64 / (rope_theta as f64).powf(exp)) as f32;
        let axis = &pos[axis_of(p)];
        for s in 0..seq_len {
            let ang = axis[s] * inv_freq;
            cos_tab[s * pairs + p] = ang.cos();
            sin_tab[s * pairs + p] = ang.sin();
        }
    }
    Ok((cos_tab, sin_tab))
}

fn pack_qwen_block_sharded(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    i: usize,
    tp: TpShardConfig,
    b: &mut impl BlobSink,
) -> Result<QwenBlockSpec> {
    let pfx = format!("{}layers.{i}", arch.key_prefix);
    let in_norm_off =
        b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.input_layernorm.weight"))?);
    let post_norm_off =
        b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.post_attention_layernorm.weight"))?);
    let q_norm_off = if arch.has_qk_norm {
        Some(b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.self_attn.q_norm.weight"))?))
    } else {
        None
    };
    let k_norm_off = if arch.has_qk_norm {
        Some(b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.self_attn.k_norm.weight"))?))
    } else {
        None
    };

    let (qkv, gate_up) = block_projections(st, &pfx, arch.hidden_size)?;
    let qkv = qkv.pack(st, DType::BF16, tp, b)?;
    let o_proj = pack_linear_sharded(
        st,
        &format!("{pfx}.self_attn.o_proj"),
        DType::BF16,
        LinearShardMode::RowShardAllReduce,
        tp,
        b,
    )?;

    let gate_up = gate_up.pack(st, DType::BF16, tp, b)?;
    let down_proj = pack_linear_sharded(
        st,
        &format!("{pfx}.mlp.down_proj"),
        DType::BF16,
        LinearShardMode::RowShardAllReduce,
        tp,
        b,
    )?;

    let mut spec = QwenBlockSpec {
        in_norm_off,
        post_norm_off,
        q_norm_off,
        k_norm_off,
        qkv,
        o_proj,
        gate_up,
        down_proj,
    };
    if arch.full_precision_fp8 {
        for linear in [&mut spec.qkv, &mut spec.o_proj, &mut spec.gate_up, &mut spec.down_proj] {
            linear.multiply_fp8_at_full_precision();
        }
    }
    Ok(spec)
}

fn pack_qwen_block(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    i: usize,
    b: &mut impl BlobSink,
) -> Result<QwenBlockSpec> {
    pack_qwen_block_sharded(st, arch, i, TpShardConfig { rank: 0, world_size: 1 }, b)
}

fn estimate_qwen_block_caps_sharded(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    world_size: usize,
) -> Result<Vec<usize>> {
    let mut caps = Vec::with_capacity(arch.num_layers);
    for i in 0..arch.num_layers {
        let pfx = format!("{}layers.{i}", arch.key_prefix);
        let (qkv, gate_up) = block_projections(st, &pfx, arch.hidden_size)?;
        let row_bytes = |suffix: &str| estimate_sharded_linear_bytes(
            st, &format!("{pfx}.{suffix}"), DType::BF16, LinearShardMode::RowShardAllReduce, world_size,
        );
        let lb = qkv.estimated_bytes(st, DType::BF16, world_size)?
            + gate_up.estimated_bytes(st, DType::BF16, world_size)?
            + row_bytes("self_attn.o_proj")? + row_bytes("mlp.down_proj")?;
        caps.push(lb + (2 << 20));
    }
    Ok(caps)
}

fn estimate_qwen_block_caps(st: &SafetensorsFile, arch: &QwenEncoderArch) -> Result<Vec<usize>> {
    estimate_qwen_block_caps_sharded(st, arch, 1)
}

/// Tokens a linear layer of a pass with FP32 activations reads at once.
const F32_TOKEN_CHUNK: usize = 256;

/// Where a pass that keeps its activations in FP32 has its buffers in the workspace. The
/// residual stream, each layer's projections and its MLP are FP32; attention reads the
/// queries, keys and values as FP16 and writes FP16, which the output projection widens.
struct F32PassLayout {
    off_h: usize,
    off_qkv: usize,
    off_qkv16: usize,
    off_attn16: usize,
    off_attn: usize,
    off_mlp_mid: usize,
    off_cos: usize,
    off_sin: usize,
    off_ci32: usize,
    off_act_buf: usize,
    off_k_full: usize,
    off_v_full: usize,
    off_deepstack: usize,
    total: usize,
}

impl F32PassLayout {
    /// `kv_tokens` is how many tokens of keys and values are kept beside the layer's own,
    /// for a cached prefix or to capture one; `deepstack_values` how many FP32 values the
    /// images add after the first layers.
    fn plan(
        arch: &QwenEncoderArch,
        seq_len: usize,
        kv_tokens: usize,
        deepstack_values: usize,
    ) -> Self {
        let align = |x: usize| (x + 255) & !255;
        let d = arch.hidden_size;
        let q_dim = arch.num_q_heads * arch.head_dim;
        let kv_dim = arch.num_kv_heads * arch.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = arch.intermediate_size.max(d).max(q_dim);
        let max_n = (2 * arch.intermediate_size).max(qkv_dim).max(d);
        let chunk = seq_len.min(F32_TOKEN_CHUNK);
        let (ci32_bytes, act_bytes) = linear_f32_acts_scratch_bytes(chunk, max_k, max_n);
        let off_h = 0usize;
        let off_qkv = align(off_h + seq_len * d * 4);
        // Once attention finishes, row shards reuse QKV for one chunk of partial sums.
        let off_qkv16 = align(off_qkv + (seq_len * qkv_dim).max(chunk * d) * 4);
        let off_attn16 = align(off_qkv16 + seq_len * qkv_dim * 2);
        let off_attn = align(off_attn16 + seq_len * q_dim * 2);
        let off_mlp_mid = align(off_attn + seq_len * q_dim * 4);
        let off_cos = align(off_mlp_mid + chunk * 2 * arch.intermediate_size * 4);
        let off_sin = align(off_cos + seq_len * (arch.head_dim / 2) * 4);
        let off_ci32 = align(off_sin + seq_len * (arch.head_dim / 2) * 4);
        let off_act_buf = align(off_ci32 + ci32_bytes);
        let off_k_full = align(off_act_buf + act_bytes);
        let kv_bytes = align((kv_tokens * kv_dim * 2).max(256));
        let off_v_full = off_k_full + kv_bytes;
        let off_deepstack = off_v_full + kv_bytes;
        let total = align(off_deepstack + (deepstack_values * 4).max(256));
        Self {
            off_h,
            off_qkv,
            off_qkv16,
            off_attn16,
            off_attn,
            off_mlp_mid,
            off_cos,
            off_sin,
            off_ci32,
            off_act_buf,
            off_k_full,
            off_v_full,
            off_deepstack,
            total,
        }
    }

    /// The scratch `exec_linear` takes over FP32 activations.
    unsafe fn scratch(&self, ws_base: *mut u8) -> LinearScratch {
        LinearScratch {
            q_act_i8: std::ptr::null_mut(),
            row_scales: std::ptr::null_mut(),
            c_i32: ws_base.add(self.off_ci32) as *mut i32,
            act_buf: ws_base.add(self.off_act_buf) as *mut c_void,
        }
    }
}

/// The inputs of a pass with FP32 activations: the token embeddings with every image's
/// embeddings at its positions, nothing rounded, then layer by layer the rows the images
/// add at their positions, and how many layers and tokens those are.
fn f32_pass_inputs(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    token_ids: &[i64],
    vision: &[VisionSpan],
) -> Result<(Vec<f32>, Vec<f32>, usize, usize)> {
    let seq_len = token_ids.len();
    let d = arch.hidden_size;
    let mut embed = gather_embeddings_f32(st, arch, token_ids)?;
    let deepstack_layers = vision.first().map_or(0, |e| e.deepstack.len());
    let vision_tokens: usize = vision.iter().map(VisionSpan::size).sum();
    let mut next_free = 0usize;
    for e in vision {
        if e.index < next_free || e.index + e.size() > seq_len {
            bail!("the images of a prompt overlap or run past its {seq_len} tokens");
        }
        next_free = e.index + e.size();
        if e.merged.len() != e.size() * d
            || e.deepstack.len() != deepstack_layers
            || e.deepstack.iter().any(|l| l.len() != e.size() * d)
        {
            bail!(
                "an image's embeddings do not match its grid of {} by {} and width {d}",
                e.rows,
                e.cols
            );
        }
        embed[e.index * d..(e.index + e.size()) * d].copy_from_slice(&e.merged);
    }
    if deepstack_layers > arch.num_layers {
        bail!("more DeepStack layers than the encoder has layers");
    }
    let mut deepstack = Vec::with_capacity(deepstack_layers * vision_tokens * d);
    for layer in 0..deepstack_layers {
        for e in vision {
            deepstack.extend_from_slice(&e.deepstack[layer]);
        }
    }
    Ok((embed, deepstack, deepstack_layers, vision_tokens))
}

struct EncoderGroup<'a> {
    pass: RankPassGuard<'a>,
    clique: &'a MultiGpuCommClique,
    rendezvous: &'a RankRendezvous,
    inputs: (&'a [u8], &'a [f32], &'a [f32]),
}

#[derive(Clone, Copy)]
enum ResidualPass<'a> {
    Local,
    WarmShard,
    Reduce(&'a MultiGpuCommClique, usize),
}

/// One decoder layer over the FP32 residual stream at `lay.off_h`. With `kv_start` the
/// layer's keys and values are written after that many tokens already in the buffers at
/// `off_k_full` and `off_v_full`, and attention reads those buffers whole.
#[allow(clippy::too_many_arguments)]
unsafe fn run_layer_f32(
    be: &CudaBackend,
    sp: &QwenBlockSpec,
    blob_ptr: *const c_void,
    arch: &QwenEncoderArch,
    ws_base: *mut u8,
    lay: &F32PassLayout,
    seq_len: usize,
    kv_start: Option<usize>,
    pass: ResidualPass<'_>,
) -> Result<()> {
    let s_ptr = be.compute_stream();
    let base_u8 = blob_ptr as *const u8;
    let d = arch.hidden_size;
    let q_dim = arch.num_q_heads * arch.head_dim;
    let kv_dim = arch.num_kv_heads * arch.head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let at = |off: usize| ws_base.add(off);
    let scratch = lay.scratch(ws_base);
    let h = at(lay.off_h);
    let qkv = at(lay.off_qkv);

    for t0 in (0..seq_len).step_by(F32_TOKEN_CHUNK) {
        let m = (seq_len - t0).min(F32_TOKEN_CHUNK);
        exec_linear(
            be,
            &sp.qkv,
            blob_ptr,
            h.add(t0 * d * 4) as *const c_void,
            m,
            DType::F32,
            InputAct::RmsNorm,
            base_u8.add(sp.in_norm_off) as *const c_void,
            RMS_EPS,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            qkv.add(t0 * qkv_dim * 4) as *mut c_void,
            &scratch,
        )?;
    }

    let norm_w = |off: Option<usize>| {
        off.map(|o| base_u8.add(o) as *const c_void)
            .unwrap_or(std::ptr::null())
    };
    dk_qk_rms_rope_split_half_f32_w16(
        qkv as *mut c_void,
        qkv_dim as i64,
        qkv.add(q_dim * 4) as *mut c_void,
        qkv_dim as i64,
        norm_w(sp.q_norm_off),
        norm_w(sp.k_norm_off),
        at(lay.off_cos) as *const f32,
        at(lay.off_sin) as *const f32,
        seq_len as i64,
        arch.num_q_heads as i32,
        arch.num_kv_heads as i32,
        arch.head_dim as i32,
        arch.head_dim as i32,
        sp.qk_norm_eps(),
        0,
        s_ptr,
    );
    let qkv16 = at(lay.off_qkv16);
    dk_cast_f32_to_f16(
        qkv as *const f32,
        qkv16 as *mut c_void,
        (seq_len * qkv_dim) as i64,
        s_ptr,
    );
    let q16 = qkv16 as *const c_void;
    let k16 = qkv16.add(q_dim * 2) as *const c_void;
    let v16 = qkv16.add((q_dim + kv_dim) * 2) as *const c_void;
    let attn16 = at(lay.off_attn16) as *mut c_void;
    if let Some(start) = kv_start {
        let k_full = at(lay.off_k_full) as *mut c_void;
        let v_full = at(lay.off_v_full) as *mut c_void;
        // The copy moves 16-bit values of either kind.
        dk_kv_cache_write_prefill_bf16(
            k16,
            v16,
            qkv_dim as i64,
            k_full,
            v_full,
            start as i32,
            seq_len as i32,
            kv_dim as i32,
            s_ptr,
        );
        let kv_len = start + seq_len;
        flash_attn_f16_checked(
            q16,
            seq_len * qkv_dim,
            qkv_dim,
            k_full,
            kv_len * kv_dim,
            kv_dim,
            v_full,
            kv_len * kv_dim,
            kv_dim,
            attn16,
            1,
            seq_len,
            kv_len,
            arch.num_q_heads,
            arch.num_kv_heads,
            arch.head_dim,
            true,
            s_ptr,
        )?;
    } else {
        flash_attn_f16_checked(
            q16,
            seq_len * qkv_dim,
            qkv_dim,
            k16,
            seq_len * qkv_dim,
            qkv_dim,
            v16,
            seq_len * qkv_dim,
            qkv_dim,
            attn16,
            1,
            seq_len,
            seq_len,
            arch.num_q_heads,
            arch.num_kv_heads,
            arch.head_dim,
            true,
            s_ptr,
        )?;
    }
    let attn = at(lay.off_attn);
    dk_cast_f16_to_f32(
        attn16 as *const c_void,
        attn as *mut f32,
        (seq_len * q_dim) as i64,
        s_ptr,
    );

    let mlp_mid = at(lay.off_mlp_mid) as *mut c_void;
    for t0 in (0..seq_len).step_by(F32_TOKEN_CHUNK) {
        let m = (seq_len - t0).min(F32_TOKEN_CHUNK);
        let h_chunk = h.add(t0 * d * 4) as *mut c_void;
        let project = |spec: &LinearSpec, input: *const c_void, act| -> Result<()> {
            let (mode, residual, out) = if matches!(pass, ResidualPass::Local) {
                (EpilogueMode::AddResidual, h_chunk, h_chunk)
            } else {
                (EpilogueMode::None, std::ptr::null_mut(), qkv.cast())
            };
            exec_linear(
                be,
                spec,
                blob_ptr,
                input,
                m,
                DType::F32,
                act,
                std::ptr::null(),
                0.0,
                mode,
                residual,
                std::ptr::null(),
                std::ptr::null(),
                out,
                &scratch,
            )?;
            if let ResidualPass::Reduce(clique, rank) = pass {
                dinkster_nn::allreduce_tp_add_f32(
                    be,
                    clique,
                    rank,
                    out.cast(),
                    h_chunk.cast(),
                    m * d,
                )?;
            }
            Ok(())
        };
        project(&sp.o_proj, attn.add(t0 * q_dim * 4).cast(), InputAct::None)?;
        exec_linear(
            be,
            &sp.gate_up,
            blob_ptr,
            h_chunk,
            m,
            DType::F32,
            InputAct::RmsNorm,
            base_u8.add(sp.post_norm_off) as *const c_void,
            RMS_EPS,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            mlp_mid,
            &scratch,
        )?;
        project(&sp.down_proj, mlp_mid, InputAct::SwiGlu)?;
    }
    Ok(())
}

/// Adds what the images contribute after layer `layer` at their positions of the FP32
/// residual stream.
unsafe fn add_deepstack_f32(
    ws_base: *mut u8,
    lay: &F32PassLayout,
    vision: &[VisionSpan],
    layer: usize,
    vision_tokens: usize,
    d: usize,
    stream: *mut c_void,
) {
    let mut row = layer * vision_tokens;
    for e in vision {
        dk_add_inplace_f32(
            ws_base.add(lay.off_h + e.index * d * 4) as *mut f32,
            ws_base.add(lay.off_deepstack + row * d * 4) as *const f32,
            (e.size() * d) as i64,
            stream,
        );
        row += e.size();
    }
}

/// Tensor-parallel sums require CUDA and compatible projections on every rank.
fn keeps_f32_activations(
    backend: &CudaBackend,
    specs: &[QwenBlockSpec],
    tp: TpShardConfig,
) -> bool {
    (backend.kind() == BackendKind::Cuda
        || (!tp.is_sharded() && backend.kind() == BackendKind::Cpu))
        && specs.iter().all(|sp| {
            [&sp.qkv, &sp.o_proj, &sp.gate_up, &sp.down_proj]
                .into_iter()
                .all(linear_runs_over_f32_activations)
        })
}

#[derive(Debug)]
pub struct Qwen3VlPrefixCache {
    prefix_token_ids: Vec<i64>,
    prefix_token_tags: Vec<i64>,
    prefix_hidden_states: Vec<f32>,
    kv: crate::PrefixKv,
}

impl Qwen3VlPrefixCache {
    pub fn matches(&self, ids: &[i64], tags: &[i64]) -> bool {
        self.prefix_token_ids == ids && self.prefix_token_tags == tags
    }

    pub fn host_bytes(&self) -> usize {
        self.kv.host_bytes
    }
}

/// A text encoder that can park its weights between prompts.
pub struct Qwen3VlEncoder {
    backend: Arc<CudaBackend>,
    prefix_owner: Arc<()>,
    ckpt_path: PathBuf,
    st: SafetensorsFile,
    arch: QwenEncoderArch,
    tp: TpShardConfig,
    layer_range: (usize, usize),
    specs: Vec<QwenBlockSpec>,
    streamer: BlockStreamer,
    ws: ManagedWorkspace,
    parked: bool,
    /// See `keeps_f32_activations`.
    f32_acts: bool,
}

impl Qwen3VlEncoder {
    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.streamer.host_weight_owners().map(|host| host as Arc<_>).collect()
    }

    /// Host bytes of the checkpoint's packed weights with none on a device, the part of
    /// them in the layers, and the largest of those layers.
    pub fn host_weight_capacity(path: &Path) -> Result<(usize, usize, usize)> {
        Self::host_weight_capacity_of_ranks(path, 1)
    }

    /// `host_weight_capacity` for an encoder loaded as `ranks` tensor parallel ranks,
    /// which each pack their own share of every layer. One rank is the whole encoder,
    /// and so are the stages of a pipeline together: each keeps the layers it runs.
    pub fn host_weight_capacity_of_ranks(path: &Path, ranks: usize) -> Result<(usize, usize, usize)> {
        let st = SafetensorsFile::open(path)?;
        let arch = QwenEncoderArch::detect(&st)?;
        TpShardConfig::new(0, ranks).context("Invalid tp_ranks")?;
        arch.ensure_divides_among(ranks)?;
        let caps = estimate_qwen_block_caps_sharded(&st, &arch, ranks)?;
        let blocks = ranks * crate::host_layout::mapped_blocks(&caps);
        let largest = caps.into_iter().max().context("Empty Qwen encoder")?;
        Ok((blocks + dinkster_safetensors::OpenFileReadAhead::host_capacity(),
            blocks, crate::host_layout::mapped_blocks(&[largest])))
    }

    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        Self::load_with(backend, ckpt_path, false)
    }

    /// Loads the encoder to multiply any FP8 weights it has at full precision
    /// (`QwenEncoderArch::full_precision_fp8`).
    pub fn load_full_precision(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
    ) -> Result<Self> {
        Self::load_with(backend, ckpt_path, true)
    }

    fn load_with(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        full_precision_fp8: bool,
    ) -> Result<Self> {
        backend.bind_thread();
        let ckpt_buf = ckpt_path.as_ref().to_path_buf();
        let st = SafetensorsFile::open(&ckpt_buf)?;
        let mut arch = QwenEncoderArch::detect(&st)?;
        arch.full_precision_fp8 = full_precision_fp8;
        let num_layers = arch.num_layers;
        let block_caps = estimate_qwen_block_caps(&st, &arch)?;
        let arch_for_pack = arch.clone();
        let (specs, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &ckpt_buf,
            "qwen3_vl.encoder_blocks",
            &block_caps,
            0,
            move |st_file, i, sw| pack_qwen_block(st_file, &arch_for_pack, i, sw),
        )
        .context("Failed to stream-build Qwen3-VL encoder blocks")?;
        let tp = TpShardConfig {
            rank: 0,
            world_size: 1,
        };
        Ok(Self {
            backend: Arc::clone(backend),
            prefix_owner: Arc::new(()),
            ckpt_path: ckpt_buf,
            st,
            arch,
            tp,
            layer_range: (0, num_layers),
            f32_acts: keeps_f32_activations(backend, &specs, tp),
            specs,
            streamer,
            ws: ManagedWorkspace::new(backend),
            parked: false,
        })
    }

    /// Loads one Tensor-Parallel (`TP = 2, 4, 8`) column/row weight shard of `Qwen3VlEncoder`
    /// onto `backend` (`1 / tp.world_size` `weights_bytes` per GPU, `<= 1.0x` total host RAM).
    pub fn load_tp(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        tp: TpShardConfig,
    ) -> Result<Self> {
        Self::load_tp_with(backend, ckpt_path, tp, false)
    }

    /// `load_tp`, at full FP8 precision when asked for (`load_full_precision`).
    pub(crate) fn load_tp_with(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        tp: TpShardConfig,
        full_precision_fp8: bool,
    ) -> Result<Self> {
        if !tp.is_sharded() {
            return Self::load_with(backend, ckpt_path, full_precision_fp8);
        }
        backend.bind_thread();
        let ckpt_buf = ckpt_path.as_ref().to_path_buf();
        let st = SafetensorsFile::open(&ckpt_buf)?;
        let mut arch = QwenEncoderArch::detect(&st)?;
        arch.full_precision_fp8 = full_precision_fp8;
        arch.ensure_divides_among(tp.world_size)?;
        let num_layers = arch.num_layers;
        let block_caps = estimate_qwen_block_caps_sharded(&st, &arch, tp.world_size)?;
        let arch_for_pack = arch.clone();
        let role_tag = format!("qwen3_vl.encoder_blocks.tp{}.r{}", tp.world_size, tp.rank);
        let (specs, streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            &ckpt_buf,
            &role_tag,
            &block_caps,
            0,
            move |st_file, i, sw| pack_qwen_block_sharded(st_file, &arch_for_pack, i, tp, sw),
        )
        .context("Failed to stream-build TP-sharded Qwen3-VL encoder blocks")?;
        Ok(Self {
            backend: Arc::clone(backend),
            prefix_owner: Arc::new(()),
            ckpt_path: ckpt_buf,
            st,
            arch,
            tp,
            layer_range: (0, num_layers),
            f32_acts: keeps_f32_activations(backend, &specs, tp),
            specs,
            streamer,
            ws: ManagedWorkspace::new(backend),
            parked: false,
        })
    }

    /// Loads a contiguous layer range `start_layer..end_layer` of `Qwen3VlEncoder` onto `backend`
    /// for Pipeline-Parallel (`PP = 2, 4, ...`, including unequal layer ratios) weight splitting.
    pub fn load_block_range(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        start_layer: usize,
        end_layer: usize,
    ) -> Result<Self> {
        Self::load_block_range_with(backend, ckpt_path, start_layer, end_layer, false)
    }

    /// `load_block_range`, at full FP8 precision when asked for (`load_full_precision`).
    pub(crate) fn load_block_range_with(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        start_layer: usize,
        end_layer: usize,
        full_precision_fp8: bool,
    ) -> Result<Self> {
        backend.bind_thread();
        let ckpt_buf = ckpt_path.as_ref().to_path_buf();
        let st = SafetensorsFile::open(&ckpt_buf)?;
        let mut arch = QwenEncoderArch::detect(&st)?;
        arch.full_precision_fp8 = full_precision_fp8;
        let block_caps = estimate_qwen_block_caps(&st, &arch)?;
        let arch_for_pack = arch.clone();
        let (specs, streamer) = BlockStreamer::build_streaming_from_checkpoint_range(
            backend,
            &ckpt_buf,
            "qwen3_vl.encoder_blocks",
            &block_caps,
            start_layer,
            end_layer,
            0,
            move |st_file, i, sw| pack_qwen_block(st_file, &arch_for_pack, i, sw),
        )
        .context("Failed to stream-build layer-range Qwen3-VL encoder blocks")?;
        let tp = TpShardConfig {
            rank: 0,
            world_size: 1,
        };
        Ok(Self {
            backend: Arc::clone(backend),
            prefix_owner: Arc::new(()),
            ckpt_path: ckpt_buf,
            st,
            arch,
            tp,
            layer_range: (start_layer, end_layer),
            f32_acts: keeps_f32_activations(backend, &specs, tp),
            specs,
            streamer,
            ws: ManagedWorkspace::new(backend),
            parked: false,
        })
    }

    /// Whether a pass keeps its activations in FP32 (`keeps_f32_activations`).
    pub fn keeps_f32_activations(&self) -> bool {
        self.f32_acts
    }

    /// Forces BF16 activations for precision comparisons.
    pub fn round_activations_to_bf16(&mut self) {
        self.f32_acts = false;
    }

    #[inline]
    pub fn tp_config(&self) -> TpShardConfig {
        self.tp
    }

    #[inline]
    pub fn layer_range(&self) -> (usize, usize) {
        self.layer_range
    }

    pub fn arch(&self) -> &QwenEncoderArch {
        &self.arch
    }

    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    pub fn num_resident_layers(&self) -> usize {
        self.streamer.num_resident()
    }

    /// Where the layers are now. The encoding does not depend on it.
    pub fn weight_placement(&self) -> dinkster_nn::WeightPlacement {
        self.streamer.placement()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.streamer.mapped_vmm_bytes() + self.ws.mapped_bytes()
    }

    pub fn encode(&mut self, token_ids: &[i64], token_tags: &[i64]) -> Result<TextEncodeOutput> {
        let (out, _) = self.encode_internal(token_ids, token_tags, None, false, &[])?;
        Ok(out)
    }

    /// Encodes `token_ids` on an explicit per-workflow `ExecutionContext` against shared `&self`
    /// weights (supports parallel dual-stream resident encoding and tight-VRAM turn-taking).
    pub fn encode_with_context(
        &self,
        ctx: &mut ExecutionContext,
        token_ids: &[i64],
        token_tags: &[i64],
    ) -> Result<TextEncodeOutput> {
        self.encode_with_vision_and_context(ctx, token_ids, token_tags, &[])
    }

    pub fn encode_with_vision_and_context(
        &self,
        ctx: &mut ExecutionContext,
        token_ids: &[i64],
        token_tags: &[i64],
        vision: &[VisionSpan],
    ) -> Result<TextEncodeOutput> {
        ctx.backend().bind_thread();
        ctx.check_cancelled()?;
        if token_ids.is_empty() {
            bail!("Qwen3VlEncoder::encode_with_context requires at least 1 token");
        }
        if self.tp.is_sharded() {
            bail!("a tensor-parallel encoder requires its full workgroup");
        }
        if self.f32_acts {
            return self.encode_f32_with_context(ctx, token_ids, token_tags, vision, None);
        }
        let seq_len = token_ids.len();
        let d = self.arch.hidden_size;
        let q_dim = self.arch.num_q_heads * self.arch.head_dim;
        let kv_dim = self.arch.num_kv_heads * self.arch.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = self.arch.intermediate_size.max(d).max(q_dim);
        let max_n = (2 * self.arch.intermediate_size).max(qkv_dim).max(d);

        let mut embed_bf16 = gather_embeddings_bf16(&self.st, &self.arch, token_ids)?;
        let align = |x: usize| (x + 255) & !255;

        let deepstack_layers = vision.first().map_or(0, |e| e.deepstack.len());
        let vision_tokens: usize = vision.iter().map(VisionSpan::size).sum();
        let mut next_free = 0usize;
        for e in vision {
            if e.index < next_free || e.index + e.size() > seq_len {
                bail!("the images of a prompt overlap or run past its {seq_len} tokens");
            }
            next_free = e.index + e.size();
            if e.merged.len() != e.size() * d
                || e.deepstack.len() != deepstack_layers
                || e.deepstack.iter().any(|l| l.len() != e.size() * d)
            {
                bail!(
                    "an image's embeddings do not match its grid of {} by {} and width {d}",
                    e.rows,
                    e.cols
                );
            }
            embed_bf16[e.index * d * 2..(e.index + e.size()) * d * 2]
                .copy_from_slice(&crate::qwen3_vl_vision::to_bf16_bytes(&e.merged));
        }
        if deepstack_layers > self.arch.num_layers {
            bail!("more DeepStack layers than the encoder has layers");
        }
        let mut deepstack_bf16 = Vec::with_capacity(deepstack_layers * vision_tokens * d * 2);
        for layer in 0..deepstack_layers {
            for e in vision {
                deepstack_bf16
                    .extend_from_slice(&crate::qwen3_vl_vision::to_bf16_bytes(&e.deepstack[layer]));
            }
        }

        const TOKEN_CHUNK: usize = 256;
        let chunk_cap = seq_len.min(TOKEN_CHUNK);
        let off_h = 0usize;
        let off_qkv = align(off_h + seq_len * d * 2);
        let off_attn_out = align(off_qkv + seq_len * qkv_dim * 2);
        let off_mlp_mid = align(off_attn_out + seq_len * q_dim * 2);
        let off_cos = align(off_mlp_mid + chunk_cap * max_n * 2);
        let off_sin = align(off_cos + seq_len * (self.arch.head_dim / 2) * 4);
        let off_qi8 = align(off_sin + seq_len * (self.arch.head_dim / 2) * 4);
        let off_row_sc = align(off_qi8 + chunk_cap * max_k + 4096);
        let off_ci32 = align(off_row_sc + chunk_cap * 4 + 4096);
        let off_act_buf = align(off_ci32 + (48 << 20).max(chunk_cap * max_n * 4));
        let off_out_f32 = align(off_act_buf + (chunk_cap * (3 * max_k + max_n) * 2).max(16 << 20));
        let off_deepstack = align(off_out_f32 + chunk_cap * d * 4);
        let total_ws = align(off_deepstack + deepstack_bf16.len().max(256));

        let guard = self.streamer.enter_context_pass(ctx, total_ws)?;
        let be_lane = Arc::clone(ctx.backend());
        let stream = be_lane.compute_stream();
        ctx.ws.copy_from_host_async(off_h, &embed_bf16, stream)?;
        if !deepstack_bf16.is_empty() {
            ctx.ws
                .copy_from_host_async(off_deepstack, &deepstack_bf16, stream)?;
        }
        let (cos_tab, sin_tab) = if vision.is_empty() {
            build_rope_tables_1d_range(0, seq_len, self.arch.head_dim, self.arch.rope_theta)
        } else {
            build_mrope_tables(seq_len, vision, self.arch.head_dim, self.arch.rope_theta)?
        };
        ctx.ws.upload_slice(off_cos, &cos_tab, stream)?;
        ctx.ws.upload_slice(off_sin, &sin_tab, stream)?;

        if ctx.mark_prewarmed(((seq_len as u64) << 16) | 0x5157) {
            for m in [chunk_cap, seq_len % TOKEN_CHUNK] {
                if m == 0 {
                    continue;
                }
                prewarm_linear(&be_lane, &self.specs[0].qkv, m)?;
                prewarm_linear(&be_lane, &self.specs[0].o_proj, m)?;
                prewarm_linear(&be_lane, &self.specs[0].gate_up, m)?;
                prewarm_linear(&be_lane, &self.specs[0].down_proj, m)?;
            }
        }

        let ws_base = ctx.ws.ptr_offset(0) as *mut u8;
        let ws_at = |off: usize| -> *mut c_void { unsafe { ws_base.add(off) as *mut c_void } };
        let scratch = LinearScratch {
            q_act_i8: ws_at(off_qi8) as *mut i8,
            row_scales: ws_at(off_row_sc) as *mut f32,
            c_i32: ws_at(off_ci32) as *mut i32,
            act_buf: ws_at(off_act_buf),
        };
        let specs_ref = &self.specs;
        let arch_ref = &self.arch;

        self.streamer
            .run_all_in_context_pass(&guard, ctx, None, |i, blob_ptr, be| unsafe {
                let sp = &specs_ref[i];
                let s_ptr = be.compute_stream();
                let base_u8 = blob_ptr as *const u8;
                let h_ptr = ws_at(off_h);
                let qkv_ptr = ws_at(off_qkv);
                let attn_out_ptr = ws_at(off_attn_out);
                let mlp_mid_ptr = ws_at(off_mlp_mid);

                for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TOKEN_CHUNK);
                    exec_linear(
                        be,
                        &sp.qkv,
                        blob_ptr,
                        (h_ptr as *const u8).add(t0 * d * 2) as *const c_void,
                        m,
                        DType::BF16,
                        InputAct::RmsNorm,
                        base_u8.add(sp.in_norm_off) as *const c_void,
                        RMS_EPS,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        (qkv_ptr as *mut u8).add(t0 * qkv_dim * 2) as *mut c_void,
                        &scratch,
                    )?;
                }

                let q_ptr = qkv_ptr;
                let k_ptr = (qkv_ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                let v_ptr = (qkv_ptr as *const u8).add((q_dim + kv_dim) * 2) as *const c_void;
                let qn_ptr = sp
                    .q_norm_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                let kn_ptr = sp
                    .k_norm_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                dk_qk_rms_rope_split_half_bf16(
                    q_ptr,
                    qkv_dim as i64,
                    k_ptr,
                    qkv_dim as i64,
                    qn_ptr,
                    kn_ptr,
                    ws_at(off_cos) as *const f32,
                    ws_at(off_sin) as *const f32,
                    seq_len as i64,
                    arch_ref.num_q_heads as i32,
                    arch_ref.num_kv_heads as i32,
                    arch_ref.head_dim as i32,
                    arch_ref.head_dim as i32,
                    sp.qk_norm_eps(),
                    0,
                    s_ptr,
                );
                flash_attn_bf16_checked(
                    q_ptr,
                    seq_len * qkv_dim,
                    qkv_dim,
                    k_ptr,
                    seq_len * qkv_dim,
                    qkv_dim,
                    v_ptr,
                    seq_len * qkv_dim,
                    qkv_dim,
                    attn_out_ptr,
                    1,
                    seq_len,
                    seq_len,
                    arch_ref.num_q_heads,
                    arch_ref.num_kv_heads,
                    arch_ref.head_dim,
                    true,
                    s_ptr,
                )?;

                for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TOKEN_CHUNK);
                    let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                    exec_linear(
                        be,
                        &sp.o_proj,
                        blob_ptr,
                        (attn_out_ptr as *const u8).add(t0 * q_dim * 2) as *const c_void,
                        m,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::AddResidual,
                        h_chunk,
                        std::ptr::null(),
                        std::ptr::null(),
                        h_chunk,
                        &scratch,
                    )?;
                }

                for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TOKEN_CHUNK);
                    let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                    exec_linear(
                        be,
                        &sp.gate_up,
                        blob_ptr,
                        h_chunk,
                        m,
                        DType::BF16,
                        InputAct::RmsNorm,
                        base_u8.add(sp.post_norm_off) as *const c_void,
                        RMS_EPS,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mlp_mid_ptr,
                        &scratch,
                    )?;
                    exec_linear(
                        be,
                        &sp.down_proj,
                        blob_ptr,
                        mlp_mid_ptr,
                        m,
                        DType::BF16,
                        InputAct::SwiGlu,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::AddResidual,
                        h_chunk,
                        std::ptr::null(),
                        std::ptr::null(),
                        h_chunk,
                        &scratch,
                    )?;
                }

                if i < deepstack_layers {
                    let mut row = i * vision_tokens;
                    for e in vision {
                        dk_add_inplace_bf16(
                            ws_at(off_h + e.index * d * 2),
                            ws_at(off_deepstack + row * d * 2),
                            (e.size() * d) as i64,
                            s_ptr,
                        );
                        row += e.size();
                    }
                }
                Ok(())
            })?;

        let mut hidden_states = Vec::with_capacity(seq_len * d);
        for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
            let m = (seq_len - t0).min(TOKEN_CHUNK);
            unsafe {
                dk_cast_bf16_to_f32(
                    ws_at(off_h + t0 * d * 2),
                    ws_at(off_out_f32) as *mut f32,
                    (m * d) as i64,
                    be_lane.compute_stream(),
                );
            }
            hidden_states.extend_from_slice(&ctx.ws.download_vec::<f32>(off_out_f32, m * d)?);
        }
        guard.finish_pass(ctx)?;
        ctx.leave_workspace_idle();

        Ok(TextEncodeOutput {
            token_ids: token_ids.to_vec(),
            token_tags: token_tags.to_vec(),
            hidden_states,
            seq_len,
        })
    }

    fn encode_tp_rank(
        &self,
        ctx: &mut ExecutionContext,
        group: EncoderGroup<'_>,
        token_ids: &[i64],
        token_tags: &[i64],
    ) -> Result<TextEncodeOutput> {
        ctx.backend().bind_thread();
        ctx.check_cancelled()?;
        if self.f32_acts {
            return self.encode_f32_with_context(ctx, token_ids, token_tags, &[], Some(group));
        }
        let clique = group.clique;
        let seq_len = token_ids.len();
        let p = self.tp.world_size;
        let rank = self.tp.rank;
        let d = self.arch.hidden_size;
        let local_q_heads = self.arch.num_q_heads / p;
        let local_kv_heads = self.arch.num_kv_heads / p;
        let q_dim = local_q_heads * self.arch.head_dim;
        let kv_dim = local_kv_heads * self.arch.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let local_inter = self.arch.intermediate_size / p;
        let max_k = local_inter.max(d).max(q_dim);
        let max_n = (2 * local_inter).max(qkv_dim).max(d);

        let (embed_slice, cos_slice, sin_slice) = group.inputs;
        let align = |x: usize| (x + 255) & !255;

        const TP_TOKEN_CHUNK: usize = 2048;
        let chunk_cap = seq_len.min(TP_TOKEN_CHUNK);
        let off_h = 0usize;
        let off_qkv = align(off_h + seq_len * d * 2);
        let off_attn_out = align(off_qkv + seq_len * qkv_dim * 2);
        let off_mlp_mid = align(off_attn_out + seq_len * q_dim * 2);
        let off_partial = align(off_mlp_mid + chunk_cap * max_n * 2);
        let off_cos = align(off_partial + chunk_cap * d * 4);
        let off_sin = align(off_cos + seq_len * (self.arch.head_dim / 2) * 4);
        let off_qi8 = align(off_sin + seq_len * (self.arch.head_dim / 2) * 4);
        let off_row_sc = align(off_qi8 + chunk_cap * max_k + 4096);
        let off_ci32 = align(off_row_sc + chunk_cap * 4 + 4096);
        let off_act_buf = align(off_ci32 + (48 << 20).max(chunk_cap * max_n * 4));
        let off_out_f32 =
            align(off_act_buf + (chunk_cap * (3 * max_k + max_n) * 2).max(16 << 20));
        let total_ws = align(off_out_f32 + chunk_cap * d * 4);

        let guard = self.streamer.enter_context_pass(ctx, total_ws)?;
        // Drain failed work before the weight lease goes out of scope.
        let pass = group.pass;
        let be_lane = Arc::clone(ctx.backend());
        let stream = be_lane.compute_stream();
        ctx.ws.copy_from_host_async(off_h, embed_slice, stream)?;
        ctx.ws.upload_slice(off_cos, cos_slice, stream)?;
        ctx.ws.upload_slice(off_sin, sin_slice, stream)?;

        // A replacement lane may need to warm up while its peers are already warm.
        let prewarms = ctx.mark_prewarmed(((seq_len as u64) << 16) | (p as u64));

        let ws_base = ctx.ws.ptr_offset(0) as *mut u8;
        let ws_at = |off: usize| -> *mut c_void { unsafe { ws_base.add(off) as *mut c_void } };
        let scratch = LinearScratch {
            q_act_i8: ws_at(off_qi8) as *mut i8,
            row_scales: ws_at(off_row_sc) as *mut f32,
            c_i32: ws_at(off_ci32) as *mut i32,
            act_buf: ws_at(off_act_buf),
        };
        let specs_ref = &self.specs;
        let head_dim = self.arch.head_dim;

        // Disable per-block graph capture around cross-GPU barriers when streaming or sharing;
        // or keep eager P2P execution across layers.
        self.streamer
            .run_all_in_context_pass(&guard, ctx, None, |i, blob_ptr, be| unsafe {
                let sp = &specs_ref[i];
                let s_ptr = be.compute_stream();
                let base_u8 = blob_ptr as *const u8;
                let h_ptr = ws_at(off_h);
                let qkv_ptr = ws_at(off_qkv);
                let attn_out_ptr = ws_at(off_attn_out);
                let mlp_mid_ptr = ws_at(off_mlp_mid);
                let partial_ptr = ws_at(off_partial);

                if i == 0 && prewarms {
                    // What these write is written again by the layer itself.
                    for m in [chunk_cap, seq_len % TP_TOKEN_CHUNK] {
                        if m == 0 {
                            continue;
                        }
                        exec_linear(
                            be,
                            &sp.qkv,
                            blob_ptr,
                            h_ptr,
                            m,
                            DType::BF16,
                            InputAct::RmsNorm,
                            base_u8.add(sp.in_norm_off) as *const c_void,
                            RMS_EPS,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            qkv_ptr,
                            &scratch,
                        )?;
                        prewarm_linear_row_tp(
                            be,
                            clique,
                            rank,
                            &sp.o_proj,
                            blob_ptr,
                            attn_out_ptr,
                            m,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            partial_ptr,
                            &scratch,
                        )?;
                        exec_linear(
                            be,
                            &sp.gate_up,
                            blob_ptr,
                            h_ptr,
                            m,
                            DType::BF16,
                            InputAct::RmsNorm,
                            base_u8.add(sp.post_norm_off) as *const c_void,
                            RMS_EPS,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            mlp_mid_ptr,
                            &scratch,
                        )?;
                        prewarm_linear_row_tp(
                            be,
                            clique,
                            rank,
                            &sp.down_proj,
                            blob_ptr,
                            mlp_mid_ptr,
                            m,
                            InputAct::SwiGlu,
                            std::ptr::null(),
                            0.0,
                            partial_ptr,
                            &scratch,
                        )?;
                    }
                    flash_attn_bf16_checked(
                        qkv_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        (qkv_ptr as *const u8).add(q_dim * 2) as *const c_void,
                        seq_len * qkv_dim,
                        qkv_dim,
                        (qkv_ptr as *const u8).add((q_dim + kv_dim) * 2) as *const c_void,
                        seq_len * qkv_dim,
                        qkv_dim,
                        attn_out_ptr,
                        1,
                        seq_len,
                        seq_len,
                        local_q_heads,
                        local_kv_heads,
                        head_dim,
                        true,
                        s_ptr,
                    )?;
                    be.sync_compute()?;
                }
                if i == 0 {
                    group.rendezvous.wait()?;
                }

                for t0 in (0..seq_len).step_by(TP_TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TP_TOKEN_CHUNK);
                    exec_linear(
                        be,
                        &sp.qkv,
                        blob_ptr,
                        (h_ptr as *const u8).add(t0 * d * 2) as *const c_void,
                        m,
                        DType::BF16,
                        InputAct::RmsNorm,
                        base_u8.add(sp.in_norm_off) as *const c_void,
                        RMS_EPS,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        (qkv_ptr as *mut u8).add(t0 * qkv_dim * 2) as *mut c_void,
                        &scratch,
                    )?;
                }

                let q_ptr = qkv_ptr;
                let k_ptr = (qkv_ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                let v_ptr = (qkv_ptr as *const u8).add((q_dim + kv_dim) * 2) as *const c_void;
                let qn_ptr = sp
                    .q_norm_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                let kn_ptr = sp
                    .k_norm_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                dk_qk_rms_rope_split_half_bf16(
                    q_ptr,
                    qkv_dim as i64,
                    k_ptr,
                    qkv_dim as i64,
                    qn_ptr,
                    kn_ptr,
                    ws_at(off_cos) as *const f32,
                    ws_at(off_sin) as *const f32,
                    seq_len as i64,
                    local_q_heads as i32,
                    local_kv_heads as i32,
                    head_dim as i32,
                    head_dim as i32,
                    sp.qk_norm_eps(),
                    0,
                    s_ptr,
                );
                flash_attn_bf16_checked(
                    q_ptr,
                    seq_len * qkv_dim,
                    qkv_dim,
                    k_ptr,
                    seq_len * qkv_dim,
                    qkv_dim,
                    v_ptr,
                    seq_len * qkv_dim,
                    qkv_dim,
                    attn_out_ptr,
                    1,
                    seq_len,
                    seq_len,
                    local_q_heads,
                    local_kv_heads,
                    head_dim,
                    true,
                    s_ptr,
                )?;

                for t0 in (0..seq_len).step_by(TP_TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TP_TOKEN_CHUNK);
                    let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                    exec_linear_row_tp(
                        be,
                        clique,
                        rank,
                        &sp.o_proj,
                        blob_ptr,
                        (attn_out_ptr as *const u8).add(t0 * q_dim * 2) as *const c_void,
                        m,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        h_chunk,
                        h_chunk,
                        partial_ptr,
                        &scratch,
                    )?;
                }

                for t0 in (0..seq_len).step_by(TP_TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TP_TOKEN_CHUNK);
                    let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                    exec_linear(
                        be,
                        &sp.gate_up,
                        blob_ptr,
                        h_chunk,
                        m,
                        DType::BF16,
                        InputAct::RmsNorm,
                        base_u8.add(sp.post_norm_off) as *const c_void,
                        RMS_EPS,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mlp_mid_ptr,
                        &scratch,
                    )?;
                    exec_linear_row_tp(
                        be,
                        clique,
                        rank,
                        &sp.down_proj,
                        blob_ptr,
                        mlp_mid_ptr,
                        m,
                        InputAct::SwiGlu,
                        std::ptr::null(),
                        0.0,
                        h_chunk,
                        h_chunk,
                        partial_ptr,
                        &scratch,
                    )?;
                }
                Ok(())
            })?;

        let mut hidden_states = Vec::new();
        if rank == 0 {
            hidden_states.reserve(seq_len * d);
            for t0 in (0..seq_len).step_by(TP_TOKEN_CHUNK) {
                let m = (seq_len - t0).min(TP_TOKEN_CHUNK);
                unsafe {
                    dk_cast_bf16_to_f32(
                        ws_at(off_h + t0 * d * 2),
                        ws_at(off_out_f32) as *mut f32,
                        (m * d) as i64,
                        be_lane.compute_stream(),
                    );
                }
                hidden_states.extend_from_slice(&ctx.ws.download_vec::<f32>(off_out_f32, m * d)?);
            }
        } else {
            be_lane.sync_compute()?;
        }
        ctx.check_cancelled()?;
        group.rendezvous.wait()?;
        guard.finish_pass(ctx)?;
        ctx.leave_workspace_idle();
        pass.finish();

        Ok(TextEncodeOutput {
            token_ids: token_ids.to_vec(),
            token_tags: token_tags.to_vec(),
            hidden_states,
            seq_len,
        })
    }

    /// Parallel multi-GPU `TP` prompt encoding across all `ranks_and_ctxs` simultaneously.
    pub fn encode_tp_workgroup(
        ranks_and_ctxs: &mut [(&Qwen3VlEncoder, &mut ExecutionContext)],
        clique: &MultiGpuCommClique,
        token_ids: &[i64],
        token_tags: &[i64],
    ) -> Result<TextEncodeOutput> {
        let n_ranks = ranks_and_ctxs.len();
        if token_ids.is_empty() {
            bail!("encode_tp_workgroup requires at least 1 token");
        }
        if n_ranks != clique.world_size() {
            bail!(
                "expected {} encoder ranks, got {n_ranks}",
                clique.world_size()
            );
        }
        let enc0 = ranks_and_ctxs[0].0;
        // Reject an incomplete workgroup before a peer can enter a collective.
        for (rank, (enc, ctx)) in ranks_and_ctxs.iter().enumerate() {
            ctx.check_cancelled()?;
            let device = clique.backend(rank).device_ordinal();
            if enc.tp.world_size != n_ranks
                || enc.tp.rank != rank
                || enc.ckpt_path != enc0.ckpt_path
                || enc.f32_acts != enc0.f32_acts
                || enc.backend.device_ordinal() != device
                || !Arc::ptr_eq(ctx.backend(), clique.backend(rank))
            {
                bail!("encoder rank {rank} does not match its checkpoint, shard or device");
            }
        }
        if n_ranks == 1 {
            let (enc, ctx) = &mut ranks_and_ctxs[0];
            return enc.encode_with_context(ctx, token_ids, token_tags);
        }
        let embed_f32;
        let embed_bf16;
        let embed_ref: &[u8] = if enc0.f32_acts {
            embed_f32 = gather_embeddings_f32(&enc0.st, &enc0.arch, token_ids)?;
            bytemuck::cast_slice(&embed_f32)
        } else {
            embed_bf16 = gather_embeddings_bf16(&enc0.st, &enc0.arch, token_ids)?;
            &embed_bf16
        };
        let (shared_cos, shared_sin) = build_rope_tables_1d_range(
            0,
            token_ids.len(),
            enc0.arch.head_dim,
            enc0.arch.rope_theta,
        );
        let rendezvous = RankRendezvous::new(n_ranks);
        let results: Vec<Result<TextEncodeOutput>> = std::thread::scope(|s| {
            let rendezvous = &rendezvous;
            let cos_ref = shared_cos.as_slice();
            let sin_ref = shared_sin.as_slice();
            let mut handles = Vec::with_capacity(n_ranks);
            for (enc_ref, ctx_ref) in ranks_and_ctxs.iter_mut() {
                let enc = *enc_ref;
                let ctx: &mut ExecutionContext = *ctx_ref;
                handles.push(s.spawn(move || {
                    let group = EncoderGroup {
                        pass: RankPassGuard::new(clique, rendezvous, enc.tp.rank),
                        clique,
                        rendezvous,
                        inputs: (embed_ref, cos_ref, sin_ref),
                    };
                    enc.encode_tp_rank(ctx, group, token_ids, token_tags)
                }));
            }
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(r) => r,
                    Err(_) => bail!("Qwen3-VL TP rank worker panicked"),
                })
                .collect()
        });
        ExecutionContext::finish_rank_pass(ranks_and_ctxs, clique, results)
    }

    /// Evaluates Pipeline-Parallel (`PP = 2..8`, contiguous layer shards `0..K`, `K..N`) prompt
    /// encoding across `stages_and_ctxs`, transferring the `[seq_len, hidden_size]` hidden states
    /// directly between GPUs via `MultiGpuCommClique` (`p2p_handoff_bf16_activation`): in FP32
    /// when every stage keeps its activations in FP32 and `p2p_fp8` is off, else in BF16.
    pub fn encode_pp_stages(
        stages_and_ctxs: &mut [(&Qwen3VlEncoder, &mut ExecutionContext)],
        clique: &MultiGpuCommClique,
        p2p_fp8: bool,
        token_ids: &[i64],
        token_tags: &[i64],
    ) -> Result<TextEncodeOutput> {
        if stages_and_ctxs.is_empty() {
            bail!("encode_pp_stages requires at least 1 stage");
        }
        if stages_and_ctxs.len() == 1 {
            let (enc, ctx) = &mut stages_and_ctxs[0];
            return enc.encode_with_context(ctx, token_ids, token_tags);
        }
        if token_ids.is_empty() {
            bail!("encode_pp_stages requires at least 1 token");
        }
        let total_layers = stages_and_ctxs[0].0.arch.num_layers;
        let mut expected_start = 0usize;
        for (stage, _) in stages_and_ctxs.iter() {
            if stage.tp.is_sharded() {
                bail!("a tensor-parallel shard cannot run as a pipeline stage");
            }
            if stage.layer_range.0 != expected_start {
                bail!(
                    "encode_pp_stages: non-contiguous layer ranges: expected start {}, got {:?}",
                    expected_start,
                    stage.layer_range
                );
            }
            expected_start = stage.layer_range.1;
        }
        if expected_start != total_layers {
            bail!(
                "encode_pp_stages: layer ranges end at {expected_start}, expected {total_layers}"
            );
        }

        if !p2p_fp8 && stages_and_ctxs.iter().all(|(stage, _)| stage.f32_acts) {
            return Self::encode_pp_stages_f32(stages_and_ctxs, clique, token_ids, token_tags);
        }

        let seq_len = token_ids.len();
        let arch = &stages_and_ctxs[0].0.arch;
        let d = arch.hidden_size;
        let q_dim = arch.num_q_heads * arch.head_dim;
        let kv_dim = arch.num_kv_heads * arch.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = arch.intermediate_size.max(d).max(q_dim);
        let max_n = (2 * arch.intermediate_size).max(qkv_dim).max(d);
        let align = |x: usize| (x + 255) & !255;

        const TOKEN_CHUNK: usize = 256;
        let chunk_cap = seq_len.min(TOKEN_CHUNK);
        let off_h = 0usize;
        let off_qkv = align(off_h + seq_len * d * 2);
        let off_attn_out = align(off_qkv + seq_len * qkv_dim * 2);
        let off_mlp_mid = align(off_attn_out + seq_len * q_dim * 2);
        let off_cos = align(off_mlp_mid + chunk_cap * max_n * 2);
        let off_sin = align(off_cos + seq_len * (arch.head_dim / 2) * 4);
        let off_qi8 = align(off_sin + seq_len * (arch.head_dim / 2) * 4);
        let off_row_sc = align(off_qi8 + chunk_cap * max_k + 4096);
        let off_ci32 = align(off_row_sc + chunk_cap * 4 + 4096);
        let off_act_buf = align(off_ci32 + (48 << 20).max(chunk_cap * max_n * 4));
        let off_out_f32 =
            align(off_act_buf + (chunk_cap * (3 * max_k + max_n) * 2).max(16 << 20));
        let total_ws = align(off_out_f32 + chunk_cap * d * 4);

        let (cos_tab, sin_tab) =
            build_rope_tables_1d_range(0, seq_len, arch.head_dim, arch.rope_theta);
        let num_stages = stages_and_ctxs.len();
        let mut hidden_states = Vec::new();

        // Keep only the current stage and (during handoff) next stage's pass open so VRAM turns over cleanly!
        let mut prev_stage_idx: Option<usize> = None;
        for s_idx in 0..num_stages {
            {
                let (enc, ctx) = &mut stages_and_ctxs[s_idx];
                ctx.backend().bind_thread();
                ctx.check_cancelled()?;
                ctx.fit_workspace(total_ws)?;
                let stream = ctx.backend().compute_stream();
                if s_idx == 0 {
                    let embed_bf16 = gather_embeddings_bf16(&enc.st, &enc.arch, token_ids)?;
                    ctx.ws.copy_from_host_async(off_h, &embed_bf16, stream)?;
                }
                ctx.ws.upload_slice(off_cos, &cos_tab, stream)?;
                ctx.ws.upload_slice(off_sin, &sin_tab, stream)?;
            }
            if let Some(prev_idx) = prev_stage_idx.take() {
                let (left, right) = stages_and_ctxs.split_at_mut(s_idx);
                let (_, prev_ctx) = &mut left[prev_idx];
                let (_, curr_ctx) = &mut right[0];
                let src_h = prev_ctx.ws.ptr_offset(off_h) as *const c_void;
                let dst_h = curr_ctx.ws.ptr_offset(off_h);
                unsafe {
                    p2p_handoff_bf16_activation(
                        clique,
                        prev_idx,
                        prev_ctx,
                        src_h,
                        s_idx,
                        curr_ctx,
                        dst_h,
                        seq_len,
                        d,
                        p2p_fp8,
                    )?;
                }
                prev_ctx.leave_workspace_idle();
            }

            let (enc, ctx) = &mut stages_and_ctxs[s_idx];
            let guard = enc.streamer.enter_context_pass(ctx, total_ws)?;
            let be_lane = Arc::clone(ctx.backend());
            for m in [chunk_cap, seq_len % TOKEN_CHUNK] {
                if m == 0 {
                    continue;
                }
                prewarm_linear(&be_lane, &enc.specs[0].qkv, m)?;
                prewarm_linear(&be_lane, &enc.specs[0].o_proj, m)?;
                prewarm_linear(&be_lane, &enc.specs[0].gate_up, m)?;
                prewarm_linear(&be_lane, &enc.specs[0].down_proj, m)?;
            }
            let ws_base = ctx.ws.ptr_offset(0) as *mut u8;
            let ws_at =
                |off: usize| -> *mut c_void { unsafe { ws_base.add(off) as *mut c_void } };
            let scratch = LinearScratch {
                q_act_i8: ws_at(off_qi8) as *mut i8,
                row_scales: ws_at(off_row_sc) as *mut f32,
                c_i32: ws_at(off_ci32) as *mut i32,
                act_buf: ws_at(off_act_buf),
            };
            let specs_ref = &enc.specs;
            let arch_ref = &enc.arch;
            enc.streamer
                .run_all_in_context_pass(&guard, ctx, None, |i, blob_ptr, be| unsafe {
                    let sp = &specs_ref[i];
                    let s_ptr = be.compute_stream();
                    let base_u8 = blob_ptr as *const u8;
                    let h_ptr = ws_at(off_h);
                    let qkv_ptr = ws_at(off_qkv);
                    let attn_out_ptr = ws_at(off_attn_out);
                    let mlp_mid_ptr = ws_at(off_mlp_mid);

                    for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                        let m = (seq_len - t0).min(TOKEN_CHUNK);
                        exec_linear(
                            be,
                            &sp.qkv,
                            blob_ptr,
                            (h_ptr as *const u8).add(t0 * d * 2) as *const c_void,
                            m,
                            DType::BF16,
                            InputAct::RmsNorm,
                            base_u8.add(sp.in_norm_off) as *const c_void,
                            RMS_EPS,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            (qkv_ptr as *mut u8).add(t0 * qkv_dim * 2) as *mut c_void,
                            &scratch,
                        )?;
                    }

                    let q_ptr = qkv_ptr;
                    let k_ptr = (qkv_ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                    let v_ptr = (qkv_ptr as *const u8).add((q_dim + kv_dim) * 2) as *const c_void;
                    let qn_ptr = sp
                        .q_norm_off
                        .map(|o| base_u8.add(o) as *const c_void)
                        .unwrap_or(std::ptr::null());
                    let kn_ptr = sp
                        .k_norm_off
                        .map(|o| base_u8.add(o) as *const c_void)
                        .unwrap_or(std::ptr::null());
                    dk_qk_rms_rope_split_half_bf16(
                        q_ptr,
                        qkv_dim as i64,
                        k_ptr,
                        qkv_dim as i64,
                        qn_ptr,
                        kn_ptr,
                        ws_at(off_cos) as *const f32,
                        ws_at(off_sin) as *const f32,
                        seq_len as i64,
                        arch_ref.num_q_heads as i32,
                        arch_ref.num_kv_heads as i32,
                        arch_ref.head_dim as i32,
                        arch_ref.head_dim as i32,
                        sp.qk_norm_eps(),
                        0,
                        s_ptr,
                    );
                    flash_attn_bf16_checked(
                        q_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        k_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        v_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        attn_out_ptr,
                        1,
                        seq_len,
                        seq_len,
                        arch_ref.num_q_heads,
                        arch_ref.num_kv_heads,
                        arch_ref.head_dim,
                        true,
                        s_ptr,
                    )?;

                    for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                        let m = (seq_len - t0).min(TOKEN_CHUNK);
                        let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                        exec_linear(
                            be,
                            &sp.o_proj,
                            blob_ptr,
                            (attn_out_ptr as *const u8).add(t0 * q_dim * 2) as *const c_void,
                            m,
                            DType::BF16,
                            InputAct::None,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::AddResidual,
                            h_chunk,
                            std::ptr::null(),
                            std::ptr::null(),
                            h_chunk,
                            &scratch,
                        )?;
                    }

                    for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                        let m = (seq_len - t0).min(TOKEN_CHUNK);
                        let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                        exec_linear(
                            be,
                            &sp.gate_up,
                            blob_ptr,
                            h_chunk,
                            m,
                            DType::BF16,
                            InputAct::RmsNorm,
                            base_u8.add(sp.post_norm_off) as *const c_void,
                            RMS_EPS,
                            EpilogueMode::None,
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            std::ptr::null(),
                            mlp_mid_ptr,
                            &scratch,
                        )?;
                        exec_linear(
                            be,
                            &sp.down_proj,
                            blob_ptr,
                            mlp_mid_ptr,
                            m,
                            DType::BF16,
                            InputAct::SwiGlu,
                            std::ptr::null(),
                            0.0,
                            EpilogueMode::AddResidual,
                            h_chunk,
                            std::ptr::null(),
                            std::ptr::null(),
                            h_chunk,
                            &scratch,
                        )?;
                    }
                    Ok(())
                })?;

            if s_idx + 1 == num_stages {
                hidden_states.reserve(seq_len * d);
                for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TOKEN_CHUNK);
                    unsafe {
                        dk_cast_bf16_to_f32(
                            ws_at(off_h + t0 * d * 2),
                            ws_at(off_out_f32) as *mut f32,
                            (m * d) as i64,
                            be_lane.compute_stream(),
                        );
                    }
                    hidden_states
                        .extend_from_slice(&ctx.ws.download_vec::<f32>(off_out_f32, m * d)?);
                }
                guard.finish_pass(ctx)?;
                ctx.leave_workspace_idle();
            } else {
                // Synchronize compute stream while `ctx.ws` stays mapped for P2P handoff to `s_idx + 1`.
                be_lane.sync_compute()?;
                drop(guard);
                prev_stage_idx = Some(s_idx);
            }
        }

        Ok(TextEncodeOutput {
            token_ids: token_ids.to_vec(),
            token_tags: token_tags.to_vec(),
            hidden_states,
            seq_len,
        })
    }

    /// `encode_pp_stages` with activations in FP32: the stages hand each other the FP32
    /// residual stream as it is.
    fn encode_pp_stages_f32(
        stages_and_ctxs: &mut [(&Qwen3VlEncoder, &mut ExecutionContext)],
        clique: &MultiGpuCommClique,
        token_ids: &[i64],
        token_tags: &[i64],
    ) -> Result<TextEncodeOutput> {
        let seq_len = token_ids.len();
        let arch = stages_and_ctxs[0].0.arch.clone();
        let d = arch.hidden_size;
        let lay = F32PassLayout::plan(&arch, seq_len, 0, 0);
        let (cos_tab, sin_tab) =
            build_rope_tables_1d_range(0, seq_len, arch.head_dim, arch.rope_theta);
        let num_stages = stages_and_ctxs.len();
        let mut hidden_states = Vec::new();

        // Only the current stage's pass is open, and during a handoff the next stage's
        // workspace beside it.
        let mut prev_stage_idx: Option<usize> = None;
        for s_idx in 0..num_stages {
            {
                let (enc, ctx) = &mut stages_and_ctxs[s_idx];
                ctx.backend().bind_thread();
                ctx.check_cancelled()?;
                ctx.fit_workspace(lay.total)?;
                let stream = ctx.backend().compute_stream();
                if s_idx == 0 {
                    let embed = gather_embeddings_f32(&enc.st, &enc.arch, token_ids)?;
                    ctx.ws.upload_slice(lay.off_h, &embed, stream)?;
                }
                ctx.ws.upload_slice(lay.off_cos, &cos_tab, stream)?;
                ctx.ws.upload_slice(lay.off_sin, &sin_tab, stream)?;
            }
            if let Some(prev_idx) = prev_stage_idx.take() {
                let (left, right) = stages_and_ctxs.split_at_mut(s_idx);
                let (_, prev_ctx) = &mut left[prev_idx];
                let (_, curr_ctx) = &mut right[0];
                let src_h = prev_ctx.ws.ptr_offset(lay.off_h) as *const c_void;
                let dst_h = curr_ctx.ws.ptr_offset(lay.off_h);
                unsafe {
                    // An FP32 value crosses as two 16-bit ones, uncompressed.
                    p2p_handoff_bf16_activation(
                        clique,
                        prev_idx,
                        prev_ctx,
                        src_h,
                        s_idx,
                        curr_ctx,
                        dst_h,
                        seq_len,
                        2 * d,
                        false,
                    )?;
                }
                prev_ctx.leave_workspace_idle();
            }

            let (enc, ctx) = &mut stages_and_ctxs[s_idx];
            let guard = enc.streamer.enter_context_pass(ctx, lay.total)?;
            let be_lane = Arc::clone(ctx.backend());
            let ws_base = ctx.ws.ptr_offset(0) as *mut u8;
            let specs_ref = &enc.specs;
            let arch_ref = &enc.arch;
            enc.streamer
                .run_all_in_context_pass(&guard, ctx, None, |i, blob_ptr, be| unsafe {
                    run_layer_f32(
                        be,
                        &specs_ref[i],
                        blob_ptr,
                        arch_ref,
                        ws_base,
                        &lay,
                        seq_len,
                        None,
                        ResidualPass::Local,
                    )
                })?;

            if s_idx + 1 == num_stages {
                hidden_states = ctx.ws.download_vec::<f32>(lay.off_h, seq_len * d)?;
                guard.finish_pass(ctx)?;
                ctx.leave_workspace_idle();
            } else {
                // The workspace stays mapped for the handoff to the next stage.
                be_lane.sync_compute()?;
                drop(guard);
                prev_stage_idx = Some(s_idx);
            }
        }

        Ok(TextEncodeOutput {
            token_ids: token_ids.to_vec(),
            token_tags: token_tags.to_vec(),
            hidden_states,
            seq_len,
        })
    }

    /// `encode` for a prompt with images: `spans` gives, in prompt order, what the vision
    /// tower returned for each. The token ids at an image's positions are not read.
    pub fn encode_with_vision(
        &mut self,
        token_ids: &[i64],
        token_tags: &[i64],
        spans: &[VisionSpan],
    ) -> Result<TextEncodeOutput> {
        let (out, _) = self.encode_internal(token_ids, token_tags, None, false, spans)?;
        Ok(out)
    }

    pub fn cache_prefix(
        &mut self,
        prefix_ids: &[i64],
        prefix_tags: &[i64],
    ) -> Result<Qwen3VlPrefixCache> {
        if prefix_ids.len() != prefix_tags.len() {
            bail!("expected one tag per prefix token");
        }
        let (out, kv_opt) = self.encode_internal(prefix_ids, prefix_tags, None, true, &[])?;
        let output_bytes = (out.token_ids.capacity() + out.token_tags.capacity()) * size_of::<i64>()
            + out.hidden_states.capacity() * size_of::<f32>();
        Ok(Qwen3VlPrefixCache {
            prefix_token_ids: out.token_ids,
            prefix_token_tags: out.token_tags,
            prefix_hidden_states: out.hidden_states,
            kv: crate::PrefixKv::capture(
                &self.prefix_owner,
                self.kv_dtype(),
                prefix_ids.len(),
                self.arch.num_kv_heads * self.arch.head_dim,
                self.specs.len(),
                kv_opt.context("encoder did not capture prefix keys and values")?,
                output_bytes,
            )?,
        })
    }

    /// Encodes `suffix_ids` conditioned on `prefix`'s cached KV states and concatenates
    /// `[prefix_hidden_states; suffix_hidden_states]` to match full `[prefix ++ suffix]` encoding!
    pub fn encode_with_prefix(
        &mut self,
        prefix: &Qwen3VlPrefixCache,
        suffix_ids: &[i64],
        suffix_tags: &[i64],
    ) -> Result<TextEncodeOutput> {
        prefix.kv.check(&self.prefix_owner, self.kv_dtype())?;
        if suffix_ids.len() != suffix_tags.len() {
            bail!("expected one tag per suffix token");
        }
        if suffix_ids.is_empty() {
            return Ok(TextEncodeOutput {
                token_ids: prefix.prefix_token_ids.clone(),
                token_tags: prefix.prefix_token_tags.clone(),
                hidden_states: prefix.prefix_hidden_states.clone(),
                seq_len: prefix.prefix_token_ids.len(),
            });
        }
        let (suf_out, _) =
            self.encode_internal(suffix_ids, suffix_tags, Some(prefix), false, &[])?;
        let total_len = prefix.prefix_token_ids.len() + suf_out.seq_len;
        let mut token_ids = Vec::with_capacity(total_len);
        token_ids.extend_from_slice(&prefix.prefix_token_ids);
        token_ids.extend_from_slice(&suf_out.token_ids);
        let mut token_tags = Vec::with_capacity(total_len);
        token_tags.extend_from_slice(&prefix.prefix_token_tags);
        token_tags.extend_from_slice(&suf_out.token_tags);
        let mut hidden_states = Vec::with_capacity(total_len * self.arch.hidden_size);
        hidden_states.extend_from_slice(&prefix.prefix_hidden_states);
        hidden_states.extend_from_slice(&suf_out.hidden_states);
        Ok(TextEncodeOutput {
            token_ids,
            token_tags,
            hidden_states,
            seq_len: total_len,
        })
    }

    /// The 16-bit float type this encoder's attention reads its keys and values in.
    fn kv_dtype(&self) -> DType {
        if self.f32_acts {
            DType::F16
        } else {
            DType::BF16
        }
    }

    /// `encode_with_vision_and_context` with activations in FP32.
    fn encode_f32_with_context(
        &self,
        ctx: &mut ExecutionContext,
        token_ids: &[i64],
        token_tags: &[i64],
        vision: &[VisionSpan],
        group: Option<EncoderGroup<'_>>,
    ) -> Result<TextEncodeOutput> {
        let seq_len = token_ids.len();
        let d = self.arch.hidden_size;
        let owned_embed;
        let owned_rope;
        let (embed, cos_tab, sin_tab, deepstack, deepstack_layers, vision_tokens) =
            if let Some((embed, cos, sin)) = group.as_ref().map(|g| g.inputs) {
                (embed, cos, sin, Vec::new(), 0, 0)
            } else {
                let (embeddings, stack, layers, tokens) =
                    f32_pass_inputs(&self.st, &self.arch, token_ids, vision)?;
                owned_embed = embeddings;
                owned_rope = if vision.is_empty() {
                    build_rope_tables_1d_range(0, seq_len, self.arch.head_dim, self.arch.rope_theta)
                } else {
                    build_mrope_tables(seq_len, vision, self.arch.head_dim, self.arch.rope_theta)?
                };
                (
                    bytemuck::cast_slice(&owned_embed),
                    owned_rope.0.as_slice(),
                    owned_rope.1.as_slice(),
                    stack,
                    layers,
                    tokens,
                )
            };
        let mut arch = self.arch.clone();
        if group.is_some() {
            arch.num_q_heads /= self.tp.world_size;
            arch.num_kv_heads /= self.tp.world_size;
            arch.intermediate_size /= self.tp.world_size;
        }
        let lay = F32PassLayout::plan(&arch, seq_len, 0, deepstack.len());
        let guard = self.streamer.enter_context_pass(ctx, lay.total)?;
        // Keep the rank guard inside the weight lease, as in the quantized pass.
        let group = group;
        let be_lane = Arc::clone(ctx.backend());
        let stream = be_lane.compute_stream();
        ctx.ws.copy_from_host_async(lay.off_h, embed, stream)?;
        if !deepstack.is_empty() {
            ctx.ws.upload_slice(lay.off_deepstack, &deepstack, stream)?;
        }
        ctx.ws.upload_slice(lay.off_cos, cos_tab, stream)?;
        ctx.ws.upload_slice(lay.off_sin, sin_tab, stream)?;

        let ws_base = ctx.ws.ptr_offset(0) as *mut u8;
        let specs_ref = &self.specs;
        let prewarm = group.is_some() && ctx.mark_prewarmed(((seq_len as u64) << 16) | 0x4650);
        self.streamer
            .run_all_in_context_pass(&guard, ctx, None, |i, blob_ptr, be| unsafe {
                if i == 0 {
                    if prewarm {
                        run_layer_f32(
                            be,
                            &specs_ref[i],
                            blob_ptr,
                            &arch,
                            ws_base,
                            &lay,
                            seq_len,
                            None,
                            ResidualPass::WarmShard,
                        )?;
                        be.sync_compute()?;
                    }
                    if let Some(g) = &group {
                        g.rendezvous.wait()?;
                    }
                }
                run_layer_f32(
                    be,
                    &specs_ref[i],
                    blob_ptr,
                    &arch,
                    ws_base,
                    &lay,
                    seq_len,
                    None,
                    group.as_ref().map_or(ResidualPass::Local, |g| {
                        ResidualPass::Reduce(g.clique, self.tp.rank)
                    }),
                )?;
                if i < deepstack_layers {
                    add_deepstack_f32(
                        ws_base,
                        &lay,
                        vision,
                        i,
                        vision_tokens,
                        d,
                        be.compute_stream(),
                    );
                }
                Ok(())
            })?;

        let hidden_states = if self.tp.rank == 0 {
            ctx.ws.download_vec::<f32>(lay.off_h, seq_len * d)?
        } else {
            be_lane.sync_compute()?;
            Vec::new()
        };
        if let Some(g) = &group {
            ctx.check_cancelled()?;
            g.rendezvous.wait()?;
        }
        guard.finish_pass(ctx)?;
        ctx.leave_workspace_idle();
        if let Some(g) = group {
            g.pass.finish();
        }

        Ok(TextEncodeOutput {
            token_ids: token_ids.to_vec(),
            token_tags: token_tags.to_vec(),
            hidden_states,
            seq_len,
        })
    }

    /// `encode_internal` with activations in FP32. The keys and values of a prefix are FP16.
    fn encode_internal_f32(
        &mut self,
        token_ids: &[i64],
        token_tags: &[i64],
        prefix: Option<&Qwen3VlPrefixCache>,
        capture_kv: bool,
        vision: &[VisionSpan],
    ) -> Result<(TextEncodeOutput, Option<Vec<(Vec<u8>, Vec<u8>)>>)> {
        let seq_len = token_ids.len();
        let prefix_len = prefix.map(|p| p.prefix_token_ids.len()).unwrap_or(0);
        let d = self.arch.hidden_size;
        let kv_dim = self.arch.num_kv_heads * self.arch.head_dim;
        let (embed, deepstack, deepstack_layers, vision_tokens) =
            f32_pass_inputs(&self.st, &self.arch, token_ids, vision)?;
        let keeps_kv = prefix.is_some() || capture_kv;
        let lay = F32PassLayout::plan(
            &self.arch,
            seq_len,
            if keeps_kv { prefix_len + seq_len } else { 0 },
            deepstack.len(),
        );

        self.ws.fit(lay.total)?;
        let res = (|| -> Result<(TextEncodeOutput, Option<Vec<(Vec<u8>, Vec<u8>)>>)> {
            let ws = &self.ws;
            let stream = self.backend.compute_stream();
            ws.upload_slice(lay.off_h, &embed, stream)?;
            if !deepstack.is_empty() {
                ws.upload_slice(lay.off_deepstack, &deepstack, stream)?;
            }
            let (cos_tab, sin_tab) = if vision.is_empty() {
                build_rope_tables_1d_range(
                    prefix_len,
                    seq_len,
                    self.arch.head_dim,
                    self.arch.rope_theta,
                )
            } else {
                build_mrope_tables(seq_len, vision, self.arch.head_dim, self.arch.rope_theta)?
            };
            ws.upload_slice(lay.off_cos, &cos_tab, stream)?;
            ws.upload_slice(lay.off_sin, &sin_tab, stream)?;

            let ws_base = ws.ptr_offset(0) as *mut u8;
            let specs_ref = &self.specs;
            let arch_ref = &self.arch;
            let mut captured_kv = Vec::new();
            self.streamer.run_all(None, |i, blob_ptr, be| unsafe {
                let s_ptr = be.compute_stream();
                if let Some(pfx_cache) = prefix {
                    let (ref pk, ref pv) = pfx_cache.kv.layers[i];
                    ws.copy_from_host_async(lay.off_k_full, pk, s_ptr)?;
                    ws.copy_from_host_async(lay.off_v_full, pv, s_ptr)?;
                }
                run_layer_f32(
                    be,
                    &specs_ref[i],
                    blob_ptr,
                    arch_ref,
                    ws_base,
                    &lay,
                    seq_len,
                    keeps_kv.then_some(prefix_len),
                    ResidualPass::Local,
                )?;
                if capture_kv {
                    let bytes = seq_len * kv_dim * 2;
                    captured_kv.push((
                        ws.download_vec::<u8>(lay.off_k_full, bytes)?,
                        ws.download_vec::<u8>(lay.off_v_full, bytes)?,
                    ));
                }
                if i < deepstack_layers {
                    add_deepstack_f32(ws_base, &lay, vision, i, vision_tokens, d, s_ptr);
                }
                Ok(())
            })?;

            let hidden_states = ws.download_vec::<f32>(lay.off_h, seq_len * d)?;
            Ok((
                TextEncodeOutput {
                    token_ids: token_ids.to_vec(),
                    token_tags: token_tags.to_vec(),
                    hidden_states,
                    seq_len,
                },
                capture_kv.then_some(captured_kv),
            ))
        })();
        self.ws.leave_idle();
        res
    }

    fn encode_internal(
        &mut self,
        token_ids: &[i64],
        token_tags: &[i64],
        prefix: Option<&Qwen3VlPrefixCache>,
        capture_kv: bool,
        vision: &[VisionSpan],
    ) -> Result<(TextEncodeOutput, Option<Vec<(Vec<u8>, Vec<u8>)>>)> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        if token_ids.is_empty() {
            bail!("Qwen3VlEncoder::encode requires at least 1 token");
        }
        if self.tp.is_sharded() {
            bail!("a tensor-parallel encoder requires its full workgroup");
        }
        if !vision.is_empty() && (prefix.is_some() || capture_kv) {
            bail!("a prompt with images cannot be encoded against a cached prefix");
        }
        if self.f32_acts {
            return self.encode_internal_f32(token_ids, token_tags, prefix, capture_kv, vision);
        }
        let seq_len = token_ids.len();
        let prefix_len = prefix.map(|p| p.prefix_token_ids.len()).unwrap_or(0);
        let total_kv_len = prefix_len + seq_len;

        let d = self.arch.hidden_size;
        let q_dim = self.arch.num_q_heads * self.arch.head_dim;
        let kv_dim = self.arch.num_kv_heads * self.arch.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let max_k = self.arch.intermediate_size.max(d).max(q_dim);
        let max_n = (2 * self.arch.intermediate_size).max(qkv_dim).max(d);

        let mut embed_bf16 = gather_embeddings_bf16(&self.st, &self.arch, token_ids)?;
        let align = |x: usize| (x + 255) & !255;

        let deepstack_layers = vision.first().map_or(0, |e| e.deepstack.len());
        let vision_tokens: usize = vision.iter().map(VisionSpan::size).sum();
        let mut next_free = 0usize;
        for e in vision {
            if e.index < next_free || e.index + e.size() > seq_len {
                bail!("the images of a prompt overlap or run past its {seq_len} tokens");
            }
            next_free = e.index + e.size();
            if e.merged.len() != e.size() * d
                || e.deepstack.len() != deepstack_layers
                || e.deepstack.iter().any(|l| l.len() != e.size() * d)
            {
                bail!(
                    "an image's embeddings do not match its grid of {} by {} and width {d}",
                    e.rows,
                    e.cols
                );
            }
            embed_bf16[e.index * d * 2..(e.index + e.size()) * d * 2]
                .copy_from_slice(&crate::qwen3_vl_vision::to_bf16_bytes(&e.merged));
        }
        if deepstack_layers > self.arch.num_layers {
            bail!("more DeepStack layers than the encoder has layers");
        }
        // Layer by layer, the rows every image adds at its positions.
        let mut deepstack_bf16 = Vec::with_capacity(deepstack_layers * vision_tokens * d * 2);
        for layer in 0..deepstack_layers {
            for e in vision {
                deepstack_bf16
                    .extend_from_slice(&crate::qwen3_vl_vision::to_bf16_bytes(&e.deepstack[layer]));
            }
        }

        const TOKEN_CHUNK: usize = 256;
        let chunk_cap = seq_len.min(TOKEN_CHUNK);

        let off_h = 0usize;
        let off_qkv = align(off_h + seq_len * d * 2);
        let off_attn_out = align(off_qkv + seq_len * qkv_dim * 2);
        let off_mlp_mid = align(off_attn_out + seq_len * q_dim * 2);
        let off_cos = align(off_mlp_mid + chunk_cap * max_n * 2);
        let off_sin = align(off_cos + seq_len * (self.arch.head_dim / 2) * 4);
        let off_qi8 = align(off_sin + seq_len * (self.arch.head_dim / 2) * 4);
        let off_row_sc = align(off_qi8 + chunk_cap * max_k + 4096);
        let off_ci32 = align(off_row_sc + chunk_cap * 4 + 4096);
        let off_act_buf = align(off_ci32 + (48 << 20).max(chunk_cap * max_n * 4));
        let off_out_f32 = align(off_act_buf + (chunk_cap * (3 * max_k + max_n) * 2).max(16 << 20));
        let off_k_full = align(off_out_f32 + chunk_cap * d * 4);
        let kv_buf_bytes = if prefix.is_some() || capture_kv {
            align(total_kv_len * kv_dim * 2)
        } else {
            256
        };
        let off_v_full = align(off_k_full + kv_buf_bytes);
        let off_deepstack = align(off_v_full + kv_buf_bytes);
        let total_ws = align(off_deepstack + deepstack_bf16.len().max(256));

        self.ws.fit(total_ws)?;
        let res = (|| -> Result<(TextEncodeOutput, Option<Vec<(Vec<u8>, Vec<u8>)>>)> {
            let ws = &self.ws;
            let stream = self.backend.compute_stream();
            ws.copy_from_host_async(off_h, &embed_bf16, stream)?;
            if !deepstack_bf16.is_empty() {
                ws.copy_from_host_async(off_deepstack, &deepstack_bf16, stream)?;
            }
            let (cos_tab, sin_tab) = if vision.is_empty() {
                build_rope_tables_1d_range(
                    prefix_len,
                    seq_len,
                    self.arch.head_dim,
                    self.arch.rope_theta,
                )
            } else {
                build_mrope_tables(seq_len, vision, self.arch.head_dim, self.arch.rope_theta)?
            };
            ws.upload_slice(off_cos, &cos_tab, stream)?;
            ws.upload_slice(off_sin, &sin_tab, stream)?;

            for m in [chunk_cap, seq_len % TOKEN_CHUNK] {
                if m == 0 {
                    continue;
                }
                prewarm_linear(&self.backend, &self.specs[0].qkv, m)?;
                prewarm_linear(&self.backend, &self.specs[0].o_proj, m)?;
                prewarm_linear(&self.backend, &self.specs[0].gate_up, m)?;
                prewarm_linear(&self.backend, &self.specs[0].down_proj, m)?;
            }

            let scratch = LinearScratch {
                q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
                row_scales: ws.ptr_offset(off_row_sc) as *mut f32,
                c_i32: ws.ptr_offset(off_ci32) as *mut i32,
                act_buf: ws.ptr_offset(off_act_buf),
            };
            let specs_ref = &self.specs;
            let arch_ref = &self.arch;
            let mut captured_kv = if capture_kv {
                Vec::with_capacity(self.arch.num_layers)
            } else {
                Vec::new()
            };

            self.streamer.run_all(None, |i, blob_ptr, be| unsafe {
                let sp = &specs_ref[i];
                let s_ptr = be.compute_stream();
                let base_u8 = blob_ptr as *const u8;
                let h_ptr = ws.ptr_offset(off_h);
                let qkv_ptr = ws.ptr_offset(off_qkv);
                let attn_out_ptr = ws.ptr_offset(off_attn_out);
                let mlp_mid_ptr = ws.ptr_offset(off_mlp_mid);

                for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TOKEN_CHUNK);
                    exec_linear(
                        be,
                        &sp.qkv,
                        blob_ptr,
                        (h_ptr as *const u8).add(t0 * d * 2) as *const c_void,
                        m,
                        DType::BF16,
                        InputAct::RmsNorm,
                        base_u8.add(sp.in_norm_off) as *const c_void,
                        RMS_EPS,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        (qkv_ptr as *mut u8).add(t0 * qkv_dim * 2) as *mut c_void,
                        &scratch,
                    )?;
                }

                let q_ptr = qkv_ptr;
                let k_ptr = (qkv_ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                let v_ptr = (qkv_ptr as *const u8).add((q_dim + kv_dim) * 2) as *const c_void;
                let qn_ptr = sp
                    .q_norm_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                let kn_ptr = sp
                    .k_norm_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());
                dk_qk_rms_rope_split_half_bf16(
                    q_ptr,
                    qkv_dim as i64,
                    k_ptr,
                    qkv_dim as i64,
                    qn_ptr,
                    kn_ptr,
                    ws.ptr_offset(off_cos) as *const f32,
                    ws.ptr_offset(off_sin) as *const f32,
                    seq_len as i64,
                    arch_ref.num_q_heads as i32,
                    arch_ref.num_kv_heads as i32,
                    arch_ref.head_dim as i32,
                    arch_ref.head_dim as i32,
                    sp.qk_norm_eps(),
                    0,
                    s_ptr,
                );

                if let Some(pfx_cache) = prefix {
                    let (ref pk, ref pv) = pfx_cache.kv.layers[i];
                    ws.copy_from_host_async(off_k_full, pk, s_ptr)?;
                    ws.copy_from_host_async(off_v_full, pv, s_ptr)?;
                    let kf_ptr = ws.ptr_offset(off_k_full);
                    let vf_ptr = ws.ptr_offset(off_v_full);
                    dk_kv_cache_write_prefill_bf16(
                        k_ptr,
                        v_ptr,
                        qkv_dim as i64,
                        kf_ptr,
                        vf_ptr,
                        prefix_len as i32,
                        seq_len as i32,
                        kv_dim as i32,
                        s_ptr,
                    );
                    flash_attn_bf16_checked(
                        q_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        kf_ptr,
                        total_kv_len * kv_dim,
                        kv_dim,
                        vf_ptr,
                        total_kv_len * kv_dim,
                        kv_dim,
                        attn_out_ptr,
                        1,
                        seq_len,
                        total_kv_len,
                        arch_ref.num_q_heads,
                        arch_ref.num_kv_heads,
                        arch_ref.head_dim,
                        true,
                        s_ptr,
                    )?;
                } else {
                    if capture_kv {
                        let kf_ptr = ws.ptr_offset(off_k_full);
                        let vf_ptr = ws.ptr_offset(off_v_full);
                        dk_kv_cache_write_prefill_bf16(
                            k_ptr,
                            v_ptr,
                            qkv_dim as i64,
                            kf_ptr,
                            vf_ptr,
                            0,
                            seq_len as i32,
                            kv_dim as i32,
                            s_ptr,
                        );
                        let slice_b = seq_len * kv_dim * 2;
                        let k_host = ws.download_vec::<u8>(off_k_full, slice_b)?;
                        let v_host = ws.download_vec::<u8>(off_v_full, slice_b)?;
                        captured_kv.push((k_host, v_host));
                    }
                    flash_attn_bf16_checked(
                        q_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        k_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        v_ptr,
                        seq_len * qkv_dim,
                        qkv_dim,
                        attn_out_ptr,
                        1,
                        seq_len,
                        seq_len,
                        arch_ref.num_q_heads,
                        arch_ref.num_kv_heads,
                        arch_ref.head_dim,
                        true,
                        s_ptr,
                    )?;
                }

                for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TOKEN_CHUNK);
                    let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                    exec_linear(
                        be,
                        &sp.o_proj,
                        blob_ptr,
                        (attn_out_ptr as *const u8).add(t0 * q_dim * 2) as *const c_void,
                        m,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::AddResidual,
                        h_chunk,
                        std::ptr::null(),
                        std::ptr::null(),
                        h_chunk,
                        &scratch,
                    )?;
                }

                for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                    let m = (seq_len - t0).min(TOKEN_CHUNK);
                    let h_chunk = (h_ptr as *mut u8).add(t0 * d * 2) as *mut c_void;
                    exec_linear(
                        be,
                        &sp.gate_up,
                        blob_ptr,
                        h_chunk,
                        m,
                        DType::BF16,
                        InputAct::RmsNorm,
                        base_u8.add(sp.post_norm_off) as *const c_void,
                        RMS_EPS,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        mlp_mid_ptr,
                        &scratch,
                    )?;

                    exec_linear(
                        be,
                        &sp.down_proj,
                        blob_ptr,
                        mlp_mid_ptr,
                        m,
                        DType::BF16,
                        InputAct::SwiGlu,
                        std::ptr::null(),
                        0.0,
                        EpilogueMode::AddResidual,
                        h_chunk,
                        std::ptr::null(),
                        std::ptr::null(),
                        h_chunk,
                        &scratch,
                    )?;
                }

                if i < deepstack_layers {
                    let mut row = i * vision_tokens;
                    for e in vision {
                        dk_add_inplace_bf16(
                            ws.ptr_offset(off_h + e.index * d * 2),
                            ws.ptr_offset(off_deepstack + row * d * 2),
                            (e.size() * d) as i64,
                            s_ptr,
                        );
                        row += e.size();
                    }
                }

                Ok(())
            })?;

            let mut hidden_states = Vec::with_capacity(seq_len * d);
            for t0 in (0..seq_len).step_by(TOKEN_CHUNK) {
                let m = (seq_len - t0).min(TOKEN_CHUNK);
                unsafe {
                    dk_cast_bf16_to_f32(
                        ws.ptr_offset(off_h + t0 * d * 2),
                        ws.ptr_offset(off_out_f32) as *mut f32,
                        (m * d) as i64,
                        self.backend.compute_stream(),
                    );
                }
                hidden_states.extend_from_slice(&ws.download_vec::<f32>(off_out_f32, m * d)?);
            }

            Ok((
                TextEncodeOutput {
                    token_ids: token_ids.to_vec(),
                    token_tags: token_tags.to_vec(),
                    hidden_states,
                    seq_len,
                },
                if capture_kv { Some(captured_kv) } else { None },
            ))
        })();
        self.ws.leave_idle();
        res
    }
    pub fn exact_footprint(&self) -> ExactFootprint {
        ExactFootprint::new(
            "qwen3_vl_encoder",
            0,
            if self.ws.is_unmapped() {
                128 << 20
            } else {
                self.ws.mapped_bytes()
            },
            self.streamer.block_caps_bytes().to_vec(),
        )
    }
}

impl ParkableStage for Qwen3VlEncoder {
    fn stage_name(&self) -> &str {
        "qwen3_vl_encoder"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = 0usize;
        freed += self.ws.release()?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        let _ = self.ckpt_path.as_path();
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let restored = self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(restored)
    }
}

/// One-shot convenience wrapper: loads Qwen3 / Qwen3-VL, encodes `token_ids` under `backend`'s hard VRAM budget,
/// and drops all model & scratch VMM allocations before returning (`0` surviving VRAM bytes).
pub fn encode_qwen3vl_tokens(
    backend: &Arc<CudaBackend>,
    ckpt_path: impl AsRef<Path>,
    token_ids: &[i64],
    token_tags: &[i64],
) -> Result<TextEncodeOutput> {
    let mut enc = Qwen3VlEncoder::load(backend, ckpt_path)?;
    let out = enc.encode(token_ids, token_tags)?;
    drop(enc);
    backend.sync_all()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{mrope_positions, VisionSpan};

    #[test]
    fn fused_and_separate_projections_agree_on_grouped_query_widths() {
        use super::{QwenEncoderArch, SafetensorsFile};
        use dinkster_safetensors::{write_raw_safetensors, RawSafetensorEntry};
        let path = std::env::temp_dir().join(format!("qwen_groups_{}.safetensors", std::process::id()));
        let common = [
            ("embed_tokens", [3, 8]), ("layers.0.self_attn.q_norm", [2, 1]),
            ("layers.0.self_attn.o_proj", [8, 16]), ("layers.0.mlp.down_proj", [8, 12]),
        ];
        let separate = [
            ("layers.0.self_attn.q_proj", [16, 8]), ("layers.0.self_attn.k_proj", [4, 8]),
            ("layers.0.self_attn.v_proj", [4, 8]), ("layers.0.mlp.gate_proj", [12, 8]),
            ("layers.0.mlp.up_proj", [12, 8]),
        ];
        let mut fused = [("layers.0.self_attn.qkv_proj", [24, 8]), ("layers.0.mlp.gate_up_proj", [24, 8])];
        let detect = |parts: &[(&str, [usize; 2])]| {
            let tensors: Vec<_> = common.iter().chain(parts).map(|(name, shape)| {
                (format!("{name}.weight"), shape, vec![0; shape[0] * shape[1] * 2])
            }).collect();
            let entries: Vec<_> = tensors.iter().map(|(name, shape, data)| RawSafetensorEntry {
                name, dtype: "BF16", shape: *shape, data,
            }).collect();
            write_raw_safetensors(&path, &[], &entries).unwrap();
            QwenEncoderArch::detect(&SafetensorsFile::open(&path).unwrap())
        };
        for parts in [&separate[..], &fused[..]] {
            let arch = detect(parts).unwrap();
            assert_eq!((arch.num_q_heads, arch.num_kv_heads, arch.intermediate_size), (8, 2, 12));
        }
        assert!(detect(&[fused[0], fused[1], separate[1]]).is_err());
        assert!(detect(&[fused[0], fused[1], separate[4]]).is_err());
        fused[0].1[0] = 23;
        assert!(detect(&fused).is_err());
        std::fs::remove_file(path).unwrap();
    }

    /// A prompt of 15 tokens with an image of 2 rows by 3 columns at token 2 and one of
    /// 3 rows by 1 column at token 10: the positions `qwen2vl_mrope_position_ids` of
    /// ComfyUI `9088485` gives it.
    #[test]
    fn positions_of_a_prompt_with_two_images_match_the_reference() {
        let span = |index, rows, cols| VisionSpan {
            index,
            rows,
            cols,
            merged: Vec::new(),
            deepstack: Vec::new(),
        };
        let pos = mrope_positions(15, &[span(2, 2, 3), span(10, 3, 1)]);
        let ints = |axis: &[f32]| axis.iter().map(|v| *v as i64).collect::<Vec<_>>();
        assert_eq!(ints(&pos[0]), [0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 7, 7, 10, 11]);
        assert_eq!(ints(&pos[1]), [0, 1, 2, 2, 2, 3, 3, 3, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!(ints(&pos[2]), [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7, 7, 7, 10, 11]);
    }
}
