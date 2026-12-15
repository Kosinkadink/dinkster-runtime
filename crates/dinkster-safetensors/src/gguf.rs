//! Zero-copy GGUF v2/v3 memory-mapped archive parser & block dequantizer (`F32`, `F16`, `BF16`,
//! `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`).
//.
//! GGUF stores tensor dimensions innermost-first (`ne[0] = in_features, ne[1] = out_features`),
//! which has the exact same row-major byte order in memory as PyTorch/Safetensors `[out_features, in_features]`.
//! Reversing `ne[0..n_dims]` into `TensorMeta::shape` makes GGUF checkpoints 100% transparent
//! to every `dinkster-models` and `dinkster-nn` loader.

use crate::TensorMeta;
use anyhow::{bail, Context, Result};
use dinkster_hal::DType;
use half::{bf16, f16};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_I8: u32 = 24;
pub const GGML_TYPE_I16: u32 = 25;
pub const GGML_TYPE_I32: u32 = 26;
pub const GGML_TYPE_BF16: u32 = 30;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Returns `(block_elems, block_bytes)` for a supported `ggml_type`.
pub fn ggml_type_block_info(ggml_type: u32) -> Result<(usize, usize)> {
    match ggml_type {
        GGML_TYPE_F32 => Ok((1, 4)),
        GGML_TYPE_F16 => Ok((1, 2)),
        GGML_TYPE_BF16 => Ok((1, 2)),
        GGML_TYPE_I8 => Ok((1, 1)),
        GGML_TYPE_I16 => Ok((1, 2)),
        GGML_TYPE_I32 => Ok((1, 4)),
        GGML_TYPE_Q4_0 => Ok((32, 18)),
        GGML_TYPE_Q4_1 => Ok((32, 20)),
        GGML_TYPE_Q5_0 => Ok((32, 22)),
        GGML_TYPE_Q5_1 => Ok((32, 24)),
        GGML_TYPE_Q8_0 => Ok((32, 34)),
        GGML_TYPE_Q2_K => Ok((256, 84)),
        GGML_TYPE_Q3_K => Ok((256, 110)),
        GGML_TYPE_Q4_K => Ok((256, 144)),
        GGML_TYPE_Q5_K => Ok((256, 176)),
        GGML_TYPE_Q6_K => Ok((256, 210)),
        GGML_TYPE_IQ4_NL => Ok((32, 18)),
        GGML_TYPE_IQ4_XS => Ok((256, 136)),
        other => bail!("Unsupported GGUF ggml_type={other}"),
    }
}

pub fn is_quantized_ggml_type(ggml_type: u32) -> bool {
    matches!(
        ggml_type,
        GGML_TYPE_Q4_0
            | GGML_TYPE_Q4_1
            | GGML_TYPE_Q5_0
            | GGML_TYPE_Q5_1
            | GGML_TYPE_Q8_0
            | GGML_TYPE_Q2_K
            | GGML_TYPE_Q3_K
            | GGML_TYPE_Q4_K
            | GGML_TYPE_Q5_K
            | GGML_TYPE_Q6_K
            | GGML_TYPE_IQ4_NL
            | GGML_TYPE_IQ4_XS
    )
}

pub struct ParsedGguf {
    pub data_offset: usize,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, TensorMeta>,
    pub ggml_types: HashMap<String, u32>,
    pub spiece_vocab: Option<Vec<(String, f32, u32)>>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .context("GGUF cursor overflow")?;
        if end > self.buf.len() {
            bail!("Unexpected EOF parsing GGUF header at offset {}", self.pos);
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self) -> Result<String> {
        let len_u64 = self.u64()?;
        let len = usize::try_from(len_u64).context("GGUF string length overflow")?;
        if len > self.buf.len().saturating_sub(self.pos) {
            bail!(
                "GGUF string length {} exceeds remaining buffer {} at offset {}",
                len,
                self.buf.len().saturating_sub(self.pos),
                self.pos
            );
        }
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn read_gguf_value_as_string(cur: &mut Cursor<'_>, vtype: u32) -> Result<Option<String>> {
    match vtype {
        0 => Ok(Some(cur.u8()?.to_string())),
        1 => Ok(Some((cur.u8()? as i8).to_string())),
        2 => Ok(Some(cur.u16()?.to_string())),
        3 => Ok(Some((cur.u16()? as i16).to_string())),
        4 => Ok(Some(cur.u32()?.to_string())),
        5 => Ok(Some((cur.u32()? as i32).to_string())),
        6 => Ok(Some(cur.f32()?.to_string())),
        7 => Ok(Some((cur.u8()? != 0).to_string())),
        8 => Ok(Some(cur.string()?)),
        9 => {
            let elem_t = cur.u32()?;
            let len_u64 = cur.u64()?;
            let len = usize::try_from(len_u64).context("GGUF array length overflow")?;
            if len > cur.buf.len().saturating_sub(cur.pos) {
                bail!("GGUF metadata array length {len} exceeds remaining file size");
            }
            for _ in 0..len {
                let _ = read_gguf_value_as_string(cur, elem_t)?;
            }
            Ok(None)
        }
        10 => Ok(Some(cur.u64()?.to_string())),
        11 => Ok(Some((cur.u64()? as i64).to_string())),
        12 => Ok(Some(cur.f64()?.to_string())),
        other => bail!("Unsupported GGUF metadata value type {other}"),
    }
}

/// A decoder language model's tensor name as llama.cpp writes it, in the Hugging Face naming
/// the engines read (`blk.3.attn_q.weight` -> `model.layers.3.self_attn.q_proj.weight`).
/// Names outside the table are returned as they are.
fn remap_llama_cpp_decoder_key(k: String) -> String {
    const TOP: &[(&str, &str)] = &[
        ("token_embd.", "model.embed_tokens."),
        ("output_norm.", "model.norm."),
        ("output.", "lm_head."),
    ];
    // Longer names first: `attn_q` is a prefix of `attn_q_norm`.
    const BLOCK: &[(&str, &str)] = &[
        ("attn_q_norm.", "self_attn.q_norm."),
        ("attn_k_norm.", "self_attn.k_norm."),
        ("attn_output.", "self_attn.o_proj."),
        ("attn_norm.", "input_layernorm."),
        ("attn_q.", "self_attn.q_proj."),
        ("attn_k.", "self_attn.k_proj."),
        ("attn_v.", "self_attn.v_proj."),
        ("ffn_norm.", "post_attention_layernorm."),
        ("ffn_gate.", "mlp.gate_proj."),
        ("ffn_down.", "mlp.down_proj."),
        ("ffn_up.", "mlp.up_proj."),
    ];
    for &(src, dst) in TOP {
        if let Some(rest) = k.strip_prefix(src) {
            return format!("{dst}{rest}");
        }
    }
    if let Some(rest) = k.strip_prefix("blk.") {
        if let Some((index, name)) = rest.split_once('.') {
            for &(src, dst) in BLOCK {
                if let Some(tail) = name.strip_prefix(src) {
                    return format!("model.layers.{index}.{dst}{tail}");
                }
            }
        }
    }
    k
}

fn remap_t5_gguf_key(mut k: String) -> String {
    const T5_SD_MAP: &[(&str, &str)] = &[
        ("enc.", "encoder."),
        (".blk.", ".block."),
        ("token_embd", "shared"),
        ("output_norm", "final_layer_norm"),
        ("attn_q", "layer.0.SelfAttention.q"),
        ("attn_k", "layer.0.SelfAttention.k"),
        ("attn_v", "layer.0.SelfAttention.v"),
        ("attn_o", "layer.0.SelfAttention.o"),
        ("attn_norm", "layer.0.layer_norm"),
        ("attn_rel_b", "layer.0.SelfAttention.relative_attention_bias"),
        ("ffn_up", "layer.1.DenseReluDense.wi_1"),
        ("ffn_down", "layer.1.DenseReluDense.wo"),
        ("ffn_gate", "layer.1.DenseReluDense.wi_0"),
        ("ffn_norm", "layer.1.layer_norm"),
    ];
    for &(src, dst) in T5_SD_MAP {
        if k.contains(src) {
            k = k.replace(src, dst);
        }
    }
    k
}

pub fn parse_gguf_mmap(path: &Path, mmap: &[u8]) -> Result<ParsedGguf> {
    let mut cur = Cursor::new(mmap);
    let magic = cur.take(4)?;
    if magic != b"GGUF" {
        bail!("Invalid GGUF magic in {}", path.display());
    }
    let version = cur.u32()?;
    if version != 2 && version != 3 {
        bail!(
            "Unsupported GGUF version {version} in {} (expected 2 or 3)",
            path.display()
        );
    }
    let n_tensors_u64 = cur.u64()?;
    let n_kv_u64 = cur.u64()?;
    const MAX_GGUF_HEADER_ITEMS: u64 = 4_000_000;
    if n_tensors_u64 > MAX_GGUF_HEADER_ITEMS || n_kv_u64 > MAX_GGUF_HEADER_ITEMS {
        bail!(
            "GGUF header counts (n_tensors={n_tensors_u64}, n_kv={n_kv_u64}) exceed sanity limit in {}",
            path.display()
        );
    }
    let n_tensors = n_tensors_u64 as usize;
    let n_kv = n_kv_u64 as usize;
    let rem_bytes = cur.buf.len().saturating_sub(cur.pos);
    if n_tensors > rem_bytes || n_kv > rem_bytes {
        bail!(
            "Truncated GGUF header (n_tensors={n_tensors}, n_kv={n_kv}, rem_bytes={rem_bytes}) in {}",
            path.display()
        );
    }

    let mut metadata = HashMap::with_capacity(n_kv.min(4096) + 2);
    metadata.insert("__format__".to_string(), "gguf".to_string());
    let mut alignment: usize = 32;
    let mut orig_shapes: HashMap<String, Vec<usize>> = HashMap::new();
    let mut ggml_tokens: Option<Vec<String>> = None;
    let mut ggml_scores: Option<Vec<f32>> = None;
    let mut ggml_ttypes: Option<Vec<u32>> = None;

    for _ in 0..n_kv {
        let key = cur.string()?;
        let vtype = cur.u32()?;
        if vtype == 9 {
            let elem_t = cur.u32()?;
            let len_u64 = cur.u64()?;
            let len = usize::try_from(len_u64).context("GGUF array length overflow")?;
            let rem = cur.buf.len().saturating_sub(cur.pos);
            if len > rem {
                bail!("GGUF array '{key}' length {len} exceeds remaining bytes {rem}");
            }
            if let Some(tname) = key.strip_prefix("comfy.gguf.orig_shape.") {
                if elem_t == 5 || elem_t == 4 {
                    let mut dims = Vec::with_capacity(len.min(16));
                    for _ in 0..len {
                        let d = cur.u32()? as i32;
                        if d > 0 {
                            dims.push(d as usize);
                        }
                    }
                    if !dims.is_empty() {
                        orig_shapes.insert(tname.to_string(), dims);
                    }
                    continue;
                }
            } else if key == "tokenizer.ggml.tokens" && elem_t == 8 {
                let mut v = Vec::with_capacity(len.min(524_288));
                for _ in 0..len {
                    v.push(cur.string()?);
                }
                ggml_tokens = Some(v);
                continue;
            } else if key == "tokenizer.ggml.scores" && elem_t == 6 {
                let mut v = Vec::with_capacity(len.min(524_288));
                for _ in 0..len {
                    v.push(cur.f32()?);
                }
                ggml_scores = Some(v);
                continue;
            } else if key == "tokenizer.ggml.token_type" && (elem_t == 5 || elem_t == 4) {
                let mut v = Vec::with_capacity(len.min(524_288));
                for _ in 0..len {
                    v.push(cur.u32()?);
                }
                ggml_ttypes = Some(v);
                continue;
            }
            for _ in 0..len {
                let _ = read_gguf_value_as_string(&mut cur, elem_t)?;
            }
            continue;
        }
        if let Some(val_str) = read_gguf_value_as_string(&mut cur, vtype)? {
            if key == "general.alignment" {
                if let Ok(a) = val_str.parse::<usize>() {
                    if a > 0 && a.is_power_of_two() {
                        alignment = a;
                    }
                }
            }
            metadata.insert(key, val_str);
        }
    }

    let is_t5_arch = matches!(
        metadata.get("general.architecture").map(String::as_str),
        Some("t5") | Some("t5encoder")
    );
    // Decoder language models written by llama.cpp. `qwen3` is the one a gate loads.
    let is_llama_cpp_decoder = matches!(
        metadata.get("general.architecture").map(String::as_str),
        Some("qwen3") | Some("qwen2") | Some("llama")
    );
    let spiece_vocab = if metadata.get("tokenizer.ggml.model").map(String::as_str) == Some("t5") {
        if let (Some(toks), Some(scs)) = (ggml_tokens, ggml_scores) {
            if toks.len() == scs.len() && !toks.is_empty() {
                let mut pcs = Vec::with_capacity(toks.len());
                for (i, (tok, sc)) in toks.into_iter().zip(scs.into_iter()).enumerate() {
                    let pt = ggml_ttypes
                        .as_ref()
                        .and_then(|tt| tt.get(i).copied())
                        .unwrap_or(1);
                    pcs.push((tok, sc, pt));
                }
                Some(pcs)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    struct RawEntry {
        name: String,
        shape: Vec<usize>,
        ggml_type: u32,
        rel_off: usize,
        byte_len: usize,
    }

    let mut entries = Vec::with_capacity(n_tensors.min(65536));
    for _ in 0..n_tensors {
        let name = cur.string()?;
        let n_dims = cur.u32()? as usize;
        if n_dims > 16 {
            bail!("GGUF tensor '{name}' n_dims={n_dims} exceeds max rank 16");
        }
        let mut ne = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let d = usize::try_from(cur.u64()?).context("GGUF dim overflow")?;
            ne.push(d);
        }
        let ggml_type = cur.u32()?;
        let rel_off = usize::try_from(cur.u64()?).context("GGUF rel_off overflow")?;

        let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)
            .with_context(|| format!("Tensor '{name}' in {}", path.display()))?;
        let inner = ne.first().copied().unwrap_or(1);
        if inner % blk_elems != 0 {
            bail!(
                "GGUF tensor '{name}' inner dim {inner} not divisible by block size {blk_elems} (type={ggml_type})"
            );
        }
        let outer_prod: usize = if ne.len() > 1 {
            ne[1..]
                .iter()
                .copied()
                .try_fold(1usize, usize::checked_mul)
                .with_context(|| format!("GGUF tensor '{name}' outer product overflow"))?
        } else {
            1
        };
        let byte_len = outer_prod
            .checked_mul(inner / blk_elems)
            .and_then(|x| x.checked_mul(blk_bytes))
            .with_context(|| format!("GGUF tensor '{name}' byte_len overflow"))?;
        let mut shape = if let Some(osh) = orig_shapes.remove(&name) {
            osh
        } else {
            let mut s = ne;
            s.reverse();
            s
        };
        if shape.is_empty() {
            shape.push(1);
        }
        let mapped_name = if is_t5_arch {
            remap_t5_gguf_key(name)
        } else if is_llama_cpp_decoder {
            remap_llama_cpp_decoder_key(name)
        } else {
            name
        };
        entries.push(RawEntry {
            name: mapped_name,
            shape,
            ggml_type,
            rel_off,
            byte_len,
        });
    }

    let data_offset = cur
        .pos
        .checked_add(alignment - 1)
        .map(|x| x & !(alignment - 1))
        .context("GGUF data_offset alignment overflow")?;
    let mut tensors = HashMap::with_capacity(n_tensors.min(65536));
    let mut ggml_types = HashMap::with_capacity(n_tensors.min(65536));

    for e in entries {
        let end = e
            .rel_off
            .checked_add(e.byte_len)
            .context("GGUF tensor end overflow")?;
        let abs_end = data_offset
            .checked_add(end)
            .context("GGUF tensor absolute offset overflow")?;
        if abs_end > mmap.len() {
            bail!(
                "GGUF tensor '{}' out of bounds ({}..{} > {}) in {}",
                e.name,
                data_offset + e.rel_off,
                data_offset + end,
                mmap.len(),
                path.display()
            );
        }
        let dtype = match e.ggml_type {
            GGML_TYPE_F32 => DType::F32,
            GGML_TYPE_F16 => DType::F16,
            GGML_TYPE_BF16 => DType::BF16,
            GGML_TYPE_I8 => DType::I8,
            GGML_TYPE_I32 => DType::I32,
            _ => DType::U8,
        };
        if is_quantized_ggml_type(e.ggml_type) {
            ggml_types.insert(e.name.clone(), e.ggml_type);
        }
        tensors.insert(
            e.name.clone(),
            TensorMeta {
                name: e.name,
                dtype,
                shape: e.shape,
                data_start: e.rel_off,
                data_end: end,
            },
        );
    }

    Ok(ParsedGguf {
        data_offset,
        metadata,
        tensors,
        ggml_types,
        spiece_vocab,
    })
}

#[inline]
fn f16_le(b0: u8, b1: u8) -> f32 {
    f16::from_bits(u16::from_le_bytes([b0, b1])).to_f32()
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Decodes one block of a quantized `ggml_type` into FP32: `blk` holds the block's bytes and
/// `out` its elements, both of the sizes `ggml_type_block_info` gives. Other types leave
/// `out` as it is.
pub fn dequant_one_block_f32(ggml_type: u32, blk: &[u8], out: &mut [f32]) {
    match ggml_type {
        GGML_TYPE_Q8_0 => {
            let d = f16_le(blk[0], blk[1]);
            for i in 0..32 {
                out[i] = (blk[2 + i] as i8 as f32) * d;
            }
        }
        GGML_TYPE_Q4_0 => {
            let d = f16_le(blk[0], blk[1]);
            for j in 0..16 {
                let x0 = (blk[2 + j] & 0x0F) as i32 - 8;
                let x1 = (blk[2 + j] >> 4) as i32 - 8;
                out[j] = (x0 as f32) * d;
                out[j + 16] = (x1 as f32) * d;
            }
        }
        GGML_TYPE_Q4_1 => {
            let d = f16_le(blk[0], blk[1]);
            let m = f16_le(blk[2], blk[3]);
            for j in 0..16 {
                let x0 = (blk[4 + j] & 0x0F) as f32;
                let x1 = (blk[4 + j] >> 4) as f32;
                out[j] = x0 * d + m;
                out[j + 16] = x1 * d + m;
            }
        }
        GGML_TYPE_Q5_0 => {
            let d = f16_le(blk[0], blk[1]);
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) << 4) as i32;
                let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                let x0 = ((blk[6 + j] & 0x0F) as i32 | xh0) - 16;
                let x1 = ((blk[6 + j] >> 4) as i32 | xh1) - 16;
                out[j] = (x0 as f32) * d;
                out[j + 16] = (x1 as f32) * d;
            }
        }
        GGML_TYPE_Q5_1 => {
            let d = f16_le(blk[0], blk[1]);
            let m = f16_le(blk[2], blk[3]);
            let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
            for j in 0..16 {
                let xh0 = (((qh >> j) & 1) << 4) as u8;
                let xh1 = (((qh >> (j + 16)) & 1) << 4) as u8;
                let x0 = ((blk[8 + j] & 0x0F) | xh0) as f32;
                let x1 = ((blk[8 + j] >> 4) | xh1) as f32;
                out[j] = x0 * d + m;
                out[j + 16] = x1 * d + m;
            }
        }
        GGML_TYPE_Q4_K => {
            let d = f16_le(blk[0], blk[1]);
            let dmin = f16_le(blk[2], blk[3]);
            let scales = &blk[4..16];
            let qs = &blk[16..144];
            let mut is = 0usize;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);
                let q_off = chunk * 32;
                let o_off = chunk * 64;
                for l in 0..32 {
                    out[o_off + l] = d1 * ((qs[q_off + l] & 0x0F) as f32) - min1;
                    out[o_off + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - min2;
                }
                is += 2;
            }
        }
        GGML_TYPE_Q5_K => {
            let d = f16_le(blk[0], blk[1]);
            let dmin = f16_le(blk[2], blk[3]);
            let scales = &blk[4..16];
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            let mut is = 0usize;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            for chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * (sc1 as f32);
                let min1 = dmin * (m1 as f32);
                let d2 = d * (sc2 as f32);
                let min2 = dmin * (m2 as f32);
                let q_off = chunk * 32;
                let o_off = chunk * 64;
                for l in 0..32 {
                    let h1 = if (qh[l] & u1) != 0 { 16.0 } else { 0.0 };
                    let h2 = if (qh[l] & u2) != 0 { 16.0 } else { 0.0 };
                    out[o_off + l] = d1 * (((qs[q_off + l] & 0x0F) as f32) + h1) - min1;
                    out[o_off + 32 + l] = d2 * (((qs[q_off + l] >> 4) as f32) + h2) - min2;
                }
                is += 2;
                u1 = u1.wrapping_shl(2);
                u2 = u2.wrapping_shl(2);
            }
        }
        GGML_TYPE_Q6_K => {
            let ql = &blk[0..128];
            let qh = &blk[128..192];
            let scales = &blk[192..208];
            let d = f16_le(blk[208], blk[209]);
            for n in 0..2 {
                let ql_b = &ql[n * 64..(n + 1) * 64];
                let qh_b = &qh[n * 32..(n + 1) * 32];
                let sc_b = &scales[n * 8..(n + 1) * 8];
                let o_b = &mut out[n * 128..(n + 1) * 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql_b[l] & 0x0F) | ((qh_b[l] & 3) << 4)) as i32 - 32;
                    let q2 = ((ql_b[l + 32] & 0x0F) | (((qh_b[l] >> 2) & 3) << 4)) as i32 - 32;
                    let q3 = ((ql_b[l] >> 4) | (((qh_b[l] >> 4) & 3) << 4)) as i32 - 32;
                    let q4 = ((ql_b[l + 32] >> 4) | (((qh_b[l] >> 6) & 3) << 4)) as i32 - 32;
                    o_b[l] = d * (sc_b[is] as i8 as f32) * (q1 as f32);
                    o_b[l + 32] = d * (sc_b[is + 2] as i8 as f32) * (q2 as f32);
                    o_b[l + 64] = d * (sc_b[is + 4] as i8 as f32) * (q3 as f32);
                    o_b[l + 96] = d * (sc_b[is + 6] as i8 as f32) * (q4 as f32);
                }
            }
        }
        GGML_TYPE_Q2_K => {
            let scales = &blk[0..16];
            let qs = &blk[16..80];
            let d = f16_le(blk[80], blk[81]);
            let dmin = f16_le(blk[82], blk[83]);
            for n in 0..2 {
                let q_b = &qs[n * 32..(n + 1) * 32];
                for s in 0..4 {
                    let shift = s * 2;
                    for l in 0..32 {
                        let is = n * 8 + s * 2 + (l / 16);
                        let sc = scales[is];
                        let dl = d * ((sc & 0x0F) as f32);
                        let ml = dmin * ((sc >> 4) as f32);
                        out[n * 128 + s * 32 + l] = dl * (((q_b[l] >> shift) & 3) as f32) - ml;
                    }
                }
            }
        }
        GGML_TYPE_Q3_K => {
            let hmask = &blk[0..32];
            let qs = &blk[32..96];
            let scales = &blk[96..108];
            let d = f16_le(blk[108], blk[109]);
            for n in 0..2 {
                let q_b = &qs[n * 32..(n + 1) * 32];
                for s in 0..4 {
                    let shift = s * 2;
                    let hbit = n * 4 + s;
                    for l in 0..32 {
                        let is = n * 8 + s * 2 + (l / 16);
                        let lsc = (scales[is & 7] >> ((is >> 3) * 4)) & 0x0F;
                        let hsc = (scales[8 + (is & 3)] >> ((is >> 2) * 2)) & 0x03;
                        let sc_signed = ((lsc | (hsc << 4)) as i32) - 32;
                        let low2 = ((q_b[l] >> shift) & 3) as i32;
                        let hi_sub = if ((hmask[l] >> hbit) & 1) != 0 { 0 } else { 4 };
                        out[n * 128 + s * 32 + l] =
                            d * (sc_signed as f32) * ((low2 - hi_sub) as f32);
                    }
                }
            }
        }
        GGML_TYPE_IQ4_NL => {
            let d = f16_le(blk[0], blk[1]);
            for j in 0..16 {
                let x0 = KVALUES_IQ4NL[(blk[2 + j] & 0x0F) as usize] as f32;
                let x1 = KVALUES_IQ4NL[(blk[2 + j] >> 4) as usize] as f32;
                out[j] = d * x0;
                out[j + 16] = d * x1;
            }
        }
        GGML_TYPE_IQ4_XS => {
            let d = f16_le(blk[0], blk[1]);
            let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
            let scales_l = &blk[4..8];
            let qs = &blk[8..136];
            for ib in 0..8 {
                let sl = (scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F;
                let sh = ((scales_h >> (2 * ib)) & 0x03) as u8;
                let ls = ((sl | (sh << 4)) as i32) - 32;
                let dl = d * (ls as f32);
                let q_sub = &qs[ib * 16..(ib + 1) * 16];
                let o_sub = &mut out[ib * 32..(ib + 1) * 32];
                for j in 0..16 {
                    o_sub[j] = dl * (KVALUES_IQ4NL[(q_sub[j] & 0x0F) as usize] as f32);
                    o_sub[j + 16] = dl * (KVALUES_IQ4NL[(q_sub[j] >> 4) as usize] as f32);
                }
            }
        }
        _ => {}
    }
}

pub fn dequantize_gguf_to_f32(ggml_type: u32, raw: &[u8], numel: usize) -> Result<Vec<f32>> {
    let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)?;
    let n_blocks = numel / blk_elems;
    if raw.len() != n_blocks * blk_bytes {
        bail!(
            "dequantize_gguf_to_f32(type={ggml_type}): raw len {} != {}",
            raw.len(),
            n_blocks * blk_bytes
        );
    }
    if !matches!(
        ggml_type,
        GGML_TYPE_Q8_0
            | GGML_TYPE_Q4_0
            | GGML_TYPE_Q4_1
            | GGML_TYPE_Q5_0
            | GGML_TYPE_Q5_1
            | GGML_TYPE_Q2_K
            | GGML_TYPE_Q3_K
            | GGML_TYPE_Q4_K
            | GGML_TYPE_Q5_K
            | GGML_TYPE_Q6_K
            | GGML_TYPE_IQ4_NL
            | GGML_TYPE_IQ4_XS
    ) {
        bail!("CPU dequantization not implemented for GGUF ggml_type={ggml_type}");
    }
    let mut dst = vec![0.0f32; numel];
    if n_blocks >= 256 {
        dst.par_chunks_mut(blk_elems * 64)
            .zip(raw.par_chunks(blk_bytes * 64))
            .for_each(|(d_chunk, s_chunk)| {
                for (d_blk, s_blk) in d_chunk
                    .chunks_exact_mut(blk_elems)
                    .zip(s_chunk.chunks_exact(blk_bytes))
                {
                    dequant_one_block_f32(ggml_type, s_blk, d_blk);
                }
            });
    } else {
        for (d_blk, s_blk) in dst
            .chunks_exact_mut(blk_elems)
            .zip(raw.chunks_exact(blk_bytes))
        {
            dequant_one_block_f32(ggml_type, s_blk, d_blk);
        }
    }
    Ok(dst)
}

pub fn write_gguf_bf16_into(ggml_type: u32, raw: &[u8], numel: usize, dst: &mut [u8]) -> Result<()> {
    if dst.len() != numel * 2 {
        bail!(
            "write_gguf_bf16_into: dst len {} != {}",
            dst.len(),
            numel * 2
        );
    }
    let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)?;
    let n_blocks = numel / blk_elems;
    if raw.len() != n_blocks * blk_bytes {
        bail!(
            "write_gguf_bf16_into(type={ggml_type}): raw len {} != {}",
            raw.len(),
            n_blocks * blk_bytes
        );
    }
    dst.par_chunks_mut(blk_elems * 2 * 64)
        .zip(raw.par_chunks(blk_bytes * 64))
        .for_each(|(d_chunk, s_chunk)| {
            let mut tmp = [0.0f32; 256];
            for (d_blk, s_blk) in d_chunk
                .chunks_exact_mut(blk_elems * 2)
                .zip(s_chunk.chunks_exact(blk_bytes))
            {
                dequant_one_block_f32(ggml_type, s_blk, &mut tmp[..blk_elems]);
                for (dc, &fv) in d_blk.chunks_exact_mut(2).zip(tmp[..blk_elems].iter()) {
                    dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                }
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tensor name of a llama.cpp Qwen3 file maps to the name the engines read, and a
    /// name that is already in that naming is left alone.
    #[test]
    fn llama_cpp_decoder_names_map_to_hugging_face_names() {
        for (src, want) in [
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("output_norm.weight", "model.norm.weight"),
            ("output.weight", "lm_head.weight"),
            ("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"),
            ("blk.27.attn_k.weight", "model.layers.27.self_attn.k_proj.weight"),
            ("blk.3.attn_v.weight", "model.layers.3.self_attn.v_proj.weight"),
            ("blk.3.attn_output.weight", "model.layers.3.self_attn.o_proj.weight"),
            ("blk.3.attn_q_norm.weight", "model.layers.3.self_attn.q_norm.weight"),
            ("blk.3.attn_k_norm.weight", "model.layers.3.self_attn.k_norm.weight"),
            ("blk.3.attn_norm.weight", "model.layers.3.input_layernorm.weight"),
            ("blk.3.ffn_norm.weight", "model.layers.3.post_attention_layernorm.weight"),
            ("blk.3.ffn_gate.weight", "model.layers.3.mlp.gate_proj.weight"),
            ("blk.3.ffn_up.weight", "model.layers.3.mlp.up_proj.weight"),
            ("blk.3.ffn_down.weight", "model.layers.3.mlp.down_proj.weight"),
            ("model.layers.3.mlp.down_proj.weight", "model.layers.3.mlp.down_proj.weight"),
        ] {
            assert_eq!(remap_llama_cpp_decoder_key(src.to_string()), want);
        }
    }
}
