//! Native Rust Text Encoders & Tokenizers for `dinkster-runtime`:
//! - `ClipTokenizer`: Pure-Rust OpenAI CLIP byte-level BPE tokenizer (`clip_vocab.json` + `clip_merges.txt`)
//!   with full ComfyUI `(word:weight)` / `((word))` prompt emphasis and multi-chunk 77-token wrapping.
//! - `ClipTextEngine`: Native GPU `CLIP-L` (`768`, `quick_gelu`), `CLIP-H` (`1024`, `gelu`), and
//!   `CLIP-G` (`1280`, `gelu` + `text_projection`) text encoder returning `final_hidden`,
//!   `penultimate_hidden`, `pooled`, and `projected_pooled`, with `ParkableStage` residency.
//! - `SpieceUnigramTokenizer`: Pure-Rust zero-dependency SentencePiece `ModelProto` Unigram Viterbi
//!   tokenizer capable of parsing the embedded `spiece_model` `[U8]` tensor directly inside
//!   `umt5_xxl_*.safetensors` (with `byte_fallback` `<0x00>..<0xFF>` and `USER_DEFINED` tokens).
//! - `T5FastTokenizer`: Fast HuggingFace `t5_tokenizer.json` wrapper with ComfyUI prompt emphasis.
//! - `T5EncoderEngine`: Native GPU `T5-XXL` & `UMT5-XXL` encoder across `BF16`, `F16`, `FP8 E4M3`,
//!   `INT8 ConvRot`, `W4A8`, `NVFP4`, and `SVDQuant` on `BlockStreamer` + `ParkableStage`, featuring
//!   zero-VRAM host mmap `shared.weight` row gather, fused `InputAct::RmsNorm` + `[q; k; v]` and
//!   `[wi_0; wi_1]` GEMMs, GPU relative-position bucket bias (`dk_t5_rel_pos_bias_f32`), and
//!   attention-masked / `zero_out_masked` `UMT5-XXL` execution.

use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, ManagedWorkspace};
use dinkster_kernels::{
    dk_cast_bf16_to_f32, dk_geglu_split_bf16, dk_gelu_exact_bf16, dk_layernorm_adaln_bf16,
    dk_masked_biased_sdpa_bf16, dk_quick_gelu_bf16, dk_rms_modulate_bf16, dk_t5_rel_pos_bias_f32,
    dk_zero_masked_tail_bf16, EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, BlobSink,
    BlockStreamer, LinearScratch, LinearSpec, SliceBlobWriter,
};
use dinkster_safetensors::SafetensorsFile;
use half::{bf16, f16};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

const CLIP_LN_EPS: f32 = 1e-5;
const T5_RMS_EPS: f32 = 1e-6;
pub const CLIP_BOS_TOKEN: u32 = 49406;
pub const CLIP_EOS_TOKEN: u32 = 49407;
pub const T5_PAD_TOKEN: u32 = 0;
pub const T5_EOS_TOKEN: u32 = 1;

// ============================================================================
// 1. ComfyUI Prompt Emphasis Parser (`(word:1.2)`, `((word))`, `\(`, `\)`)
// ============================================================================

fn parse_parentheses(s: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut nesting = 0i32;
    for ch in s.chars() {
        if ch == '(' {
            if nesting == 0 {
                if !current.is_empty() {
                    result.push(std::mem::take(&mut current));
                }
                current.push('(');
            } else {
                current.push(ch);
            }
            nesting += 1;
        } else if ch == ')' {
            nesting -= 1;
            if nesting == 0 {
                current.push(')');
                result.push(std::mem::take(&mut current));
            } else if nesting < 0 {
                nesting = 0;
                current.push(')');
            } else {
                current.push(ch);
            }
        } else {
            current.push(ch);
        }
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

fn token_weights_inner(s: &str, current_weight: f32, out: &mut Vec<(String, f32)>) {
    for part in parse_parentheses(s) {
        if part.starts_with('(') && part.ends_with(')') && part.len() >= 2 {
            let inner = &part[1..part.len() - 1];
            let mut colon_byte = None;
            let mut depth = 0i32;
            for (bi, ch) in inner.char_indices() {
                if ch == '(' {
                    depth += 1;
                } else if ch == ')' {
                    depth -= 1;
                } else if ch == ':' && depth == 0 {
                    colon_byte = Some(bi);
                }
            }
            let (sub_text, mult_w) = if let Some(cb) = colon_byte {
                let rhs = inner[cb + 1..].trim();
                if let Ok(parsed_w) = rhs.parse::<f32>() {
                    (&inner[..cb], parsed_w)
                } else {
                    (inner, current_weight * 1.1)
                }
            } else {
                (inner, current_weight * 1.1)
            };
            token_weights_inner(sub_text, mult_w, out);
        } else {
            out.push((part, current_weight));
        }
    }
}

/// Parses a ComfyUI prompt with optional `(word:weight)` and `\(` / `\)` escapes into `(segment, weight)` pairs.
pub fn parse_comfy_prompt_weights(prompt: &str) -> Vec<(String, f32)> {
    const ESC_OPEN: char = '\u{0001}';
    const ESC_CLOSE: char = '\u{0002}';
    let escaped = prompt.replace("\\(", "\u{0001}").replace("\\)", "\u{0002}");
    let mut raw = Vec::new();
    token_weights_inner(&escaped, 1.0, &mut raw);
    let mut out = Vec::with_capacity(raw.len());
    for (seg, w) in raw {
        let unesc: String = seg
            .chars()
            .map(|c| match c {
                ESC_OPEN => '(',
                ESC_CLOSE => ')',
                other => other,
            })
            .collect();
        if !unesc.is_empty() {
            out.push((unesc, w));
        }
    }
    out
}

pub fn discover_tokenizer_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("DK_TOKENIZER_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let cwd_cand = PathBuf::from("assets/tokenizer");
    if cwd_cand.is_dir() {
        return Some(cwd_cand);
    }
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            let cand = anc.join("assets/tokenizer");
            if cand.is_dir() {
                return Some(cand);
            }
        }
    }
    let manifest_cand = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/tokenizer");
    if manifest_cand.is_dir() {
        return Some(manifest_cand);
    }
    None
}

// ============================================================================
// 2. Pure-Rust OpenAI CLIP Byte-Level BPE Tokenizer (`ClipTokenizer`)
// ============================================================================

fn build_clip_bytes_to_unicode() -> [char; 256] {
    let mut direct = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1u8..=0xACu8).chain(0xAEu8..=0xFFu8) {
        direct[b as usize] = true;
    }
    let mut table = ['\0'; 256];
    let mut extra = 0u32;
    for b in 0..256usize {
        if direct[b] {
            table[b] = char::from_u32(b as u32).unwrap();
        } else {
            table[b] = char::from_u32(256 + extra).unwrap();
            extra += 1;
        }
    }
    table
}

fn clip_pre_tokenize(lowered: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut rest = lowered;
    while !rest.is_empty() {
        // Skip leading whitespace
        let trimmed = rest.trim_start();
        if trimmed.is_empty() {
            break;
        }
        rest = trimmed;

        if rest.starts_with("<|startoftext|>") {
            tokens.push("<|startoftext|>".to_string());
            rest = &rest["<|startoftext|>".len()..];
            continue;
        }
        if rest.starts_with("<|endoftext|>") {
            tokens.push("<|endoftext|>".to_string());
            rest = &rest["<|endoftext|>".len()..];
            continue;
        }
        if rest.starts_with('\'') {
            let mut matched_contr = None;
            for c in ["'re", "'ve", "'ll", "'s", "'t", "'m", "'d"] {
                if rest.starts_with(c) {
                    matched_contr = Some(c);
                    break;
                }
            }
            if let Some(c) = matched_contr {
                tokens.push(c.to_string());
                rest = &rest[c.len()..];
                continue;
            }
        }
        let mut chars = rest.char_indices();
        let (_, first) = chars.next().unwrap();
        if first.is_alphabetic() {
            let mut end = first.len_utf8();
            for (bi, ch) in chars {
                if ch.is_alphabetic() {
                    end = bi + ch.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(rest[..end].to_string());
            rest = &rest[end..];
        } else if first.is_numeric() {
            let end = first.len_utf8();
            tokens.push(rest[..end].to_string());
            rest = &rest[end..];
        } else {
            let mut end = first.len_utf8();
            for (bi, ch) in chars {
                if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
                    end = bi + ch.len_utf8();
                } else {
                    break;
                }
            }
            tokens.push(rest[..end].to_string());
            rest = &rest[end..];
        }
    }
    tokens
}

pub struct ClipTokenizer {
    byte_encoder: [char; 256],
    vocab: HashMap<String, u32>,
    bpe_ranks: HashMap<(String, String), usize>,
}

impl ClipTokenizer {
    pub fn auto_discover() -> Result<Self> {
        let dir = discover_tokenizer_dir()
            .context("Could not auto-discover `assets/tokenizer`; set DK_TOKENIZER_DIR")?;
        Self::from_files(dir.join("clip_vocab.json"), dir.join("clip_merges.txt"))
    }

    pub fn from_files(vocab_json: impl AsRef<Path>, merges_txt: impl AsRef<Path>) -> Result<Self> {
        let vocab_str = std::fs::read_to_string(vocab_json.as_ref()).with_context(|| {
            format!(
                "Failed to read CLIP vocab {}",
                vocab_json.as_ref().display()
            )
        })?;
        let vocab: HashMap<String, u32> =
            serde_json::from_str(&vocab_str).context("Failed to parse CLIP vocab.json")?;
        let merges_str = std::fs::read_to_string(merges_txt.as_ref()).with_context(|| {
            format!(
                "Failed to read CLIP merges {}",
                merges_txt.as_ref().display()
            )
        })?;
        let mut bpe_ranks = HashMap::new();
        let mut rank = 0usize;
        for line in merges_str.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with("#version:") {
                continue;
            }
            let mut it = trimmed.split_whitespace();
            if let (Some(a), Some(b)) = (it.next(), it.next()) {
                bpe_ranks.insert((a.to_string(), b.to_string()), rank);
                rank += 1;
            }
        }
        Ok(Self {
            byte_encoder: build_clip_bytes_to_unicode(),
            vocab,
            bpe_ranks,
        })
    }

    fn bpe_word(&self, token: &str) -> Vec<String> {
        if token == "<|startoftext|>" || token == "<|endoftext|>" {
            return vec![token.to_string()];
        }
        let chars: Vec<char> = token.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<String> = Vec::with_capacity(chars.len());
        for (i, &ch) in chars.iter().enumerate() {
            if i + 1 == chars.len() {
                let mut s = String::with_capacity(ch.len_utf8() + 4);
                s.push(ch);
                s.push_str("</w>");
                word.push(s);
            } else {
                word.push(ch.to_string());
            }
        }
        if word.len() == 1 {
            return word;
        }
        loop {
            let mut best_pair: Option<(usize, (String, String))> = None;
            for pair in word.windows(2) {
                let key = (pair[0].clone(), pair[1].clone());
                if let Some(&r) = self.bpe_ranks.get(&key) {
                    if best_pair.as_ref().map(|(br, _)| r < *br).unwrap_or(true) {
                        best_pair = Some((r, key));
                    }
                }
            }
            let Some((_, (first, second))) = best_pair else {
                break;
            };
            let mut new_word = Vec::with_capacity(word.len());
            let mut i = 0usize;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == first && word[i + 1] == second {
                    let mut merged = String::with_capacity(first.len() + second.len());
                    merged.push_str(&first);
                    merged.push_str(&second);
                    new_word.push(merged);
                    i += 2;
                } else {
                    new_word.push(word[i].clone());
                    i += 1;
                }
            }
            word = new_word;
            if word.len() == 1 {
                break;
            }
        }
        word
    }

    /// Encodes a plain text fragment into raw CLIP BPE token IDs (without BOS/EOS wrapping).
    pub fn encode_fragment(&self, text: &str) -> Vec<u32> {
        let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
        let lowered = collapsed.to_lowercase();
        let mut ids = Vec::new();
        for pre in clip_pre_tokenize(&lowered) {
            if pre == "<|startoftext|>" {
                ids.push(CLIP_BOS_TOKEN);
                continue;
            }
            if pre == "<|endoftext|>" {
                ids.push(CLIP_EOS_TOKEN);
                continue;
            }
            let encoded: String = pre
                .as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize])
                .collect();
            for piece in self.bpe_word(&encoded) {
                if let Some(&id) = self.vocab.get(&piece) {
                    ids.push(id);
                } else {
                    ids.push(CLIP_EOS_TOKEN);
                }
            }
        }
        ids
    }

    /// Tokenizes a ComfyUI prompt into 77-token chunks `[(token_id, weight)]`.
    /// - `pad_with_end = true` for `CLIP-L` (pads with `49407`)
    /// - `pad_with_end = false` for `CLIP-G` (pads with `0` after the single `49407` EOS token)
    pub fn tokenize_chunks(
        &self,
        prompt: &str,
        pad_with_end: bool,
        chunk_len: usize,
    ) -> Vec<Vec<(u32, f32)>> {
        let chunk_len = chunk_len.max(3);
        let payload_cap = chunk_len - 2;
        let pad_id = if pad_with_end { CLIP_EOS_TOKEN } else { 0 };

        let mut weighted_tokens: Vec<(u32, f32)> = Vec::new();
        for (seg, w) in parse_comfy_prompt_weights(prompt) {
            for id in self.encode_fragment(&seg) {
                weighted_tokens.push((id, w));
            }
        }

        if weighted_tokens.is_empty() {
            let mut chunk = Vec::with_capacity(chunk_len);
            chunk.push((CLIP_BOS_TOKEN, 1.0));
            chunk.push((CLIP_EOS_TOKEN, 1.0));
            while chunk.len() < chunk_len {
                chunk.push((pad_id, 1.0));
            }
            return vec![chunk];
        }

        let mut chunks = Vec::new();
        let mut cursor = 0usize;
        while cursor < weighted_tokens.len() {
            let take = (weighted_tokens.len() - cursor).min(payload_cap);
            let mut chunk = Vec::with_capacity(chunk_len);
            chunk.push((CLIP_BOS_TOKEN, 1.0));
            chunk.extend_from_slice(&weighted_tokens[cursor..cursor + take]);
            chunk.push((CLIP_EOS_TOKEN, 1.0));
            while chunk.len() < chunk_len {
                chunk.push((pad_id, 1.0));
            }
            chunks.push(chunk);
            cursor += take;
        }
        chunks
    }
}

// ============================================================================
// 3. Native GPU CLIP-L / CLIP-H / CLIP-G Text Encoder (`ClipTextEngine`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct ClipEncodeOutput {
    pub batch_size: usize,
    pub seq_len: usize,
    pub hidden_size: usize,
    /// LayerNormed output of the final transformer layer `[B, S, hidden]` (used by SD1.5).
    pub final_hidden_f32: Vec<f32>,
    /// Un-normed output of layer `num_layers - 2` `[B, S, hidden]` (used by SDXL & SD3).
    pub penultimate_hidden_f32: Vec<f32>,
    /// `final_hidden[b, eos_idx]` `[B, hidden]` (used by Flux `CLIP-L` pooled vector).
    pub pooled_f32: Vec<f32>,
    /// `text_projection(pooled)` `[B, hidden]` when `text_projection.weight` exists (used by SDXL `CLIP-G` ADM `y` & SD3).
    pub projected_pooled_f32: Option<Vec<f32>>,
}

#[derive(Clone)]
struct ClipLayerSpec {
    ln1_w_off: usize,
    ln1_b_off: usize,
    qkv: LinearSpec,
    out_proj: LinearSpec,
    ln2_w_off: usize,
    ln2_b_off: usize,
    fc1: LinearSpec,
    fc2: LinearSpec,
}

/// Where the weights of a CLIP text model are in its one block.
#[derive(Clone)]
struct ClipWeightsSpec {
    layers: Vec<ClipLayerSpec>,
    final_ln_w_off: usize,
    final_ln_b_off: usize,
    text_projection: Option<LinearSpec>,
}

fn push_bf16_into(st: &SafetensorsFile, key: &str, sink: &mut impl BlobSink) -> Result<usize> {
    let (off, dst) = sink.alloc_aligned_slice(st.bf16_byte_len(key)?);
    st.write_bf16_into(key, dst)?;
    Ok(off)
}

/// The key prefix of the text projection, when the checkpoint has one.
fn clip_text_projection_prefix(st: &SafetensorsFile, pfx: &str) -> Option<String> {
    let proj_root = pfx.strip_suffix("text_model.").unwrap_or(pfx);
    let proj_pfx = format!("{proj_root}text_projection");
    if st.contains(&format!("{proj_pfx}.weight")) {
        Some(proj_pfx)
    } else if st.contains("text_projection.weight") {
        Some("text_projection".to_string())
    } else {
        None
    }
}

/// An upper bound on the bytes `pack_clip_weights` writes.
fn clip_weights_cap_bytes(
    st: &SafetensorsFile,
    pfx: &str,
    num_layers: usize,
    proj_pfx: Option<&str>,
) -> Result<usize> {
    let norm = |key: String| -> Result<usize> { Ok(st.bf16_byte_len(&key)? + 256) };
    let linear = |prefix: String| estimate_packed_linear_bytes(st, &prefix, DType::BF16);
    let mut cap = 2 << 20;
    for i in 0..num_layers {
        let lp = format!("{pfx}encoder.layers.{i}");
        for name in ["layer_norm1", "layer_norm2"] {
            cap += norm(format!("{lp}.{name}.weight"))? + norm(format!("{lp}.{name}.bias"))?;
        }
        for name in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "mlp.fc1",
            "mlp.fc2",
        ] {
            cap += linear(format!("{lp}.{name}"))?;
        }
    }
    cap += norm(format!("{pfx}final_layer_norm.weight"))?
        + norm(format!("{pfx}final_layer_norm.bias"))?;
    if let Some(proj_pfx) = proj_pfx {
        cap += linear(proj_pfx.to_string())?;
    }
    Ok(cap)
}

fn pack_clip_weights(
    st: &SafetensorsFile,
    pfx: &str,
    num_layers: usize,
    proj_pfx: Option<&str>,
    sink: &mut impl BlobSink,
) -> Result<ClipWeightsSpec> {
    let mut layers = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let lp = format!("{pfx}encoder.layers.{i}");
        let ln1_w_off = push_bf16_into(st, &format!("{lp}.layer_norm1.weight"), sink)?;
        let ln1_b_off = push_bf16_into(st, &format!("{lp}.layer_norm1.bias"), sink)?;
        let qkv = pack_combined_linears(
            st,
            &[
                &format!("{lp}.self_attn.q_proj"),
                &format!("{lp}.self_attn.k_proj"),
                &format!("{lp}.self_attn.v_proj"),
            ],
            DType::BF16,
            sink,
        )?;
        let out_proj = pack_linear(
            st,
            &format!("{lp}.self_attn.out_proj"),
            DType::BF16,
            None,
            sink,
        )?;
        let ln2_w_off = push_bf16_into(st, &format!("{lp}.layer_norm2.weight"), sink)?;
        let ln2_b_off = push_bf16_into(st, &format!("{lp}.layer_norm2.bias"), sink)?;
        let fc1 = pack_linear(st, &format!("{lp}.mlp.fc1"), DType::BF16, None, sink)?;
        let fc2 = pack_linear(st, &format!("{lp}.mlp.fc2"), DType::BF16, None, sink)?;
        layers.push(ClipLayerSpec {
            ln1_w_off,
            ln1_b_off,
            qkv,
            out_proj,
            ln2_w_off,
            ln2_b_off,
            fc1,
            fc2,
        });
    }
    let final_ln_w_off = push_bf16_into(st, &format!("{pfx}final_layer_norm.weight"), sink)?;
    let final_ln_b_off = push_bf16_into(st, &format!("{pfx}final_layer_norm.bias"), sink)?;
    let text_projection = match proj_pfx {
        Some(proj_pfx) => Some(pack_linear(st, proj_pfx, DType::BF16, None, sink)?),
        None => None,
    };
    Ok(ClipWeightsSpec {
        layers,
        final_ln_w_off,
        final_ln_b_off,
        text_projection,
    })
}

pub struct ClipTextEngine {
    backend: Arc<CudaBackend>,
    /// The checkpoint, which token embedding rows are read from as an encode needs them.
    st: SafetensorsFile,
    token_embed_key: String,
    /// The layers, the final norm and the text projection as one block, built from the
    /// checkpoint by path: given back when host memory runs short, it is packed again from
    /// the file.
    weights: BlockStreamer,
    parked: bool,
    vocab_size: usize,
    max_positions: usize,
    hidden_size: usize,
    mlp_dim: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    use_quick_gelu: bool,
    pos_embed_f32: Vec<f32>,
    layers: Vec<ClipLayerSpec>,
    final_ln_w_off: usize,
    final_ln_b_off: usize,
    text_projection: Option<LinearSpec>,
    /// Mapped while an encode runs and idle between encodes, when it goes to whoever asks
    /// for device memory.
    scratch: ManagedWorkspace,
}

impl ClipTextEngine {
    pub fn mapped_vmm_bytes(&self) -> usize {
        self.weights.mapped_vmm_bytes() + self.scratch.mapped_bytes()
    }

    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.weights.host_weight_owners().map(|host| host as Arc<_>).collect()
    }

    pub fn from_safetensors(backend: &Arc<CudaBackend>, st: &SafetensorsFile) -> Result<Self> {
        Self::load(backend, st.path())
    }

    fn layout(st: &SafetensorsFile) -> Result<(&'static str, usize, Option<String>, usize)> {
        let pfx = [
            "text_model.",
            "cond_stage_model.transformer.text_model.",
            "clip_l.transformer.text_model.",
            "clip_g.transformer.text_model.",
            "clip_h.transformer.text_model.",
            "",
        ]
        .into_iter()
        .find(|p| st.contains(&format!("{p}embeddings.token_embedding.weight")))
        .with_context(|| {
            format!(
                "Could not find CLIP `embeddings.token_embedding.weight` in {}",
                st.path().display()
            )
        })?;

        let mut num_layers = 0usize;
        while st.contains(&format!(
            "{pfx}encoder.layers.{num_layers}.self_attn.q_proj.weight"
        )) {
            num_layers += 1;
        }
        if num_layers < 2 {
            bail!("Invalid CLIP checkpoint: found {num_layers} layers");
        }
        let proj_pfx = clip_text_projection_prefix(st, pfx);
        let cap = clip_weights_cap_bytes(st, pfx, num_layers, proj_pfx.as_deref())?;
        Ok((pfx, num_layers, proj_pfx, cap))
    }

    pub fn host_weight_capacity(path: &Path) -> Result<(usize, usize, usize)> {
        let st = SafetensorsFile::open(path)?;
        let (pfx, _, _, cap) = Self::layout(&st)?;
        let pos = st.meta(&format!("{pfx}embeddings.position_embedding.weight"))?;
        let (total, streamed, largest) = crate::host_layout::decoder_capacity(&[cap]);
        Ok((total + pos.shape.iter().product::<usize>() * size_of::<f32>(), streamed, largest))
    }

    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())
            .with_context(|| format!("Failed to open CLIP checkpoint {:?}", ckpt_path.as_ref()))?;
        let (pfx, num_layers, proj_pfx, cap) = Self::layout(&st)?;
        let token_embed_key = format!("{pfx}embeddings.token_embedding.weight");
        let pos_key = format!("{pfx}embeddings.position_embedding.weight");
        let tok_meta = st.meta(&token_embed_key)?;
        let pos_meta = st.meta(&pos_key)?;
        let vocab_size = tok_meta.shape[0];
        let hidden_size = tok_meta.shape[1];
        let max_positions = pos_meta.shape[0];
        let pos_embed_f32 = st.read_f32_vec(&pos_key)?;

        let num_heads = match hidden_size {
            768 => 12,
            1024 => 16,
            1280 => 20,
            other if other % 64 == 0 => other / 64,
            other => bail!("Unsupported CLIP hidden_size {other}"),
        };
        let head_dim = hidden_size / num_heads;
        // OpenAI CLIP-L (768) uses quick_gelu; OpenCLIP ViT-H (1024) & ViT-bigG (1280) use exact GELU.
        let use_quick_gelu = hidden_size == 768;

        let (mlp_dim, _) = st.linear_logical_shape(&format!("{pfx}encoder.layers.0.mlp.fc1"))?;

        let (specs, weights) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            ckpt_path.as_ref(),
            "clip_text_engine.weights",
            &[cap],
            0,
            move |st: &SafetensorsFile, _which, writer: &mut SliceBlobWriter<'_>| {
                pack_clip_weights(st, pfx, num_layers, proj_pfx.as_deref(), writer)
            },
        )
        .context("Failed to load the CLIP text model weights")?;
        let ClipWeightsSpec {
            layers,
            final_ln_w_off,
            final_ln_b_off,
            text_projection,
        } = specs.into_iter().next().context("no CLIP weight block")?;

        Ok(Self {
            backend: Arc::clone(backend),
            st,
            token_embed_key,
            weights,
            parked: false,
            vocab_size,
            max_positions,
            hidden_size,
            mlp_dim,
            num_layers,
            num_heads,
            head_dim,
            use_quick_gelu,
            pos_embed_f32,
            layers,
            final_ln_w_off,
            final_ln_b_off,
            text_projection,
            scratch: ManagedWorkspace::new(backend),
        })
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn has_text_projection(&self) -> bool {
        self.text_projection.is_some()
    }

    /// Encodes a batch `[batch_size, seq_len]` of raw token IDs (`seq_len <= max_positions`).
    pub fn encode_ids(
        &mut self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<ClipEncodeOutput> {
        let out = self.encode_ids_in_scratch(token_ids, batch_size, seq_len);
        self.scratch.leave_idle();
        out
    }

    fn encode_ids_in_scratch(
        &mut self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<ClipEncodeOutput> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        if batch_size == 0 || seq_len == 0 {
            bail!("ClipTextEngine::encode_ids: empty batch or seq_len");
        }
        if seq_len > self.max_positions {
            bail!(
                "ClipTextEngine::encode_ids: seq_len {} exceeds max_positions {}",
                seq_len,
                self.max_positions
            );
        }
        if token_ids.len() != batch_size * seq_len {
            bail!(
                "ClipTextEngine::encode_ids: token_ids len {} != {} * {}",
                token_ids.len(),
                batch_size,
                seq_len
            );
        }

        let d = self.hidden_size;
        let rows = batch_size * seq_len;
        let mut x_bf16_host = vec![0u8; rows * d * 2];
        let mut eos_indices = vec![0usize; batch_size];
        let mut tok_row = vec![0.0f32; d];
        for b in 0..batch_size {
            let mut found_eos = None;
            for s in 0..seq_len {
                let tid = token_ids[b * seq_len + s] as usize;
                if tid == CLIP_EOS_TOKEN as usize && found_eos.is_none() {
                    found_eos = Some(s);
                }
                read_embedding_row_f32(
                    &self.st,
                    &self.token_embed_key,
                    tid.min(self.vocab_size - 1),
                    d,
                    1.0,
                    &mut tok_row,
                )?;
                let pos_row = &self.pos_embed_f32[s * d..(s + 1) * d];
                let dst_row =
                    &mut x_bf16_host[(b * seq_len + s) * d * 2..(b * seq_len + s + 1) * d * 2];
                for (dc, (&tv, &pv)) in dst_row
                    .chunks_exact_mut(2)
                    .zip(tok_row.iter().zip(pos_row.iter()))
                {
                    let bits = bf16::from_f32(tv + pv).to_bits();
                    dc.copy_from_slice(&bits.to_le_bytes());
                }
            }
            // Match `(input_tokens == eos_token_id).int().argmax(dim=-1)`: index of first 49407, or 0 if absent!
            eos_indices[b] = found_eos.unwrap_or(0);
        }

        self.run_embedded_forward(&x_bf16_host, &eos_indices, batch_size, seq_len)
    }

    fn run_embedded_forward(
        &mut self,
        x_bf16_host: &[u8],
        eos_indices: &[usize],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<ClipEncodeOutput> {
        let d = self.hidden_size;
        let mlp = self.mlp_dim;
        let rows = batch_size * seq_len;
        let align = |x: usize| (x + 255) & !255;

        let off_x = 0usize;
        let off_penult = align(off_x + rows * d * 2);
        let off_norm = align(off_penult + rows * d * 2);
        let off_qkv = align(off_norm + rows * d * 2);
        let off_mlp = align(off_qkv + rows * 3 * d * 2);
        let off_f32_out = align(off_mlp + rows * mlp * 2);
        let off_pooled_bf16 = align(off_f32_out + rows * d * 4);
        let off_proj_bf16 = align(off_pooled_bf16 + batch_size * d * 2);
        let off_proj_f32 = align(off_proj_bf16 + batch_size * d * 2);
        let max_k = mlp.max(d);
        let max_n = mlp.max(3 * d);
        let c_i32_bytes = align((rows * max_n * 4).max(48 << 20));
        let act_buf_bytes = align(rows * (3 * max_k + max_n) * 2);
        let lin_scratch_bytes =
            align(rows * max_k) + align(rows * 4) + c_i32_bytes + act_buf_bytes + 65536;
        let off_lin_scratch = align(off_proj_f32 + batch_size * d * 4);
        let total_scratch = align(off_lin_scratch + lin_scratch_bytes);

        // Held before the scratch allocation, which may ask idle weights for memory.
        let weights = self.weights.hold_all()?;
        self.scratch.fit(total_scratch)?;
        let ws = &self.scratch;
        let stream = self.backend.compute_stream();
        ws.copy_from_host_async(off_x, x_bf16_host, stream)?;

        let w_base_void = weights[0];
        let w_base = w_base_void as *const u8;
        let x_ptr = ws.ptr_offset(off_x);
        let penult_ptr = ws.ptr_offset(off_penult);
        let norm_ptr = ws.ptr_offset(off_norm);
        let qkv_ptr = ws.ptr_offset(off_qkv);
        let mlp_ptr = ws.ptr_offset(off_mlp);

        let ls_base = ws.ptr_offset(off_lin_scratch) as *mut u8;
        let c_off = align(rows * max_k) + align(rows * 4);
        let act_off = c_off + c_i32_bytes;
        let lin_scratch = unsafe {
            LinearScratch {
                q_act_i8: ls_base as *mut i8,
                row_scales: ls_base.add(align(rows * max_k)) as *mut f32,
                c_i32: ls_base.add(c_off) as *mut i32,
                act_buf: ls_base.add(act_off) as *mut c_void,
            }
        };

        let sm_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        unsafe {
            for (li, layer) in self.layers.iter().enumerate() {
                dk_layernorm_adaln_bf16(
                    x_ptr,
                    w_base.add(layer.ln1_w_off) as *const c_void,
                    w_base.add(layer.ln1_b_off) as *const c_void,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    norm_ptr,
                    batch_size as i32,
                    seq_len as i32,
                    d as i32,
                    CLIP_LN_EPS,
                    stream,
                );
                exec_linear(
                    &self.backend,
                    &layer.qkv,
                    w_base_void,
                    norm_ptr,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    qkv_ptr,
                    &lin_scratch,
                )?;

                let q_u8 = qkv_ptr as *const u8;
                dk_masked_biased_sdpa_bf16(
                    q_u8 as *const c_void,
                    (3 * d) as i64,
                    q_u8.add(d * 2) as *const c_void,
                    (3 * d) as i64,
                    q_u8.add(2 * d * 2) as *const c_void,
                    (3 * d) as i64,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    norm_ptr,
                    batch_size as i32,
                    seq_len as i32,
                    self.num_heads as i32,
                    self.head_dim as i32,
                    sm_scale,
                    1, // causal mask!
                    stream,
                );

                exec_linear(
                    &self.backend,
                    &layer.out_proj,
                    w_base_void,
                    norm_ptr,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::AddResidual,
                    x_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    x_ptr,
                    &lin_scratch,
                )?;

                dk_layernorm_adaln_bf16(
                    x_ptr,
                    w_base.add(layer.ln2_w_off) as *const c_void,
                    w_base.add(layer.ln2_b_off) as *const c_void,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    norm_ptr,
                    batch_size as i32,
                    seq_len as i32,
                    d as i32,
                    CLIP_LN_EPS,
                    stream,
                );

                exec_linear(
                    &self.backend,
                    &layer.fc1,
                    w_base_void,
                    norm_ptr,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    mlp_ptr,
                    &lin_scratch,
                )?;

                if self.use_quick_gelu {
                    dk_quick_gelu_bf16(mlp_ptr, mlp_ptr, (rows * mlp) as i64, stream);
                } else {
                    dk_gelu_exact_bf16(mlp_ptr, mlp_ptr, (rows * mlp) as i64, stream);
                }

                exec_linear(
                    &self.backend,
                    &layer.fc2,
                    w_base_void,
                    mlp_ptr,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::AddResidual,
                    x_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    x_ptr,
                    &lin_scratch,
                )?;

                if li + 2 == self.num_layers {
                    dinkster_hal::d2d_copy_async(penult_ptr, x_ptr, rows * d * 2, stream)?;
                }
            }

            // Final LayerNorm -> `norm_ptr`
            dk_layernorm_adaln_bf16(
                x_ptr,
                w_base.add(self.final_ln_w_off) as *const c_void,
                w_base.add(self.final_ln_b_off) as *const c_void,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                0,
                0,
                std::ptr::null(),
                std::ptr::null(),
                0,
                norm_ptr,
                batch_size as i32,
                seq_len as i32,
                d as i32,
                CLIP_LN_EPS,
                stream,
            );

            // Download `penultimate_hidden_f32` and `final_hidden_f32`
            let f32_dev = ws.ptr_offset(off_f32_out) as *mut f32;
            dk_cast_bf16_to_f32(penult_ptr, f32_dev, (rows * d) as i64, stream);
            self.backend.sync_compute()?;
            let mut penultimate_hidden_f32 = vec![0.0f32; rows * d];
            ws.copy_to_host_sync(
                off_f32_out,
                bytemuck::cast_slice_mut(&mut penultimate_hidden_f32),
            )?;

            dk_cast_bf16_to_f32(norm_ptr, f32_dev, (rows * d) as i64, stream);
            self.backend.sync_compute()?;
            let mut final_hidden_f32 = vec![0.0f32; rows * d];
            ws.copy_to_host_sync(off_f32_out, bytemuck::cast_slice_mut(&mut final_hidden_f32))?;

            let mut pooled_f32 = vec![0.0f32; batch_size * d];
            for (b, &eos_i) in eos_indices.iter().enumerate() {
                let src_row =
                    &final_hidden_f32[(b * seq_len + eos_i) * d..(b * seq_len + eos_i + 1) * d];
                pooled_f32[b * d..(b + 1) * d].copy_from_slice(src_row);
            }

            let projected_pooled_f32 = if let Some(ref proj_spec) = self.text_projection {
                let mut pooled_bf16 = vec![0u8; batch_size * d * 2];
                for (dc, &fv) in pooled_bf16.chunks_exact_mut(2).zip(pooled_f32.iter()) {
                    dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                }
                ws.copy_from_host_async(off_pooled_bf16, &pooled_bf16, stream)?;
                let proj_out_bf16 = ws.ptr_offset(off_proj_bf16);
                exec_linear(
                    &self.backend,
                    proj_spec,
                    w_base_void,
                    ws.ptr_offset(off_pooled_bf16),
                    batch_size,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    proj_out_bf16,
                    &lin_scratch,
                )?;
                let proj_f32_dev = ws.ptr_offset(off_proj_f32) as *mut f32;
                dk_cast_bf16_to_f32(proj_out_bf16, proj_f32_dev, (batch_size * d) as i64, stream);
                self.backend.sync_compute()?;
                let mut proj_host = vec![0.0f32; batch_size * d];
                ws.copy_to_host_sync(off_proj_f32, bytemuck::cast_slice_mut(&mut proj_host))?;
                Some(proj_host)
            } else {
                None
            };

            Ok(ClipEncodeOutput {
                batch_size,
                seq_len,
                hidden_size: d,
                final_hidden_f32,
                penultimate_hidden_f32,
                pooled_f32,
                projected_pooled_f32,
            })
        }
    }

    /// Encodes a ComfyUI prompt string (supporting multi-77-chunk concatenation and `(word:weight)` emphasis).
    pub fn encode_prompt(
        &mut self,
        tokenizer: &ClipTokenizer,
        prompt: &str,
        pad_with_end: bool,
    ) -> Result<ClipEncodeOutput> {
        let chunks = tokenizer.tokenize_chunks(prompt, pad_with_end, 77);
        let pad_id = if pad_with_end { CLIP_EOS_TOKEN } else { 0 };
        let d = self.hidden_size;

        let mut empty_ids = vec![pad_id; 77];
        empty_ids[0] = CLIP_BOS_TOKEN;
        empty_ids[1] = CLIP_EOS_TOKEN;
        let mut empty_cached: Option<ClipEncodeOutput> = None;

        let mut cat_final = Vec::with_capacity(chunks.len() * 77 * d);
        let mut cat_penult = Vec::with_capacity(chunks.len() * 77 * d);
        let mut first_pooled = Vec::new();
        let mut first_proj_pooled = None;

        for (ci, chunk) in chunks.iter().enumerate() {
            let ids: Vec<u32> = chunk.iter().map(|&(t, _)| t).collect();
            let has_weights = chunk.iter().any(|&(_, w)| (w - 1.0).abs() > 1e-6);
            let mut out = self.encode_ids(&ids, 1, 77)?;

            if has_weights {
                if empty_cached.is_none() {
                    empty_cached = Some(self.encode_ids(&empty_ids, 1, 77)?);
                }
                let emp = empty_cached.as_ref().unwrap();
                for (arr, emp_arr) in [
                    (&mut out.final_hidden_f32, &emp.final_hidden_f32),
                    (&mut out.penultimate_hidden_f32, &emp.penultimate_hidden_f32),
                ] {
                    let orig_mean: f64 =
                        arr.iter().map(|&v| v as f64).sum::<f64>() / (arr.len() as f64);
                    for (s, &(_, w)) in chunk.iter().enumerate() {
                        if (w - 1.0).abs() > 1e-6 {
                            for k in 0..d {
                                let ev = emp_arr[s * d + k];
                                let zv = arr[s * d + k];
                                arr[s * d + k] = (zv - ev) * w + ev;
                            }
                        }
                    }
                    let new_mean: f64 =
                        arr.iter().map(|&v| v as f64).sum::<f64>() / (arr.len() as f64);
                    if new_mean.abs() > 1e-8 {
                        let scale = (orig_mean / new_mean) as f32;
                        for v in arr.iter_mut() {
                            *v *= scale;
                        }
                    }
                }
            }

            if ci == 0 {
                first_pooled = out.pooled_f32;
                first_proj_pooled = out.projected_pooled_f32;
            }
            cat_final.extend_from_slice(&out.final_hidden_f32);
            cat_penult.extend_from_slice(&out.penultimate_hidden_f32);
        }

        Ok(ClipEncodeOutput {
            batch_size: 1,
            seq_len: chunks.len() * 77,
            hidden_size: d,
            final_hidden_f32: cat_final,
            penultimate_hidden_f32: cat_penult,
            pooled_f32: first_pooled,
            projected_pooled_f32: first_proj_pooled,
        })
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            "clip_text_engine",
            self.weights.block_caps_bytes().into_iter().sum(),
            scratch_estimate_bytes.max(self.scratch.mapped_bytes()),
            Vec::new(),
        )
    }
}

impl ParkableStage for ClipTextEngine {
    fn stage_name(&self) -> &str {
        "clip_text_engine"
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        freed += self.scratch.release()?;
        freed += self.weights.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.weights.mapped_vmm_bytes());
        }
        let mapped = self.weights.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}

/// Reads row `row` of the `[rows, d]` embedding table `key` from the checkpoint as FP32, with
/// NaN read as zero. `scale` multiplies the rows of a table held as FP8 or INT8.
fn read_embedding_row_f32(
    st: &SafetensorsFile,
    key: &str,
    row: usize,
    d: usize,
    scale: f32,
    dst: &mut [f32],
) -> Result<()> {
    let m = st.meta(key)?;
    let raw = st.bytes(key)?;
    if let Some(gt) = st.tensor_ggml_type(key) {
        let (blk_elems, blk_bytes) = dinkster_safetensors::gguf::ggml_type_block_info(gt)?;
        let row_bytes = (d / blk_elems) * blk_bytes;
        let row_vals = dinkster_safetensors::gguf::dequantize_gguf_to_f32(
            gt,
            &raw[row * row_bytes..(row + 1) * row_bytes],
            d,
        )?;
        for (o, &v) in dst.iter_mut().zip(row_vals.iter()) {
            *o = if v.is_nan() { 0.0 } else { v };
        }
        return Ok(());
    }
    match m.dtype {
        DType::F16 => {
            let s = &raw[row * d * 2..(row + 1) * d * 2];
            for (o, c) in dst.iter_mut().zip(s.chunks_exact(2)) {
                let v = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                *o = if v.is_nan() { 0.0 } else { v };
            }
        }
        DType::BF16 => {
            let s = &raw[row * d * 2..(row + 1) * d * 2];
            for (o, c) in dst.iter_mut().zip(s.chunks_exact(2)) {
                let v = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                *o = if v.is_nan() { 0.0 } else { v };
            }
        }
        DType::F32 => {
            let s = &raw[row * d * 4..(row + 1) * d * 4];
            for (o, c) in dst.iter_mut().zip(s.chunks_exact(4)) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                *o = if v.is_nan() { 0.0 } else { v };
            }
        }
        DType::F8E4M3 => {
            let s = &raw[row * d..(row + 1) * d];
            let sc = scale;
            for (o, &b) in dst.iter_mut().zip(s.iter()) {
                *o = fp8_e4m3_to_f32_clean(b) * sc;
            }
        }
        DType::I8 => {
            let s = &raw[row * d..(row + 1) * d];
            let sc = scale;
            for (o, &b) in dst.iter_mut().zip(s.iter()) {
                *o = ((b as i8) as f32) * sc;
            }
        }
        other => bail!("Unsupported embedding dtype {other:?} for `{key}`"),
    }
    Ok(())
}

// ============================================================================
// 4. Pure-Rust SentencePiece `ModelProto` Unigram Tokenizer & T5 Fast Tokenizer
// ============================================================================

#[derive(Clone, Default)]
struct SpTrieNode {
    edges: Vec<(u8, u32)>,
    piece: Option<(u32, f32, u32)>, // (token_id, score, piece_type)
}

pub struct SpieceUnigramTokenizer {
    trie: Vec<SpTrieNode>,
    byte_tokens: [u32; 256],
    has_byte_fallback: bool,
    unk_id: u32,
    unk_score: f32,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    special_pieces: Vec<(String, u32)>,
}

fn read_pb_varint(buf: &[u8], idx: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *idx >= buf.len() {
            bail!("Truncated SentencePiece protobuf varint");
        }
        let b = buf[*idx];
        *idx += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            bail!("Overflow in SentencePiece protobuf varint");
        }
    }
}

fn skip_pb_field(buf: &[u8], idx: &mut usize, wire: u64) -> Result<()> {
    match wire {
        0 => {
            let _ = read_pb_varint(buf, idx)?;
        }
        1 => {
            *idx += 8;
        }
        2 => {
            let ln = read_pb_varint(buf, idx)? as usize;
            *idx += ln;
        }
        5 => {
            *idx += 4;
        }
        other => bail!("Unsupported protobuf wire type {other}"),
    }
    if *idx > buf.len() {
        bail!("Truncated protobuf field");
    }
    Ok(())
}

fn parse_hex_byte_piece(piece: &str) -> Option<u8> {
    if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

impl SpieceUnigramTokenizer {
    pub fn from_file(model_file: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(model_file.as_ref()).with_context(|| {
            format!(
                "Failed to read SentencePiece model {}",
                model_file.as_ref().display()
            )
        })?;
        Self::from_proto_bytes(&bytes)
    }

    /// Parses a serialized SentencePiece `ModelProto` (`spiece_model` tensor or `.model` file).
    pub fn from_proto_bytes(proto: &[u8]) -> Result<Self> {
        let mut pieces: Vec<(String, f32, u32)> = Vec::new();
        let mut byte_fallback = false;
        let mut add_dummy_prefix = true;
        let mut remove_extra_whitespaces = true;

        let mut idx = 0usize;
        while idx < proto.len() {
            let tag = read_pb_varint(proto, &mut idx)?;
            let field_no = tag >> 3;
            let wire = tag & 7;
            if wire == 2 && field_no == 1 {
                let ln = read_pb_varint(proto, &mut idx)? as usize;
                let end = idx + ln;
                let mut piece_s = String::new();
                let mut score = 0.0f32;
                let mut ptype = 1u32; // NORMAL
                while idx < end {
                    let stag = read_pb_varint(proto, &mut idx)?;
                    let sf = stag >> 3;
                    let sw = stag & 7;
                    match (sf, sw) {
                        (1, 2) => {
                            let sln = read_pb_varint(proto, &mut idx)? as usize;
                            piece_s = String::from_utf8_lossy(&proto[idx..idx + sln]).into_owned();
                            idx += sln;
                        }
                        (2, 5) => {
                            score = f32::from_le_bytes(proto[idx..idx + 4].try_into().unwrap());
                            idx += 4;
                        }
                        (3, 0) => {
                            ptype = read_pb_varint(proto, &mut idx)? as u32;
                        }
                        _ => skip_pb_field(proto, &mut idx, sw)?,
                    }
                }
                pieces.push((piece_s, score, ptype));
            } else if wire == 2 && field_no == 2 {
                // TrainerSpec
                let ln = read_pb_varint(proto, &mut idx)? as usize;
                let end = idx + ln;
                while idx < end {
                    let stag = read_pb_varint(proto, &mut idx)?;
                    let sf = stag >> 3;
                    let sw = stag & 7;
                    if sf == 35 && sw == 0 {
                        byte_fallback = read_pb_varint(proto, &mut idx)? != 0;
                    } else {
                        skip_pb_field(proto, &mut idx, sw)?;
                    }
                }
            } else if wire == 2 && field_no == 3 {
                // NormalizerSpec
                let ln = read_pb_varint(proto, &mut idx)? as usize;
                let end = idx + ln;
                while idx < end {
                    let stag = read_pb_varint(proto, &mut idx)?;
                    let sf = stag >> 3;
                    let sw = stag & 7;
                    match (sf, sw) {
                        (3, 0) => add_dummy_prefix = read_pb_varint(proto, &mut idx)? != 0,
                        (4, 0) => remove_extra_whitespaces = read_pb_varint(proto, &mut idx)? != 0,
                        _ => skip_pb_field(proto, &mut idx, sw)?,
                    }
                }
            } else {
                skip_pb_field(proto, &mut idx, wire)?;
            }
        }

        Self::from_pieces(
            &pieces,
            byte_fallback,
            add_dummy_prefix,
            remove_extra_whitespaces,
        )
    }

    pub fn from_pieces(
        pieces: &[(String, f32, u32)],
        byte_fallback: bool,
        add_dummy_prefix: bool,
        remove_extra_whitespaces: bool,
    ) -> Result<Self> {
        if pieces.is_empty() {
            bail!("SentencePiece vocabulary contained 0 pieces");
        }

        let mut trie = vec![SpTrieNode::default()];
        let mut byte_tokens = [0u32; 256];
        let mut seen_bytes = 0usize;
        let mut unk_id = 0u32;
        let mut min_score = f32::INFINITY;
        let mut special_pieces = Vec::new();

        for (id_usize, (piece, score, ptype)) in pieces.iter().enumerate() {
            let id = id_usize as u32;
            match *ptype {
                1 | 4 => {
                    // NORMAL (1) or USER_DEFINED (4)
                    if *ptype == 1 && *score < min_score {
                        min_score = *score;
                    }
                    if *ptype == 4 && !piece.is_empty() {
                        special_pieces.push((piece.clone(), id));
                    }
                    if !piece.is_empty() {
                        let mut cur = 0usize;
                        for &b in piece.as_bytes() {
                            let next = if let Some(&(_, child)) =
                                trie[cur].edges.iter().find(|&&(eb, _)| eb == b)
                            {
                                child as usize
                            } else {
                                let child = trie.len() as u32;
                                trie[cur].edges.push((b, child));
                                trie.push(SpTrieNode::default());
                                child as usize
                            };
                            cur = next;
                        }
                        let eff_score = if *ptype == 4 { 0.0 } else { *score };
                        trie[cur].piece = Some((id, eff_score, *ptype));
                    }
                }
                2 => {
                    unk_id = id;
                }
                6 => {
                    if let Some(bv) = parse_hex_byte_piece(piece) {
                        byte_tokens[bv as usize] = id;
                        seen_bytes += 1;
                    }
                }
                _ => {}
            }
        }

        // Sort trie edges for binary search
        for node in &mut trie {
            node.edges.sort_unstable_by_key(|&(b, _)| b);
        }
        // Sort longer special pieces first
        special_pieces.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        if !min_score.is_finite() {
            min_score = -10.0;
        }
        let unk_score = min_score - 10.0;
        let has_byte_fallback = byte_fallback && seen_bytes == 256;

        Ok(Self {
            trie,
            byte_tokens,
            has_byte_fallback,
            unk_id,
            unk_score,
            add_dummy_prefix,
            remove_extra_whitespaces,
            special_pieces,
        })
    }

    fn normalize(&self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }
        let s = if self.remove_extra_whitespaces {
            input.split_whitespace().collect::<Vec<_>>().join(" ")
        } else {
            input.to_string()
        };
        if s.is_empty() {
            return String::new();
        }
        let mut out = String::with_capacity(s.len() + 8);
        if self.add_dummy_prefix {
            out.push('\u{2581}');
        }
        for ch in s.chars() {
            if ch == ' ' {
                out.push('\u{2581}');
            } else {
                out.push(ch);
            }
        }
        out
    }

    /// Encodes a text fragment into SentencePiece Unigram token IDs (optionally appending `eos = 1`).
    pub fn encode(&self, text: &str, add_eos: bool) -> Vec<u32> {
        let norm = self.normalize(text);
        if norm.is_empty() {
            return if add_eos {
                vec![T5_EOS_TOKEN]
            } else {
                Vec::new()
            };
        }

        let bytes = norm.as_bytes();
        let n = bytes.len();
        let mut is_char_boundary = vec![false; n + 1];
        for (bi, _) in norm.char_indices() {
            is_char_boundary[bi] = true;
        }
        is_char_boundary[n] = true;

        // Viterbi DP over UTF-8 byte positions at character boundaries
        // Backpointer stores `(prev_byte_pos, token_id_or_u32_max_for_byte_fallback)`.
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut backptr: Vec<(usize, u32)> = vec![(0, self.unk_id); n + 1];
        best_score[0] = 0.0;

        for pos in 0..n {
            if !is_char_boundary[pos] || !best_score[pos].is_finite() {
                continue;
            }
            let base_sc = best_score[pos];
            let mut cur = 0usize;
            let mut matched_any = false;
            for end in (pos + 1)..=n {
                let b = bytes[end - 1];
                if let Ok(ei) = self.trie[cur].edges.binary_search_by_key(&b, |&(eb, _)| eb) {
                    cur = self.trie[cur].edges[ei].1 as usize;
                    if is_char_boundary[end] {
                        if let Some((tid, pscore, _)) = self.trie[cur].piece {
                            matched_any = true;
                            let cand = base_sc + pscore;
                            if cand > best_score[end] {
                                best_score[end] = cand;
                                backptr[end] = (pos, tid);
                            }
                        }
                    }
                } else {
                    break;
                }
            }

            // Single-codepoint unknown / byte_fallback transition (always evaluated so unreachable tails remain reachable)
            let ch_len = norm[pos..].chars().next().unwrap().len_utf8();
            let next_pos = pos + ch_len;
            if !matched_any || !best_score[next_pos].is_finite() {
                let cand = base_sc + self.unk_score;
                if cand > best_score[next_pos] {
                    best_score[next_pos] = cand;
                    let tok_marker = if self.has_byte_fallback {
                        u32::MAX
                    } else {
                        self.unk_id
                    };
                    backptr[next_pos] = (pos, tok_marker);
                }
            }
        }

        // Backtrack from `n` -> `0`
        let mut rev_spans: Vec<(usize, usize, u32)> = Vec::new();
        let mut cur_end = n;
        while cur_end > 0 {
            let (prev, tid) = backptr[cur_end];
            rev_spans.push((prev, cur_end, tid));
            cur_end = prev;
        }
        rev_spans.reverse();

        let mut ids = Vec::with_capacity(rev_spans.len() + 2);
        let mut run_unk = false;
        for (s, e, tid) in rev_spans {
            if tid == u32::MAX {
                for &b in &bytes[s..e] {
                    ids.push(self.byte_tokens[b as usize]);
                }
                run_unk = false;
            } else if tid == self.unk_id && !self.has_byte_fallback {
                // SentencePiece fuses consecutive UNK codepoints into 1 `<unk>` token
                if !run_unk {
                    ids.push(self.unk_id);
                    run_unk = true;
                }
            } else {
                ids.push(tid);
                run_unk = false;
            }
        }
        if add_eos {
            ids.push(T5_EOS_TOKEN);
        }
        ids
    }

    /// Tokenizes a ComfyUI prompt into `(padded_weighted_tokens, valid_len)` matching `UMT5XXlTokenizer`
    /// (`min_length = 512`, `pad_token = 0`, `eos_token = 1`).
    pub fn tokenize_comfy(&self, prompt: &str, min_length: usize) -> (Vec<(u32, f32)>, usize) {
        let mut out: Vec<(u32, f32)> = Vec::new();
        for (seg, w) in parse_comfy_prompt_weights(prompt) {
            for id in self.encode(&seg, false) {
                out.push((id, w));
            }
        }
        out.push((T5_EOS_TOKEN, 1.0));
        let valid_len = out.len();
        while out.len() < min_length {
            out.push((T5_PAD_TOKEN, 1.0));
        }
        (out, valid_len)
    }

    pub fn special_pieces_count(&self) -> usize {
        self.special_pieces.len()
    }
}

pub struct T5FastTokenizer {
    inner: Tokenizer,
}

impl T5FastTokenizer {
    pub fn auto_discover() -> Result<Self> {
        let dir = discover_tokenizer_dir()
            .context("Could not auto-discover `assets/tokenizer`; set DK_TOKENIZER_DIR")?;
        Self::from_file(dir.join("t5_tokenizer.json"))
    }

    pub fn from_file(tokenizer_json: impl AsRef<Path>) -> Result<Self> {
        let inner = Tokenizer::from_file(tokenizer_json.as_ref()).map_err(|e| {
            anyhow::anyhow!(
                "Failed to load T5 tokenizer {}: {e}",
                tokenizer_json.as_ref().display()
            )
        })?;
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str, add_eos: bool) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("T5Tokenizer encode failed: {e}"))?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if add_eos {
            ids.push(T5_EOS_TOKEN);
        }
        Ok(ids)
    }

    /// Tokenizes a ComfyUI prompt into `(padded_weighted_tokens, valid_len)` matching `T5XXLTokenizer`
    /// (`min_length = 256` for Flux, `77` for SD3, `pad_token = 0`, `eos_token = 1`).
    pub fn tokenize_comfy(
        &self,
        prompt: &str,
        min_length: usize,
    ) -> Result<(Vec<(u32, f32)>, usize)> {
        let mut out: Vec<(u32, f32)> = Vec::new();
        for (seg, w) in parse_comfy_prompt_weights(prompt) {
            for id in self.encode(&seg, false)? {
                out.push((id, w));
            }
        }
        out.push((T5_EOS_TOKEN, 1.0));
        let valid_len = out.len();
        while out.len() < min_length {
            out.push((T5_PAD_TOKEN, 1.0));
        }
        Ok((out, valid_len))
    }
}

// ============================================================================
// 5. Native GPU T5-XXL & UMT5-XXL Text Encoder (`T5EncoderEngine`)
// ============================================================================

#[derive(Debug, Clone)]
pub struct T5EncodeOutput {
    pub batch_size: usize,
    pub seq_len: usize,
    pub hidden_size: usize,
    pub valid_lens: Vec<usize>,
    pub hidden_states_f32: Vec<f32>,
}

#[derive(Clone)]
struct T5BlockSpec {
    ln0_off: usize,
    qkv: LinearSpec,
    o: LinearSpec,
    ln1_off: usize,
    wi_01: LinearSpec,
    wo: LinearSpec,
    rel_bias_table_idx: usize,
}

pub struct T5EncoderEngine {
    backend: Arc<CudaBackend>,
    st: SafetensorsFile,
    embed_key: String,
    embed_scale: f32,
    /// The blocks, with the relative position tables and the final norm attached as its
    /// stem.
    streamer: BlockStreamer,
    parked: bool,
    is_umt5: bool,
    vocab_size: usize,
    d_model: usize,
    inner_dim: usize,
    d_ff: usize,
    num_layers: usize,
    num_heads: usize,
    head_dim: usize,
    num_buckets: usize,
    num_rel_tables: usize,
    blocks: Vec<T5BlockSpec>,
    rel_tables_off: usize,
    final_ln_off: usize,
    embedded_spiece: Option<Arc<SpieceUnigramTokenizer>>,
    /// Mapped while an encode runs and idle between encodes, when it goes to whoever asks
    /// for device memory.
    scratch: ManagedWorkspace,
}

fn push_bf16_clean_into(
    st: &SafetensorsFile,
    key: &str,
    sink: &mut impl BlobSink,
) -> Result<usize> {
    let vals = st.read_f32_vec(key)?;
    let (off, dst) = sink.alloc_aligned_slice(vals.len() * 2);
    for (dc, &fv) in dst.chunks_exact_mut(2).zip(vals.iter()) {
        let clean = if fv.is_nan() { 0.0 } else { fv };
        dc.copy_from_slice(&bf16::from_f32(clean).to_bits().to_le_bytes());
    }
    Ok(off)
}

#[derive(Clone)]
struct T5FixedSpec {
    rel_tables_off: usize,
    final_ln_off: usize,
}

/// Packs the relative position tables of the blocks that have one, in block order and with
/// NaN read as zero, then the final norm.
fn pack_t5_fixed_into(
    st: &SafetensorsFile,
    pfx: &str,
    num_layers: usize,
    sink: &mut impl BlobSink,
) -> Result<T5FixedSpec> {
    let mut rel_flat_f32 = Vec::new();
    for i in 0..num_layers {
        let rk = format!("{pfx}block.{i}.layer.0.SelfAttention.relative_attention_bias.weight");
        if st.contains(&rk) {
            let mut tbl = st.read_f32_vec(&rk)?;
            for v in &mut tbl {
                if v.is_nan() {
                    *v = 0.0;
                }
            }
            rel_flat_f32.extend_from_slice(&tbl);
        }
    }
    let rel_tables_off = sink.push_pod(&rel_flat_f32);
    let final_ln_key = format!("{pfx}final_layer_norm.weight");
    let (final_ln_off, final_ln_dst) = sink.alloc_aligned_slice(st.bf16_byte_len(&final_ln_key)?);
    st.write_bf16_into(&final_ln_key, final_ln_dst)?;
    Ok(T5FixedSpec {
        rel_tables_off,
        final_ln_off,
    })
}

fn pack_t5_block_into(
    st: &SafetensorsFile,
    pfx: &str,
    rel_bias_table_idx: usize,
    i: usize,
    sink: &mut impl BlobSink,
) -> Result<T5BlockSpec> {
    let bp = format!("{pfx}block.{i}");
    let ln0_off = push_bf16_clean_into(st, &format!("{bp}.layer.0.layer_norm.weight"), sink)?;
    let qkv = pack_combined_linears(
        st,
        &[
            &format!("{bp}.layer.0.SelfAttention.q"),
            &format!("{bp}.layer.0.SelfAttention.k"),
            &format!("{bp}.layer.0.SelfAttention.v"),
        ],
        DType::BF16,
        sink,
    )?;
    let o = pack_linear(
        st,
        &format!("{bp}.layer.0.SelfAttention.o"),
        DType::BF16,
        None,
        sink,
    )?;
    let ln1_off = push_bf16_clean_into(st, &format!("{bp}.layer.1.layer_norm.weight"), sink)?;
    let wi_01 = pack_combined_linears(
        st,
        &[
            &format!("{bp}.layer.1.DenseReluDense.wi_0"),
            &format!("{bp}.layer.1.DenseReluDense.wi_1"),
        ],
        DType::BF16,
        sink,
    )?;
    let wo = pack_linear(
        st,
        &format!("{bp}.layer.1.DenseReluDense.wo"),
        DType::BF16,
        None,
        sink,
    )?;
    Ok(T5BlockSpec {
        ln0_off,
        qkv,
        o,
        ln1_off,
        wi_01,
        wo,
        rel_bias_table_idx,
    })
}

fn fp8_e4m3_to_f32_clean(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 15 && man == 7 {
        0.0 // nan_to_num(nan=0.0) matching comfy/text_encoders/t5.py:216!
    } else if exp == 0 {
        sign * (man as f32) * (2.0f32.powi(-9))
    } else {
        sign * (1.0f32 + (man as f32) / 8.0f32) * (2.0f32.powi(exp - 7))
    }
}

struct T5Layout {
    pfx: &'static str,
    embed_key: String,
    num_buckets: usize,
    num_heads: usize,
    num_rel_tables: usize,
    block_rel_idx: Vec<usize>,
    fixed_cap: usize,
    block_caps: Vec<usize>,
}

impl T5EncoderEngine {
    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.streamer.host_weight_owners().map(|host| host as Arc<_>).collect()
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn open(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_vram_budget(backend, ckpt_path, usize::MAX)
    }

    fn layout(st: &SafetensorsFile) -> Result<T5Layout> {
        let pfx = [
            "encoder.",
            "t5xxl.transformer.encoder.",
            "umt5xxl.transformer.encoder.",
            "transformer.encoder.",
            "",
        ]
        .into_iter()
        .find(|p| st.contains(&format!("{p}block.0.layer.0.SelfAttention.q.weight")))
        .with_context(|| {
            format!(
                "Could not find T5 `block.0.layer.0.SelfAttention.q.weight` in {}",
                st.path().display()
            )
        })?;

        let root_pfx = pfx.strip_suffix("encoder.").unwrap_or(pfx);
        let embed_key = [
            format!("{root_pfx}shared.weight"),
            "shared.weight".to_string(),
            format!("{pfx}embed_tokens.weight"),
        ]
        .into_iter()
        .find(|k| st.contains(k))
        .context("Could not find T5 `shared.weight` or `embed_tokens.weight`")?;

        let d_model = st.meta(&embed_key)?.shape[1];
        let bias = st.meta(&format!("{pfx}block.0.layer.0.SelfAttention.relative_attention_bias.weight"))?;
        let num_buckets = bias.shape[0];
        let num_heads = bias.shape[1];
        let mut num_rel_tables = 0;
        let mut block_rel_idx = Vec::new();
        let mut block_caps = Vec::new();
        for i in 0.. {
            let bp = format!("{pfx}block.{i}");
            if !st.contains(&format!("{bp}.layer.0.SelfAttention.q.weight")) {
                break;
            }
            if st.contains(&format!("{bp}.layer.0.SelfAttention.relative_attention_bias.weight")) {
                block_rel_idx.push(num_rel_tables);
                num_rel_tables += 1;
            } else {
                block_rel_idx.push(0);
            }
            let mut cap = d_model * 4 + (1 << 20);
            for name in [
                "0.SelfAttention.q", "0.SelfAttention.k", "0.SelfAttention.v", "0.SelfAttention.o",
                "1.DenseReluDense.wi_0", "1.DenseReluDense.wi_1", "1.DenseReluDense.wo",
            ] {
                cap += estimate_packed_linear_bytes(st, &format!("{bp}.layer.{name}"), DType::BF16)?;
            }
            block_caps.push(cap);
        }
        if block_caps.is_empty() {
            bail!("Found 0 T5 encoder blocks");
        }
        let fixed_cap = num_rel_tables * num_buckets * num_heads * 4
            + st.bf16_byte_len(&format!("{pfx}final_layer_norm.weight"))?
            + (1 << 20);
        Ok(T5Layout { pfx, embed_key, num_buckets, num_heads, num_rel_tables, block_rel_idx, fixed_cap, block_caps })
    }

    pub fn host_weight_capacity(path: &Path) -> Result<(usize, usize, usize)> {
        let layout = Self::layout(&SafetensorsFile::open(path)?)?;
        let (total, streamed, largest) = crate::host_layout::decoder_capacity(&layout.block_caps);
        Ok((total + crate::host_layout::mapped_blocks(&[layout.fixed_cap]), streamed, largest))
    }

    pub fn open_with_vram_budget(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        vram_budget_bytes: usize,
    ) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        let T5Layout { pfx, embed_key, num_buckets, num_heads, num_rel_tables, block_rel_idx, fixed_cap, block_caps } = Self::layout(&st)?;
        let num_layers = block_caps.len();
        let embed_scale_key = embed_key.replace(".weight", ".weight_scale");
        let embed_scale = if st.contains(&embed_scale_key) {
            st.read_f32_vec(&embed_scale_key)?
                .first()
                .copied()
                .unwrap_or(1.0)
        } else {
            1.0
        };

        let emb_meta = st.meta(&embed_key)?;
        let vocab_size = emb_meta.shape[0];
        let d_model = emb_meta.shape[1];

        let (inner_dim, _) =
            st.linear_logical_shape(&format!("{pfx}block.0.layer.0.SelfAttention.q"))?;
        let (d_ff, _) =
            st.linear_logical_shape(&format!("{pfx}block.0.layer.1.DenseReluDense.wi_0"))?;

        let head_dim = inner_dim / num_heads;

        let has_per_block_rel_bias = st.contains(&format!(
            "{pfx}block.1.layer.0.SelfAttention.relative_attention_bias.weight"
        ));
        let is_umt5 = has_per_block_rel_bias || vocab_size > 100_000;

        let embedded_spiece = if st.contains("spiece_model") {
            Some(Arc::new(SpieceUnigramTokenizer::from_proto_bytes(
                st.bytes("spiece_model")?,
            )?))
        } else if let Some(pcs) = st.gguf_spiece_vocab() {
            let add_space = st
                .metadata_str("tokenizer.ggml.add_space_prefix")
                .map(|v| v != "false" && v != "0")
                .unwrap_or(true);
            let rem_ws = st
                .metadata_str("tokenizer.ggml.remove_extra_whitespaces")
                .map(|v| v == "true" || v == "1")
                .unwrap_or(true);
            let has_bytes = pcs.iter().filter(|(_, _, pt)| *pt == 6).count() == 256;
            Some(Arc::new(SpieceUnigramTokenizer::from_pieces(
                pcs, has_bytes, add_space, rem_ws,
            )?))
        } else {
            None
        };

        // The relative position tables and the final norm are one small block of a streamer
        // of their own, built from the checkpoint by path like the blocks below.
        let (fixed_specs, fixed) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            ckpt_path.as_ref(),
            if is_umt5 { "umt5_encoder.fixed" } else { "t5_encoder.fixed" },
            &[fixed_cap],
            0,
            move |st: &SafetensorsFile, _which, writer: &mut SliceBlobWriter<'_>| {
                pack_t5_fixed_into(st, pfx, num_layers, writer)
            },
        )
        .context("Failed to load the T5 relative position tables and final norm")?;
        let T5FixedSpec {
            rel_tables_off,
            final_ln_off,
        } = fixed_specs.into_iter().next().context("no fixed T5 block")?;

        // Built from the checkpoint by path, so a block given back when host memory runs
        // short is packed again from the file, and a second encoder opened from the same
        // checkpoint shares the host copies.
        let (blocks, mut streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            ckpt_path.as_ref(),
            if is_umt5 { "umt5_encoder.blocks" } else { "t5_encoder.blocks" },
            &block_caps,
            BlockStreamer::headroom_for_limit(backend, vram_budget_bytes),
            move |st: &SafetensorsFile, idx, writer: &mut SliceBlobWriter<'_>| {
                pack_t5_block_into(st, pfx, block_rel_idx[idx], idx, writer)
            },
        )?;
        streamer.attach_stem(fixed);

        Ok(Self {
            backend: Arc::clone(backend),
            st,
            embed_key,
            embed_scale,
            streamer,
            parked: false,
            is_umt5,
            vocab_size,
            d_model,
            inner_dim,
            d_ff,
            num_layers,
            num_heads,
            head_dim,
            num_buckets,
            num_rel_tables,
            blocks,
            rel_tables_off,
            final_ln_off,
            embedded_spiece,
            scratch: ManagedWorkspace::new(backend),
        })
    }

    pub fn is_umt5(&self) -> bool {
        self.is_umt5
    }

    pub fn hidden_size(&self) -> usize {
        self.d_model
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn embedded_spiece(&self) -> Option<&SpieceUnigramTokenizer> {
        self.embedded_spiece.as_deref()
    }

    /// The tokenizer the checkpoint carries, for a holder that tokenizes while the
    /// engine is lent to no call.
    pub fn shared_spiece(&self) -> Option<Arc<SpieceUnigramTokenizer>> {
        self.embedded_spiece.clone()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.streamer.mapped_vmm_bytes() + self.scratch.mapped_bytes()
    }

    fn gather_embed_row_f32(&self, tid: u32, dst: &mut [f32]) -> Result<()> {
        read_embedding_row_f32(
            &self.st,
            &self.embed_key,
            (tid as usize).min(self.vocab_size - 1),
            self.d_model,
            self.embed_scale,
            dst,
        )
    }

    /// Encodes a batch `[batch_size, seq_len]` of token IDs with default `T5-XXL` (unmasked)
    /// or `UMT5-XXL` (`valid_lens` derived from non-zero / pre-pad tokens + `zero_out_masked = true`) settings.
    pub fn encode_ids(
        &mut self,
        token_ids: &[u32],
        batch_size: usize,
        seq_len: usize,
    ) -> Result<T5EncodeOutput> {
        let auto_valid: Option<Vec<usize>> = if self.is_umt5 {
            let mut vl = Vec::with_capacity(batch_size);
            for b in 0..batch_size {
                let row = &token_ids[b * seq_len..(b + 1) * seq_len];
                let mut count = seq_len;
                while count > 0 && row[count - 1] == T5_PAD_TOKEN {
                    count -= 1;
                }
                vl.push(count.max(1));
            }
            Some(vl)
        } else {
            None
        };
        let weighted: Vec<(u32, f32)> = token_ids.iter().map(|&t| (t, 1.0)).collect();
        self.encode_weighted_tokens(
            &weighted,
            batch_size,
            seq_len,
            auto_valid.as_deref(),
            self.is_umt5,
        )
    }

    /// Encodes a prompt string directly (using the checkpoint's embedded `spiece_model` for `UMT5-XXL`
    /// or `T5FastTokenizer::auto_discover()` for `T5-XXL`).
    pub fn encode_prompt(
        &mut self,
        prompt: &str,
        min_length: Option<usize>,
    ) -> Result<T5EncodeOutput> {
        let default_min = if self.is_umt5 { 512 } else { 256 };
        let min_len = min_length.unwrap_or(default_min);
        let (tokens, valid_len) = if let Some(ref sp) = self.embedded_spiece {
            sp.tokenize_comfy(prompt, min_len)
        } else {
            let fast = T5FastTokenizer::auto_discover()?;
            fast.tokenize_comfy(prompt, min_len)?
        };
        let seq_len = tokens.len();
        let vl_arr = [valid_len];
        let valid_opt = if self.is_umt5 {
            Some(&vl_arr[..])
        } else {
            None
        };
        self.encode_weighted_tokens(&tokens, 1, seq_len, valid_opt, self.is_umt5)
    }

    /// Full ComfyUI-compatible weighted-token encoder (`encode_token_weights` + optional attention mask + `zero_out_masked`).
    pub fn encode_weighted_tokens(
        &mut self,
        tokens: &[(u32, f32)],
        batch_size: usize,
        seq_len: usize,
        valid_lens: Option<&[usize]>,
        zero_out_masked: bool,
    ) -> Result<T5EncodeOutput> {
        let out = self.encode_weighted_tokens_in_scratch(
            tokens,
            batch_size,
            seq_len,
            valid_lens,
            zero_out_masked,
        );
        self.scratch.leave_idle();
        out
    }

    fn encode_weighted_tokens_in_scratch(
        &mut self,
        tokens: &[(u32, f32)],
        batch_size: usize,
        seq_len: usize,
        valid_lens: Option<&[usize]>,
        zero_out_masked: bool,
    ) -> Result<T5EncodeOutput> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        if batch_size == 0 || seq_len == 0 {
            bail!("T5EncoderEngine::encode_weighted_tokens: empty batch or seq_len");
        }
        if tokens.len() != batch_size * seq_len {
            bail!(
                "T5EncoderEngine::encode_weighted_tokens: len {} != {} * {}",
                tokens.len(),
                batch_size,
                seq_len
            );
        }

        let has_weights = tokens.iter().any(|&(_, w)| (w - 1.0).abs() > 1e-6);
        let d = self.d_model;
        let rows = batch_size * seq_len;

        let mut embed_bf16_host = vec![0u8; rows * d * 2];
        let mut row_f32 = vec![0.0f32; d];
        for (ri, &(tid, _)) in tokens.iter().enumerate() {
            self.gather_embed_row_f32(tid, &mut row_f32)?;
            let dst = &mut embed_bf16_host[ri * d * 2..(ri + 1) * d * 2];
            for (dc, &fv) in dst.chunks_exact_mut(2).zip(row_f32.iter()) {
                dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
            }
        }

        let vl_vec: Vec<usize> = valid_lens
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![seq_len; batch_size]);
        let mut out = self.run_t5_forward(
            &embed_bf16_host,
            batch_size,
            seq_len,
            valid_lens,
            zero_out_masked,
        )?;

        if has_weights && batch_size == 1 {
            let mut empty_toks = vec![(T5_PAD_TOKEN, 1.0f32); seq_len];
            empty_toks[0] = (T5_EOS_TOKEN, 1.0);
            let emp_vl = [1usize];
            let emp = self.encode_weighted_tokens(
                &empty_toks,
                1,
                seq_len,
                if valid_lens.is_some() {
                    Some(&emp_vl[..])
                } else {
                    None
                },
                zero_out_masked,
            )?;
            let orig_mean: f64 = out.hidden_states_f32.iter().map(|&v| v as f64).sum::<f64>()
                / (out.hidden_states_f32.len() as f64);
            for (s, &(_, w)) in tokens.iter().enumerate() {
                if (w - 1.0).abs() > 1e-6 {
                    for k in 0..d {
                        let ev = emp.hidden_states_f32[s * d + k];
                        let zv = out.hidden_states_f32[s * d + k];
                        out.hidden_states_f32[s * d + k] = (zv - ev) * w + ev;
                    }
                }
            }
            let new_mean: f64 = out.hidden_states_f32.iter().map(|&v| v as f64).sum::<f64>()
                / (out.hidden_states_f32.len() as f64);
            if new_mean.abs() > 1e-8 {
                let scale = (orig_mean / new_mean) as f32;
                for v in &mut out.hidden_states_f32 {
                    *v *= scale;
                }
            }
            if zero_out_masked {
                let vlen = vl_vec[0].min(seq_len);
                out.hidden_states_f32[vlen * d..].fill(0.0);
            }
        }

        out.valid_lens = vl_vec;
        Ok(out)
    }

    fn run_t5_forward(
        &mut self,
        embed_bf16_host: &[u8],
        batch_size: usize,
        seq_len: usize,
        valid_lens: Option<&[usize]>,
        zero_out_masked: bool,
    ) -> Result<T5EncodeOutput> {
        let d = self.d_model;
        let inner = self.inner_dim;
        let ff = self.d_ff;
        let heads = self.num_heads;
        let rows = batch_size * seq_len;
        let align = |x: usize| (x + 255) & !255;

        let off_x = 0usize;
        let off_qkv = align(off_x + rows * d * 2);
        let off_attn_out = align(off_qkv + rows * 3 * inner * 2);
        let off_wi = align(off_attn_out + rows * inner * 2);
        let off_ff_act = align(off_wi + rows * 2 * ff * 2);
        let off_rel_bias = align(off_ff_act + rows * ff * 2);
        let off_valid_lens = align(off_rel_bias + heads * seq_len * seq_len * 4);
        let off_out_f32 = align(off_valid_lens + batch_size * 4);
        let max_k = ff.max(d).max(inner);
        let max_n = (2 * ff).max(3 * inner).max(d);
        let c_i32_bytes = align((rows * max_n * 4).max(48 << 20));
        let act_buf_bytes = align(rows * (3 * max_k + max_n) * 2);
        let lin_scratch_bytes =
            align(rows * max_k) + align(rows * 4) + c_i32_bytes + act_buf_bytes + 65536;
        let off_lin_scratch = align(off_out_f32 + rows * d * 4);
        let total_scratch = align(off_lin_scratch + lin_scratch_bytes);

        // Held before the scratch allocation, which may ask idle weights for memory.
        let fixed = self
            .streamer
            .hold_stem()?
            .context("the T5 encoder has no block for its position tables and final norm")?;
        self.scratch.fit(total_scratch)?;
        let ws = &self.scratch;
        let stream = self.backend.compute_stream();
        ws.copy_from_host_async(off_x, embed_bf16_host, stream)?;

        let valid_lens_dev: *const i32 = if let Some(vl) = valid_lens {
            let vl_i32: Vec<i32> = vl.iter().map(|&v| v as i32).collect();
            ws.copy_from_host_async(off_valid_lens, bytemuck::cast_slice(&vl_i32), stream)?;
            ws.ptr_offset(off_valid_lens) as *const i32
        } else {
            std::ptr::null()
        };

        let fixed_base = fixed[0] as *const u8;
        let x_ptr = ws.ptr_offset(off_x);
        let qkv_ptr = ws.ptr_offset(off_qkv);
        let attn_out_ptr = ws.ptr_offset(off_attn_out);
        let wi_ptr = ws.ptr_offset(off_wi);
        let ff_act_ptr = ws.ptr_offset(off_ff_act);
        let rel_bias_buf = ws.ptr_offset(off_rel_bias) as *mut f32;

        let ls_base = ws.ptr_offset(off_lin_scratch) as *mut u8;
        let c_off = align(rows * max_k) + align(rows * 4);
        let act_off = c_off + c_i32_bytes;
        let lin_scratch = unsafe {
            LinearScratch {
                q_act_i8: ls_base as *mut i8,
                row_scales: ls_base.add(align(rows * max_k)) as *mut f32,
                c_i32: ls_base.add(c_off) as *mut i32,
                act_buf: ls_base.add(act_off) as *mut c_void,
            }
        };

        let rel_table_stride_elems = self.num_buckets * heads;
        let num_buckets_i32 = self.num_buckets as i32;
        let heads_i32 = heads as i32;
        let head_dim_i32 = self.head_dim as i32;
        let num_rel_tables = self.num_rel_tables;
        let rel_tables_off = self.rel_tables_off;
        let blocks_ref = &self.blocks;

        // If single shared table (`T5-XXL`), compute `[heads, S, S]` once before block 0!
        if num_rel_tables == 1 {
            unsafe {
                let tbl0 = fixed_base.add(rel_tables_off) as *const f32;
                dk_t5_rel_pos_bias_f32(
                    tbl0,
                    rel_bias_buf,
                    seq_len as i32,
                    heads_i32,
                    num_buckets_i32,
                    128,
                    stream,
                );
            }
        }

        self.streamer.run_all(None, |blk_idx, blob_ptr, be| {
            let s_ptr = be.compute_stream();
            let blob_u8 = blob_ptr as *const u8;
            let sp = &blocks_ref[blk_idx];
            unsafe {
                if num_rel_tables > 1 {
                    let tbl = (fixed_base.add(rel_tables_off) as *const f32)
                        .add(sp.rel_bias_table_idx * rel_table_stride_elems);
                    dk_t5_rel_pos_bias_f32(
                        tbl,
                        rel_bias_buf,
                        seq_len as i32,
                        heads_i32,
                        num_buckets_i32,
                        128,
                        s_ptr,
                    );
                }

                // 1. Self-Attention with fused T5LayerNorm (`InputAct::RmsNorm`, eps = 1e-6) + `[q; k; v]`
                exec_linear(
                    be,
                    &sp.qkv,
                    blob_ptr,
                    x_ptr,
                    rows,
                    DType::BF16,
                    InputAct::RmsNorm,
                    blob_u8.add(sp.ln0_off) as *const c_void,
                    T5_RMS_EPS,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    qkv_ptr,
                    &lin_scratch,
                )?;

                let q_u8 = qkv_ptr as *const u8;
                dk_masked_biased_sdpa_bf16(
                    q_u8 as *const c_void,
                    (3 * inner) as i64,
                    q_u8.add(inner * 2) as *const c_void,
                    (3 * inner) as i64,
                    q_u8.add(2 * inner * 2) as *const c_void,
                    (3 * inner) as i64,
                    rel_bias_buf as *const f32,
                    heads_i32,
                    valid_lens_dev,
                    attn_out_ptr,
                    batch_size as i32,
                    seq_len as i32,
                    heads_i32,
                    head_dim_i32,
                    1.0, // T5 does NOT scale QK^T by 1/sqrt(head_dim)!
                    0,   // bidirectional!
                    s_ptr,
                );

                exec_linear(
                    be,
                    &sp.o,
                    blob_ptr,
                    attn_out_ptr,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::AddResidual,
                    x_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    x_ptr,
                    &lin_scratch,
                )?;

                // 2. Gated-GELU (`gelu_pytorch_tanh`) FeedForward with fused T5LayerNorm + `[wi_0; wi_1]`
                exec_linear(
                    be,
                    &sp.wi_01,
                    blob_ptr,
                    x_ptr,
                    rows,
                    DType::BF16,
                    InputAct::RmsNorm,
                    blob_u8.add(sp.ln1_off) as *const c_void,
                    T5_RMS_EPS,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    wi_ptr,
                    &lin_scratch,
                )?;

                dk_geglu_split_bf16(wi_ptr, ff_act_ptr, rows as i64, ff as i32, 0, s_ptr);

                exec_linear(
                    be,
                    &sp.wo,
                    blob_ptr,
                    ff_act_ptr,
                    rows,
                    DType::BF16,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    EpilogueMode::AddResidual,
                    x_ptr,
                    std::ptr::null(),
                    std::ptr::null(),
                    x_ptr,
                    &lin_scratch,
                )?;
            }
            Ok(())
        })?;

        unsafe {
            dk_rms_modulate_bf16(
                x_ptr,
                fixed_base.add(self.final_ln_off) as *const c_void,
                std::ptr::null(),
                0,
                x_ptr,
                batch_size as i32,
                seq_len as i32,
                d as i32,
                T5_RMS_EPS,
                stream,
            );

            if zero_out_masked && !valid_lens_dev.is_null() {
                dk_zero_masked_tail_bf16(
                    x_ptr,
                    valid_lens_dev,
                    batch_size as i32,
                    seq_len as i32,
                    d as i32,
                    stream,
                );
            }

            let out_f32_dev = ws.ptr_offset(off_out_f32) as *mut f32;
            dk_cast_bf16_to_f32(x_ptr, out_f32_dev, (rows * d) as i64, stream);
        }
        self.backend.sync_compute()?;

        let mut hidden_states_f32 = vec![0.0f32; rows * d];
        ws.copy_to_host_sync(
            off_out_f32,
            bytemuck::cast_slice_mut(&mut hidden_states_f32),
        )?;
        Ok(T5EncodeOutput {
            batch_size,
            seq_len,
            hidden_size: d,
            valid_lens: valid_lens
                .map(|v| v.to_vec())
                .unwrap_or_else(|| vec![seq_len; batch_size]),
            hidden_states_f32,
        })
    }

    pub fn exact_footprint(&self, scratch_estimate_bytes: usize) -> ExactFootprint {
        ExactFootprint::new(
            if self.is_umt5 {
                "umt5_encoder"
            } else {
                "t5_encoder"
            },
            self.streamer.stem_caps_bytes(),
            scratch_estimate_bytes.max(self.scratch.mapped_bytes()),
            self.streamer.block_caps_bytes(),
        )
    }
}

impl ParkableStage for T5EncoderEngine {
    fn stage_name(&self) -> &str {
        if self.is_umt5 {
            "umt5_encoder"
        } else {
            "t5_encoder"
        }
    }

    fn is_parked(&self) -> bool {
        self.parked
    }

    fn park_to_host(&mut self) -> Result<usize> {
        self.backend.sync_compute()?;
        let mut freed = 0usize;
        freed += self.scratch.release()?;
        freed += self.streamer.park_to_pinned_host()?;
        self.parked = true;
        Ok(freed)
    }

    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize> {
        if !self.parked {
            return Ok(self.mapped_vmm_bytes());
        }
        let mapped = self.streamer.resume_from_pinned_host(headroom_bytes)?;
        self.parked = false;
        Ok(mapped)
    }
}
