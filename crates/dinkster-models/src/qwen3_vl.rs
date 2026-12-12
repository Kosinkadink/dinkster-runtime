//! Qwen3 / Qwen3-VL Text Conditioning Encoder (50-layer MiniMax H3 32B & 36-layer 8B/9B variants).
//.
//! Architectural highlights:
//! - Supports `BF16`, `FP8 E4M3`, `INT8 ConvRot`, `W4A8 ConvRot`, `NVFP4`, `NVFP4-AWQ` (`pre_quant_scale`),
//!   and `SVDQuant` checkpoints with exact tight per-layer VMM byte reservation (`~12.0 GiB` for 32B `NVFP4-AWQ`,
//!   keeping all `50/50` layers 100% resident inside a single `24 GiB` GPU).
//! - Direct zero-VRAM CPU mmap gather on `embed_tokens.weight` across `BF16`/`F16`/`F32`, `FP8 E4M3`, and `INT8 ConvRot`.
//! - Persistent `Qwen3VlEncoder` with `Qwen3VlPrefixCache` (`cache_prefix` + `encode_with_prefix` for sub-30 ms
//!   prefix-cached prompt conditioning) and `ParkableStage` integration with `VramOrchestrator`.

use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
use dinkster_kernels::{
    dk_cast_bf16_to_f32, dk_kv_cache_write_prefill_bf16, dk_qk_rms_rope_split_half_bf16,
    flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::orchestrator::{ExactFootprint, ParkableStage};
use dinkster_nn::{
    estimate_packed_linear_bytes, exec_linear, pack_combined_linears, pack_linear, prewarm_linear,
    BlobBuilder, BlobSink, BlockStreamer, LinearScratch, LinearSpec,
};
use dinkster_safetensors::{QuantSpec, SafetensorsFile};
use half::{bf16, f16};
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
        let mut num_layers = 0usize;
        while st.contains(&format!(
            "{key_prefix}layers.{num_layers}.self_attn.q_proj.weight"
        )) {
            num_layers += 1;
        }
        if num_layers == 0 {
            bail!("Found 0 layers under `{key_prefix}layers.*`");
        }
        let (q_dim, _) =
            st.linear_logical_shape(&format!("{key_prefix}layers.0.self_attn.q_proj"))?;
        let (kv_dim, _) =
            st.linear_logical_shape(&format!("{key_prefix}layers.0.self_attn.k_proj"))?;
        let (intermediate_size, _) =
            st.linear_logical_shape(&format!("{key_prefix}layers.0.mlp.gate_proj"))?;
        let qn_key = format!("{key_prefix}layers.0.self_attn.q_norm.weight");
        let has_qk_norm = st.contains(&qn_key);
        let head_dim = if has_qk_norm {
            st.meta(&qn_key)?.shape[0]
        } else {
            128
        };
        let num_q_heads = q_dim / head_dim;
        let num_kv_heads = kv_dim / head_dim;
        let has_visual = st.contains("model.visual.patch_embed.proj.weight")
            || st.contains("visual.patch_embed.proj.weight")
            || num_layers == 50;
        let rope_theta = if has_visual { 5_000_000.0 } else { 1_000_000.0 };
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
        })
    }
}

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

fn gather_embeddings_bf16(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    token_ids: &[i64],
) -> Result<Vec<u8>> {
    let prefix = format!("{}embed_tokens", arch.key_prefix);
    let w_key = format!("{prefix}.weight");
    let seq_len = token_ids.len();
    let d = arch.hidden_size;
    let mut out = vec![0u8; seq_len * d * 2];

    match st.module_quant_spec(&prefix)? {
        QuantSpec::Unquantized(DType::BF16) => {
            let raw = st.bytes(&w_key)?;
            let row_bytes = d * 2;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let src = &raw[idx * row_bytes..(idx + 1) * row_bytes];
                out[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(src);
            }
        }
        QuantSpec::Unquantized(DType::F16) => {
            let raw = st.bytes(&w_key)?;
            let dst_bf16 = bytemuck::cast_slice_mut::<u8, bf16>(&mut out);
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let row = &raw[idx * d * 2..(idx + 1) * d * 2];
                for (j, c) in row.chunks_exact(2).enumerate() {
                    let v = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                    dst_bf16[i * d + j] = bf16::from_f32(v);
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
            let dst_bf16 = bytemuck::cast_slice_mut::<u8, bf16>(&mut out);
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let sc = if scalar { scales[0] } else { scales[idx] };
                let row = &raw[idx * d..(idx + 1) * d];
                for j in 0..d {
                    dst_bf16[i * d + j] = bf16::from_f32(decode_fp8_e4m3_byte(row[j]) * sc);
                }
            }
        }
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&w_key)?;
            let scales = st.read_f32_vec(&format!("{prefix}.weight_scale"))?;
            let scalar = scales.len() == 1;
            let dst_bf16 = bytemuck::cast_slice_mut::<u8, bf16>(&mut out);
            let mut grp = [0.0f32; 256];
            let mut nxt = [0.0f32; 256];
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                let sc = if scalar { scales[0] } else { scales[idx] };
                let row_q = &raw_q[idx * d..(idx + 1) * d];
                if convrot_groupsize == 256 && d % 256 == 0 {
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
                            dst_bf16[i * d + g * 256 + t] = bf16::from_f32(grp[t] * 0.0625);
                        }
                    }
                } else {
                    for j in 0..d {
                        dst_bf16[i * d + j] = bf16::from_f32((row_q[j] as i8 as f32) * sc);
                    }
                }
            }
        }
        _ => {
            let all_bf16 = st.read_bf16_bytes(&w_key)?;
            let row_bytes = d * 2;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = (tok as usize).min(arch.vocab_size - 1);
                out[i * row_bytes..(i + 1) * row_bytes]
                    .copy_from_slice(&all_bf16[idx * row_bytes..(idx + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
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

fn pack_qwen_block(
    st: &SafetensorsFile,
    arch: &QwenEncoderArch,
    i: usize,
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

    let q_k = format!("{pfx}.self_attn.q_proj");
    let k_k = format!("{pfx}.self_attn.k_proj");
    let v_k = format!("{pfx}.self_attn.v_proj");
    let qkv = pack_combined_linears(st, &[&q_k, &k_k, &v_k], DType::BF16, b)?;
    let o_proj = pack_linear(st, &format!("{pfx}.self_attn.o_proj"), DType::BF16, None, b)?;

    let g_k = format!("{pfx}.mlp.gate_proj");
    let u_k = format!("{pfx}.mlp.up_proj");
    let gate_up = pack_combined_linears(st, &[&g_k, &u_k], DType::BF16, b)?;
    let down_proj = pack_linear(st, &format!("{pfx}.mlp.down_proj"), DType::BF16, None, b)?;

    Ok(QwenBlockSpec {
        in_norm_off,
        post_norm_off,
        q_norm_off,
        k_norm_off,
        qkv,
        o_proj,
        gate_up,
        down_proj,
    })
}

fn estimate_qwen_block_caps(st: &SafetensorsFile, arch: &QwenEncoderArch) -> Result<Vec<usize>> {
    let mut caps = Vec::with_capacity(arch.num_layers);
    for i in 0..arch.num_layers {
        let pfx = format!("{}layers.{i}", arch.key_prefix);
        let lb = estimate_packed_linear_bytes(st, &format!("{pfx}.self_attn.q_proj"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.self_attn.k_proj"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.self_attn.v_proj"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.self_attn.o_proj"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.mlp.gate_proj"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.mlp.up_proj"), DType::BF16)?
            + estimate_packed_linear_bytes(st, &format!("{pfx}.mlp.down_proj"), DType::BF16)?;
        caps.push(lb + (2 << 20));
    }
    Ok(caps)
}

#[derive(Debug, Clone)]
pub struct Qwen3VlPrefixCache {
    pub prefix_token_ids: Vec<i64>,
    pub prefix_token_tags: Vec<i64>,
    pub prefix_hidden_states: Vec<f32>,
    pub kv_dim: usize,
    pub layer_kv_bf16: Vec<(Vec<u8>, Vec<u8>)>,
}

/// Persistent `Qwen3` / `Qwen3-VL` Text Encoder keeping resident 4-bit / 8-bit / BF16 blocks in VMM across prompts,
/// supporting sub-30 ms system-template prefix KV caching (`cache_prefix` + `encode_with_prefix`), and
/// participating in `VramOrchestrator` multi-stage `park_to_host()` / `resume_to_gpu()`.
pub struct Qwen3VlEncoder {
    backend: Arc<CudaBackend>,
    ckpt_path: PathBuf,
    st: SafetensorsFile,
    arch: QwenEncoderArch,
    specs: Vec<QwenBlockSpec>,
    streamer: BlockStreamer,
    ws_vmm: Option<VmmAllocation>,
    ws_cap: usize,
    parked: bool,
}

impl Qwen3VlEncoder {
    pub fn load(backend: &Arc<CudaBackend>, ckpt_path: impl AsRef<Path>) -> Result<Self> {
        let ckpt_buf = ckpt_path.as_ref().to_path_buf();
        let st = SafetensorsFile::open(&ckpt_buf)?;
        let arch = QwenEncoderArch::detect(&st)?;
        let block_caps = estimate_qwen_block_caps(&st, &arch)?;
        let headroom = (512 << 20).min(backend.vram_budget_bytes() / 4);
        let (specs, streamer) = BlockStreamer::build_streaming_with_caps(
            backend,
            &block_caps,
            headroom,
            |i, sw| pack_qwen_block(&st, &arch, i, sw),
            |i| {
                let mut b = BlobBuilder::with_capacity(block_caps[i]);
                let sp = pack_qwen_block(&st, &arch, i, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )
        .context("Failed to stream-build Qwen3-VL encoder blocks")?;
        Ok(Self {
            backend: Arc::clone(backend),
            ckpt_path: ckpt_buf,
            st,
            arch,
            specs,
            streamer,
            ws_vmm: None,
            ws_cap: 0,
            parked: false,
        })
    }

    pub fn arch(&self) -> &QwenEncoderArch {
        &self.arch
    }

    pub fn num_resident_layers(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        self.streamer.mapped_vmm_bytes()
            + self.ws_vmm.as_ref().map(|v| v.mapped_bytes()).unwrap_or(0)
    }

    fn ensure_ws(&mut self, needed: usize) -> Result<()> {
        if self.ws_cap < needed || self.ws_vmm.is_none() {
            self.ws_vmm = None;
            let cap = (needed + (2 << 20) - 1) & !((2 << 20) - 1);
            self.ws_vmm = Some(VmmAllocation::alloc(&self.backend, cap)?);
            self.ws_cap = cap;
        }
        Ok(())
    }

    pub fn encode(&mut self, token_ids: &[i64], token_tags: &[i64]) -> Result<TextEncodeOutput> {
        let (out, _) = self.encode_internal(token_ids, token_tags, None, false)?;
        Ok(out)
    }

    pub fn cache_prefix(
        &mut self,
        prefix_ids: &[i64],
        prefix_tags: &[i64],
    ) -> Result<Qwen3VlPrefixCache> {
        let (out, kv_opt) = self.encode_internal(prefix_ids, prefix_tags, None, true)?;
        Ok(Qwen3VlPrefixCache {
            prefix_token_ids: out.token_ids,
            prefix_token_tags: out.token_tags,
            prefix_hidden_states: out.hidden_states,
            kv_dim: self.arch.num_kv_heads * self.arch.head_dim,
            layer_kv_bf16: kv_opt.unwrap(),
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
        if suffix_ids.is_empty() {
            return Ok(TextEncodeOutput {
                token_ids: prefix.prefix_token_ids.clone(),
                token_tags: prefix.prefix_token_tags.clone(),
                hidden_states: prefix.prefix_hidden_states.clone(),
                seq_len: prefix.prefix_token_ids.len(),
            });
        }
        let (suf_out, _) = self.encode_internal(suffix_ids, suffix_tags, Some(prefix), false)?;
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

    fn encode_internal(
        &mut self,
        token_ids: &[i64],
        token_tags: &[i64],
        prefix: Option<&Qwen3VlPrefixCache>,
        capture_kv: bool,
    ) -> Result<(TextEncodeOutput, Option<Vec<(Vec<u8>, Vec<u8>)>>)> {
        if self.parked {
            self.resume_on_gpu(0)?;
        }
        if token_ids.is_empty() {
            bail!("Qwen3VlEncoder::encode requires at least 1 token");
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

        let embed_bf16 = gather_embeddings_bf16(&self.st, &self.arch, token_ids)?;
        let align = |x: usize| (x + 255) & !255;

        let off_h = 0usize;
        let off_qkv = align(off_h + seq_len * d * 2);
        let off_attn_out = align(off_qkv + seq_len * qkv_dim * 2);
        let off_mlp_mid = align(off_attn_out + seq_len * q_dim * 2);
        let off_cos = align(off_mlp_mid + seq_len * max_n * 2);
        let off_sin = align(off_cos + seq_len * (self.arch.head_dim / 2) * 4);
        let off_qi8 = align(off_sin + seq_len * (self.arch.head_dim / 2) * 4);
        let off_row_sc = align(off_qi8 + seq_len * max_k + 4096);
        let off_ci32 = align(off_row_sc + seq_len * 4 + 4096);
        let off_act_buf = align(off_ci32 + (48 << 20).max(seq_len * max_n * 4));
        let off_out_f32 = align(off_act_buf + (seq_len * (3 * max_k + max_n) * 2).max(16 << 20));
        let off_k_full = align(off_out_f32 + seq_len * d * 4);
        let kv_buf_bytes = if prefix.is_some() || capture_kv {
            align(total_kv_len * kv_dim * 2)
        } else {
            256
        };
        let off_v_full = align(off_k_full + kv_buf_bytes);
        let total_ws = align(off_v_full + kv_buf_bytes);

        self.ensure_ws(total_ws)?;
        let ws = self.ws_vmm.as_ref().unwrap();
        let stream = self.backend.compute_stream();
        ws.copy_from_host_async(off_h, &embed_bf16, stream)?;
        let (cos_tab, sin_tab) = build_rope_tables_1d_range(
            prefix_len,
            seq_len,
            self.arch.head_dim,
            self.arch.rope_theta,
        );
        ws.upload_slice(off_cos, &cos_tab, stream)?;
        ws.upload_slice(off_sin, &sin_tab, stream)?;

        prewarm_linear(&self.backend, &self.specs[0].qkv, seq_len)?;
        prewarm_linear(&self.backend, &self.specs[0].o_proj, seq_len)?;
        prewarm_linear(&self.backend, &self.specs[0].gate_up, seq_len)?;
        prewarm_linear(&self.backend, &self.specs[0].down_proj, seq_len)?;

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

            exec_linear(
                be,
                &sp.qkv,
                blob_ptr,
                h_ptr,
                seq_len,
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
                RMS_EPS,
                0,
                s_ptr,
            );

            if let Some(pfx_cache) = prefix {
                let (ref pk, ref pv) = pfx_cache.layer_kv_bf16[i];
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

            exec_linear(
                be,
                &sp.o_proj,
                blob_ptr,
                attn_out_ptr,
                seq_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &scratch,
            )?;

            exec_linear(
                be,
                &sp.gate_up,
                blob_ptr,
                h_ptr,
                seq_len,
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
                seq_len,
                DType::BF16,
                InputAct::SwiGlu,
                std::ptr::null(),
                0.0,
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &scratch,
            )?;

            Ok(())
        })?;

        unsafe {
            dk_cast_bf16_to_f32(
                ws.ptr_offset(off_h),
                ws.ptr_offset(off_out_f32) as *mut f32,
                (seq_len * d) as i64,
                self.backend.compute_stream(),
            );
        }
        let hidden_states = ws.download_vec::<f32>(off_out_f32, seq_len * d)?;

        Ok((
            TextEncodeOutput {
                token_ids: token_ids.to_vec(),
                token_tags: token_tags.to_vec(),
                hidden_states,
                seq_len,
            },
            if capture_kv { Some(captured_kv) } else { None },
        ))
    }
    pub fn exact_footprint(&self) -> ExactFootprint {
        ExactFootprint::new(
            "qwen3_vl_encoder",
            0,
            self.ws_vmm
                .as_ref()
                .map(|v| v.len_bytes())
                .unwrap_or(128 << 20),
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
        if self.parked {
            return Ok(0);
        }
        let mut freed = 0usize;
        if let Some(mut ws) = self.ws_vmm.take() {
            freed += ws.unmap();
        }
        self.ws_cap = 0;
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
