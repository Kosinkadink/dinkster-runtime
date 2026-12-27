//! Prompt prefill and autoregressive decoding for `Qwen3LlmModel`.
//!
//! A model owns either the whole network or one shard of a `Qwen3LlmWorkgroup`.
//! Each generation holds its KV cache and scratch space until the last token. To reuse
//! a prefix across calls, capture a `LlmPrefixKvSnapshot` before releasing that state.

use crate::text_encoder_group::{
    ensure_one_device, ensure_split_devices, stage_layers, EncoderDispatch, EncoderMethod,
    EncoderPart,
};
use anyhow::{bail, Context, Result};
use dinkster_hal::{
    d2d_peer_copy_async, multigpu::MultiGpuCommClique, ComputeBackend, CudaBackend, CudaGraph,
    DType, GpuEvent, ManagedWorkspace,
};
use dinkster_hal::BackendKind;
use dinkster_kernels::{
    dk_cast_f16_to_f32, dk_cast_f32_to_f16, dk_fa2_splitkv_decode, dk_fa2_splitkv_scratch_bytes,
    dk_gqa_decode_fallback_bf16, dk_gqa_decode_fallback_f16, dk_kv_cache_write_prefill_bf16,
    dk_llm_decode_attn_f32,
    dk_llm_embed_gather_bf16, dk_llm_embed_gather_bf16_table_f32, dk_llm_embed_gather_fp8_bf16,
    dk_llm_embed_gather_gguf_bf16, dk_llm_embed_gather_gguf_f32, dk_llm_sample_token_bf16,
    dk_llm_sample_token_f32, dk_mgpu_bcast_sampled_token, dk_qk_rms_rope_decode_bf16,
    dk_qk_rms_rope_split_half_bf16, dk_qk_rms_rope_split_half_f32_w16,
    dk_qkv_rms_rope_decode_f32_to_f16, flash_attn_bf16_checked, flash_attn_f16_checked,
    EpilogueMode, InputAct,
};
use dinkster_nn::{
    allreduce_tp_sum_bf16, estimate_packed_linear_bytes, exec_linear, exec_linear_gemv_m1,
    exec_linear_gemv_m1_f32, exec_linear_over_f32, linear_decodes_over_f32_activations,
    linear_f32_acts_scratch_bytes, pack_combined_linears_sharded, pack_linear,
    pack_linear_sharded, prewarm_linear, prewarm_linear_exec, BlobSink, BlockStreamer,
    F32ProductInput, LinearEncoding, LinearScratch, LinearShardMode, LinearSpec, ResidentPtrs,
    TpShardConfig,
};
use dinkster_safetensors::{QuantSpec, SafetensorsFile};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

mod admission;
#[cfg(test)]
mod tests;
pub use admission::{estimate_generation, GenerationEstimate, RankEstimate};
use admission::{kv_capacity, ShardPlan};

#[derive(Debug, Clone)]
pub struct LlmArchConfig {
    pub key_prefix: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub has_qk_norm: bool,
    pub tie_word_embeddings: bool,
    pub is_int8_blocks: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub model_weight_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct LlmLoadOptions {
    pub max_seq_len: usize,
    pub max_prefill_len: usize,
    pub rope_theta_override: Option<f32>,
    pub rms_norm_eps_override: Option<f32>,
}

impl Default for LlmLoadOptions {
    fn default() -> Self {
        Self {
            max_seq_len: 2048,
            max_prefill_len: 1024,
            rope_theta_override: None,
            rms_norm_eps_override: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LlmSamplingParams {
    pub max_new_tokens: usize,
    pub do_sample: bool,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub seed: u64,
    pub stop_tokens: Vec<i32>,
    /// Keep `false` (default) during pure decode throughput benchmarks or fixed-length generation;
    /// if `true` and `stop_tokens` is non-empty, truncates returned tokens at first EOS token.
    pub truncate_at_eos: bool,
}

impl Default for LlmSamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 256,
            do_sample: false,
            temperature: 1.0,
            top_k: 50,
            top_p: 0.9,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            seed: 42,
            stop_tokens: vec![151643, 151645],
            truncate_at_eos: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LlmGenerateResult {
    pub generated_ids: Vec<i32>,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub load_s: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub total_gen_ms: f64,
    pub prefill_tok_per_s: f64,
    pub decode_tok_per_s: f64,
    pub decode_ms_per_tok: f64,
    pub model_weight_bytes: usize,
    pub effective_gb_per_s: f64,
    pub whole_model_cuda_graph: bool,
    pub num_resident_layers: usize,
}

#[derive(Clone)]
struct LlmBlockSpec {
    in_norm_off: usize,
    post_norm_off: usize,
    q_norm_off: Option<usize>,
    k_norm_off: Option<usize>,
    qkv: LinearSpec,
    o_proj: LinearSpec,
    gate_up: LinearSpec,
    down_proj: LinearSpec,
}

struct EmbedTableSpec {
    w_off: usize,
    scale_off: Option<usize>,
    scale_is_scalar: bool,
    is_int8: bool,
    is_fp8: bool,
    convrot_group_size: usize,
    /// The `ggml_type` of a table held as GGUF blocks, which `w_off` then points at.
    gguf_type: Option<u32>,
    /// Whether the table is plain BF16, which with GGUF blocks is what `launch_gather_f32`
    /// reads.
    is_bf16: bool,
}

impl EmbedTableSpec {
    fn from_linear(lin_sp: &LinearSpec) -> Result<Self> {
        match &lin_sp.encoding {
            LinearEncoding::Dense { dtype, w_off, .. } => Ok(Self {
                w_off: *w_off,
                scale_off: None,
                scale_is_scalar: false,
                is_int8: false,
                is_fp8: false,
                convrot_group_size: 0,
                gguf_type: None,
                is_bf16: *dtype == DType::BF16,
            }),
            LinearEncoding::Int8ConvRot {
                group_size,
                w_off,
                scale_off,
                scale_is_scalar,
                ..
            } => Ok(Self {
                w_off: *w_off,
                scale_off: Some(*scale_off),
                scale_is_scalar: *scale_is_scalar,
                is_int8: true,
                is_fp8: false,
                convrot_group_size: *group_size,
                gguf_type: None,
                is_bf16: false,
            }),
            LinearEncoding::Fp8E4M3 {
                w_off,
                w_scale_f32_off,
                w_scale_is_scalar,
                ..
            } => Ok(Self {
                w_off: *w_off,
                scale_off: Some(*w_scale_f32_off),
                scale_is_scalar: *w_scale_is_scalar,
                is_int8: false,
                is_fp8: true,
                convrot_group_size: 0,
                gguf_type: None,
                is_bf16: false,
            }),
            LinearEncoding::Gguf {
                ggml_type,
                w_blocks_off,
                ..
            } => Ok(Self {
                w_off: *w_blocks_off,
                scale_off: None,
                scale_is_scalar: false,
                is_int8: false,
                is_fp8: false,
                convrot_group_size: 0,
                gguf_type: Some(*ggml_type),
                is_bf16: false,
            }),
            other => bail!("Unsupported embed_tokens quantization encoding: {other:?}"),
        }
    }

    /// Queues the gather of `num_tokens` rows of the table at `emb_base` into `out_bf16`.
    /// Returns `false`, having queued nothing, when the backend cannot gather this encoding.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_gather(
        &self,
        emb_base: *const u8,
        token_ids_dev: *const i32,
        out_bf16: *mut c_void,
        num_tokens: usize,
        vocab_size: usize,
        hidden_size: usize,
        stream: *mut c_void,
    ) -> bool {
        if let Some(ggml_type) = self.gguf_type {
            return dk_llm_embed_gather_gguf_bf16(
                emb_base.add(self.w_off),
                ggml_type,
                token_ids_dev,
                out_bf16,
                num_tokens as i32,
                vocab_size as i32,
                hidden_size as i32,
                stream,
            );
        }
        let sc_ptr = self
            .scale_off
            .map(|o| emb_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        if self.is_fp8 {
            dk_llm_embed_gather_fp8_bf16(
                emb_base.add(self.w_off),
                sc_ptr,
                i32::from(self.scale_is_scalar),
                token_ids_dev,
                out_bf16,
                num_tokens as i32,
                vocab_size as i32,
                hidden_size as i32,
                stream,
            );
        } else {
            dk_llm_embed_gather_bf16(
                emb_base.add(self.w_off) as *const c_void,
                sc_ptr,
                i32::from(self.scale_is_scalar),
                i32::from(self.is_int8),
                self.convrot_group_size as i32,
                token_ids_dev,
                out_bf16,
                num_tokens as i32,
                vocab_size as i32,
                hidden_size as i32,
                stream,
            );
        }
        true
    }

    /// Whether `launch_gather_f32` reads the table.
    fn gathers_f32(&self) -> bool {
        self.is_bf16 || self.gguf_type.is_some()
    }

    /// `launch_gather` with the rows widened or decoded to FP32, for a table `gathers_f32`
    /// holds for.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_gather_f32(
        &self,
        emb_base: *const u8,
        token_ids_dev: *const i32,
        out_f32: *mut f32,
        num_tokens: usize,
        vocab_size: usize,
        hidden_size: usize,
        stream: *mut c_void,
    ) -> bool {
        if let Some(ggml_type) = self.gguf_type {
            return dk_llm_embed_gather_gguf_f32(
                emb_base.add(self.w_off),
                ggml_type,
                token_ids_dev,
                out_f32,
                num_tokens as i32,
                vocab_size as i32,
                hidden_size as i32,
                stream,
            );
        }
        dk_llm_embed_gather_bf16_table_f32(
            emb_base.add(self.w_off) as *const c_void,
            token_ids_dev,
            out_f32,
            num_tokens as i32,
            vocab_size as i32,
            hidden_size as i32,
            stream,
        );
        true
    }
}

/// Rows a linear layer of a prefill with FP32 activations reads at once.
const F32_ROW_CHUNK: usize = 1024;

/// Where a shard has its buffers in the workspace. A shard that keeps its activations in
/// FP32 (`f32_acts`) has the hidden states, each layer's projections and the logits as FP32,
/// and beside them the FP16 queries, keys and values attention reads and the FP16 output it
/// writes; the others have all of them as BF16.
struct LlmWorkspaceLayout {
    max_prefill: usize,
    max_seq_len: usize,
    max_gen_steps: usize,
    off_prompt_ids: usize,
    off_cur_tok: usize,
    off_step_idx: usize,
    off_cache_pos: usize,
    off_rng_state: usize,
    off_gen_ids: usize,
    off_sampler_scratch: usize,
    off_cos: usize,
    off_sin: usize,
    off_h: usize,
    off_qkv: usize,
    off_qkv16: usize,
    off_attn: usize,
    off_attn16: usize,
    off_gate_up: usize,
    off_logits: usize,
    off_splitkv: usize,
    splitkv_bytes: usize,
    off_qi8: usize,
    off_rsc: usize,
    off_ci32: usize,
    off_act: usize,
    off_tp_part: usize,
    total_bytes: usize,
}

impl LlmWorkspaceLayout {
    /// `tp_part_rows` is how many rows of hidden states the buffer at `off_tp_part` holds: the
    /// rows a tensor parallel rank prefills at once, which it writes its part of a sum over
    /// the ranks to, and one row otherwise.
    fn plan(
        cfg: &LlmArchConfig,
        max_prefill: usize,
        max_seq_len: usize,
        max_gen_steps: usize,
        tp_part_rows: usize,
        f32_acts: bool,
    ) -> Self {
        let align = |x: usize| (x + 255) & !255;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let gate_up_dim = 2 * cfg.intermediate_size;
        let max_k = cfg.hidden_size.max(cfg.intermediate_size).max(q_dim);
        let max_n = gate_up_dim.max(qkv_dim).max(cfg.vocab_size);
        let splitkv_bytes = unsafe {
            dk_fa2_splitkv_scratch_bytes(1, cfg.num_q_heads as i32, cfg.head_dim as i32, 64)
        }
        .max(2 << 20);

        let off_prompt_ids = 0usize;
        let off_cur_tok = align(off_prompt_ids + max_prefill * 4);
        let off_step_idx = align(off_cur_tok + 16);
        let off_cache_pos = align(off_step_idx + 16);
        let off_rng_state = align(off_cache_pos + 16);
        let off_gen_ids = align(off_rng_state + 16);
        let off_sampler_scratch = align(off_gen_ids + max_gen_steps * 4);
        let off_cos = align(off_sampler_scratch + 4096);
        let off_sin = align(off_cos + max_seq_len * (cfg.head_dim / 2) * 4);
        let off_h = align(off_sin + max_seq_len * (cfg.head_dim / 2) * 4);
        // FP32 activations go through the MLP a chunk of rows at a time.
        let (act, f16_rows, mlp_rows) = if f32_acts {
            (4, max_prefill, max_prefill.min(F32_ROW_CHUNK))
        } else {
            (2, 0, max_prefill)
        };
        let (f32_ci32_bytes, f32_act_bytes) = if f32_acts {
            linear_f32_acts_scratch_bytes(mlp_rows, max_k, max_n)
        } else {
            (0, 0)
        };
        let off_qkv = align(off_h + max_prefill * cfg.hidden_size * act);
        let off_qkv16 = align(off_qkv + max_prefill * qkv_dim * act);
        let off_attn = align(off_qkv16 + f16_rows * qkv_dim * 2);
        let off_attn16 = align(off_attn + max_prefill * q_dim * act);
        let off_gate_up = align(off_attn16 + f16_rows * q_dim * 2);
        let off_logits = align(off_gate_up + mlp_rows * gate_up_dim * act);
        let off_splitkv = align(off_logits + cfg.vocab_size * act);
        let off_qi8 = align(off_splitkv + splitkv_bytes);
        let off_rsc = align(off_qi8 + max_prefill * max_k + 4096);
        let off_ci32 = align(off_rsc + max_prefill * 4 + 4096);
        let off_act = align(off_ci32 + (48 << 20).max(max_prefill * max_n * 4).max(f32_ci32_bytes));
        let off_tp_part = align(
            off_act + (max_prefill * (3 * max_k + gate_up_dim) * 2 + 4096).max(f32_act_bytes),
        );
        let total_bytes =
            align(off_tp_part + tp_part_rows.min(mlp_rows) * cfg.hidden_size * act + 4096);

        Self {
            max_prefill,
            max_seq_len,
            max_gen_steps,
            off_prompt_ids,
            off_cur_tok,
            off_step_idx,
            off_cache_pos,
            off_rng_state,
            off_gen_ids,
            off_sampler_scratch,
            off_cos,
            off_sin,
            off_h,
            off_qkv,
            off_qkv16,
            off_attn,
            off_attn16,
            off_gate_up,
            off_logits,
            off_splitkv,
            splitkv_bytes,
            off_qi8,
            off_rsc,
            off_ci32,
            off_act,
            off_tp_part,
            total_bytes,
        }
    }
}

fn detect_llm_arch(st: &SafetensorsFile, opts: &LlmLoadOptions) -> Result<LlmArchConfig> {
    let key_prefix = if st.contains("model.embed_tokens.weight") {
        "model.".to_string()
    } else if st.contains("model.language_model.embed_tokens.weight") {
        "model.language_model.".to_string()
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
        bail!("Found 0 transformer layers under `{key_prefix}layers.*`");
    }

    let (q_out_dim, _) =
        st.linear_logical_shape(&format!("{key_prefix}layers.0.self_attn.q_proj"))?;
    let (k_out_dim, _) =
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
    let num_q_heads = q_out_dim / head_dim;
    let num_kv_heads = k_out_dim / head_dim;

    let lm_head_exists =
        st.contains("lm_head.weight") || st.contains(&format!("{key_prefix}lm_head.weight"));
    let tie_word_embeddings = !lm_head_exists;

    let is_int8_blocks = matches!(
        st.module_quant_spec(&format!("{key_prefix}layers.0.self_attn.q_proj"))?,
        QuantSpec::Int8Tensorwise { .. } | QuantSpec::Float8E4M3 { .. }
    );

    let has_visual = st.contains("model.visual.patch_embed.proj.weight")
        || st.contains("visual.patch_embed.proj.weight");
    let rope_theta =
        opts.rope_theta_override
            .unwrap_or(if has_visual { 5_000_000.0 } else { 1_000_000.0 });
    let rms_norm_eps = opts.rms_norm_eps_override.unwrap_or(1e-6);

    // The bytes of the weights as packed, whichever way the checkpoint stores them.
    let mut layer_weight_sum = 0usize;
    for li in 0..num_layers {
        layer_weight_sum +=
            llm_layer_linear_bytes(st, &key_prefix, li)? + (2 * hidden_size + 2 * head_dim) * 2;
    }
    let embed_bytes =
        estimate_packed_linear_bytes(st, &format!("{key_prefix}embed_tokens"), DType::BF16)?;
    let lm_head_bytes = if tie_word_embeddings {
        0
    } else {
        let lh_pfx = if st.contains("lm_head.weight") {
            "lm_head".to_string()
        } else {
            format!("{key_prefix}lm_head")
        };
        estimate_packed_linear_bytes(st, &lh_pfx, DType::BF16)?
    };
    let model_weight_bytes = layer_weight_sum + embed_bytes + lm_head_bytes;

    Ok(LlmArchConfig {
        key_prefix,
        vocab_size,
        hidden_size,
        intermediate_size,
        num_layers,
        num_q_heads,
        num_kv_heads,
        head_dim,
        has_qk_norm,
        tie_word_embeddings,
        is_int8_blocks,
        rms_norm_eps,
        rope_theta,
        model_weight_bytes,
    })
}

/// The packed bytes of the seven linears of layer `li`.
fn llm_layer_linear_bytes(st: &SafetensorsFile, key_prefix: &str, li: usize) -> Result<usize> {
    let mut bytes = 0usize;
    for linear in [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ] {
        bytes += estimate_packed_linear_bytes(
            st,
            &format!("{key_prefix}layers.{li}.{linear}"),
            DType::BF16,
        )?;
    }
    Ok(bytes)
}

fn build_rope_tables_1d(
    max_seq_len: usize,
    head_dim: usize,
    rope_theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let pairs = head_dim / 2;
    let mut inv_freq = vec![0.0f32; pairs];
    for p in 0..pairs {
        let exp = (2 * p) as f64 / (head_dim as f64);
        inv_freq[p] = (1.0f64 / (rope_theta as f64).powf(exp)) as f32;
    }
    let mut cos_tab = vec![0.0f32; max_seq_len * pairs];
    let mut sin_tab = vec![0.0f32; max_seq_len * pairs];
    for s in 0..max_seq_len {
        for p in 0..pairs {
            let ang = (s as f32) * inv_freq[p];
            cos_tab[s * pairs + p] = ang.cos();
            sin_tab[s * pairs + p] = ang.sin();
        }
    }
    (cos_tab, sin_tab)
}

/// Packs one of the weights a pass reads beside the layers: `0`, the token embedding, or `1`,
/// the output head of a model that does not tie it to the embedding. The final norm's weight
/// follows either, so a device that holds only one of them has the norm. Returns the matrix
/// and the norm weight's offset.
fn pack_llm_head_block(
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    which: usize,
    b: &mut impl BlobSink,
) -> Result<(LinearSpec, usize)> {
    let prefix = if which == 0 {
        format!("{}embed_tokens", cfg.key_prefix)
    } else {
        llm_head_prefix(st, cfg)
    };
    let matrix = pack_linear(st, &prefix, DType::BF16, None, b)?;
    let final_norm_off =
        b.push_aligned(&st.read_bf16_bytes(&format!("{}norm.weight", cfg.key_prefix))?);
    Ok((matrix, final_norm_off))
}

fn head_caps(
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    which: &[usize],
) -> Result<Vec<usize>> {
    let mut caps = Vec::with_capacity(which.len());
    for &w in which {
        let prefix = if w == 0 {
            format!("{}embed_tokens", cfg.key_prefix)
        } else {
            llm_head_prefix(st, cfg)
        };
        caps.push(estimate_packed_linear_bytes(st, &prefix, DType::BF16)? + (2 << 20));
    }
    Ok(caps)
}

fn build_llm_head_streamer(
    backend: &Arc<CudaBackend>,
    ckpt_path: &Path,
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    which: &[usize],
) -> Result<(Vec<(LinearSpec, usize)>, BlockStreamer)> {
    let caps = head_caps(st, cfg, which)?;
    let names: Vec<String> = which.iter().map(|w| w.to_string()).collect();
    let role_tag = format!("qwen3_llm.head.{}", names.join("+"));
    let (cfg, which) = (cfg.clone(), which.to_vec());
    BlockStreamer::build_streaming_from_checkpoint(
        backend,
        ckpt_path,
        &role_tag,
        &caps,
        16 << 20,
        move |st, i, sw| pack_llm_head_block(st, &cfg, which[i], sw),
    )
    .context("Failed to load the LLM token embedding and output head")
}

/// What a captured decode graph depends on: the sampling settings and every address the
/// graph reads or writes.
type DecodeGraphKey = ((bool, u32, usize, u32, u32, u32, u32), Vec<usize>);

fn decode_graph_key(sampling: &LlmSamplingParams, layers: &[*const c_void], others: &[usize]) -> DecodeGraphKey {
    (
        (
            sampling.do_sample,
            sampling.temperature.to_bits(),
            sampling.top_k,
            sampling.top_p.to_bits(),
            sampling.min_p.to_bits(),
            sampling.repetition_penalty.to_bits(),
            sampling.presence_penalty.to_bits(),
        ),
        layers.iter().map(|p| *p as usize).chain(others.iter().copied()).collect(),
    )
}

/// The bytes of the sampled token, and of the cache position, that the last stage of a
/// pipeline feeds back to the stages before it: one `i32` each.
const TOKEN_FEEDBACK_BYTES: usize = std::mem::size_of::<i32>();

/// The signature the streamer keys its per-block graphs of the decode layers by, for a shard
/// that decodes block by block.
const DECODE_BLOCK_GRAPH_SIG: u64 = 0xDEC0_DE01;

/// The token embedding and the output head one shard holds, as blocks of its streamer's stem.
struct LlmHeadPart {
    /// The stem block of the embedding and its table.
    embed: Option<(usize, EmbedTableSpec)>,
    /// The stem block of the output head, its matrix, and the offset of the final norm's
    /// weight in that block.
    lm_head: Option<(usize, LinearSpec, usize)>,
}

/// The addresses of an `LlmHeadPart`, kept for one call. Null for what the part does not hold.
struct HeadPartHold {
    _hold: Option<ResidentPtrs>,
    embed: *const u8,
    lm_head: *const c_void,
    final_norm: *const c_void,
}

impl LlmHeadPart {
    /// A tied head needs the embedding block even on an output-only stage.
    fn blocks(cfg: &LlmArchConfig, want_embed: bool, want_lm_head: bool) -> Vec<usize> {
        let mut which = Vec::new();
        if want_embed || (want_lm_head && cfg.tie_word_embeddings) {
            which.push(0);
        }
        if want_lm_head && !cfg.tie_word_embeddings {
            which.push(1);
        }
        which
    }

    fn build(
        backend: &Arc<CudaBackend>,
        ckpt_path: &Path,
        st: &SafetensorsFile,
        cfg: &LlmArchConfig,
        want_embed: bool,
        want_lm_head: bool,
    ) -> Result<(Self, Option<BlockStreamer>)> {
        let which = Self::blocks(cfg, want_embed, want_lm_head);
        let mut part = Self {
            embed: None,
            lm_head: None,
        };
        if which.is_empty() {
            return Ok((part, None));
        }
        let (specs, stem) = build_llm_head_streamer(backend, ckpt_path, st, cfg, &which)?;
        for (block, (&w, (matrix, final_norm_off))) in which.iter().zip(specs).enumerate() {
            if w == 0 && want_embed {
                part.embed = Some((block, EmbedTableSpec::from_linear(&matrix)?));
            }
            if want_lm_head && (w == 1 || cfg.tie_word_embeddings) {
                part.lm_head = Some((block, matrix, final_norm_off));
            }
        }
        Ok((part, Some(stem)))
    }

    /// Brings the part's blocks to where the backend reads them and keeps them there while
    /// the returned value lives.
    fn hold(&self, streamer: &BlockStreamer) -> Result<HeadPartHold> {
        let hold = streamer.hold_stem()?;
        let at = |block: usize| hold.as_ref().map_or(std::ptr::null(), |h| h[block]);
        let embed = self
            .embed
            .as_ref()
            .map_or(std::ptr::null(), |(block, _)| at(*block) as *const u8);
        let (lm_head, final_norm) = match &self.lm_head {
            Some((block, _, norm_off)) if !at(*block).is_null() => (at(*block), unsafe {
                (at(*block) as *const u8).add(*norm_off) as *const c_void
            }),
            _ => (std::ptr::null(), std::ptr::null()),
        };
        Ok(HeadPartHold {
            _hold: hold,
            embed,
            lm_head,
            final_norm,
        })
    }
}

fn llm_head_prefix(st: &SafetensorsFile, cfg: &LlmArchConfig) -> String {
    if st.contains("lm_head.weight") {
        "lm_head".to_string()
    } else {
        format!("{}lm_head", cfg.key_prefix)
    }
}

/// Packs layer `bi` as rank `tp.rank` of `tp.world_size` holds it: the whole layer for a
/// world of one. A tensor parallel rank holds its slice of the outputs of `q/k/v` and
/// `gate/up`, and the matching slice of the inputs of `o_proj` and `down_proj`, whose outputs
/// the ranks add up.
fn pack_llm_block(
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    bi: usize,
    tp: TpShardConfig,
    b: &mut impl BlobSink,
) -> Result<LlmBlockSpec> {
    let pfx = format!("{}layers.{bi}", cfg.key_prefix);
    let in_norm_off =
        b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.input_layernorm.weight"))?);
    let post_norm_off =
        b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.post_attention_layernorm.weight"))?);
    let (q_norm_off, k_norm_off) = if cfg.has_qk_norm {
        (
            Some(b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.self_attn.q_norm.weight"))?)),
            Some(b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.self_attn.k_norm.weight"))?)),
        )
    } else {
        (None, None)
    };
    let qkv = pack_combined_linears_sharded(
        st,
        &[
            &format!("{pfx}.self_attn.q_proj"),
            &format!("{pfx}.self_attn.k_proj"),
            &format!("{pfx}.self_attn.v_proj"),
        ],
        DType::BF16,
        tp,
        b,
    )?;
    let o_proj = pack_linear_sharded(
        st,
        &format!("{pfx}.self_attn.o_proj"),
        DType::BF16,
        LinearShardMode::RowShardAllReduce,
        tp,
        b,
    )?;
    let gate_up = pack_combined_linears_sharded(
        st,
        &[
            &format!("{pfx}.mlp.gate_proj"),
            &format!("{pfx}.mlp.up_proj"),
        ],
        DType::BF16,
        tp,
        b,
    )?;
    let down_proj = pack_linear_sharded(
        st,
        &format!("{pfx}.mlp.down_proj"),
        DType::BF16,
        LinearShardMode::RowShardAllReduce,
        tp,
        b,
    )?;

    Ok(LlmBlockSpec {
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

/// What the kernels of one shard compute with and write to: all of a shard but its layers'
/// weights, so that a pass over the streamer's blocks can read it.
struct ShardCore {
    /// The model's shapes as this shard computes them: a tensor parallel rank has its share
    /// of the attention heads and of the MLP's width.
    cfg: LlmArchConfig,
    tp: TpShardConfig,
    /// The buffers and flags the tensor parallel ranks share. `Some` exactly when
    /// `tp.is_sharded()`.
    clique: Option<Arc<MultiGpuCommClique>>,
    head: LlmHeadPart,
    specs: Vec<LlmBlockSpec>,
    /// Whether the hidden states, the projections and the logits stay FP32 from the
    /// embedding to the sampler, with attention and the KV cache in FP16
    /// (`keeps_f32_activations`). Otherwise every activation is rounded to BF16.
    f32_acts: bool,
    /// `[layers, 2, max_seq_len, num_kv_heads, head_dim]` of 16-bit floats for the shard's
    /// layers: FP16 with `f32_acts`, else BF16. Like
    /// `ws`, mapped while a call runs (`take_scratch`) and idle between calls, when it goes
    /// to whoever asks for device memory.
    kv_cache_gpu: ManagedWorkspace,
    layer_kv_stride_elems: usize,
    ws: ManagedWorkspace,
    wsl: LlmWorkspaceLayout,
}

impl ShardCore {
    fn scratch(&self) -> LinearScratch {
        LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        }
    }

    /// The key and value caches of the shard's layer `bi`.
    #[inline]
    fn layer_kv_ptrs(&self, bi: usize) -> (*mut c_void, *mut c_void) {
        let half_bytes = self.layer_kv_stride_elems * 2;
        (
            self.kv_cache_gpu.ptr_offset(bi * 2 * half_bytes),
            self.kv_cache_gpu.ptr_offset(bi * 2 * half_bytes + half_bytes),
        )
    }

    /// Row `row` of the hidden states.
    #[inline]
    fn h_row(&self, row: usize) -> *mut c_void {
        self.ws
            .ptr_offset(self.wsl.off_h + row * self.h_row_bytes())
    }

    /// The bytes of one row of the hidden states.
    #[inline]
    fn h_row_bytes(&self) -> usize {
        self.cfg.hidden_size * if self.f32_acts { 4 } else { 2 }
    }

    /// The 16-bit float type of the KV cache.
    fn kv_dtype(&self) -> DType {
        if self.f32_acts {
            DType::F16
        } else {
            DType::BF16
        }
    }

    #[inline]
    fn cur_tok_ptr(&self) -> *mut i32 {
        self.ws.ptr_offset(self.wsl.off_cur_tok) as *mut i32
    }

    #[inline]
    fn cache_pos_ptr(&self) -> *mut i32 {
        self.ws.ptr_offset(self.wsl.off_cache_pos) as *mut i32
    }

    /// Queues the gather of the embeddings of `num_tokens` tokens into the hidden states, on
    /// a shard that holds the embedding. Returns `false`, having queued nothing, when the
    /// backend cannot gather the table's encoding.
    unsafe fn emit_embed(
        &self,
        be: &CudaBackend,
        hold: &HeadPartHold,
        token_ids: *const i32,
        num_tokens: usize,
    ) -> bool {
        let Some((_, embed_spec)) = &self.head.embed else {
            return true;
        };
        if self.f32_acts {
            return embed_spec.launch_gather_f32(
                hold.embed,
                token_ids,
                self.h_row(0) as *mut f32,
                num_tokens,
                self.cfg.vocab_size,
                self.cfg.hidden_size,
                be.compute_stream(),
            );
        }
        embed_spec.launch_gather(
            hold.embed,
            token_ids,
            self.h_row(0),
            num_tokens,
            self.cfg.vocab_size,
            self.cfg.hidden_size,
            be.compute_stream(),
        )
    }

    /// Queues what follows the layers for the hidden state at `last_h`: the final norm, the
    /// output head and the sampler on a shard that holds them, and on a tensor parallel rank
    /// the broadcast by which rank 0's token, step and position reach the other ranks.
    unsafe fn emit_tail(
        &self,
        be: &CudaBackend,
        hold: &HeadPartHold,
        last_h: *const c_void,
        sampling: &LlmSamplingParams,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let stream = be.compute_stream();
        let (ws, wsl) = (&self.ws, &self.wsl);
        if let Some((_, lm_head_spec, _)) = &self.head.lm_head {
            let logits = ws.ptr_offset(wsl.off_logits);
            let sample = if self.f32_acts {
                exec_linear_gemv_m1_f32(
                    be,
                    lm_head_spec,
                    hold.lm_head,
                    last_h,
                    false,
                    std::ptr::null_mut(),
                    InputAct::RmsNorm,
                    hold.final_norm,
                    self.cfg.rms_norm_eps,
                    std::ptr::null_mut(),
                    logits as *mut f32,
                    scratch,
                )?;
                Self::sample_f32
            } else {
                exec_linear_gemv_m1(
                    be,
                    lm_head_spec,
                    hold.lm_head,
                    last_h,
                    InputAct::RmsNorm,
                    hold.final_norm,
                    self.cfg.rms_norm_eps,
                    std::ptr::null_mut(),
                    logits,
                    scratch,
                )?;
                dk_llm_sample_token_bf16
            };
            let stochastic = sampling.do_sample && sampling.temperature > 1e-5 && sampling.top_k != 1;
            let penalize = sampling.repetition_penalty != 1.0 || sampling.presence_penalty != 0.0;
            if penalize || (stochastic && (sampling.min_p != 0.0 || dinkster_kernels::active_kernel_vtable().sample_sorted.is_some())) {
                // The output projection has finished with its accumulator. Reuse that
                // space on the same stream without allocating during graph capture.
                let params = dinkster_kernels::vtable::TokenSampling {
                    logits,
                    scratch: ws.ptr_offset(wsl.off_ci32),
                    scratch_bytes: wsl.off_act - wsl.off_ci32,
                    current: self.cur_tok_ptr(),
                    generated: ws.ptr_offset(wsl.off_gen_ids).cast(),
                    step: ws.ptr_offset(wsl.off_step_idx).cast(),
                    position: self.cache_pos_ptr(),
                    rng: ws.ptr_offset(wsl.off_rng_state).cast(),
                    vocab: self.cfg.vocab_size as i32,
                    max_steps: wsl.max_gen_steps as i32,
                    fp32: i32::from(self.f32_acts),
                    top_k: if stochastic { sampling.top_k.min(self.cfg.vocab_size) as i32 } else { 1 },
                    temperature: sampling.temperature,
                    top_p: sampling.top_p,
                    min_p: sampling.min_p,
                    repetition: sampling.repetition_penalty,
                    presence: sampling.presence_penalty,
                };
                dinkster_kernels::dk_llm_sample_sorted(&params, stream)?;
            } else {
                sample(
                    logits,
                    ws.ptr_offset(wsl.off_sampler_scratch),
                    self.cur_tok_ptr(),
                    ws.ptr_offset(wsl.off_gen_ids) as *mut i32,
                    ws.ptr_offset(wsl.off_step_idx) as *mut i32,
                    self.cache_pos_ptr(),
                    ws.ptr_offset(wsl.off_rng_state) as *mut u64,
                    self.cfg.vocab_size as i32,
                    wsl.max_gen_steps as i32,
                    i32::from(sampling.do_sample),
                    sampling.temperature,
                    sampling.top_k as i32,
                    sampling.top_p,
                    stream,
                );
            }
        }
        if let Some(clique) = &self.clique {
            let (tok_seq, tok_ready, tok_ring) = clique.token_bcast_ptrs(self.tp.rank);
            dk_mgpu_bcast_sampled_token(
                self.cur_tok_ptr(),
                ws.ptr_offset(wsl.off_gen_ids) as *mut i32,
                ws.ptr_offset(wsl.off_step_idx) as *mut i32,
                self.cache_pos_ptr(),
                tok_ring,
                tok_seq,
                tok_ready,
                self.tp.rank as i32,
                wsl.max_gen_steps as i32,
                stream,
            );
        }
        Ok(())
    }

    /// `dk_llm_sample_token_f32` with the logits behind the pointer type of
    /// `dk_llm_sample_token_bf16`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_f32(
        logits: *const c_void,
        sampler_scratch_dev: *mut c_void,
        cur_tok_dev: *mut i32,
        gen_ids_dev: *mut i32,
        step_idx_dev: *mut i32,
        cache_pos_dev: *mut i32,
        rng_state_dev: *mut u64,
        vocab_size: i32,
        max_steps: i32,
        do_sample: i32,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        stream: *mut c_void,
    ) {
        dk_llm_sample_token_f32(
            logits as *const f32,
            sampler_scratch_dev,
            cur_tok_dev,
            gen_ids_dev,
            step_idx_dev,
            cache_pos_dev,
            rng_state_dev,
            vocab_size,
            max_steps,
            do_sample,
            temperature,
            top_k,
            top_p,
            stream,
        )
    }

    /// Queues `h += linear(x)` over `rows` rows of `x`; `decode` is the one row of a decode
    /// step, which goes through the fused GEMV. On a tensor parallel rank the linear is
    /// row-sharded: its output is this rank's part of a sum, which the ranks add up and add
    /// to `h` together.
    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_residual_linear(
        &self,
        be: &CudaBackend,
        spec: &LinearSpec,
        blob_ptr: *const c_void,
        x: *const c_void,
        rows: usize,
        decode: bool,
        input_act: InputAct,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let h_ptr = self.h_row(0);
        let (residual, out) = match &self.clique {
            Some(_) => (
                std::ptr::null_mut(),
                self.ws.ptr_offset(self.wsl.off_tp_part),
            ),
            None => (h_ptr, h_ptr),
        };
        if decode {
            exec_linear_gemv_m1(
                be,
                spec,
                blob_ptr,
                x,
                input_act,
                std::ptr::null(),
                0.0,
                residual,
                out,
                scratch,
            )?;
        } else {
            exec_linear(
                be,
                spec,
                blob_ptr,
                x,
                rows,
                DType::BF16,
                input_act,
                std::ptr::null(),
                0.0,
                if residual.is_null() {
                    EpilogueMode::None
                } else {
                    EpilogueMode::AddResidual
                },
                residual,
                std::ptr::null(),
                std::ptr::null(),
                out,
                scratch,
            )?;
        }
        if let Some(clique) = &self.clique {
            allreduce_tp_sum_bf16(
                be,
                clique,
                self.tp.rank,
                out,
                h_ptr,
                h_ptr,
                rows * self.cfg.hidden_size,
            )?;
        }
        Ok(())
    }

    /// Queues the shard's layer `bi` for the one token of a decode step: its hidden state
    /// is read and written in place, and its key and value are appended to the layer's cache
    /// at the position the workspace holds.
    unsafe fn exec_decode_layer(
        &self,
        be: &CudaBackend,
        bi: usize,
        blob_ptr: *const c_void,
        scratch: &LinearScratch,
    ) -> Result<()> {
        if self.f32_acts {
            return self.exec_decode_layer_f32(be, bi, blob_ptr, scratch, self.clique.as_deref());
        }
        let (cfg, sp, ws, wsl) = (&self.cfg, &self.specs[bi], &self.ws, &self.wsl);
        let stream = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let max_seq_len = wsl.max_seq_len;
        let h_ptr = self.h_row(0);
        let qkv_ptr = ws.ptr_offset(wsl.off_qkv);
        let attn_ptr = ws.ptr_offset(wsl.off_attn);
        let gate_up_ptr = ws.ptr_offset(wsl.off_gate_up);
        let (k_cache, v_cache) = self.layer_kv_ptrs(bi);

        // RMSNorm and the fused q/k/v projection.
        exec_linear_gemv_m1(
            be,
            &sp.qkv,
            blob_ptr,
            h_ptr,
            InputAct::RmsNorm,
            base_u8.add(sp.in_norm_off) as *const c_void,
            cfg.rms_norm_eps,
            std::ptr::null_mut(),
            qkv_ptr,
            scratch,
        )?;

        // The q/k norms and the rotary embedding at the cache position.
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
        dk_qk_rms_rope_decode_bf16(
            q_ptr,
            k_ptr,
            qn_ptr,
            kn_ptr,
            ws.ptr_offset(wsl.off_cos) as *const f32,
            ws.ptr_offset(wsl.off_sin) as *const f32,
            self.cache_pos_ptr(),
            cfg.num_q_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.head_dim as i32,
            max_seq_len as i32,
            cfg.rms_norm_eps,
            0,
            stream,
        );

        // Attention over the cache, which also appends this token's key and value to it.
        let ran_fa2 = dk_fa2_splitkv_decode(
            q_ptr,
            k_cache,
            v_cache,
            (max_seq_len * kv_dim) as i64,
            kv_dim as i64,
            cfg.head_dim as i64,
            k_ptr,
            v_ptr,
            kv_dim as i64,
            kv_dim as i64,
            cfg.head_dim as i64,
            self.cache_pos_ptr(),
            attn_ptr,
            ws.ptr_offset(wsl.off_splitkv),
            1,
            max_seq_len as i32,
            cfg.num_q_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.head_dim as i32,
            0,
            1,
            stream,
        );
        if !ran_fa2 {
            dk_gqa_decode_fallback_bf16(
                q_ptr,
                k_cache,
                v_cache,
                k_ptr,
                v_ptr,
                self.cache_pos_ptr(),
                attn_ptr,
                max_seq_len as i32,
                cfg.num_q_heads as i32,
                cfg.num_kv_heads as i32,
                cfg.head_dim as i32,
                stream,
            );
        }

        // h += o_proj(attention)
        self.exec_residual_linear(
            be,
            &sp.o_proj,
            blob_ptr,
            attn_ptr,
            1,
            true,
            InputAct::None,
            scratch,
        )?;

        // RMSNorm and the fused gate/up projection.
        exec_linear_gemv_m1(
            be,
            &sp.gate_up,
            blob_ptr,
            h_ptr,
            InputAct::RmsNorm,
            base_u8.add(sp.post_norm_off) as *const c_void,
            cfg.rms_norm_eps,
            std::ptr::null_mut(),
            gate_up_ptr,
            scratch,
        )?;

        // h += down_proj(SwiGLU(gate, up))
        self.exec_residual_linear(
            be,
            &sp.down_proj,
            blob_ptr,
            gate_up_ptr,
            1,
            true,
            InputAct::SwiGlu,
            scratch,
        )
    }

    unsafe fn project_residual_f32(
        &self,
        be: &CudaBackend,
        clique: Option<&MultiGpuCommClique>,
        hidden: *mut f32,
        rows: usize,
        project: impl FnOnce(*mut f32, *mut f32) -> Result<()>,
    ) -> Result<()> {
        let Some(clique) = clique else {
            return project(hidden, hidden);
        };
        let partial = self.ws.ptr_offset(self.wsl.off_tp_part).cast();
        project(std::ptr::null_mut(), partial)?;
        dinkster_nn::allreduce_tp_add_f32(
            be,
            clique,
            self.tp.rank,
            partial,
            hidden,
            rows * self.cfg.hidden_size,
        )
    }

    /// `exec_decode_layer` of a shard that keeps its activations in FP32: the projections
    /// read and write FP32, and the queries, keys and values are rounded to FP16 only once
    /// normed and rotated, for attention, whose FP16 output the output projection reads.
    unsafe fn exec_decode_layer_f32(
        &self,
        be: &CudaBackend,
        bi: usize,
        blob_ptr: *const c_void,
        scratch: &LinearScratch,
        clique: Option<&MultiGpuCommClique>,
    ) -> Result<()> {
        let (cfg, sp, ws, wsl) = (&self.cfg, &self.specs[bi], &self.ws, &self.wsl);
        let stream = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let max_seq_len = wsl.max_seq_len;
        let h = self.h_row(0) as *mut f32;
        let qkv = ws.ptr_offset(wsl.off_qkv) as *mut f32;
        let qkv16 = ws.ptr_offset(wsl.off_qkv16) as *mut u8;
        let attn16 = ws.ptr_offset(wsl.off_attn16);
        let attn_tmp = ws.ptr_offset(wsl.off_attn) as *mut f32;
        let gate_up = ws.ptr_offset(wsl.off_gate_up) as *mut f32;
        let (k_cache, v_cache) = self.layer_kv_ptrs(bi);
        let norm_w = |off: Option<usize>| {
            off.map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null())
        };

        exec_linear_gemv_m1_f32(
            be,
            &sp.qkv,
            blob_ptr,
            h as *const c_void,
            false,
            std::ptr::null_mut(),
            InputAct::RmsNorm,
            base_u8.add(sp.in_norm_off) as *const c_void,
            cfg.rms_norm_eps,
            std::ptr::null_mut(),
            qkv,
            scratch,
        )?;
        // One launch norms and rotates the query and the new key, appends the new key and
        // value to the cache and attends over it, where the kernels take the shape. Its
        // scratch starts zeroed, as `take_scratch` maps the workspace, and each launch leaves
        // the part that must be zero as it found it.
        let fused = dk_llm_decode_attn_f32(
            qkv as *const f32,
            k_cache,
            v_cache,
            norm_w(sp.q_norm_off),
            norm_w(sp.k_norm_off),
            ws.ptr_offset(wsl.off_cos) as *const f32,
            ws.ptr_offset(wsl.off_sin) as *const f32,
            self.cache_pos_ptr(),
            attn_tmp,
            ws.ptr_offset(wsl.off_splitkv),
            wsl.splitkv_bytes as i64,
            max_seq_len as i32,
            cfg.num_q_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.head_dim as i32,
            cfg.rms_norm_eps,
            0,
            stream,
        );
        if !fused {
            dk_qkv_rms_rope_decode_f32_to_f16(
                qkv,
                qkv16 as *mut c_void,
                norm_w(sp.q_norm_off),
                norm_w(sp.k_norm_off),
                ws.ptr_offset(wsl.off_cos) as *const f32,
                ws.ptr_offset(wsl.off_sin) as *const f32,
                self.cache_pos_ptr(),
                cfg.num_q_heads as i32,
                cfg.num_kv_heads as i32,
                cfg.head_dim as i32,
                max_seq_len as i32,
                cfg.rms_norm_eps,
                0,
                stream,
            );

            // Attention over the cache, which also appends this token's key and value to it.
            let q16 = qkv16 as *const c_void;
            let k16 = qkv16.add(q_dim * 2) as *const c_void;
            let v16 = qkv16.add((q_dim + kv_dim) * 2) as *const c_void;
            let ran_fa2 = dk_fa2_splitkv_decode(
                q16,
                k_cache,
                v_cache,
                (max_seq_len * kv_dim) as i64,
                kv_dim as i64,
                cfg.head_dim as i64,
                k16,
                v16,
                kv_dim as i64,
                kv_dim as i64,
                cfg.head_dim as i64,
                self.cache_pos_ptr(),
                attn16,
                ws.ptr_offset(wsl.off_splitkv),
                1,
                max_seq_len as i32,
                cfg.num_q_heads as i32,
                cfg.num_kv_heads as i32,
                cfg.head_dim as i32,
                0,
                0,
                stream,
            );
            if !ran_fa2 {
                dk_gqa_decode_fallback_f16(
                    q16,
                    k_cache,
                    v_cache,
                    k16,
                    v16,
                    self.cache_pos_ptr(),
                    attn16,
                    max_seq_len as i32,
                    cfg.num_q_heads as i32,
                    cfg.num_kv_heads as i32,
                    cfg.head_dim as i32,
                    stream,
                );
            }
        }

        // h += o_proj(attention)
        let (attn, attn_is_f16, attn_f32_tmp) = if fused {
            (attn_tmp as *const c_void, false, std::ptr::null_mut())
        } else {
            (attn16 as *const c_void, true, attn_tmp)
        };
        self.project_residual_f32(be, clique, h, 1, |residual, out| {
            exec_linear_gemv_m1_f32(
                be,
                &sp.o_proj,
                blob_ptr,
                attn,
                attn_is_f16,
                attn_f32_tmp,
                InputAct::None,
                std::ptr::null(),
                0.0,
                residual,
                out,
                scratch,
            )
        })?;
        exec_linear_gemv_m1_f32(
            be,
            &sp.gate_up,
            blob_ptr,
            h as *const c_void,
            false,
            std::ptr::null_mut(),
            InputAct::RmsNorm,
            base_u8.add(sp.post_norm_off) as *const c_void,
            cfg.rms_norm_eps,
            std::ptr::null_mut(),
            gate_up,
            scratch,
        )?;
        // h += down_proj(SwiGLU(gate, up))
        self.project_residual_f32(be, clique, h, 1, |residual, out| {
            exec_linear_gemv_m1_f32(
                be,
                &sp.down_proj,
                blob_ptr,
                gate_up as *const c_void,
                false,
                std::ptr::null_mut(),
                InputAct::SwiGlu,
                std::ptr::null(),
                0.0,
                residual,
                out,
                scratch,
            )
        })
    }

    /// `exec_prefill_layer` of a shard that keeps its activations in FP32. The rows go
    /// through each projection a chunk at a time.
    unsafe fn exec_prefill_layer_f32(
        &self,
        be: &CudaBackend,
        bi: usize,
        blob_ptr: *const c_void,
        rows: usize,
        prefix_len: usize,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let (cfg, sp, ws, wsl) = (&self.cfg, &self.specs[bi], &self.ws, &self.wsl);
        let stream = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let d = cfg.hidden_size;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let h = self.h_row(0) as *mut u8;
        let qkv = ws.ptr_offset(wsl.off_qkv) as *mut u8;
        let qkv16 = ws.ptr_offset(wsl.off_qkv16) as *mut u8;
        let attn16 = ws.ptr_offset(wsl.off_attn16);
        let attn = ws.ptr_offset(wsl.off_attn) as *mut u8;
        let gate_up = ws.ptr_offset(wsl.off_gate_up);
        let (k_cache, v_cache) = self.layer_kv_ptrs(bi);
        let norm_w = |off: Option<usize>| {
            off.map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null())
        };

        for r0 in (0..rows).step_by(F32_ROW_CHUNK) {
            exec_linear_over_f32(
                be,
                &sp.qkv,
                blob_ptr,
                h.add(r0 * d * 4) as *const c_void,
                (rows - r0).min(F32_ROW_CHUNK),
                InputAct::RmsNorm,
                base_u8.add(sp.in_norm_off) as *const c_void,
                cfg.rms_norm_eps,
                EpilogueMode::None,
                std::ptr::null_mut(),
                qkv.add(r0 * qkv_dim * 4) as *mut c_void,
                scratch,
                F32ProductInput::RoundedTo16Bits,
            )?;
        }

        let rope_pair_off = prefix_len * (cfg.head_dim / 2);
        dk_qk_rms_rope_split_half_f32_w16(
            qkv as *mut c_void,
            qkv_dim as i64,
            qkv.add(q_dim * 4) as *mut c_void,
            qkv_dim as i64,
            norm_w(sp.q_norm_off),
            norm_w(sp.k_norm_off),
            (ws.ptr_offset(wsl.off_cos) as *const f32).add(rope_pair_off),
            (ws.ptr_offset(wsl.off_sin) as *const f32).add(rope_pair_off),
            rows as i64,
            cfg.num_q_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.head_dim as i32,
            cfg.head_dim as i32,
            cfg.rms_norm_eps,
            0,
            stream,
        );
        dk_cast_f32_to_f16(
            qkv as *const f32,
            qkv16 as *mut c_void,
            (rows * qkv_dim) as i64,
            stream,
        );
        let q16 = qkv16 as *const c_void;
        let k16 = qkv16.add(q_dim * 2) as *const c_void;
        let v16 = qkv16.add((q_dim + kv_dim) * 2) as *const c_void;
        // The copy moves 16-bit values of either kind.
        dk_kv_cache_write_prefill_bf16(
            k16,
            v16,
            qkv_dim as i64,
            k_cache,
            v_cache,
            prefix_len as i32,
            rows as i32,
            kv_dim as i32,
            stream,
        );
        if prefix_len == 0 {
            flash_attn_f16_checked(
                q16,
                rows * qkv_dim,
                qkv_dim,
                k16,
                rows * qkv_dim,
                qkv_dim,
                v16,
                rows * qkv_dim,
                qkv_dim,
                attn16,
                1,
                rows,
                rows,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                true,
                stream,
            )?;
        } else {
            let cached = prefix_len + rows;
            flash_attn_f16_checked(
                q16,
                rows * qkv_dim,
                qkv_dim,
                k_cache,
                cached * kv_dim,
                kv_dim,
                v_cache,
                cached * kv_dim,
                kv_dim,
                attn16,
                1,
                rows,
                cached,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                true,
                stream,
            )?;
        }
        dk_cast_f16_to_f32(
            attn16 as *const c_void,
            attn as *mut f32,
            (rows * q_dim) as i64,
            stream,
        );

        for r0 in (0..rows).step_by(F32_ROW_CHUNK) {
            let m = (rows - r0).min(F32_ROW_CHUNK);
            let h_chunk = h.add(r0 * d * 4) as *mut c_void;
            let clique = self.clique.as_deref();
            let epilogue = if clique.is_some() {
                EpilogueMode::None
            } else {
                EpilogueMode::AddResidual
            };
            self.project_residual_f32(be, clique, h_chunk.cast(), m, |residual, out| {
                exec_linear_over_f32(
                    be,
                    &sp.o_proj,
                    blob_ptr,
                    attn.add(r0 * q_dim * 4) as *const c_void,
                    m,
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    epilogue,
                    residual.cast(),
                    out.cast(),
                    scratch,
                    F32ProductInput::RoundedTo16Bits,
                )
            })?;
            exec_linear_over_f32(
                be,
                &sp.gate_up,
                blob_ptr,
                h_chunk,
                m,
                InputAct::RmsNorm,
                base_u8.add(sp.post_norm_off) as *const c_void,
                cfg.rms_norm_eps,
                EpilogueMode::None,
                std::ptr::null_mut(),
                gate_up,
                scratch,
                F32ProductInput::RoundedTo16Bits,
            )?;
            self.project_residual_f32(be, clique, h_chunk.cast(), m, |residual, out| {
                exec_linear_over_f32(
                    be,
                    &sp.down_proj,
                    blob_ptr,
                    gate_up,
                    m,
                    InputAct::SwiGlu,
                    std::ptr::null(),
                    0.0,
                    epilogue,
                    residual.cast(),
                    out.cast(),
                    scratch,
                    F32ProductInput::RoundedTo16Bits,
                )
            })?;
        }
        Ok(())
    }

    /// Queues one decode step of the shard with every layer at its address in `layers`: the
    /// embedding of the current token, the layers, and what follows them (`emit_tail`).
    unsafe fn emit_decode_step(
        &self,
        be: &CudaBackend,
        hold: &HeadPartHold,
        layers: &[*const c_void],
        sampling: &LlmSamplingParams,
        scratch: &LinearScratch,
    ) -> Result<()> {
        self.emit_embed(be, hold, self.cur_tok_ptr(), 1);
        for (bi, &blob_ptr) in layers.iter().enumerate() {
            self.exec_decode_layer(be, bi, blob_ptr, scratch)?;
        }
        self.emit_tail(be, hold, self.h_row(0), sampling, scratch)
    }

    /// Queues the shard's layer `bi` over `rows` rows of hidden states that follow
    /// `prefix_len` tokens already in the layer's cache, and writes the rows' keys and values
    /// to the cache behind them.
    unsafe fn exec_prefill_layer(
        &self,
        be: &CudaBackend,
        bi: usize,
        blob_ptr: *const c_void,
        rows: usize,
        prefix_len: usize,
        scratch: &LinearScratch,
    ) -> Result<()> {
        if self.f32_acts {
            return self.exec_prefill_layer_f32(be, bi, blob_ptr, rows, prefix_len, scratch);
        }
        let (cfg, sp, ws, wsl) = (&self.cfg, &self.specs[bi], &self.ws, &self.wsl);
        let stream = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let h_ptr = self.h_row(0);
        let qkv_ptr = ws.ptr_offset(wsl.off_qkv);
        let attn_ptr = ws.ptr_offset(wsl.off_attn);
        let gate_up_ptr = ws.ptr_offset(wsl.off_gate_up);
        let (k_cache, v_cache) = self.layer_kv_ptrs(bi);

        exec_linear(
            be,
            &sp.qkv,
            blob_ptr,
            h_ptr,
            rows,
            DType::BF16,
            InputAct::RmsNorm,
            base_u8.add(sp.in_norm_off) as *const c_void,
            cfg.rms_norm_eps,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            qkv_ptr,
            scratch,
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
        let rope_pair_off = prefix_len * (cfg.head_dim / 2);
        dk_qk_rms_rope_split_half_bf16(
            q_ptr,
            qkv_dim as i64,
            k_ptr,
            qkv_dim as i64,
            qn_ptr,
            kn_ptr,
            (ws.ptr_offset(wsl.off_cos) as *const f32).add(rope_pair_off),
            (ws.ptr_offset(wsl.off_sin) as *const f32).add(rope_pair_off),
            rows as i64,
            cfg.num_q_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.head_dim as i32,
            cfg.head_dim as i32,
            cfg.rms_norm_eps,
            0,
            stream,
        );
        dk_kv_cache_write_prefill_bf16(
            k_ptr,
            v_ptr,
            qkv_dim as i64,
            k_cache,
            v_cache,
            prefix_len as i32,
            rows as i32,
            kv_dim as i32,
            stream,
        );

        // The rows attend to each other where they were just computed, or, behind a prefix,
        // to the cache that now holds the prefix and them.
        if prefix_len == 0 {
            flash_attn_bf16_checked(
                q_ptr,
                rows * qkv_dim,
                qkv_dim,
                k_ptr,
                rows * qkv_dim,
                qkv_dim,
                v_ptr,
                rows * qkv_dim,
                qkv_dim,
                attn_ptr,
                1,
                rows,
                rows,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                true,
                stream,
            )?;
        } else {
            let cached = prefix_len + rows;
            flash_attn_bf16_checked(
                q_ptr,
                rows * qkv_dim,
                qkv_dim,
                k_cache,
                cached * kv_dim,
                kv_dim,
                v_cache,
                cached * kv_dim,
                kv_dim,
                attn_ptr,
                1,
                rows,
                cached,
                cfg.num_q_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                true,
                stream,
            )?;
        }

        self.exec_residual_linear(
            be,
            &sp.o_proj,
            blob_ptr,
            attn_ptr,
            rows,
            false,
            InputAct::None,
            scratch,
        )?;

        exec_linear(
            be,
            &sp.gate_up,
            blob_ptr,
            h_ptr,
            rows,
            DType::BF16,
            InputAct::RmsNorm,
            base_u8.add(sp.post_norm_off) as *const c_void,
            cfg.rms_norm_eps,
            EpilogueMode::None,
            std::ptr::null_mut(),
            std::ptr::null(),
            std::ptr::null(),
            gate_up_ptr,
            scratch,
        )?;

        self.exec_residual_linear(
            be,
            &sp.down_proj,
            blob_ptr,
            gate_up_ptr,
            rows,
            false,
            InputAct::SwiGlu,
            scratch,
        )
    }
}

/// Each stage checks the layers and endpoints it owns. The pipeline must agree
/// on one hidden-state format before any stage allocates its workspace.
fn keeps_f32_activations(
    backend: &CudaBackend,
    specs: &[LlmBlockSpec],
    head: &LlmHeadPart,
) -> bool {
    matches!(backend.kind(), BackendKind::Cuda | BackendKind::Cpu)
        && specs.iter().all(|sp| {
            [&sp.qkv, &sp.o_proj, &sp.gate_up, &sp.down_proj]
                .into_iter()
                .all(linear_decodes_over_f32_activations)
        })
        && head.embed.as_ref().is_none_or(|(_, table)| table.gathers_f32())
        && head
            .lm_head
            .as_ref()
            .is_none_or(|(_, matrix, _)| linear_decodes_over_f32_activations(matrix))
}

/// The part of the model one `Qwen3LlmModel` holds.
enum ShardPart {
    /// Every layer, the embedding and the output head.
    Whole,
    /// Stage `index` of a pipeline of `of` stages: the layers `layers`, with the embedding
    /// on the stage that has the first layer and the output head on the stage that has the
    /// last.
    Stage {
        index: usize,
        of: usize,
        layers: std::ops::Range<usize>,
    },
    /// One rank of a tensor parallel workgroup: its slice of every layer and the embedding.
    /// Rank 0 also holds the output head and samples; its token reaches the other ranks
    /// through the communication clique.
    TpRank { tp: TpShardConfig },
}

/// Why a tensor parallel rank left a call it could have finished.
#[derive(Debug)]
struct PeerRankFailed;

impl std::fmt::Display for PeerRankFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("another tensor parallel rank failed")
    }
}

impl std::error::Error for PeerRankFailed {}

/// Where a tensor parallel rank meets the other ranks between the parts of a call. The
/// ranks' kernels wait for each other on the devices, so a rank must not start a part its
/// peers will not run.
struct RankSync<'a> {
    barrier: &'a std::sync::Barrier,
    clique: &'a MultiGpuCommClique,
    rank: usize,
}

impl RankSync<'_> {
    /// Waits until every rank has finished the part of the call that gave `part`. A rank
    /// whose part failed says so before it waits, and every rank leaves the call here once
    /// any has failed, so none waits for a peer that is gone.
    fn meet<T>(sync: Option<&Self>, part: Result<T>) -> Result<T> {
        let Some(sync) = sync else {
            return part;
        };
        if part.is_err() {
            sync.clique.mark_rank_failed(sync.rank);
        }
        sync.barrier.wait();
        let done = part?;
        if sync.clique.any_rank_failed() {
            return Err(PeerRankFailed.into());
        }
        Ok(done)
    }
}

/// What a shard keeps for the length of one call.
struct StageCall {
    head: HeadPartHold,
    scratch: LinearScratch,
    /// Keeps the layers at the addresses the decode graph was captured with.
    _layers: Option<ResidentPtrs>,
}

/// One shard of an autoregressive decoder on one backend: a contiguous range of its layers,
/// whole or as one tensor parallel rank's slice of each, with the token embedding and the
/// output head where the shard needs them. The whole model on one device is the shard that
/// holds everything (`load`).
pub struct Qwen3LlmModel {
    backend: Arc<CudaBackend>,
    prefix_owner: Arc<()>,
    /// The whole model's shapes.
    cfg: LlmArchConfig,
    /// The decoder layers this shard holds.
    layers: std::ops::Range<usize>,
    core: ShardCore,
    /// The shard's layers, with the embedding and the output head it holds attached as the
    /// stem.
    streamer: BlockStreamer,
    cached_decode_graph: Option<(DecodeGraphKey, CudaGraph)>,
    /// Recorded behind what the shard queues for a token, for the pipeline stage that runs
    /// next to wait on.
    step_done_ev: GpuEvent,
    /// Whether the shard gave its device memory back and no call has brought it back.
    parked: bool,
    load_s: f64,
}

impl Qwen3LlmModel {
    /// RAM attributable to this decoder at admission, excluding device allocations.
    pub fn resident_ram_bytes(&self) -> usize {
        self.streamer.held_checkpoint_bytes() + self.host_workspace_bytes()
    }

    fn host_workspace_bytes(&self) -> usize {
        if self.backend.computes_in_host_memory() {
            self.core.ws.mapped_bytes() + self.core.kv_cache_gpu.mapped_bytes()
        } else {
            0
        }
    }

    /// Loads the whole model onto `backend`.
    pub fn load(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        Self::load_part(backend, ckpt_path.as_ref(), opts, ShardPart::Whole, None)
    }

    fn load_part(
        backend: &Arc<CudaBackend>,
        ckpt_path: &Path,
        opts: &LlmLoadOptions,
        part: ShardPart,
        clique: Option<Arc<MultiGpuCommClique>>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        backend.bind_thread();
        let st = SafetensorsFile::open(ckpt_path)?;
        let cfg = detect_llm_arch(&st, opts)?;
        let whole = matches!(part, ShardPart::Whole);
        let ShardPlan { layers, tp, want_embed, want_lm_head, role_tag, local_cfg,
            block_caps, layer_kv_stride_elems, .. } = part.plan(&st, &cfg, opts)?;
        if tp.is_sharded() && clique.as_ref().map(|c| c.world_size()) != Some(tp.world_size) {
            bail!("tensor parallel rank {} needs a clique of {} devices", tp.rank, tp.world_size);
        }

        // The token embedding with the final norm, and the output head when it is a matrix
        // of its own, are blocks of a streamer of their own: weights the memory system
        // places like the layers', and on a backend that computes in host memory the one
        // copy of them.
        let (head, stem) =
            LlmHeadPart::build(backend, ckpt_path, &st, &cfg, want_embed, want_lm_head)?;

        // Built from the checkpoint by path, so a block given back when host memory runs
        // short is packed again from the file.
        let (specs, mut streamer) = {
            let (cfg, first_layer) = (cfg.clone(), layers.start);
            BlockStreamer::build_streaming_from_checkpoint(
                backend,
                ckpt_path,
                &role_tag,
                &block_caps,
                16 << 20,
                move |st, bi, sw| pack_llm_block(st, &cfg, first_layer + bi, tp, sw),
            )
        }
        .context("Failed to stream-build LLM transformer blocks")?;
        if let Some(stem) = stem {
            streamer.attach_stem(stem);
        }
        let f32_acts = keeps_f32_activations(backend, &specs, &head);
        let wsl = opts.workspace(&local_cfg, tp, f32_acts);

        let mut model = Self {
            backend: Arc::clone(backend),
            prefix_owner: Arc::new(()),
            cfg,
            layers,
            core: ShardCore {
                cfg: local_cfg,
                tp,
                clique,
                head,
                specs,
                f32_acts,
                kv_cache_gpu: ManagedWorkspace::new(backend),
                layer_kv_stride_elems,
                ws: ManagedWorkspace::new(backend),
                wsl,
            },
            streamer,
            cached_decode_graph: None,
            step_done_ev: GpuEvent::new_on(backend)?,
            parked: false,
            load_s: 0.0,
        };
        if whole {
            model.prepare_scratch()?;
        }
        model.load_s = t0.elapsed().as_secs_f64();
        Ok(model)
    }

    fn prepare_scratch(&mut self) -> Result<()> {
        self.backend.bind_thread();
        self.take_scratch()?;
        let backend = &self.backend;
        let hold = self.core.head.hold(&self.streamer)?;
        // Tokens are gathered without a result to check, so a backend that cannot gather this
        // table's encoding is found out here, on the zeroed current-token slot.
        let gathers = unsafe {
            self.core.emit_embed(backend, &hold, self.core.cur_tok_ptr(), 1)
        };
        if !gathers {
            bail!(
                "the {} backend cannot gather token embeddings stored as this checkpoint stores them",
                backend.kind().as_str()
            );
        }
        self.prewarm_decode_kernels(&hold)?;
        self.backend.sync_all()?;
        drop(hold);
        self.leave_scratch_idle();
        Ok(())
    }

    /// Brings back weights the shard parked, and maps the KV cache and the workspace for a
    /// call. Idle between calls, they go to whoever asks for device memory; a call finds
    /// them as it left them or maps them again, zeroed, with the rotary tables written
    /// anew. No call reads what an earlier call left in the KV cache.
    fn take_scratch(&mut self) -> Result<()> {
        if self.parked {
            self.streamer.resume_from_pinned_host(0)?;
            self.parked = false;
        }
        let stream = self.backend.compute_stream();
        let core = &mut self.core;
        let kv_bytes = kv_capacity(core.specs.len(), core.layer_kv_stride_elems);
        let kv_replaced = core.kv_cache_gpu.fit(kv_bytes)?;
        if kv_replaced {
            core.kv_cache_gpu.zero_async(stream)?;
        }
        let ws_replaced = core.ws.fit(core.wsl.total_bytes)?;
        if ws_replaced {
            core.ws.zero_async(stream)?;
            let (cos_tab, sin_tab) = build_rope_tables_1d(
                core.wsl.max_seq_len,
                core.cfg.head_dim,
                core.cfg.rope_theta,
            );
            core.ws.upload_slice(core.wsl.off_cos, &cos_tab, stream)?;
            core.ws.upload_slice(core.wsl.off_sin, &sin_tab, stream)?;
        }
        if kv_replaced || ws_replaced {
            // A decode graph holds the addresses it was captured with.
            self.cached_decode_graph = None;
        }
        Ok(())
    }

    fn leave_scratch_idle(&mut self) {
        self.core.kv_cache_gpu.leave_idle();
        self.core.ws.leave_idle();
    }

    /// The whole model's shapes, whatever part of it this shard holds.
    pub fn config(&self) -> &LlmArchConfig {
        &self.cfg
    }

    pub fn num_resident_layers(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    /// Whether this shard is the whole model: every layer, unsharded, with the embedding and
    /// the output head.
    fn is_whole_model(&self) -> bool {
        self.layers == (0..self.cfg.num_layers) && !self.core.tp.is_sharded()
    }

    /// The logits the most recent token of the last `generate` call was sampled from, as FP32. After a call with `max_new_tokens == 1` these are the logits of the token that
    /// follows the prompt.
    ///
    /// Fails when the workspace was given to another user of the device since that call, and
    /// on a shard that holds no output head.
    pub fn last_logits_f32(&mut self) -> Result<Vec<f32>> {
        if self.core.head.lm_head.is_none() {
            bail!("this shard of the model holds no output head, so it has no logits");
        }
        if !self.core.ws.take_active() {
            bail!("the logits of the last call went with the workspace, which was given back since");
        }
        let (ws, off, n) = (&self.core.ws, self.core.wsl.off_logits, self.cfg.vocab_size);
        let logits = if self.core.f32_acts {
            ws.download_vec::<f32>(off, n)
        } else {
            ws.download_vec::<u16>(off, n).map(|bits| {
                bits.into_iter()
                    .map(|b| f32::from_bits(u32::from(b) << 16))
                    .collect()
            })
        };
        self.core.ws.leave_idle();
        logits
    }

    /// Runs the kernels of a decode step once, outside any graph capture: each sets itself
    /// up on its first launch, which a capture must not record.
    fn prewarm_decode_kernels(&self, hold: &HeadPartHold) -> Result<()> {
        let (be, core) = (&*self.backend, &self.core);
        let (cfg, ws, wsl) = (&core.cfg, &core.ws, &core.wsl);
        let scratch = core.scratch();
        let h_ptr = core.h_row(0);
        if core.f32_acts {
            if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
                // Warmup runs before the other ranks are ready to communicate.
                unsafe { core.exec_decode_layer_f32(be, 0, dummy_blob, &scratch, None)? };
            }
            if let Some((_, lm_head_spec, _)) = &core.head.lm_head {
                unsafe {
                    exec_linear_gemv_m1_f32(
                        be,
                        lm_head_spec,
                        hold.lm_head,
                        h_ptr,
                        false,
                        std::ptr::null_mut(),
                        InputAct::RmsNorm,
                        hold.final_norm,
                        cfg.rms_norm_eps,
                        std::ptr::null_mut(),
                        ws.ptr_offset(wsl.off_logits) as *mut f32,
                        &scratch,
                    )?;
                }
            }
            return Ok(());
        }
        if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
            let sp = &core.specs[0];
            let base_u8 = dummy_blob as *const u8;
            // A tensor parallel rank writes its part of the row-sharded linears beside the
            // hidden state; the sum over the ranks is not run here.
            let (residual, out) = if core.tp.is_sharded() {
                (std::ptr::null_mut(), ws.ptr_offset(wsl.off_tp_part))
            } else {
                (h_ptr, h_ptr)
            };
            unsafe {
                exec_linear_gemv_m1(
                    be,
                    &sp.qkv,
                    dummy_blob,
                    h_ptr,
                    InputAct::RmsNorm,
                    base_u8.add(sp.in_norm_off) as *const c_void,
                    cfg.rms_norm_eps,
                    std::ptr::null_mut(),
                    ws.ptr_offset(wsl.off_qkv),
                    &scratch,
                )?;
                exec_linear_gemv_m1(
                    be,
                    &sp.o_proj,
                    dummy_blob,
                    ws.ptr_offset(wsl.off_attn),
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    residual,
                    out,
                    &scratch,
                )?;
                exec_linear_gemv_m1(
                    be,
                    &sp.gate_up,
                    dummy_blob,
                    h_ptr,
                    InputAct::RmsNorm,
                    base_u8.add(sp.post_norm_off) as *const c_void,
                    cfg.rms_norm_eps,
                    std::ptr::null_mut(),
                    ws.ptr_offset(wsl.off_gate_up),
                    &scratch,
                )?;
                exec_linear_gemv_m1(
                    be,
                    &sp.down_proj,
                    dummy_blob,
                    ws.ptr_offset(wsl.off_gate_up),
                    InputAct::SwiGlu,
                    std::ptr::null(),
                    0.0,
                    residual,
                    out,
                    &scratch,
                )?;

                let (kc0, vc0) = core.layer_kv_ptrs(0);
                let q_dim = cfg.num_q_heads * cfg.head_dim;
                let kv_dim = cfg.num_kv_heads * cfg.head_dim;
                let q_ptr = ws.ptr_offset(wsl.off_qkv);
                let k_ptr = (q_ptr as *mut u8).add(q_dim * 2) as *const c_void;
                let v_ptr = (q_ptr as *mut u8).add((q_dim + kv_dim) * 2) as *const c_void;
                let _ = dk_fa2_splitkv_decode(
                    q_ptr,
                    kc0,
                    vc0,
                    (wsl.max_seq_len * kv_dim) as i64,
                    kv_dim as i64,
                    cfg.head_dim as i64,
                    k_ptr,
                    v_ptr,
                    kv_dim as i64,
                    kv_dim as i64,
                    cfg.head_dim as i64,
                    core.cache_pos_ptr(),
                    ws.ptr_offset(wsl.off_attn),
                    ws.ptr_offset(wsl.off_splitkv),
                    1,
                    wsl.max_seq_len as i32,
                    cfg.num_q_heads as i32,
                    cfg.num_kv_heads as i32,
                    cfg.head_dim as i32,
                    0,
                    1,
                    be.compute_stream(),
                );
            }
        }
        if let Some((_, lm_head_spec, _)) = &core.head.lm_head {
            unsafe {
                exec_linear_gemv_m1(
                    be,
                    lm_head_spec,
                    hold.lm_head,
                    h_ptr,
                    InputAct::RmsNorm,
                    hold.final_norm,
                    cfg.rms_norm_eps,
                    std::ptr::null_mut(),
                    ws.ptr_offset(wsl.off_logits),
                    &scratch,
                )?;
            }
        }
        Ok(())
    }

    /// Sets up the matrix products of a prefill of `rows` rows, outside any graph capture.
    fn prewarm_prefill_kernels(&self, rows: usize, scratch: &LinearScratch) -> Result<()> {
        let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() else {
            return Ok(());
        };
        let (be, core) = (&*self.backend, &self.core);
        let (ws, wsl) = (&core.ws, &core.wsl);
        let sp0 = &core.specs[0];
        let b0 = dummy_blob as *const u8;
        let h_ptr = core.h_row(0);
        let residual_out = if core.tp.is_sharded() {
            ws.ptr_offset(wsl.off_tp_part)
        } else {
            h_ptr
        };
        let (rows, act_dtype) = if core.f32_acts {
            (rows.min(F32_ROW_CHUNK), DType::F32)
        } else {
            (rows, DType::BF16)
        };
        unsafe {
            prewarm_linear_exec(
                be,
                &sp0.qkv,
                dummy_blob,
                h_ptr,
                rows,
                act_dtype,
                InputAct::RmsNorm,
                b0.add(sp0.in_norm_off) as *const c_void,
                ws.ptr_offset(wsl.off_qkv),
                scratch,
            )?;
            prewarm_linear_exec(
                be,
                &sp0.o_proj,
                dummy_blob,
                ws.ptr_offset(wsl.off_attn),
                rows,
                act_dtype,
                InputAct::None,
                std::ptr::null(),
                residual_out,
                scratch,
            )?;
            prewarm_linear_exec(
                be,
                &sp0.gate_up,
                dummy_blob,
                h_ptr,
                rows,
                act_dtype,
                InputAct::RmsNorm,
                b0.add(sp0.post_norm_off) as *const c_void,
                ws.ptr_offset(wsl.off_gate_up),
                scratch,
            )?;
            prewarm_linear_exec(
                be,
                &sp0.down_proj,
                dummy_blob,
                ws.ptr_offset(wsl.off_gate_up),
                rows,
                act_dtype,
                InputAct::SwiGlu,
                std::ptr::null(),
                residual_out,
                scratch,
            )?;
        }
        if let Some((_, lm_head_spec, _)) = &core.head.lm_head {
            let _ = prewarm_linear(be, lm_head_spec, 1);
        }
        Ok(())
    }

    /// Readies the shard for a call that prefills `prefill_rows` rows: maps its scratch,
    /// places its head, and captures its decode step as one graph when every layer is where
    /// the backend reads it, keeping the graph it has while every address is the one it was
    /// captured with. A backend without command graphs, and a shard whose layers are not all
    /// resident, decode block by block through the streamer instead.
    fn prepare_call(
        &mut self,
        prefill_rows: usize,
        sampling: &LlmSamplingParams,
    ) -> Result<StageCall> {
        self.backend.bind_thread();
        self.take_scratch()?;
        let head = self.core.head.hold(&self.streamer)?;
        let scratch = self.core.scratch();
        self.prewarm_prefill_kernels(prefill_rows, &scratch)?;

        if !self.backend.is_capturing_graph()
            && self.streamer.govern_before_pointer_snapshot(64 << 20)? > 0
        {
            self.cached_decode_graph = None;
        }
        let layers = self
            .streamer
            .all_resident_ptrs()
            .filter(|_| self.backend.supports_command_graph());
        match &layers {
            None => self.cached_decode_graph = None,
            Some(ptrs) => {
                let key = decode_graph_key(
                    sampling,
                    ptrs,
                    &[
                        head.embed as usize,
                        head.lm_head as usize,
                        self.core.ws.ptr_offset(0) as usize,
                        self.core.kv_cache_gpu.ptr_offset(0) as usize,
                    ],
                );
                if self.cached_decode_graph.as_ref().map(|(k, _)| k) != Some(&key) {
                    self.backend.sync_all()?;
                    self.backend.begin_graph_capture()?;
                    let queued = unsafe {
                        self.core
                            .emit_decode_step(&self.backend, &head, ptrs, sampling, &scratch)
                    };
                    let graph = self.backend.end_graph_capture();
                    queued?;
                    self.cached_decode_graph = Some((key, graph?));
                }
            }
        }
        self.backend.sync_all()?;
        Ok(StageCall {
            head,
            scratch,
            _layers: layers,
        })
    }

    /// Queues the shard's layers over `rows` rows of hidden states that follow `prefix_len`
    /// tokens already in the KV cache.
    fn prefill_layers(
        &mut self,
        rows: usize,
        prefix_len: usize,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let core = &self.core;
        self.streamer.run_all(None, |bi, blob_ptr, be| unsafe {
            core.exec_prefill_layer(be, bi, blob_ptr, rows, prefix_len, scratch)
        })
    }

    /// Queues the shard's part of one decode step: one launch of its graph, or without one
    /// the same work block by block through the streamer.
    fn decode_step(&mut self, call: &StageCall, sampling: &LlmSamplingParams) -> Result<()> {
        if let Some((_, graph)) = &self.cached_decode_graph {
            return self.backend.launch_graph(graph);
        }
        self.backend.bind_thread();
        let (be, core) = (&*self.backend, &self.core);
        unsafe {
            core.emit_embed(be, &call.head, core.cur_tok_ptr(), 1);
            self.streamer
                .run_all(Some(DECODE_BLOCK_GRAPH_SIG), |bi, blob_ptr, be| {
                    core.exec_decode_layer(be, bi, blob_ptr, &call.scratch)
                })?;
            core.emit_tail(be, &call.head, core.h_row(0), sampling, &call.scratch)
        }
    }

    /// Generates up to `sampling.max_new_tokens` tokens from `prompt_ids` (`i32` token IDs).
    /// Only for the whole model; the shards of a workgroup generate together.
    pub fn generate(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        self.require_whole_model("generate")?;
        Self::run_stages(std::slice::from_mut(self), None, prompt_ids, None, sampling, None)
    }

    fn require_whole_model(&self, what: &str) -> Result<()> {
        if !self.is_whole_model() {
            bail!("{what} needs the whole model, and this is one shard of it");
        }
        Ok(())
    }

    /// Checks that a call that prefills `rows` tokens behind `prefix_len` cached ones and
    /// generates `max_new` fits the lengths the shard was loaded for. A call behind a prefix
    /// (`behind_prefix`) may ask for no tokens: it prefills and returns none.
    fn check_call_lengths(
        &self,
        prefix_len: usize,
        rows: usize,
        max_new: usize,
        behind_prefix: bool,
    ) -> Result<()> {
        let wsl = &self.core.wsl;
        if rows == 0 {
            bail!("prompt_ids must contain at least 1 token");
        }
        if max_new == 0 && !behind_prefix {
            bail!("max_new_tokens must be >= 1");
        }
        if rows > wsl.max_prefill {
            bail!(
                "prompt length {rows} exceeds max_prefill_len {}",
                wsl.max_prefill
            );
        }
        if prefix_len + rows + max_new > wsl.max_seq_len {
            bail!(
                "prompt ({}) + max_new_tokens ({max_new}) exceeds max_seq_len ({})",
                prefix_len + rows,
                wsl.max_seq_len
            );
        }
        Ok(())
    }

    /// Checks that `stages` are the stages of one pipeline over the whole model, in order.
    fn check_pipeline(stages: &[Qwen3LlmModel]) -> Result<()> {
        let mut next_layer = 0usize;
        for (r, st) in stages.iter().enumerate() {
            if st.core.tp.is_sharded() {
                bail!("pipeline stage {r} is a tensor parallel rank");
            }
            if st.layers.start != next_layer {
                bail!(
                    "pipeline stage {r} starts at layer {}, the stages before it end at {next_layer}",
                    st.layers.start
                );
            }
            next_layer = st.layers.end;
        }
        match stages.first() {
            Some(first) if next_layer == first.cfg.num_layers => Ok(()),
            Some(first) => bail!(
                "the pipeline's stages hold {next_layer} of the model's {} layers",
                first.cfg.num_layers
            ),
            None => bail!("a pipeline needs at least 1 stage"),
        }
    }

    /// Generates with the stages of a pipeline, each holding a contiguous range of the
    /// layers, from the calling thread: the prompt is prefilled stage by stage, each handing
    /// its hidden states to the next, and every token then makes the same round, with the
    /// last stage's sampled token and position fed back to the stages before it. `clique`
    /// connects the stages' devices, stage `r` being its rank `r`; a single stage needs none.
    fn generate_pp_stages(
        stages: &mut [Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        Self::check_pipeline(stages)?;
        Self::run_stages(stages, clique, prompt_ids, None, sampling, None)
    }

    /// Generates with the ranks of a tensor parallel workgroup, in rank order. Each rank
    /// runs the whole call on a thread of its own, bound to its device, and the ranks stay
    /// in step through the kernels that add up their parts of every layer; rank 0's result
    /// is returned.
    fn generate_tp_ranks(
        ranks: &mut [Qwen3LlmModel],
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        let n = ranks.len();
        for (rank, model) in ranks.iter().enumerate() {
            let tp = model.core.tp;
            if tp.rank != rank || tp.world_size != n || model.layers != (0..model.cfg.num_layers) {
                bail!(
                    "shard {rank} of {n} is not rank {rank} of a tensor parallel workgroup of {n}"
                );
            }
        }
        let clique = match ranks.first().map(|model| model.core.clique.clone()) {
            None => bail!("a tensor parallel workgroup needs at least 1 rank"),
            Some(None) => return Self::run_stages(ranks, None, prompt_ids, None, sampling, None),
            Some(Some(clique)) => clique,
        };
        // A call the ranks would all refuse is refused here: past this point every rank
        // that runs reaches the first meeting.
        ranks[0].check_call_lengths(0, prompt_ids.len(), sampling.max_new_tokens, false)?;
        let barrier = std::sync::Barrier::new(n);
        let results: Vec<Result<LlmGenerateResult>> = std::thread::scope(|s| {
            let (barrier, clique) = (&barrier, &*clique);
            let spawned: Vec<_> = ranks
                .iter_mut()
                .enumerate()
                .map(|(rank, model)| {
                    std::thread::Builder::new()
                        .name(format!("dk-llm-tp-{rank}"))
                        .spawn_scoped(s, move || {
                            let sync = RankSync {
                                barrier,
                                clique,
                                rank,
                            };
                            Self::run_stages(
                                std::slice::from_mut(model),
                                None,
                                prompt_ids,
                                None,
                                sampling,
                                Some(&sync),
                            )
                        })
                })
                .collect();
            // A rank whose thread did not start is stood in for at the first meeting, where
            // the other ranks learn of it and leave.
            for (rank, spawn) in spawned.iter().enumerate() {
                if spawn.is_err() {
                    clique.mark_rank_failed(rank);
                }
            }
            for spawn in &spawned {
                if spawn.is_err() {
                    barrier.wait();
                }
            }
            spawned
                .into_iter()
                .map(|spawn| match spawn?.join() {
                    Ok(result) => result,
                    Err(_) => bail!("the thread of a tensor parallel rank panicked"),
                })
                .collect()
        });
        // The rank that failed says why; the others only say that one did.
        let mut rank0 = None;
        let mut peer_failed = None;
        for (rank, result) in results.into_iter().enumerate() {
            match result {
                Ok(result) if rank == 0 => rank0 = Some(result),
                Ok(_) => {}
                Err(e) if e.is::<PeerRankFailed>() => peer_failed = Some(e),
                Err(e) => return Err(e.context(format!("tensor parallel rank {rank} failed"))),
            }
        }
        match peer_failed {
            Some(e) => Err(e),
            None => rank0.context("tensor parallel rank 0 returned nothing"),
        }
    }

    fn run_stages(
        stages: &mut [Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        prompt_ids: &[i32],
        prefix: Option<&LlmPrefixKvSnapshot>,
        sampling: &LlmSamplingParams,
        rank_sync: Option<&RankSync>,
    ) -> Result<LlmGenerateResult> {
        let out =
            Self::run_stages_in_scratch(stages, clique, prompt_ids, prefix, sampling, rank_sync);
        for st in stages.iter_mut() {
            st.leave_scratch_idle();
        }
        out
    }

    /// Copies `bytes` from `src` on stage `from` to `dst` on stage `to`. With `chained` the
    /// copy is queued on the source stage's stream behind its work, directly between the two
    /// devices, and nothing waits for it; otherwise the source stage's work is finished
    /// first. Stages without a clique copy through host memory, which is where a backend
    /// that computes in host memory has the bytes already.
    #[allow(clippy::too_many_arguments)]
    unsafe fn copy_between_stages(
        stages: &[Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        chained: bool,
        to: usize,
        dst: *mut c_void,
        from: usize,
        src: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        let (src_be, dst_be) = (&stages[from].backend, &stages[to].backend);
        if chained {
            return d2d_peer_copy_async(dst, dst_be, src, src_be, bytes, src_be.compute_stream());
        }
        if let Some(clique) = clique {
            return clique.copy_between_ranks(dst, to, src, from, bytes, None);
        }
        match (
            src_be.computes_in_host_memory(),
            dst_be.computes_in_host_memory(),
        ) {
            (true, true) => {
                src_be.sync_compute()?;
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
                Ok(())
            }
            (true, false) => {
                src_be.sync_compute()?;
                dst_be.h2d_copy_sync(dst, std::slice::from_raw_parts(src as *const u8, bytes))
            }
            // The copy is queued behind the source stage's work and waited for.
            (false, true) => {
                src_be.d2h_copy_sync(std::slice::from_raw_parts_mut(dst as *mut u8, bytes), src)
            }
            (false, false) => {
                let mut bounce = vec![0u8; bytes];
                src_be.d2h_copy_sync(&mut bounce, src)?;
                dst_be.h2d_copy_sync(dst, &bounce)
            }
        }
    }

    /// Carries the token the last stage sampled to the first stage, and the cache position
    /// it advanced to to every stage before it.
    unsafe fn feed_back_token(
        stages: &[Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        chained: bool,
    ) -> Result<()> {
        let last = stages.len() - 1;
        let sampled = &stages[last].core;
        Self::copy_between_stages(
            stages,
            clique,
            chained,
            0,
            stages[0].core.cur_tok_ptr() as *mut c_void,
            last,
            sampled.cur_tok_ptr() as *const c_void,
            TOKEN_FEEDBACK_BYTES,
        )?;
        for (r, st) in stages[..last].iter().enumerate() {
            Self::copy_between_stages(
                stages,
                clique,
                chained,
                r,
                st.core.cache_pos_ptr() as *mut c_void,
                last,
                sampled.cache_pos_ptr() as *const c_void,
                TOKEN_FEEDBACK_BYTES,
            )?;
        }
        Ok(())
    }

    /// Prefills `prompt_ids` behind `prefix_len` tokens already in the KV caches, stage by
    /// stage, each handing its hidden states to the next, samples the first token on the
    /// last stage and waits for it.
    fn prefill_stages(
        stages: &mut [Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        calls: &[StageCall],
        prompt_ids: &[i32],
        prefix_len: usize,
        sampling: &LlmSamplingParams,
    ) -> Result<()> {
        let last = stages.len() - 1;
        let rows = prompt_ids.len();
        for st in stages.iter() {
            let (ws, wsl, stream) = (&st.core.ws, &st.core.wsl, st.backend.compute_stream());
            ws.upload_slice(wsl.off_step_idx, &[0i32], stream)?;
            ws.upload_slice(
                wsl.off_cache_pos,
                &[(prefix_len + rows) as i32 - 1],
                stream,
            )?;
            ws.upload_slice(
                wsl.off_rng_state,
                &[sampling.seed ^ 0x9e37_79b9_7f4a_7c15u64],
                stream,
            )?;
        }
        {
            let st = &stages[0];
            let (ws, wsl) = (&st.core.ws, &st.core.wsl);
            ws.upload_slice(wsl.off_prompt_ids, prompt_ids, st.backend.compute_stream())?;
            st.backend.bind_thread();
            unsafe {
                st.core.emit_embed(
                    &st.backend,
                    &calls[0].head,
                    ws.ptr_offset(wsl.off_prompt_ids) as *const i32,
                    rows,
                );
            }
        }
        for r in 0..=last {
            stages[r].backend.bind_thread();
            stages[r].prefill_layers(rows, prefix_len, &calls[r].scratch)?;
            if r < last {
                unsafe {
                    Self::copy_between_stages(
                        stages,
                        clique,
                        false,
                        r + 1,
                        stages[r + 1].core.h_row(0),
                        r,
                        stages[r].core.h_row(0),
                        rows * stages[r].core.h_row_bytes(),
                    )?;
                }
            }
        }
        let st = &stages[last];
        st.backend.bind_thread();
        unsafe {
            st.core.emit_tail(
                &st.backend,
                &calls[last].head,
                st.core.h_row(rows - 1),
                sampling,
                &calls[last].scratch,
            )?;
        }
        st.backend.sync_compute()?;
        if last > 0 {
            unsafe { Self::feed_back_token(stages, clique, false)? };
        }
        Ok(())
    }

    /// Decodes `decode_steps` tokens, each one round of the stages, and waits for the last.
    /// With `chained`, each stage's stream waits through an event for the stage that runs
    /// before it, and the copies between stages are queued behind the stages' work.
    fn decode_stages(
        stages: &mut [Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        calls: &[StageCall],
        decode_steps: usize,
        chained: bool,
        sampling: &LlmSamplingParams,
    ) -> Result<()> {
        let last = stages.len() - 1;
        for _ in 0..decode_steps {
            for r in 0..=last {
                if chained {
                    let st = &stages[r];
                    st.backend.bind_thread();
                    stages[if r == 0 { last } else { r - 1 }]
                        .step_done_ev
                        .wait_on(st.backend.compute_stream())?;
                }
                stages[r].decode_step(&calls[r], sampling)?;
                if r < last {
                    unsafe {
                        Self::copy_between_stages(
                            stages,
                            clique,
                            chained,
                            r + 1,
                            stages[r + 1].core.h_row(0),
                            r,
                            stages[r].core.h_row(0),
                            stages[r].core.h_row_bytes(),
                        )?;
                    }
                    if chained {
                        stages[r]
                            .step_done_ev
                            .record(stages[r].backend.compute_stream())?;
                    }
                }
            }
            if last > 0 {
                unsafe { Self::feed_back_token(stages, clique, chained)? };
                if chained {
                    stages[last]
                        .step_done_ev
                        .record(stages[last].backend.compute_stream())?;
                }
            }
        }
        stages[last].backend.sync_compute()
    }

    fn run_stages_in_scratch(
        stages: &mut [Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        prompt_ids: &[i32],
        prefix: Option<&LlmPrefixKvSnapshot>,
        sampling: &LlmSamplingParams,
        rank_sync: Option<&RankSync>,
    ) -> Result<LlmGenerateResult> {
        let n = stages.len();
        let last = n - 1;
        let rows = prompt_ids.len();
        let prefix_len = prefix.map_or(0, |snap| snap.len);
        let max_new = sampling.max_new_tokens;
        stages[0].check_call_lengths(prefix_len, rows, max_new, prefix.is_some())?;
        if !(0.0..=1.0).contains(&sampling.min_p) || !(0.0..=1.0).contains(&sampling.top_p)
            || !sampling.repetition_penalty.is_finite() || sampling.repetition_penalty <= 0.0
            || !sampling.presence_penalty.is_finite() || !sampling.temperature.is_finite()
            || sampling.temperature < 0.0
        {
            bail!("Expected probabilities in [0,1], a positive repetition penalty and finite sampling settings with nonnegative temperature");
        }

        // Everything a call sets up before it is timed: scratch, head, decode graphs, and
        // the KV cache of a prefix.
        let prepared = stages
            .iter_mut()
            .map(|st| st.prepare_call(rows, sampling))
            .collect::<Result<Vec<_>>>();
        let calls = RankSync::meet(rank_sync, prepared)?;
        if let Some(snap) = prefix {
            for st in stages.iter() {
                st.restore_prefix_kv(snap)?;
            }
        }
        let all_graphed = stages.iter().all(|st| st.cached_decode_graph.is_some());

        let t_wall0 = Instant::now();
        let prefilled =
            Self::prefill_stages(stages, clique, &calls, prompt_ids, prefix_len, sampling);
        RankSync::meet(rank_sync, prefilled)?;
        let prefill_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        // When every stage has its graph and the devices copy to each other directly, a
        // stage's stream waits for the stage before it through an event, and the host waits
        // for nothing until the last token.
        let decode_steps = max_new.saturating_sub(1);
        let t_dec0 = Instant::now();
        let chained = n > 1 && all_graphed && clique.is_some_and(|c| c.has_direct_p2p());
        let decoded =
            Self::decode_stages(stages, clique, &calls, decode_steps, chained, sampling);
        RankSync::meet(rank_sync, decoded)?;
        let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let total_gen_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        let sampled = &stages[last].core;
        let mut gen_ids = sampled
            .ws
            .download_vec::<i32>(sampled.wsl.off_gen_ids, max_new)?;
        if sampling.truncate_at_eos && !sampling.stop_tokens.is_empty() {
            if let Some(pos) = gen_ids
                .iter()
                .position(|t| sampling.stop_tokens.contains(t))
            {
                gen_ids.truncate(pos + 1);
            }
        }

        let prefill_tok_per_s = if prefill_ms > 0.0 {
            (rows as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let (decode_tok_per_s, decode_ms_per_tok) = if decode_steps > 0 && decode_ms > 0.0 {
            (
                (decode_steps as f64) / (decode_ms / 1000.0),
                decode_ms / (decode_steps as f64),
            )
        } else {
            (0.0, 0.0)
        };
        let model_weight_bytes = stages[0].cfg.model_weight_bytes;
        let effective_gb_per_s = if decode_ms_per_tok > 0.0 {
            (model_weight_bytes as f64 / 1e9) / (decode_ms_per_tok / 1000.0)
        } else {
            0.0
        };

        Ok(LlmGenerateResult {
            generated_tokens: gen_ids.len(),
            generated_ids: gen_ids,
            prompt_tokens: rows,
            load_s: stages[0].load_s,
            prefill_ms,
            decode_ms,
            total_gen_ms,
            prefill_tok_per_s,
            decode_tok_per_s,
            decode_ms_per_tok,
            model_weight_bytes,
            effective_gb_per_s,
            whole_model_cuda_graph: all_graphed,
            num_resident_layers: stages.iter().map(|st| st.num_resident_layers()).sum(),
        })
    }

    /// Prefills `prefix_ids`, such as a system template shared by many prompts, and returns
    /// every layer's `[prefix_len, num_kv_heads * head_dim]` keys and values, so that
    /// `generate_with_prefix_kv` prefills only what follows the prefix. Only for the whole
    /// model.
    pub fn capture_prefix_kv(&mut self, prefix_ids: &[i32]) -> Result<LlmPrefixKvSnapshot> {
        self.require_whole_model("capture_prefix_kv")?;
        self.take_scratch()?;
        let out = self.capture_prefix_kv_in_scratch(prefix_ids);
        self.leave_scratch_idle();
        out
    }

    fn capture_prefix_kv_in_scratch(&mut self, prefix_ids: &[i32]) -> Result<LlmPrefixKvSnapshot> {
        if prefix_ids.is_empty() {
            bail!("prefix_ids must contain at least 1 token");
        }
        let p_len = prefix_ids.len();
        if p_len > self.core.wsl.max_prefill {
            bail!(
                "prefix length {p_len} exceeds max_prefill_len {}",
                self.core.wsl.max_prefill
            );
        }
        let hold = self.core.head.hold(&self.streamer)?;
        let scratch = self.core.scratch();
        {
            let (ws, wsl) = (&self.core.ws, &self.core.wsl);
            ws.upload_slice(wsl.off_prompt_ids, prefix_ids, self.backend.compute_stream())?;
            unsafe {
                self.core.emit_embed(
                    &self.backend,
                    &hold,
                    ws.ptr_offset(wsl.off_prompt_ids) as *const i32,
                    p_len,
                );
            }
        }
        self.prefill_layers(p_len, 0, &scratch)?;
        self.backend.sync_compute()?;

        let core = &self.core;
        let kv_dim = core.cfg.num_kv_heads * core.cfg.head_dim;
        let slice_bytes = p_len * kv_dim * 2;
        let half_bytes = core.layer_kv_stride_elems * 2;
        let mut layer_kv = Vec::with_capacity(core.specs.len());
        for bi in 0..core.specs.len() {
            let k_vec = core
                .kv_cache_gpu
                .download_vec::<u8>(bi * 2 * half_bytes, slice_bytes)?;
            let v_vec = core
                .kv_cache_gpu
                .download_vec::<u8>(bi * 2 * half_bytes + half_bytes, slice_bytes)?;
            layer_kv.push((k_vec, v_vec));
        }
        Ok(LlmPrefixKvSnapshot {
            len: p_len,
            kv: crate::PrefixKv::capture(
                &self.prefix_owner,
                core.kv_dtype(),
                p_len,
                kv_dim,
                self.cfg.num_layers,
                layer_kv,
                0,
            )?,
        })
    }

    /// Writes the keys and values `snap` holds for this shard's layers to the head of the KV
    /// cache.
    fn restore_prefix_kv(&self, snap: &LlmPrefixKvSnapshot) -> Result<()> {
        let stream = self.backend.compute_stream();
        let half_bytes = self.core.layer_kv_stride_elems * 2;
        for (bi, (k_bytes, v_bytes)) in snap.kv.layers[self.layers.clone()].iter().enumerate() {
            self.core
                .kv_cache_gpu
                .copy_from_host_async(bi * 2 * half_bytes, k_bytes, stream)?;
            self.core.kv_cache_gpu.copy_from_host_async(
                bi * 2 * half_bytes + half_bytes,
                v_bytes,
                stream,
            )?;
        }
        self.backend.sync_all()
    }

    /// Writes `snap`'s keys and values back to the KV cache, prefills `suffix_ids` behind
    /// them, and generates up to `sampling.max_new_tokens` tokens. Only for the whole model.
    pub fn generate_with_prefix_kv(
        &mut self,
        snap: &LlmPrefixKvSnapshot,
        suffix_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        self.require_whole_model("generate_with_prefix_kv")?;
        snap.kv.check(&self.prefix_owner, self.core.kv_dtype())?;
        Self::run_stages(
            std::slice::from_mut(self),
            None,
            suffix_ids,
            Some(snap),
            sampling,
            None,
        )
    }
}

#[derive(Debug)]
pub struct LlmPrefixKvSnapshot {
    len: usize,
    kv: crate::PrefixKv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmParallelMode {
    TensorParallel,
    PipelineParallel,
}

impl LlmParallelMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pp" | "pipeline" | "pipeline_parallel" => Ok(Self::PipelineParallel),
            "tp" | "tensor" | "tensor_parallel" => Ok(Self::TensorParallel),
            _ => bail!("unknown language model parallel mode {s:?}; expected tp or pp"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TensorParallel => "tp",
            Self::PipelineParallel => "pp",
        }
    }
}

/// The shards of one model on several backends, loaded together and generating together:
/// the ranks of a tensor parallel workgroup, or the stages of a pipeline.
pub struct Qwen3LlmWorkgroup {
    mode: LlmParallelMode,
    /// What connects the shards' devices. A pipeline has none when it is one stage, and
    /// when its stages are not on distinct devices of one kind: such stages hand over
    /// through host memory.
    clique: Option<Arc<MultiGpuCommClique>>,
    shards: Vec<Qwen3LlmModel>,
    load_s: f64,
}

impl Qwen3LlmWorkgroup {
    /// Loads the model across the first `num_gpus` devices, each with `per_gpu_budget_bytes`:
    /// as tensor parallel ranks that each hold a slice of every layer, or as pipeline stages
    /// that each hold an equal share of the layers.
    pub fn load(
        num_gpus: usize,
        per_gpu_budget_bytes: usize,
        mode: LlmParallelMode,
        ckpt_path: impl AsRef<Path>,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let avail = CudaBackend::device_count();
        if avail < num_gpus {
            bail!("a language model workgroup of {num_gpus} GPUs was asked for, only {avail} visible");
        }
        let mut backends = Vec::with_capacity(num_gpus);
        for ord in 0..num_gpus {
            backends.push(CudaBackend::new_on_device(ord, per_gpu_budget_bytes)?);
        }
        let mut group = Self::load_on_backends(backends, mode, ckpt_path.as_ref(), opts)?;
        group.load_s = t0.elapsed().as_secs_f64();
        Ok(group)
    }

    /// Use the caller's device order and existing memory budgets for every shard.
    pub fn load_on_backends(
        backends: Vec<Arc<CudaBackend>>,
        mode: LlmParallelMode,
        ckpt_path: &Path,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let num_gpus = backends.len();
        if num_gpus == 0 {
            bail!("a language model workgroup needs at least 1 GPU");
        }
        if let [backend] = backends.as_slice() {
            let model = Qwen3LlmModel::load(backend, ckpt_path, opts)?;
            return Ok(Self {
                mode,
                clique: None,
                load_s: model.load_seconds(),
                shards: vec![model],
            });
        }
        if !crate::distinct_gpus(&backends) {
            bail!("parallel generation requires distinct GPUs of one kind");
        }
        let cfg = detect_llm_arch(&SafetensorsFile::open(ckpt_path)?, opts)?;
        let parts = mode.parts(&cfg, num_gpus)?;
        let clique = Self::clique_for(&backends, &cfg, opts)?;
        let tp = (mode == LlmParallelMode::TensorParallel).then_some(&clique);
        let shards = Self::load_parts(&backends, ckpt_path, opts, parts, tp)?;
        Ok(Self { mode, clique: Some(clique), shards, load_s: t0.elapsed().as_secs_f64() })
    }

    /// Loads the model as a pipeline of the given stages, in order: each runs the number of
    /// layers given with it, which follow the layers of the stage before, on its backend.
    /// The backends may be of different kinds. A stage on a backend that computes in host
    /// memory reads its weights where the checkpoint's are, and only the hidden states and
    /// the sampled token and position cross between it and a device.
    pub fn load_pipeline(
        stages: &[(Arc<CudaBackend>, usize)],
        ckpt_path: impl AsRef<Path>,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let ckpt_path = ckpt_path.as_ref();
        let cfg = detect_llm_arch(&SafetensorsFile::open(ckpt_path)?, opts)?;
        let total: usize = stages.iter().map(|(_, layers)| layers).sum();
        if stages.is_empty() || total != cfg.num_layers || stages.iter().any(|(_, n)| *n == 0) {
            bail!(
                "a pipeline's stages must each hold at least 1 layer and together the model's {}; {} stages were given with {total}",
                cfg.num_layers,
                stages.len()
            );
        }
        let backends: Vec<Arc<CudaBackend>> =
            stages.iter().map(|(be, _)| Arc::clone(be)).collect();
        let clique = if backends.len() > 1 && crate::distinct_gpus(&backends) {
            Some(Self::clique_for(&backends, &cfg, opts)?)
        } else {
            None
        };

        let mut parts = Vec::with_capacity(stages.len());
        let mut first = 0usize;
        for (index, (_, layers)) in stages.iter().enumerate() {
            parts.push(ShardPart::Stage {
                index,
                of: stages.len(),
                layers: first..first + layers,
            });
            first += layers;
        }
        let shards = Self::load_parts(&backends, ckpt_path, opts, parts, None)?;
        Ok(Self {
            mode: LlmParallelMode::PipelineParallel,
            clique,
            shards,
            load_s: t0.elapsed().as_secs_f64(),
        })
    }

    /// Loads the model on `backends` by `method`: whole on one, as a pipeline with a stage
    /// on each, in their order, each taking as equal a share of the layers as there is, or
    /// as a tensor parallel rank on each. A model that cannot be loaded this way is
    /// refused and nothing stands in for it.
    pub fn load_as(
        backends: &[Arc<CudaBackend>],
        method: EncoderMethod,
        ckpt_path: &Path,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        match method {
            EncoderMethod::Whole => {
                ensure_one_device("A whole language model", backends.len())?;
                Self::load_on_backends(backends.to_vec(), LlmParallelMode::PipelineParallel, ckpt_path, opts)
            }
            EncoderMethod::Pipeline => {
                ensure_split_devices("language model", method, backends)?;
                let cfg = detect_llm_arch(&SafetensorsFile::open(ckpt_path)?, opts)?;
                let stages: Vec<_> = stage_layers(cfg.num_layers, backends.len())?
                    .into_iter()
                    .zip(backends)
                    .map(|(layers, backend)| (Arc::clone(backend), layers.len()))
                    .collect();
                Self::load_pipeline(&stages, ckpt_path, opts)
            }
            EncoderMethod::TensorParallel => {
                ensure_split_devices("language model", method, backends)?;
                if !crate::distinct_gpus(backends) {
                    bail!(
                        "Tensor parallel ranks run at the same time, each on a GPU of its own, \
                         and the devices given are not distinct GPUs of one kind. Give it one \
                         backend for each GPU, or ask for pp, whose stages run in turn"
                    );
                }
                Self::load_on_backends(backends.to_vec(), LlmParallelMode::TensorParallel, ckpt_path, opts)
            }
        }
    }

    /// The clique of `backends`, with rings for one row of hidden states and buffers for
    /// the rows of the longest prefill.
    fn clique_for(
        backends: &[Arc<CudaBackend>],
        cfg: &LlmArchConfig,
        opts: &LlmLoadOptions,
    ) -> Result<Arc<MultiGpuCommClique>> {
        let (elems, bytes) = opts.clique_limits(cfg);
        MultiGpuCommClique::new(backends.to_vec(), elems, bytes)
    }

    /// Loads `parts` at the same time, part `r` on `backends[r]` from a thread bound to it.
    fn load_parts(
        backends: &[Arc<CudaBackend>],
        ckpt_path: &Path,
        opts: &LlmLoadOptions,
        parts: Vec<ShardPart>,
        tp: Option<&Arc<MultiGpuCommClique>>,
    ) -> Result<Vec<Qwen3LlmModel>> {
        let mut shards = std::thread::scope(|s| {
            let loads: Vec<_> = backends
                .iter()
                .zip(parts)
                .map(|(be, part)| {
                    s.spawn(move || Qwen3LlmModel::load_part(be, ckpt_path, opts, part, tp.cloned()))
                })
                .collect();
            loads
                .into_iter()
                .enumerate()
                .map(|(r, load)| match load.join() {
                    Ok(shard) => shard.with_context(|| format!("shard {r} failed to load")),
                    Err(_) => bail!("the thread that loaded shard {r} panicked"),
                })
                .collect::<Result<Vec<_>>>()
        })?;
        // Only one rank owns the output head. All ranks must still agree on
        // the reduction format. Hybrid pipelines transfer BF16 between CPU and GPU.
        let f32_acts = shards.iter().all(|s| s.core.f32_acts)
            && backends.iter().all(|be| be.kind() == backends[0].kind());
        for shard in &mut shards {
            let core = &mut shard.core;
            if core.f32_acts != f32_acts {
                core.f32_acts = f32_acts;
                core.wsl = opts.workspace(&core.cfg, core.tp, f32_acts);
            }
            shard.prepare_scratch()?;
        }
        Ok(shards)
    }

    pub fn config(&self) -> &LlmArchConfig {
        self.shards[0].config()
    }

    pub fn mode(&self) -> LlmParallelMode {
        self.mode
    }

    pub fn world_size(&self) -> usize {
        self.shards.len()
    }

    /// The method the model runs by: whole when it is one shard.
    pub fn method(&self) -> EncoderMethod {
        match (self.shards.len(), self.mode) {
            (1, _) => EncoderMethod::Whole,
            (_, LlmParallelMode::PipelineParallel) => EncoderMethod::Pipeline,
            (_, LlmParallelMode::TensorParallel) => EncoderMethod::TensorParallel,
        }
    }

    /// What the model runs as. Stages without a clique hand over through host memory,
    /// wherever they are.
    pub fn dispatch(&self) -> EncoderDispatch {
        let handoff = match &self.clique {
            _ if self.shards.len() == 1 => "none",
            Some(clique) if clique.has_direct_p2p() => "peer",
            _ => "host",
        };
        let parts = self
            .shards
            .iter()
            .map(|shard| EncoderPart {
                device: shard.backend.device_ordinal(),
                backend: shard.backend.kind().as_str(),
                layers: [shard.layers.start, shard.layers.end],
                rank: shard.core.tp.is_sharded().then_some(shard.core.tp.rank),
            })
            .collect();
        let f32 = self.shards.iter().all(|shard| shard.core.f32_acts);
        EncoderDispatch {
            method: self.method().as_str(),
            parts,
            handoff,
            activations: if f32 { "f32" } else { "bf16" },
        }
    }

    /// Device memory each shard holds, in the backends' order: its weights, its KV cache
    /// and workspace, and its share of what connects the shards.
    pub fn mapped_bytes_by_part(&self) -> Vec<usize> {
        let linked = |part: usize| self.clique.as_ref().map_or(0, |clique| clique.mapped_bytes(part));
        self.shards
            .iter()
            .enumerate()
            .map(|(part, shard)| {
                let core = &shard.core;
                shard.streamer.mapped_vmm_bytes()
                    + core.ws.mapped_bytes()
                    + core.kv_cache_gpu.mapped_bytes()
                    + linked(part)
            })
            .collect()
    }

    /// The host copies of the shards' weights, each once: the first and the last stage
    /// of a pipeline share the token embedding when it is also the output head.
    pub fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        let mut seen = std::collections::HashSet::new();
        self.shards
            .iter()
            .flat_map(|shard| shard.streamer.host_weight_owners())
            .filter(|host| seen.insert(Arc::as_ptr(host)))
            .map(|host| host as Arc<_>)
            .collect()
    }

    pub fn is_parked(&self) -> bool {
        self.shards.iter().all(|shard| shard.parked)
    }

    /// Takes every shard's weights off its device and lets go of the KV caches and the
    /// workspaces. Returns the device bytes freed. What connects the shards' devices
    /// stays, and the next call brings the weights back.
    pub fn park_to_host(&mut self) -> Result<usize> {
        let mut freed = 0;
        for shard in &mut self.shards {
            shard.backend.bind_thread();
            freed += shard.core.kv_cache_gpu.release()?;
            freed += shard.core.ws.release()?;
            freed += shard.streamer.park_to_pinned_host()?;
            // A decode graph holds the addresses it was captured with.
            shard.cached_decode_graph = None;
            shard.parked = true;
        }
        Ok(freed)
    }

    /// Host bytes the shards on a backend that computes in host memory compute in.
    pub fn host_workspace_bytes(&self) -> usize {
        self.shards.iter().map(Qwen3LlmModel::host_workspace_bytes).sum()
    }

    pub fn resident_ram_bytes(&self) -> usize {
        BlockStreamer::held_checkpoint_bytes_for(self.shards.iter().map(|s| &s.streamer))
            + self.host_workspace_bytes()
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    /// The bytes that cross between host memory and a device for each decoded token of a
    /// pipeline: the row of hidden states a stage hands to the next, and the token and the
    /// position the last stage feeds back, wherever exactly one of the two stages computes
    /// in host memory. Weights are not among them: each stage reads its own where they are.
    pub fn host_device_bytes_per_token(&self) -> usize {
        if self.mode != LlmParallelMode::PipelineParallel {
            return 0;
        }
        let on_host = |r: usize| self.shards[r].backend.computes_in_host_memory();
        let last = self.shards.len() - 1;
        let mut bytes = 0usize;
        for r in 0..last {
            if on_host(r) != on_host(r + 1) {
                bytes += self.shards[r].core.h_row_bytes();
            }
            // The cache position goes to every stage before the last, the token to the first.
            if on_host(last) != on_host(r) {
                bytes += TOKEN_FEEDBACK_BYTES * if r == 0 { 2 } else { 1 };
            }
        }
        bytes
    }

    /// `Qwen3LlmModel::last_logits_f32` of the shard that samples.
    pub fn last_logits_f32(&mut self) -> Result<Vec<f32>> {
        let sampler = match self.mode {
            LlmParallelMode::TensorParallel => self.shards.first_mut(),
            LlmParallelMode::PipelineParallel => self.shards.last_mut(),
        };
        sampler
            .context("the workgroup has no shards")?
            .last_logits_f32()
    }

    pub fn generate(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        let mut out = match self.mode {
            LlmParallelMode::TensorParallel => {
                Qwen3LlmModel::generate_tp_ranks(&mut self.shards, prompt_ids, sampling)?
            }
            LlmParallelMode::PipelineParallel => Qwen3LlmModel::generate_pp_stages(
                &mut self.shards,
                self.clique.as_deref(),
                prompt_ids,
                sampling,
            )?,
        };
        out.load_s = self.load_s;
        Ok(out)
    }
}
