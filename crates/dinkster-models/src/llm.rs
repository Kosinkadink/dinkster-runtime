//! SOTA Native Autoregressive LLM / VLM Text Decode Engine (`Qwen3LlmModel`).
//.
//! Supports `Qwen3` (`0.6B` / `1.7B` / `4B` / `8B` / `14B` / `32B`), `Qwen3-VL` (`2B` / `4B` / `8B` / `32B`),
//! `Qwen2.5`, and `Llama-3` / `Mistral` architectures in both **Dense `BF16`** and **`INT8 ConvRot`**.
//.
//! Key performance innovations over ComfyUI / `dinkster-inference` (`llama.py`):
//! 1. **Sibling Weight Fusion (`[q_proj, k_proj, v_proj]` & `[gate_proj, up_proj]`)** for both `BF16` and `INT8 ConvRot`
//!    (whereas `dinkster-inference` falls back to 5 separate `cuBLAS` `M=1` GEMMs per layer on `BF16` `Qwen3-4B`).
//! 2. **Bandwidth-Optimal Fused `M=1` `BF16` & `INT8 ConvRot` GEMV Kernels** (`dk_bf16_gemv_fused` &
//!    `dk_int8_gemv_convrot_fused`), folding `RMSNorm` / `SwiGLU` prologues and `AddResidual` epilogues directly
//!    into shared-memory 128-bit `uint4`/`int4` streaming GEMVs (including fusing `final_norm` into `lm_head`).
//! 3. **Tensor-Core GQA Split-KV FlashDecoding** (`dk_fa2_splitkv_decode`) with `seqlenq_ngroups_swapped`,
//!    device-resident `*cache_pos_dev`, and fused `K_new`/`V_new` KV-cache append (`0` LSE HBM writes).
//! 4. **On-Device Parallel Token Sampler** (`dk_llm_sample_token_bf16`: deterministic Greedy Argmax or
//!    `Temperature + Top-K + Top-P` nucleus sampling) updating `*cur_tok_dev`, `gen_ids_dev[*step]`, and `*cache_pos_dev += 1` on GPU.
//! 5. **Single Whole-Model `CudaGraph` Decode**: When all layers reside in VMM (`>= 12 GiB` for `4B`/`8B`),
//!    all 36 layers + embedding gather + `final_norm` + `lm_head` + token sampler capture into **ONE single `CUgraph`**
//!    replayed `N - 1` times back-to-back on the CUDA stream (`0` Python per-token overhead, `0` `.item()` stream stalls).
//!    Under tight `8 GiB` VRAM budgets, `BlockStreamer` automatically streams tail blocks with per-block `CUgraph`s.

use anyhow::{bail, Context, Result};
use dinkster_hal::{
    d2d_peer_copy_async, multigpu::MultiGpuCommClique, ComputeBackend, CudaBackend, CudaGraph,
    DType, GpuEvent, ManagedWorkspace,
};
use dinkster_kernels::{
    dk_fa2_splitkv_decode, dk_fa2_splitkv_scratch_bytes, dk_gqa_decode_fallback_bf16,
    dk_kv_cache_write_prefill_bf16, dk_llm_embed_gather_bf16, dk_llm_embed_gather_fp8_bf16,
    dk_llm_embed_gather_gguf_bf16,
    dk_llm_sample_token_bf16, dk_mgpu_allreduce_1cta_bf16, dk_mgpu_bcast_sampled_token,
    dk_mgpu_reduce_peers_bf16, dk_mgpu_system_barrier, dk_qk_rms_rope_decode_bf16,
    dk_qk_rms_rope_split_half_bf16, flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::{
    allreduce_tp_sum_bf16, estimate_packed_linear_bytes, exec_linear, exec_linear_gemv_m1,
    pack_combined_linears_sharded, pack_linear, pack_linear_sharded, prewarm_linear,
    prewarm_linear_exec, BlobSink, BlockStreamer, LinearEncoding, LinearScratch,
    LinearShardMode, LinearSpec, ResidentPtrs, TpShardConfig,
};
use dinkster_safetensors::{QuantSpec, SafetensorsFile};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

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
}

impl EmbedTableSpec {
    fn from_linear(lin_sp: &LinearSpec) -> Result<Self> {
        match &lin_sp.encoding {
            LinearEncoding::Dense { w_off, .. } => Ok(Self {
                w_off: *w_off,
                scale_off: None,
                scale_is_scalar: false,
                is_int8: false,
                is_fp8: false,
                convrot_group_size: 0,
                gguf_type: None,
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
}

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
    off_attn: usize,
    off_gate_up: usize,
    off_logits: usize,
    off_splitkv: usize,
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
        let off_qkv = align(off_h + max_prefill * cfg.hidden_size * 2);
        let off_attn = align(off_qkv + max_prefill * qkv_dim * 2);
        let off_gate_up = align(off_attn + max_prefill * q_dim * 2);
        let off_logits = align(off_gate_up + max_prefill * gate_up_dim * 2);
        let off_splitkv = align(off_logits + cfg.vocab_size * 2);
        let off_qi8 = align(off_splitkv + splitkv_bytes);
        let off_rsc = align(off_qi8 + max_prefill * max_k + 4096);
        let off_ci32 = align(off_rsc + max_prefill * 4 + 4096);
        let off_act = align(off_ci32 + (48 << 20).max(max_prefill * max_n * 4));
        let off_tp_part = align(off_act + max_prefill * (3 * max_k + gate_up_dim) * 2 + 4096);
        let total_bytes = align(off_tp_part + tp_part_rows * cfg.hidden_size * 2 + 4096);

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
            off_attn,
            off_gate_up,
            off_logits,
            off_splitkv,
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

/// Builds the streamer of the head blocks `which` (see `pack_llm_head_block`) from the
/// checkpoint by path, so a block given back when host memory runs short is packed again from
/// the file, and models opened from the same checkpoint share the host copies.
fn build_llm_head_streamer(
    backend: &Arc<CudaBackend>,
    ckpt_path: &Path,
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    which: &[usize],
) -> Result<(Vec<(LinearSpec, usize)>, BlockStreamer)> {
    let mut caps = Vec::with_capacity(which.len());
    for &w in which {
        let prefix = if w == 0 {
            format!("{}embed_tokens", cfg.key_prefix)
        } else {
            llm_head_prefix(st, cfg)
        };
        caps.push(estimate_packed_linear_bytes(st, &prefix, DType::BF16)? + (2 << 20));
    }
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
type DecodeGraphKey = ((bool, u32, usize, u32), Vec<usize>);

fn decode_graph_key(sampling: &LlmSamplingParams, layers: &[*const c_void], others: &[usize]) -> DecodeGraphKey {
    (
        (
            sampling.do_sample,
            sampling.temperature.to_bits(),
            sampling.top_k,
            sampling.top_p.to_bits(),
        ),
        layers.iter().map(|p| *p as usize).chain(others.iter().copied()).collect(),
    )
}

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
    /// Builds the stem that holds the token embedding (`want_embed`) and the output head
    /// (`want_lm_head`) on `backend`. A model that ties its head to the embedding holds the
    /// embedding for either. No stem when neither is wanted.
    fn build(
        backend: &Arc<CudaBackend>,
        ckpt_path: &Path,
        st: &SafetensorsFile,
        cfg: &LlmArchConfig,
        want_embed: bool,
        want_lm_head: bool,
    ) -> Result<(Self, Option<BlockStreamer>)> {
        let mut which = Vec::new();
        if want_embed || (want_lm_head && cfg.tie_word_embeddings) {
            which.push(0);
        }
        if want_lm_head && !cfg.tie_word_embeddings {
            which.push(1);
        }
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
    /// `[layers, 2, max_seq_len, num_kv_heads, head_dim]` BF16 for the shard's layers. Like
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
            .ptr_offset(self.wsl.off_h + row * self.cfg.hidden_size * 2)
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
            exec_linear_gemv_m1(
                be,
                lm_head_spec,
                hold.lm_head,
                last_h,
                InputAct::RmsNorm,
                hold.final_norm,
                self.cfg.rms_norm_eps,
                std::ptr::null_mut(),
                ws.ptr_offset(wsl.off_logits),
                scratch,
            )?;
            dk_llm_sample_token_bf16(
                ws.ptr_offset(wsl.off_logits),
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
    load_s: f64,
}

impl Qwen3LlmModel {
    /// Loads the whole model onto `backend`.
    pub fn load(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        Self::load_part(backend, ckpt_path.as_ref(), opts, ShardPart::Whole)
    }

    fn load_part(
        backend: &Arc<CudaBackend>,
        ckpt_path: &Path,
        opts: &LlmLoadOptions,
        part: ShardPart,
    ) -> Result<Self> {
        let t0 = Instant::now();
        backend.bind_thread();
        let st = SafetensorsFile::open(ckpt_path)?;
        let cfg = detect_llm_arch(&st, opts)?;
        let max_seq_len = opts.max_seq_len.max(256);
        let max_prefill = opts.max_prefill_len.max(64).min(max_seq_len);

        let tp = TpShardConfig {
            rank: 0,
            world_size: 1,
        };
        let clique: Option<Arc<MultiGpuCommClique>> = None;
        let (layers, want_embed, want_lm_head, role_tag) = match part {
            ShardPart::Whole => (0..cfg.num_layers, true, true, "qwen3_llm.layers".to_string()),
            ShardPart::Stage { index, of, layers } => {
                if layers.is_empty() || layers.end > cfg.num_layers {
                    bail!(
                        "pipeline stage {index} of {of} asks for layers {}..{} of a model with {}",
                        layers.start,
                        layers.end,
                        cfg.num_layers
                    );
                }
                // The range is part of the tag: stages that hold different layers must not
                // share host copies, whatever their place in their pipelines.
                let tag = format!(
                    "qwen3_llm.pp{index}of{of}.layers{}to{}",
                    layers.start, layers.end
                );
                (
                    layers.clone(),
                    layers.start == 0,
                    layers.end == cfg.num_layers,
                    tag,
                )
            }
        };
        let mut local_cfg = cfg.clone();
        local_cfg.num_q_heads /= tp.world_size;
        local_cfg.num_kv_heads /= tp.world_size;
        local_cfg.intermediate_size /= tp.world_size;

        // The token embedding with the final norm, and the output head when it is a matrix
        // of its own, are blocks of a streamer of their own: weights the memory system
        // places like the layers', and on a backend that computes in host memory the one
        // copy of them.
        let (head, stem) =
            LlmHeadPart::build(backend, ckpt_path, &st, &cfg, want_embed, want_lm_head)?;

        // The KV cache and the workspace are planned here and mapped by `take_scratch`.
        let layer_kv_stride_elems = max_seq_len * local_cfg.num_kv_heads * local_cfg.head_dim;
        let wsl = LlmWorkspaceLayout::plan(
            &local_cfg,
            max_prefill,
            max_seq_len,
            max_seq_len,
            if tp.is_sharded() { max_prefill } else { 1 },
        );

        // Each layer is one block, with room for what packing adds to the weights.
        let mut block_caps = Vec::with_capacity(layers.len());
        for li in layers.clone() {
            let full = llm_layer_linear_bytes(&st, &cfg.key_prefix, li)?;
            block_caps.push(if tp.is_sharded() {
                full / tp.world_size + (3 << 20)
            } else {
                full + (2 << 20)
            });
        }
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

        let mut model = Self {
            backend: Arc::clone(backend),
            cfg,
            layers,
            core: ShardCore {
                cfg: local_cfg,
                tp,
                clique,
                head,
                specs,
                kv_cache_gpu: ManagedWorkspace::new(backend),
                layer_kv_stride_elems,
                ws: ManagedWorkspace::new(backend),
                wsl,
            },
            streamer,
            cached_decode_graph: None,
            step_done_ev: GpuEvent::new_on(backend)?,
            load_s: 0.0,
        };
        model.take_scratch()?;
        let hold = model.core.head.hold(&model.streamer)?;
        // Tokens are gathered without a result to check, so a backend that cannot gather this
        // table's encoding is found out here, on the zeroed current-token slot.
        let gathers = unsafe {
            model
                .core
                .emit_embed(backend, &hold, model.core.cur_tok_ptr(), 1)
        };
        if !gathers {
            bail!(
                "the {} backend cannot gather token embeddings stored as this checkpoint stores them",
                backend.kind().as_str()
            );
        }
        model.prewarm_decode_kernels(&hold)?;
        model.backend.sync_all()?;
        drop(hold);
        model.leave_scratch_idle();
        model.load_s = t0.elapsed().as_secs_f64();
        Ok(model)
    }

    /// Maps the KV cache and the workspace for a call. Idle between calls, they go to whoever
    /// asks for device memory; a call finds them as it left them or maps them again, zeroed,
    /// with the rotary tables written anew. No call reads what an earlier call left in the
    /// KV cache.
    fn take_scratch(&mut self) -> Result<()> {
        let stream = self.backend.compute_stream();
        let core = &mut self.core;
        let kv_bytes = (core.specs.len() * 2 * core.layer_kv_stride_elems * 2).max(4096);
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

    /// The logits the most recent token of the last `generate` call was sampled from, widened
    /// to FP32. After a call with `max_new_tokens == 1` these are the logits of the token that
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
        let bits = self
            .core
            .ws
            .download_vec::<u16>(self.core.wsl.off_logits, self.cfg.vocab_size);
        self.core.ws.leave_idle();
        Ok(bits?
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect())
    }

    /// Runs the kernels of a decode step once, outside any graph capture: each sets itself
    /// up on its first launch, which a capture must not record.
    fn prewarm_decode_kernels(&self, hold: &HeadPartHold) -> Result<()> {
        let (be, core) = (&*self.backend, &self.core);
        let (cfg, ws, wsl) = (&core.cfg, &core.ws, &core.wsl);
        let scratch = core.scratch();
        let h_ptr = core.h_row(0);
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
        unsafe {
            prewarm_linear_exec(
                be,
                &sp0.qkv,
                dummy_blob,
                h_ptr,
                rows,
                DType::BF16,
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
                DType::BF16,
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
                DType::BF16,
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
                DType::BF16,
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
        Self::run_stages(std::slice::from_mut(self), None, prompt_ids, None, sampling)
    }

    fn require_whole_model(&self, what: &str) -> Result<()> {
        if !self.is_whole_model() {
            bail!("{what} needs the whole model, and this is one shard of it");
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
        Self::run_stages(stages, clique, prompt_ids, None, sampling)
    }

    fn run_stages(
        stages: &mut [Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        prompt_ids: &[i32],
        prefix: Option<&LlmPrefixKvSnapshot>,
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        let out = Self::run_stages_in_scratch(stages, clique, prompt_ids, prefix, sampling);
        for st in stages.iter_mut() {
            st.leave_scratch_idle();
        }
        out
    }

    /// Copies `bytes` from `src` on stage `from` to `dst` on stage `to`. With `chained` the
    /// copy is queued on the source stage's stream behind its work, directly between the two
    /// devices, and nothing waits for it; otherwise the source stage's work is finished
    /// first.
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
        let clique = clique.context("the stages of a pipeline have no clique to copy through")?;
        clique.copy_between_ranks(dst, to, src, from, bytes, None)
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
            4,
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
                4,
            )?;
        }
        Ok(())
    }

    fn run_stages_in_scratch(
        stages: &mut [Qwen3LlmModel],
        clique: Option<&MultiGpuCommClique>,
        prompt_ids: &[i32],
        prefix: Option<&LlmPrefixKvSnapshot>,
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        let n = stages.len();
        let last = n - 1;
        let rows = prompt_ids.len();
        let prefix_len = prefix.map_or(0, |snap| snap.prefix_ids.len());
        let max_new = sampling.max_new_tokens;
        if rows == 0 {
            bail!("prompt_ids must contain at least 1 token");
        }
        if max_new == 0 {
            bail!("max_new_tokens must be >= 1");
        }
        {
            let wsl = &stages[0].core.wsl;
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
        }
        let h_bytes = stages[0].cfg.hidden_size * 2;

        // Everything a call sets up before it is timed: scratch, head, decode graphs, and
        // the KV cache of a prefix.
        let calls = stages
            .iter_mut()
            .map(|st| st.prepare_call(rows, sampling))
            .collect::<Result<Vec<_>>>()?;
        if let Some(snap) = prefix {
            for st in stages.iter() {
                st.restore_prefix_kv(snap)?;
            }
        }
        let all_graphed = stages.iter().all(|st| st.cached_decode_graph.is_some());

        // The prompt, stage by stage, and the first token.
        let t_wall0 = Instant::now();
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
        for r in 0..n {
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
                        rows * h_bytes,
                    )?;
                }
            }
        }
        {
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
        }
        if n > 1 {
            unsafe { Self::feed_back_token(stages, clique, false)? };
        }
        let prefill_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        // One round of the stages for each further token. When every stage has its graph and
        // the devices copy to each other directly, a stage's stream waits for the stage
        // before it through an event and the host waits for nothing until the last token.
        let decode_steps = max_new - 1;
        let t_dec0 = Instant::now();
        let chained = n > 1 && all_graphed && clique.is_some_and(|c| c.has_direct_p2p());
        for _ in 0..decode_steps {
            for r in 0..n {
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
                            h_bytes,
                        )?;
                    }
                    if chained {
                        stages[r]
                            .step_done_ev
                            .record(stages[r].backend.compute_stream())?;
                    }
                }
            }
            if n > 1 {
                unsafe { Self::feed_back_token(stages, clique, chained)? };
                if chained {
                    stages[last]
                        .step_done_ev
                        .record(stages[last].backend.compute_stream())?;
                }
            }
        }
        stages[last].backend.sync_compute()?;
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

    /// Runs a single prefill pass over `prefix_ids` (e.g. a VLM / upsampler system template) and snapshots
    /// all layers' `[prefix_len, num_kv_heads * head_dim]` `BF16` KV cache so subsequent calls via
    /// `generate_with_prefix_kv` only prefill `suffix_ids`. Only for the whole model.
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
            prefix_ids: prefix_ids.to_vec(),
            kv_dim,
            layer_kv,
        })
    }

    /// Writes the keys and values `snap` holds for this shard's layers to the head of the KV
    /// cache.
    fn restore_prefix_kv(&self, snap: &LlmPrefixKvSnapshot) -> Result<()> {
        let stream = self.backend.compute_stream();
        let half_bytes = self.core.layer_kv_stride_elems * 2;
        for (bi, (k_bytes, v_bytes)) in snap.layer_kv[self.layers.clone()].iter().enumerate() {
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

    /// Restores `snap`'s prefix KV cache onto GPU, prefills ONLY `suffix_ids`, and generates `sampling.max_new_tokens`.
    /// Only for the whole model.
    pub fn generate_with_prefix_kv(
        &mut self,
        snap: &LlmPrefixKvSnapshot,
        suffix_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        self.require_whole_model("generate_with_prefix_kv")?;
        if snap.layer_kv.len() != self.cfg.num_layers {
            bail!(
                "Prefix KV snapshot layer count {} != model layers {}",
                snap.layer_kv.len(),
                self.cfg.num_layers
            );
        }
        Self::run_stages(
            std::slice::from_mut(self),
            None,
            suffix_ids,
            Some(snap),
            sampling,
        )
    }
}

#[derive(Debug, Clone)]
pub struct LlmPrefixKvSnapshot {
    pub prefix_ids: Vec<i32>,
    pub kv_dim: usize,
    pub layer_kv: Vec<(Vec<u8>, Vec<u8>)>,
}

// ============================================================================
// Multi-GPU LLM Engine (`TensorParallel` TP=2/4 & `PipelineParallel` PP=2..=8)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlmParallelMode {
    TensorParallel,
    PipelineParallel,
}

impl LlmParallelMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "pp" | "pipeline" | "pipeline_parallel" => Self::PipelineParallel,
            _ => Self::TensorParallel,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::TensorParallel => "tp",
            Self::PipelineParallel => "pp",
        }
    }
}

struct TpRankWorkerState {
    rank: usize,
    world_size: usize,
    clique: Arc<MultiGpuCommClique>,
    backend: Arc<CudaBackend>,
    local_cfg: LlmArchConfig,
    /// The embedding on every rank, and the output head on rank 0.
    head: LlmHeadPart,
    specs: Vec<LlmBlockSpec>,
    /// This rank's shard of the layers, with `head` attached as its stem.
    streamer: BlockStreamer,
    /// Like `ws`, mapped while a call runs (`take_scratch`) and idle between calls, when it
    /// goes to whoever asks for device memory.
    kv_cache_gpu: ManagedWorkspace,
    layer_kv_stride_elems: usize,
    ws: ManagedWorkspace,
    wsl: LlmWorkspaceLayout,
    cached_decode_graph: Option<(DecodeGraphKey, CudaGraph)>,
}

impl TpRankWorkerState {
    /// Maps the KV cache and the workspace for a call; see `Qwen3LlmModel::take_scratch`.
    fn take_scratch(&mut self) -> Result<()> {
        let stream = self.backend.compute_stream();
        let kv_bytes = self.local_cfg.num_layers * 2 * self.layer_kv_stride_elems * 2;
        if self.kv_cache_gpu.fit(kv_bytes)? {
            self.kv_cache_gpu.zero_async(stream)?;
        }
        if self.ws.fit(self.wsl.total_bytes)? {
            self.ws.zero_async(stream)?;
            let (cos_tab, sin_tab) = build_rope_tables_1d(
                self.wsl.max_seq_len,
                self.local_cfg.head_dim,
                self.local_cfg.rope_theta,
            );
            self.ws.upload_slice(self.wsl.off_cos, &cos_tab, stream)?;
            self.ws.upload_slice(self.wsl.off_sin, &sin_tab, stream)?;
        }
        Ok(())
    }

    fn leave_scratch_idle(&mut self) {
        self.kv_cache_gpu.leave_idle();
        self.ws.leave_idle();
    }

    fn scratch(&self) -> LinearScratch {
        LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        }
    }

    #[inline]
    fn layer_kv_ptrs(&self, layer_idx: usize) -> (*mut c_void, *mut c_void) {
        let layer_bytes = 2 * self.layer_kv_stride_elems * 2;
        let half_bytes = self.layer_kv_stride_elems * 2;
        (
            self.kv_cache_gpu.ptr_offset(layer_idx * layer_bytes),
            self.kv_cache_gpu
                .ptr_offset(layer_idx * layer_bytes + half_bytes),
        )
    }

    unsafe fn emit_embed(&self, head: &HeadPartHold, token_ids_dev: *const i32, num_tokens: usize) {
        let (_, embed_spec) = self.head.embed.as_ref().expect("every rank holds the embedding");
        embed_spec.launch_gather(
            head.embed,
            token_ids_dev,
            self.ws.ptr_offset(self.wsl.off_h),
            num_tokens,
            self.local_cfg.vocab_size,
            self.local_cfg.hidden_size,
            self.backend.compute_stream(),
        );
    }

    unsafe fn emit_rank0_lm_head_and_bcast(
        &self,
        head: &HeadPartHold,
        last_h_ptr: *const c_void,
        sampling: &LlmSamplingParams,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let stream = self.backend.compute_stream();
        if self.rank == 0 {
            let (_, lm_sp, _) = self
                .head
                .lm_head
                .as_ref()
                .context("TP rank 0 holds no output head")?;
            exec_linear_gemv_m1(
                &self.backend,
                lm_sp,
                head.lm_head,
                last_h_ptr,
                InputAct::RmsNorm,
                head.final_norm,
                self.local_cfg.rms_norm_eps,
                std::ptr::null_mut(),
                self.ws.ptr_offset(self.wsl.off_logits),
                scratch,
            )?;
            dk_llm_sample_token_bf16(
                self.ws.ptr_offset(self.wsl.off_logits),
                self.ws.ptr_offset(self.wsl.off_sampler_scratch),
                self.ws.ptr_offset(self.wsl.off_cur_tok) as *mut i32,
                self.ws.ptr_offset(self.wsl.off_gen_ids) as *mut i32,
                self.ws.ptr_offset(self.wsl.off_step_idx) as *mut i32,
                self.ws.ptr_offset(self.wsl.off_cache_pos) as *mut i32,
                self.ws.ptr_offset(self.wsl.off_rng_state) as *mut u64,
                self.local_cfg.vocab_size as i32,
                self.wsl.max_gen_steps as i32,
                i32::from(sampling.do_sample),
                sampling.temperature,
                sampling.top_k as i32,
                sampling.top_p,
                stream,
            );
        }
        if self.world_size > 1 {
            let (tok_seq, tok_ready, tok_ring) = self.clique.token_bcast_ptrs(self.rank);
            dk_mgpu_bcast_sampled_token(
                self.ws.ptr_offset(self.wsl.off_cur_tok) as *mut i32,
                self.ws.ptr_offset(self.wsl.off_gen_ids) as *mut i32,
                self.ws.ptr_offset(self.wsl.off_step_idx) as *mut i32,
                self.ws.ptr_offset(self.wsl.off_cache_pos) as *mut i32,
                tok_ring,
                tok_seq,
                tok_ready,
                self.rank as i32,
                self.wsl.max_gen_steps as i32,
                stream,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_one_tp_decode_layer(
        be: &CudaBackend,
        clique: &MultiGpuCommClique,
        rank: usize,
        world_size: usize,
        cfg: &LlmArchConfig,
        sp: &LlmBlockSpec,
        blob_ptr: *const c_void,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        max_seq_len: usize,
        ws: &ManagedWorkspace,
        wsl: &LlmWorkspaceLayout,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let stream = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let h_ptr = ws.ptr_offset(wsl.off_h);
        let qkv_ptr = ws.ptr_offset(wsl.off_qkv);
        let attn_ptr = ws.ptr_offset(wsl.off_attn);
        let gate_up_ptr = ws.ptr_offset(wsl.off_gate_up);
        let tp_part_ptr = ws.ptr_offset(wsl.off_tp_part);
        let (ar_seq, ar_ready, ar_ack) = clique.allreduce_1cta_ptrs(rank);
        let ring_ptrs = clique.ring_ptrs_dev();
        let ring_stride = clique.small_ring_stride_elems() as i32;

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
            ws.ptr_offset(wsl.off_cache_pos) as *const i32,
            cfg.num_q_heads as i32,
            cfg.num_kv_heads as i32,
            cfg.head_dim as i32,
            max_seq_len as i32,
            cfg.rms_norm_eps,
            0,
            stream,
        );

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
            ws.ptr_offset(wsl.off_cache_pos) as *const i32,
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
                ws.ptr_offset(wsl.off_cache_pos) as *const i32,
                attn_ptr,
                max_seq_len as i32,
                cfg.num_q_heads as i32,
                cfg.num_kv_heads as i32,
                cfg.head_dim as i32,
                stream,
            );
        }

        // Row-sharded `o_proj` -> `tp_part_ptr`, then 1-CTA P2P `AllReduce` + `h_ptr` residual!
        exec_linear_gemv_m1(
            be,
            &sp.o_proj,
            blob_ptr,
            attn_ptr,
            InputAct::None,
            std::ptr::null(),
            0.0,
            std::ptr::null_mut(),
            tp_part_ptr,
            scratch,
        )?;
        dk_mgpu_allreduce_1cta_bf16(
            tp_part_ptr,
            h_ptr,
            h_ptr,
            ring_ptrs.as_ptr(),
            ar_seq,
            ar_ready,
            ar_ack,
            rank as i32,
            world_size as i32,
            ring_stride,
            cfg.hidden_size as i32,
            stream,
        );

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

        // Row-sharded `down_proj` -> `tp_part_ptr`, then 1-CTA P2P `AllReduce` + `h_ptr` residual!
        exec_linear_gemv_m1(
            be,
            &sp.down_proj,
            blob_ptr,
            gate_up_ptr,
            InputAct::SwiGlu,
            std::ptr::null(),
            0.0,
            std::ptr::null_mut(),
            tp_part_ptr,
            scratch,
        )?;
        dk_mgpu_allreduce_1cta_bf16(
            tp_part_ptr,
            h_ptr,
            h_ptr,
            ring_ptrs.as_ptr(),
            ar_seq,
            ar_ready,
            ar_ack,
            rank as i32,
            world_size as i32,
            ring_stride,
            cfg.hidden_size as i32,
            stream,
        );
        Ok(())
    }

    fn run_generate(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
        sync_barrier: &std::sync::Barrier,
    ) -> Result<Option<(Vec<i32>, f64, f64, f64, bool, usize)>> {
        let out = self.run_generate_in_scratch(prompt_ids, sampling, sync_barrier);
        self.leave_scratch_idle();
        out
    }

    fn run_generate_in_scratch(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
        sync_barrier: &std::sync::Barrier,
    ) -> Result<Option<(Vec<i32>, f64, f64, f64, bool, usize)>> {
        self.backend.bind_thread();
        let p_len = prompt_ids.len();
        let max_new = sampling.max_new_tokens;
        let stream = self.backend.compute_stream();
        let q_dim = self.local_cfg.num_q_heads * self.local_cfg.head_dim;
        let kv_dim = self.local_cfg.num_kv_heads * self.local_cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;

        // Mapping the scratch and placing the head can fail; they are inside what the other
        // ranks wait for, so a rank that fails here still meets them at the barrier.
        let pre_res = (|| -> Result<(bool, HeadPartHold, LinearScratch)> {
            self.take_scratch()?;
            let head = self.head.hold(&self.streamer)?;
            let scratch = self.scratch();
            // Prewarm prefill GEMMs for `p_len` outside graph capture
            if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
                let sp0 = &self.specs[0];
                let b0 = dummy_blob as *const u8;
                unsafe {
                    prewarm_linear_exec(
                        &self.backend,
                        &sp0.qkv,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_h),
                        p_len,
                        DType::BF16,
                        InputAct::RmsNorm,
                        b0.add(sp0.in_norm_off) as *const c_void,
                        self.ws.ptr_offset(self.wsl.off_qkv),
                        &scratch,
                    )?;
                    prewarm_linear_exec(
                        &self.backend,
                        &sp0.o_proj,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_attn),
                        p_len,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        self.clique.large_rank_ptr(self.rank),
                        &scratch,
                    )?;
                    prewarm_linear_exec(
                        &self.backend,
                        &sp0.gate_up,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_h),
                        p_len,
                        DType::BF16,
                        InputAct::RmsNorm,
                        b0.add(sp0.post_norm_off) as *const c_void,
                        self.ws.ptr_offset(self.wsl.off_gate_up),
                        &scratch,
                    )?;
                    prewarm_linear_exec(
                        &self.backend,
                        &sp0.down_proj,
                        dummy_blob,
                        self.ws.ptr_offset(self.wsl.off_gate_up),
                        p_len,
                        DType::BF16,
                        InputAct::SwiGlu,
                        std::ptr::null(),
                        self.clique.large_rank_ptr(self.rank),
                        &scratch,
                    )?;
                    if let Some((_, lm_sp, _)) = &self.head.lm_head {
                        let _ = prewarm_linear(&self.backend, lm_sp, 1);
                    }
                }
            }

            if !self.backend.is_capturing_graph()
                && self.streamer.govern_before_pointer_snapshot(64 << 20)? > 0
            {
                self.cached_decode_graph = None;
            }
            let resident_ptrs = self.streamer.all_resident_ptrs();
            let whole_model_graph = resident_ptrs.is_some();
            if !whole_model_graph {
                self.cached_decode_graph = None;
            }
            if let Some(ref ptrs) = resident_ptrs {
                let g_key = decode_graph_key(
                    sampling,
                    ptrs,
                    &[
                        head.embed as usize,
                        head.lm_head as usize,
                        self.ws.ptr_offset(0) as usize,
                        self.kv_cache_gpu.ptr_offset(0) as usize,
                    ],
                );
                if self.cached_decode_graph.as_ref().map(|(k, _)| k) != Some(&g_key) {
                    self.backend.sync_all()?;
                    self.backend.begin_graph_capture()?;
                    unsafe {
                        self.emit_embed(&head, self.ws.ptr_offset(self.wsl.off_cur_tok) as *const i32, 1);
                        for (bi, &blob_ptr) in ptrs.iter().enumerate() {
                            let (kc, vc) = self.layer_kv_ptrs(bi);
                            Self::exec_one_tp_decode_layer(
                                &self.backend,
                                &self.clique,
                                self.rank,
                                self.world_size,
                                &self.local_cfg,
                                &self.specs[bi],
                                blob_ptr,
                                kc,
                                vc,
                                self.wsl.max_seq_len,
                                &self.ws,
                                &self.wsl,
                                &scratch,
                            )?;
                        }
                        self.emit_rank0_lm_head_and_bcast(
                            &head,
                            self.ws.ptr_offset(self.wsl.off_h),
                            sampling,
                            &scratch,
                        )?;
                    }
                    let graph = self.backend.end_graph_capture()?;
                    self.cached_decode_graph = Some((g_key, graph));
                }
            }
            self.backend.sync_all()?;
            Ok((whole_model_graph, head, scratch))
        })();
        if pre_res.is_err() {
            self.clique.mark_rank_failed(self.rank);
        }
        sync_barrier.wait();
        let (whole_model_graph, head, scratch) = pre_res?;
        if self.clique.any_rank_failed() {
            bail!("Peer TP rank failed during prewarm / CUgraph capture");
        }

        // Stage 1: Batched TP Prefill
        let t_wall0 = Instant::now();
        self.ws
            .upload_slice(self.wsl.off_prompt_ids, prompt_ids, stream)?;
        self.ws
            .upload_slice(self.wsl.off_step_idx, &[0i32], stream)?;
        self.ws
            .upload_slice(self.wsl.off_cache_pos, &[(p_len as i32) - 1], stream)?;
        self.ws.upload_slice(
            self.wsl.off_rng_state,
            &[sampling.seed ^ 0x9e37_79b9_7f4a_7c15u64],
            stream,
        )?;
        unsafe {
            self.emit_embed(
                &head,
                self.ws.ptr_offset(self.wsl.off_prompt_ids) as *const i32,
                p_len,
            );
        }

        let cfg_ref = &self.local_cfg;
        let specs_ref = &self.specs;
        let ws_ref = &self.ws;
        let wsl_ref = &self.wsl;
        let kv_ref = &self.kv_cache_gpu;
        let kv_stride_elems = self.layer_kv_stride_elems;
        let clique_ref = &self.clique;
        let rank = self.rank;
        let world_size = self.world_size;

        self.streamer.run_all(None, |bi, blob_ptr, be| unsafe {
            let sp = &specs_ref[bi];
            let s_ptr = be.compute_stream();
            let base_u8 = blob_ptr as *const u8;
            let h_ptr = ws_ref.ptr_offset(wsl_ref.off_h);
            let qkv_ptr = ws_ref.ptr_offset(wsl_ref.off_qkv);
            let attn_ptr = ws_ref.ptr_offset(wsl_ref.off_attn);
            let gate_up_ptr = ws_ref.ptr_offset(wsl_ref.off_gate_up);
            let my_large = clique_ref.large_rank_ptr(rank);
            let (bar_seq, bar_ready) = clique_ref.barrier_ptrs(rank);
            let sc = LinearScratch {
                q_act_i8: ws_ref.ptr_offset(wsl_ref.off_qi8) as *mut i8,
                row_scales: ws_ref.ptr_offset(wsl_ref.off_rsc) as *mut f32,
                c_i32: ws_ref.ptr_offset(wsl_ref.off_ci32) as *mut i32,
                act_buf: ws_ref.ptr_offset(wsl_ref.off_act),
            };

            exec_linear(
                be,
                &sp.qkv,
                blob_ptr,
                h_ptr,
                p_len,
                DType::BF16,
                InputAct::RmsNorm,
                base_u8.add(sp.in_norm_off) as *const c_void,
                cfg_ref.rms_norm_eps,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                qkv_ptr,
                &sc,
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
                ws_ref.ptr_offset(wsl_ref.off_cos) as *const f32,
                ws_ref.ptr_offset(wsl_ref.off_sin) as *const f32,
                p_len as i64,
                cfg_ref.num_q_heads as i32,
                cfg_ref.num_kv_heads as i32,
                cfg_ref.head_dim as i32,
                cfg_ref.head_dim as i32,
                cfg_ref.rms_norm_eps,
                0,
                s_ptr,
            );

            let layer_bytes = 2 * kv_stride_elems * 2;
            let kc_ptr = kv_ref.ptr_offset(bi * layer_bytes);
            let vc_ptr = kv_ref.ptr_offset(bi * layer_bytes + kv_stride_elems * 2);
            dk_kv_cache_write_prefill_bf16(
                k_ptr,
                v_ptr,
                qkv_dim as i64,
                kc_ptr,
                vc_ptr,
                0,
                p_len as i32,
                kv_dim as i32,
                s_ptr,
            );

            flash_attn_bf16_checked(
                q_ptr,
                p_len * qkv_dim,
                qkv_dim,
                k_ptr,
                p_len * qkv_dim,
                qkv_dim,
                v_ptr,
                p_len * qkv_dim,
                qkv_dim,
                attn_ptr,
                1,
                p_len,
                p_len,
                cfg_ref.num_q_heads,
                cfg_ref.num_kv_heads,
                cfg_ref.head_dim,
                true,
                s_ptr,
            )?;

            exec_linear(
                be,
                &sp.o_proj,
                blob_ptr,
                attn_ptr,
                p_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                my_large,
                &sc,
            )?;
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, s_ptr);
            dk_mgpu_reduce_peers_bf16(
                clique_ref.large_ptrs_dev().as_ptr(),
                h_ptr,
                h_ptr,
                world_size as i32,
                (p_len * cfg_ref.hidden_size) as i64,
                s_ptr,
            );
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, s_ptr);

            exec_linear(
                be,
                &sp.gate_up,
                blob_ptr,
                h_ptr,
                p_len,
                DType::BF16,
                InputAct::RmsNorm,
                base_u8.add(sp.post_norm_off) as *const c_void,
                cfg_ref.rms_norm_eps,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                gate_up_ptr,
                &sc,
            )?;

            exec_linear(
                be,
                &sp.down_proj,
                blob_ptr,
                gate_up_ptr,
                p_len,
                DType::BF16,
                InputAct::SwiGlu,
                std::ptr::null(),
                0.0,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                my_large,
                &sc,
            )?;
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, s_ptr);
            dk_mgpu_reduce_peers_bf16(
                clique_ref.large_ptrs_dev().as_ptr(),
                h_ptr,
                h_ptr,
                world_size as i32,
                (p_len * cfg_ref.hidden_size) as i64,
                s_ptr,
            );
            dk_mgpu_system_barrier(bar_seq, bar_ready, rank as i32, world_size as i32, s_ptr);
            Ok(())
        })?;

        unsafe {
            let last_h = (self.ws.ptr_offset(self.wsl.off_h) as *const u8)
                .add((p_len - 1) * self.local_cfg.hidden_size * 2)
                as *const c_void;
            self.emit_rank0_lm_head_and_bcast(&head, last_h, sampling, &scratch)?;
        }
        self.backend.sync_compute()?;
        sync_barrier.wait();
        let prefill_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        // Stage 2: Synchronized Whole-Model `CUgraph` TP Decode!
        let decode_steps = max_new.saturating_sub(1);
        let t_dec0 = Instant::now();
        if decode_steps > 0 {
            if let Some((_, ref graph)) = self.cached_decode_graph {
                for _ in 0..decode_steps {
                    self.backend.launch_graph(graph)?;
                }
            } else {
                let max_seq = self.wsl.max_seq_len;
                for _ in 0..decode_steps {
                    unsafe {
                        self.emit_embed(&head, self.ws.ptr_offset(self.wsl.off_cur_tok) as *const i32, 1);
                    }
                    let cfg_r = &self.local_cfg;
                    let sp_r = &self.specs;
                    let ws_r = &self.ws;
                    let wsl_r = &self.wsl;
                    let kv_r = &self.kv_cache_gpu;
                    let kv_se = self.layer_kv_stride_elems;
                    let cl_r = &self.clique;
                    self.streamer
                        .run_all(Some(0xDEC0_DE02), |bi, blob_ptr, be| unsafe {
                            let layer_bytes = 2 * kv_se * 2;
                            let kc = kv_r.ptr_offset(bi * layer_bytes);
                            let vc = kv_r.ptr_offset(bi * layer_bytes + kv_se * 2);
                            let sc = LinearScratch {
                                q_act_i8: ws_r.ptr_offset(wsl_r.off_qi8) as *mut i8,
                                row_scales: ws_r.ptr_offset(wsl_r.off_rsc) as *mut f32,
                                c_i32: ws_r.ptr_offset(wsl_r.off_ci32) as *mut i32,
                                act_buf: ws_r.ptr_offset(wsl_r.off_act),
                            };
                            Self::exec_one_tp_decode_layer(
                                be, cl_r, rank, world_size, cfg_r, &sp_r[bi], blob_ptr, kc, vc,
                                max_seq, ws_r, wsl_r, &sc,
                            )
                        })?;
                    unsafe {
                        self.emit_rank0_lm_head_and_bcast(
                            &head,
                            self.ws.ptr_offset(self.wsl.off_h),
                            sampling,
                            &scratch,
                        )?;
                    }
                }
            }
        }
        self.backend.sync_compute()?;
        sync_barrier.wait();
        let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let total_gen_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        if self.rank == 0 {
            let gen_ids = self.ws.download_vec::<i32>(self.wsl.off_gen_ids, max_new)?;
            Ok(Some((
                gen_ids,
                prefill_ms,
                decode_ms,
                total_gen_ms,
                whole_model_graph,
                self.streamer.num_resident(),
            )))
        } else {
            Ok(None)
        }
    }
}

enum TpWorkerCmd {
    Generate {
        prompt_ids: Arc<Vec<i32>>,
        sampling: LlmSamplingParams,
        barrier: Arc<std::sync::Barrier>,
        reply_rank0:
            Option<std::sync::mpsc::Sender<Result<(Vec<i32>, f64, f64, f64, bool, usize)>>>,
        reply_other: Option<std::sync::mpsc::Sender<Result<()>>>,
    },
    Shutdown,
}

enum MultiGpuLlmBackend {
    TensorParallel {
        senders: Vec<std::sync::mpsc::Sender<TpWorkerCmd>>,
        handles: Vec<std::thread::JoinHandle<()>>,
    },
    PipelineParallel {
        clique: Arc<MultiGpuCommClique>,
        stages: Vec<Qwen3LlmModel>,
    },
}

/// Multi-GPU Autoregressive LLM Engine supporting both:
/// - **`LlmParallelMode::TensorParallel` (`TP = 2, 4`)**: Per-rank whole-model `CUgraph` decode with
///   1-CTA P2P `dk_mgpu_allreduce_1cta_bf16` multiplying effective HBM decode bandwidth across GPUs!
/// - **`LlmParallelMode::PipelineParallel` (`PP = 2..=8`)**: Contiguous layer range partitioning with
///   asynchronous P2P stream event chaining (`0` CPU sync per token, fits 32B-72B models across heterogeneous rigs).
pub struct Qwen3MultiGpuEngine {
    mode: LlmParallelMode,
    world_size: usize,
    cfg: LlmArchConfig,
    max_prefill: usize,
    max_seq_len: usize,
    load_s: f64,
    inner: MultiGpuLlmBackend,
}

impl Qwen3MultiGpuEngine {
    pub fn load(
        num_gpus: usize,
        per_gpu_budget_bytes: usize,
        mode: LlmParallelMode,
        ckpt_path: impl AsRef<Path>,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        let t0 = Instant::now();
        if num_gpus == 0 {
            bail!("Qwen3MultiGpuEngine requires num_gpus >= 1");
        }
        let ckpt_buf = ckpt_path.as_ref().to_path_buf();
        let st_probe = SafetensorsFile::open(&ckpt_buf)?;
        let cfg = detect_llm_arch(&st_probe, opts)?;
        drop(st_probe);

        let max_seq_len = opts.max_seq_len.max(256);
        let max_prefill = opts.max_prefill_len.max(64).min(max_seq_len);
        let large_cap = (max_prefill * cfg.hidden_size * 2 + (4 << 20)).max(16 << 20);

        let avail = CudaBackend::device_count();
        if avail < num_gpus {
            bail!("Qwen3MultiGpuEngine requested {num_gpus} GPUs, only {avail} visible");
        }
        let mut backends = Vec::with_capacity(num_gpus);
        for ord in 0..num_gpus {
            backends.push(CudaBackend::new_on_device(ord, per_gpu_budget_bytes)?);
        }
        let clique = MultiGpuCommClique::new(backends, cfg.hidden_size.max(8192), large_cap)?;

        match mode {
            LlmParallelMode::TensorParallel => {
                if cfg.num_q_heads % num_gpus != 0
                    || cfg.num_kv_heads % num_gpus != 0
                    || cfg.intermediate_size % num_gpus != 0
                {
                    bail!(
                        "TP={num_gpus} requires q_heads ({}), kv_heads ({}), intermediate ({}) divisible by {num_gpus}",
                        cfg.num_q_heads,
                        cfg.num_kv_heads,
                        cfg.intermediate_size
                    );
                }
                let mut senders = Vec::with_capacity(num_gpus);
                let mut handles = Vec::with_capacity(num_gpus);
                let (ready_tx, ready_rx) = std::sync::mpsc::channel::<(usize, Result<usize>)>();

                for rank in 0..num_gpus {
                    let (tx, rx) = std::sync::mpsc::channel::<TpWorkerCmd>();
                    let r_tx = ready_tx.clone();
                    let cl_clone = Arc::clone(&clique);
                    let cfg_clone = cfg.clone();
                    let ckpt_clone = ckpt_buf.clone();
                    let handle = std::thread::Builder::new()
                        .name(format!("dk-llm-tp-{rank}"))
                        .spawn(move || {
                            let init = (|| -> Result<TpRankWorkerState> {
                                let be = Arc::clone(cl_clone.backend(rank));
                                be.bind_thread();
                                let st = SafetensorsFile::open(&ckpt_clone)?;
                                let mut local_cfg = cfg_clone.clone();
                                local_cfg.num_q_heads /= num_gpus;
                                local_cfg.num_kv_heads /= num_gpus;
                                local_cfg.intermediate_size /= num_gpus;

                                let (head, stem) = LlmHeadPart::build(
                                    &be,
                                    &ckpt_clone,
                                    &st,
                                    &cfg_clone,
                                    true,
                                    rank == 0,
                                )?;

                                let layer_kv_stride_elems =
                                    max_seq_len * local_cfg.num_kv_heads * local_cfg.head_dim;
                                let kv_total_bytes =
                                    local_cfg.num_layers * 2 * layer_kv_stride_elems * 2;
                                let mut kv_cache_gpu = ManagedWorkspace::new(&be);
                                kv_cache_gpu.fit(kv_total_bytes)?;
                                kv_cache_gpu.zero_async(be.compute_stream())?;

                                let wsl = LlmWorkspaceLayout::plan(
                                    &local_cfg,
                                    max_prefill,
                                    max_seq_len,
                                    max_seq_len,
                                    1,
                                );
                                let mut ws = ManagedWorkspace::new(&be);
                                ws.fit(wsl.total_bytes)?;
                                ws.zero_async(be.compute_stream())?;

                                let (cos_tab, sin_tab) = build_rope_tables_1d(
                                    max_seq_len,
                                    local_cfg.head_dim,
                                    local_cfg.rope_theta,
                                );
                                ws.upload_slice(wsl.off_cos, &cos_tab, be.compute_stream())?;
                                ws.upload_slice(wsl.off_sin, &sin_tab, be.compute_stream())?;

                                let q_dim = local_cfg.num_q_heads * local_cfg.head_dim;
                                let kv_dim = local_cfg.num_kv_heads * local_cfg.head_dim;
                                let mut block_caps = Vec::with_capacity(local_cfg.num_layers);
                                for bi in 0..local_cfg.num_layers {
                                    let lp = format!("{}layers.{bi}", cfg_clone.key_prefix);
                                    let full_lb = estimate_packed_linear_bytes(
                                        &st,
                                        &format!("{lp}.self_attn.q_proj"),
                                        DType::BF16,
                                    )? + estimate_packed_linear_bytes(
                                        &st,
                                        &format!("{lp}.self_attn.k_proj"),
                                        DType::BF16,
                                    )? + estimate_packed_linear_bytes(
                                        &st,
                                        &format!("{lp}.self_attn.v_proj"),
                                        DType::BF16,
                                    )? + estimate_packed_linear_bytes(
                                        &st,
                                        &format!("{lp}.self_attn.o_proj"),
                                        DType::BF16,
                                    )? + estimate_packed_linear_bytes(
                                        &st,
                                        &format!("{lp}.mlp.gate_proj"),
                                        DType::BF16,
                                    )? + estimate_packed_linear_bytes(
                                        &st,
                                        &format!("{lp}.mlp.up_proj"),
                                        DType::BF16,
                                    )? + estimate_packed_linear_bytes(
                                        &st,
                                        &format!("{lp}.mlp.down_proj"),
                                        DType::BF16,
                                    )?;
                                    block_caps.push(full_lb / num_gpus + (3 << 20));
                                }

                                // Built from the checkpoint by path, so a block given back
                                // when host memory runs short is packed again from the file.
                                let (specs, mut streamer) = {
                                    let cfg = cfg_clone.clone();
                                    BlockStreamer::build_streaming_from_checkpoint(
                                        &be,
                                        &ckpt_clone,
                                        &format!("qwen3_llm.tp{rank}of{num_gpus}.layers"),
                                        &block_caps,
                                        16 << 20,
                                        move |st, bi, sw| {
                                            let tp = TpShardConfig {
                                                rank,
                                                world_size: num_gpus,
                                            };
                                            pack_llm_block(st, &cfg, bi, tp, sw)
                                        },
                                    )?
                                };
                                if let Some(stem) = stem {
                                    streamer.attach_stem(stem);
                                }

                                // Prewarm decode GEMV kernels outside CUgraph capture
                                let scratch = LinearScratch {
                                    q_act_i8: ws.ptr_offset(wsl.off_qi8) as *mut i8,
                                    row_scales: ws.ptr_offset(wsl.off_rsc) as *mut f32,
                                    c_i32: ws.ptr_offset(wsl.off_ci32) as *mut i32,
                                    act_buf: ws.ptr_offset(wsl.off_act),
                                };
                                if let Some(dummy_blob) = streamer.any_block_or_slot_ptr() {
                                    let sp0 = &specs[0];
                                    let b0 = dummy_blob as *const u8;
                                    unsafe {
                                        exec_linear_gemv_m1(
                                            &be,
                                            &sp0.qkv,
                                            dummy_blob,
                                            ws.ptr_offset(wsl.off_h),
                                            InputAct::RmsNorm,
                                            b0.add(sp0.in_norm_off) as *const c_void,
                                            local_cfg.rms_norm_eps,
                                            std::ptr::null_mut(),
                                            ws.ptr_offset(wsl.off_qkv),
                                            &scratch,
                                        )?;
                                        exec_linear_gemv_m1(
                                            &be,
                                            &sp0.o_proj,
                                            dummy_blob,
                                            ws.ptr_offset(wsl.off_attn),
                                            InputAct::None,
                                            std::ptr::null(),
                                            0.0,
                                            std::ptr::null_mut(),
                                            ws.ptr_offset(wsl.off_tp_part),
                                            &scratch,
                                        )?;
                                        exec_linear_gemv_m1(
                                            &be,
                                            &sp0.gate_up,
                                            dummy_blob,
                                            ws.ptr_offset(wsl.off_h),
                                            InputAct::RmsNorm,
                                            b0.add(sp0.post_norm_off) as *const c_void,
                                            local_cfg.rms_norm_eps,
                                            std::ptr::null_mut(),
                                            ws.ptr_offset(wsl.off_gate_up),
                                            &scratch,
                                        )?;
                                        exec_linear_gemv_m1(
                                            &be,
                                            &sp0.down_proj,
                                            dummy_blob,
                                            ws.ptr_offset(wsl.off_gate_up),
                                            InputAct::SwiGlu,
                                            std::ptr::null(),
                                            0.0,
                                            std::ptr::null_mut(),
                                            ws.ptr_offset(wsl.off_tp_part),
                                            &scratch,
                                        )?;
                                        let kc0 = kv_cache_gpu.ptr_offset(0);
                                        let vc0 =
                                            kv_cache_gpu.ptr_offset(layer_kv_stride_elems * 2);
                                        let q_ptr = ws.ptr_offset(wsl.off_qkv);
                                        let k_ptr =
                                            (q_ptr as *mut u8).add(q_dim * 2) as *const c_void;
                                        let v_ptr = (q_ptr as *mut u8).add((q_dim + kv_dim) * 2)
                                            as *const c_void;
                                        let _ = dk_fa2_splitkv_decode(
                                            q_ptr,
                                            kc0,
                                            vc0,
                                            (wsl.max_seq_len * kv_dim) as i64,
                                            kv_dim as i64,
                                            local_cfg.head_dim as i64,
                                            k_ptr,
                                            v_ptr,
                                            kv_dim as i64,
                                            kv_dim as i64,
                                            local_cfg.head_dim as i64,
                                            ws.ptr_offset(wsl.off_cache_pos) as *const i32,
                                            ws.ptr_offset(wsl.off_attn),
                                            ws.ptr_offset(wsl.off_splitkv),
                                            1,
                                            wsl.max_seq_len as i32,
                                            local_cfg.num_q_heads as i32,
                                            local_cfg.num_kv_heads as i32,
                                            local_cfg.head_dim as i32,
                                            0,
                                            1,
                                            be.compute_stream(),
                                        );
                                    }
                                }
                                be.sync_all()?;
                                kv_cache_gpu.leave_idle();
                                ws.leave_idle();

                                Ok(TpRankWorkerState {
                                    rank,
                                    world_size: num_gpus,
                                    clique: cl_clone,
                                    backend: be,
                                    local_cfg,
                                    head,
                                    specs,
                                    streamer,
                                    kv_cache_gpu,
                                    layer_kv_stride_elems,
                                    ws,
                                    wsl,
                                    cached_decode_graph: None,
                                })
                            })();

                            let mut state = match init {
                                Ok(s) => {
                                    let _ = r_tx.send((rank, Ok(s.streamer.num_resident())));
                                    s
                                }
                                Err(e) => {
                                    let _ = r_tx.send((rank, Err(e)));
                                    return;
                                }
                            };

                            while let Ok(cmd) = rx.recv() {
                                match cmd {
                                    TpWorkerCmd::Generate {
                                        prompt_ids,
                                        sampling,
                                        barrier,
                                        reply_rank0,
                                        reply_other,
                                    } => {
                                        let res =
                                            state.run_generate(&prompt_ids, &sampling, &barrier);
                                        match res {
                                            Ok(Some(r0_data)) => {
                                                if let Some(tx0) = reply_rank0 {
                                                    let _ = tx0.send(Ok(r0_data));
                                                }
                                            }
                                            Ok(None) => {
                                                if let Some(txo) = reply_other {
                                                    let _ = txo.send(Ok(()));
                                                }
                                            }
                                            Err(e) => {
                                                state.clique.mark_rank_failed(rank);
                                                if let Some(tx0) = reply_rank0 {
                                                    let _ = tx0.send(Err(e));
                                                } else if let Some(txo) = reply_other {
                                                    let _ = txo.send(Err(e));
                                                }
                                            }
                                        }
                                    }
                                    TpWorkerCmd::Shutdown => break,
                                }
                            }
                        })?;
                    senders.push(tx);
                    handles.push(handle);
                }
                drop(ready_tx);

                let mut init_err: Option<anyhow::Error> = None;
                for _ in 0..num_gpus {
                    match ready_rx.recv() {
                        Ok((_, Ok(_))) => {}
                        Ok((r, Err(e))) => {
                            if init_err.is_none() {
                                init_err = Some(e.context(format!("TP rank {r} load failed")));
                            }
                        }
                        Err(e) => {
                            if init_err.is_none() {
                                init_err = Some(anyhow::anyhow!("TP worker closed: {e}"));
                            }
                        }
                    }
                }
                if let Some(err) = init_err {
                    for tx in &senders {
                        let _ = tx.send(TpWorkerCmd::Shutdown);
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(err);
                }

                Ok(Self {
                    mode,
                    world_size: num_gpus,
                    cfg,
                    max_prefill,
                    max_seq_len,
                    load_s: t0.elapsed().as_secs_f64(),
                    inner: MultiGpuLlmBackend::TensorParallel {
                        senders,
                        handles,
                    },
                })
            }
            LlmParallelMode::PipelineParallel => {
                if cfg.num_layers < num_gpus {
                    bail!("PP={num_gpus} exceeds total layers {}", cfg.num_layers);
                }
                // The stages load at the same time, each on a thread bound to its device.
                let stage_results: Vec<Result<Qwen3LlmModel>> = std::thread::scope(|s| {
                    let mut jhs = Vec::with_capacity(num_gpus);
                    for rank in 0..num_gpus {
                        let be = Arc::clone(clique.backend(rank));
                        let ckpt = ckpt_buf.as_path();
                        let layers = (rank * cfg.num_layers) / num_gpus
                            ..((rank + 1) * cfg.num_layers) / num_gpus;
                        jhs.push(s.spawn(move || {
                            Qwen3LlmModel::load_part(
                                &be,
                                ckpt,
                                opts,
                                ShardPart::Stage {
                                    index: rank,
                                    of: num_gpus,
                                    layers,
                                },
                            )
                        }));
                    }
                    jhs.into_iter()
                        .map(|jh| jh.join().expect("PP init thread panicked"))
                        .collect()
                });
                let stages = stage_results.into_iter().collect::<Result<Vec<_>>>()?;

                Ok(Self {
                    mode,
                    world_size: num_gpus,
                    cfg,
                    max_prefill,
                    max_seq_len,
                    load_s: t0.elapsed().as_secs_f64(),
                    inner: MultiGpuLlmBackend::PipelineParallel { clique, stages },
                })
            }
        }
    }

    pub fn config(&self) -> &LlmArchConfig {
        &self.cfg
    }

    pub fn mode(&self) -> LlmParallelMode {
        self.mode
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    pub fn generate(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        let senders = match &mut self.inner {
            MultiGpuLlmBackend::PipelineParallel { clique, stages } => {
                let mut out =
                    Qwen3LlmModel::generate_pp_stages(stages, Some(clique.as_ref()), prompt_ids, sampling)?;
                out.load_s = self.load_s;
                return Ok(out);
            }
            MultiGpuLlmBackend::TensorParallel { senders, .. } => senders,
        };
        if prompt_ids.is_empty() {
            bail!("prompt_ids must contain at least 1 token");
        }
        let p_len = prompt_ids.len();
        let max_new = sampling.max_new_tokens;
        if max_new == 0 {
            bail!("max_new_tokens must be >= 1");
        }
        if p_len > self.max_prefill {
            bail!(
                "prompt length {p_len} exceeds max_prefill_len {}",
                self.max_prefill
            );
        }
        if p_len + max_new > self.max_seq_len {
            bail!(
                "prompt ({p_len}) + max_new ({max_new}) exceeds max_seq_len ({})",
                self.max_seq_len
            );
        }

        let decode_steps = max_new.saturating_sub(1);
        let (mut gen_ids, prefill_ms, decode_ms, total_gen_ms, whole_graph, num_res) =
                {
                    let barrier = Arc::new(std::sync::Barrier::new(self.world_size));
                    let p_arc = Arc::new(prompt_ids.to_vec());
                    let (tx0, rx0) = std::sync::mpsc::channel();
                    let mut other_rxs = Vec::with_capacity(self.world_size.saturating_sub(1));

                    for (r, s) in senders.iter().enumerate() {
                        if r == 0 {
                            s.send(TpWorkerCmd::Generate {
                                prompt_ids: Arc::clone(&p_arc),
                                sampling: sampling.clone(),
                                barrier: Arc::clone(&barrier),
                                reply_rank0: Some(tx0.clone()),
                                reply_other: None,
                            })
                            .map_err(|_| anyhow::anyhow!("TP rank 0 disconnected"))?;
                        } else {
                            let (txo, rxo) = std::sync::mpsc::channel();
                            s.send(TpWorkerCmd::Generate {
                                prompt_ids: Arc::clone(&p_arc),
                                sampling: sampling.clone(),
                                barrier: Arc::clone(&barrier),
                                reply_rank0: None,
                                reply_other: Some(txo),
                            })
                            .map_err(|_| anyhow::anyhow!("TP rank {r} disconnected"))?;
                            other_rxs.push(rxo);
                        }
                    }
                    drop(tx0);
                    let r0_res = rx0.recv()?;
                    let mut other_err: Option<anyhow::Error> = None;
                    for rxo in other_rxs {
                        if let Err(e) = rxo.recv()? {
                            if other_err.is_none() {
                                other_err = Some(e);
                            }
                        }
                    }
                    if let Some(e) = other_err {
                        return Err(e);
                    }
                    r0_res?
                };

        if sampling.truncate_at_eos && !sampling.stop_tokens.is_empty() {
            if let Some(pos) = gen_ids
                .iter()
                .position(|t| sampling.stop_tokens.contains(t))
            {
                gen_ids.truncate(pos + 1);
            }
        }
        let prefill_tok_per_s = if prefill_ms > 0.0 {
            (p_len as f64) / (prefill_ms / 1000.0)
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
        let effective_gb_per_s = if decode_ms_per_tok > 0.0 {
            (self.cfg.model_weight_bytes as f64 / 1e9) / (decode_ms_per_tok / 1000.0)
        } else {
            0.0
        };

        Ok(LlmGenerateResult {
            generated_tokens: gen_ids.len(),
            generated_ids: gen_ids,
            prompt_tokens: p_len,
            load_s: self.load_s,
            prefill_ms,
            decode_ms,
            total_gen_ms,
            prefill_tok_per_s,
            decode_tok_per_s,
            decode_ms_per_tok,
            model_weight_bytes: self.cfg.model_weight_bytes,
            effective_gb_per_s,
            whole_model_cuda_graph: whole_graph,
            num_resident_layers: num_res,
        })
    }
}

impl Drop for Qwen3MultiGpuEngine {
    fn drop(&mut self) {
        if let MultiGpuLlmBackend::TensorParallel {
            senders, handles, ..
        } = &mut self.inner
        {
            for tx in senders.iter() {
                let _ = tx.send(TpWorkerCmd::Shutdown);
            }
            for h in handles.drain(..) {
                let _ = h.join();
            }
        }
    }
}
