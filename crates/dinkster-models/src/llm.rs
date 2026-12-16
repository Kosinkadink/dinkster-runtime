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
    estimate_packed_linear_bytes, exec_linear, exec_linear_gemv_m1, pack_combined_linears,
    pack_combined_linears_col_sharded, pack_linear, pack_linear_row_sharded, prewarm_linear,
    prewarm_linear_exec, BlobSink, BlockStreamer, LinearEncoding, LinearScratch,
    LinearSpec, ResidentPtrs,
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
    final_norm_off: usize,
}

impl EmbedTableSpec {
    fn from_linear(lin_sp: &LinearSpec, final_norm_off: usize) -> Result<Self> {
        match &lin_sp.encoding {
            LinearEncoding::Dense { w_off, .. } => Ok(Self {
                w_off: *w_off,
                scale_off: None,
                scale_is_scalar: false,
                is_int8: false,
                is_fp8: false,
                convrot_group_size: 0,
                gguf_type: None,
                final_norm_off,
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
                final_norm_off,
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
                final_norm_off,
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
                final_norm_off,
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
    fn plan(
        cfg: &LlmArchConfig,
        max_prefill: usize,
        max_seq_len: usize,
        max_gen_steps: usize,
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
        let total_bytes = align(off_tp_part + cfg.hidden_size * 2 + 4096);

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

    // Compute exact active LLM parameter bytes across BF16, FP8, INT8, W4A8, NVFP4, and SVDQuant!
    let mut layer_weight_sum = 0usize;
    for li in 0..num_layers {
        let lp = format!("{key_prefix}layers.{li}");
        layer_weight_sum +=
            estimate_packed_linear_bytes(st, &format!("{lp}.self_attn.q_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{lp}.self_attn.k_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{lp}.self_attn.v_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{lp}.self_attn.o_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{lp}.mlp.gate_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{lp}.mlp.up_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(st, &format!("{lp}.mlp.down_proj"), DType::BF16)?
                + (2 * hidden_size + 2 * head_dim) * 2;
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

/// The token embedding and the output head one rank or stage of the multi-GPU engine holds,
/// as blocks of its streamer's stem.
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
                part.embed = Some((block, EmbedTableSpec::from_linear(&matrix, final_norm_off)?));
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

/// The token embedding with the final norm's weight, and the output head, kept at their
/// addresses for one call.
struct HeadHold {
    _hold: ResidentPtrs,
    embed: *const u8,
    lm_head: *const c_void,
}

fn pack_llm_block(
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    bi: usize,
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
    let qkv = pack_combined_linears(
        st,
        &[
            &format!("{pfx}.self_attn.q_proj"),
            &format!("{pfx}.self_attn.k_proj"),
            &format!("{pfx}.self_attn.v_proj"),
        ],
        DType::BF16,
        b,
    )?;
    let o_proj = pack_linear(st, &format!("{pfx}.self_attn.o_proj"), DType::BF16, None, b)?;
    let gate_up = pack_combined_linears(
        st,
        &[
            &format!("{pfx}.mlp.gate_proj"),
            &format!("{pfx}.mlp.up_proj"),
        ],
        DType::BF16,
        b,
    )?;
    let down_proj = pack_linear(st, &format!("{pfx}.mlp.down_proj"), DType::BF16, None, b)?;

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

pub struct Qwen3LlmModel {
    backend: Arc<CudaBackend>,
    cfg: LlmArchConfig,
    embed_spec: EmbedTableSpec,
    lm_head_spec: LinearSpec,
    specs: Vec<LlmBlockSpec>,
    /// The layers, with the embedding and output head attached as its stem (`hold_head`).
    streamer: BlockStreamer,
    /// `[num_layers, 2, max_seq_len, num_kv_heads, head_dim]` BF16. Like `ws`, mapped while
    /// a call runs (`take_scratch`) and idle between calls, when it goes to whoever asks
    /// for device memory.
    kv_cache_gpu: ManagedWorkspace,
    layer_kv_stride_elems: usize,
    ws: ManagedWorkspace,
    wsl: LlmWorkspaceLayout,
    cached_decode_graph: Option<(DecodeGraphKey, CudaGraph)>,
    ev_prefill_start: GpuEvent,
    ev_prefill_end: GpuEvent,
    ev_decode_end: GpuEvent,
    load_s: f64,
}

impl Qwen3LlmModel {
    pub fn load(
        backend: &Arc<CudaBackend>,
        ckpt_path: impl AsRef<Path>,
        opts: &LlmLoadOptions,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let st = SafetensorsFile::open(ckpt_path.as_ref())?;
        let cfg = detect_llm_arch(&st, opts)?;
        let max_seq_len = opts.max_seq_len.max(256);
        let max_prefill = opts.max_prefill_len.max(64).min(max_seq_len);
        let max_gen_steps = max_seq_len;

        // 1. The token embedding with the final norm, and the output head when it is a matrix
        //    of its own, are blocks of a streamer of their own: weights the memory system
        //    places like the layers', and on a backend that computes in host memory the one
        //    copy of them.
        let head_blocks: &[usize] = if cfg.tie_word_embeddings { &[0] } else { &[0, 1] };
        let (head_specs, head) =
            build_llm_head_streamer(backend, ckpt_path.as_ref(), &st, &cfg, head_blocks)?;
        let mut head_specs = head_specs.into_iter();
        let (embed_lin, final_norm_off) = head_specs.next().context("no embedding block")?;
        let embed_spec = EmbedTableSpec::from_linear(&embed_lin, final_norm_off)?;
        let lm_head_spec = match head_specs.next() {
            Some((lm_head, _)) => lm_head,
            None => embed_lin,
        };

        // 3. The KV cache and the workspace are planned here and mapped by `take_scratch`.
        let layer_kv_stride_elems = max_seq_len * cfg.num_kv_heads * cfg.head_dim;
        let kv_cache_gpu = ManagedWorkspace::new(backend);
        let wsl = LlmWorkspaceLayout::plan(&cfg, max_prefill, max_seq_len, max_gen_steps);
        let ws = ManagedWorkspace::new(backend);

        // 4. Stream-pack all `num_layers` Transformer blocks into VMM using exact per-layer quantized byte bounds!
        let mut block_caps = Vec::with_capacity(cfg.num_layers);
        for bi in 0..cfg.num_layers {
            let lp = format!("{}layers.{bi}", cfg.key_prefix);
            let lb =
                estimate_packed_linear_bytes(&st, &format!("{lp}.self_attn.q_proj"), DType::BF16)?
                    + estimate_packed_linear_bytes(
                        &st,
                        &format!("{lp}.self_attn.k_proj"),
                        DType::BF16,
                    )?
                    + estimate_packed_linear_bytes(
                        &st,
                        &format!("{lp}.self_attn.v_proj"),
                        DType::BF16,
                    )?
                    + estimate_packed_linear_bytes(
                        &st,
                        &format!("{lp}.self_attn.o_proj"),
                        DType::BF16,
                    )?
                    + estimate_packed_linear_bytes(
                        &st,
                        &format!("{lp}.mlp.gate_proj"),
                        DType::BF16,
                    )?
                    + estimate_packed_linear_bytes(&st, &format!("{lp}.mlp.up_proj"), DType::BF16)?
                    + estimate_packed_linear_bytes(
                        &st,
                        &format!("{lp}.mlp.down_proj"),
                        DType::BF16,
                    )?;
            block_caps.push(lb + (2 << 20));
        }

        let (specs, mut streamer) = {
            let cfg = cfg.clone();
            BlockStreamer::build_streaming_from_checkpoint(
                backend,
                ckpt_path.as_ref(),
                "qwen3_llm.layers",
                &block_caps,
                16 << 20,
                move |st, bi, sw| pack_llm_block(st, &cfg, bi, sw),
            )
        }
        .context("Failed to stream-build LLM transformer blocks")?;
        streamer.attach_stem(head);

        let ev_prefill_start = GpuEvent::new()?;
        let ev_prefill_end = GpuEvent::new()?;
        let ev_decode_end = GpuEvent::new()?;

        let mut model = Self {
            backend: Arc::clone(backend),
            cfg,
            embed_spec,
            lm_head_spec,
            specs,
            streamer,
            kv_cache_gpu,
            layer_kv_stride_elems,
            ws,
            wsl,
            cached_decode_graph: None,
            ev_prefill_start,
            ev_prefill_end,
            ev_decode_end,
            load_s: 0.0,
        };
        model.take_scratch()?;
        // Tokens are gathered without a result to check, so a backend that cannot gather this
        // table's encoding is found out here, on the zeroed current-token slot.
        let head = model.hold_head()?;
        let gathers = unsafe {
            model.embed_spec.launch_gather(
                head.embed,
                model.ws.ptr_offset(model.wsl.off_cur_tok) as *const i32,
                model.ws.ptr_offset(model.wsl.off_h),
                1,
                model.cfg.vocab_size,
                model.cfg.hidden_size,
                backend.compute_stream(),
            )
        };
        if !gathers {
            bail!(
                "the {} backend cannot gather token embeddings stored as this checkpoint stores them",
                backend.kind().as_str()
            );
        }
        model.prewarm_decode_kernels(&head)?;
        model.backend.sync_all()?;
        drop(head);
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
        let kv_bytes = self.cfg.num_layers * 2 * self.layer_kv_stride_elems * 2;
        let kv_replaced = self.kv_cache_gpu.fit(kv_bytes)?;
        if kv_replaced {
            self.kv_cache_gpu.zero_async(stream)?;
        }
        let ws_replaced = self.ws.fit(self.wsl.total_bytes)?;
        if ws_replaced {
            self.ws.zero_async(stream)?;
            let (cos_tab, sin_tab) = build_rope_tables_1d(
                self.wsl.max_seq_len,
                self.cfg.head_dim,
                self.cfg.rope_theta,
            );
            self.ws.upload_slice(self.wsl.off_cos, &cos_tab, stream)?;
            self.ws.upload_slice(self.wsl.off_sin, &sin_tab, stream)?;
        }
        if kv_replaced || ws_replaced {
            // A decode graph holds the addresses it was captured with.
            self.cached_decode_graph = None;
        }
        Ok(())
    }

    fn leave_scratch_idle(&mut self) {
        self.kv_cache_gpu.leave_idle();
        self.ws.leave_idle();
    }

    pub fn config(&self) -> &LlmArchConfig {
        &self.cfg
    }

    pub fn num_resident_layers(&self) -> usize {
        self.streamer.num_resident()
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_s
    }

    /// The logits the most recent token of the last `generate` call was sampled from, widened
    /// to FP32. After a call with `max_new_tokens == 1` these are the logits of the token that
    /// follows the prompt.
    ///
    /// Fails when the workspace was given to another user of the device since that call.
    pub fn last_logits_f32(&mut self) -> Result<Vec<f32>> {
        if !self.ws.take_active() {
            bail!("the logits of the last call went with the workspace, which was given back since");
        }
        let bits = self
            .ws
            .download_vec::<u16>(self.wsl.off_logits, self.cfg.vocab_size);
        self.ws.leave_idle();
        Ok(bits?
            .into_iter()
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect())
    }

    /// Brings the token embedding and the output head to where the backend reads them and
    /// keeps them there while the returned value lives.
    fn hold_head(&self) -> Result<HeadHold> {
        let hold = self
            .streamer
            .hold_stem()?
            .context("the language model has no embedding block")?;
        let lm_head = if self.cfg.tie_word_embeddings {
            hold[0]
        } else {
            hold[1]
        };
        Ok(HeadHold {
            embed: hold[0] as *const u8,
            lm_head,
            _hold: hold,
        })
    }

    #[inline]
    fn layer_kv_ptrs(&self, layer_idx: usize) -> (*mut c_void, *mut c_void) {
        let layer_bytes = 2 * self.layer_kv_stride_elems * 2;
        let half_bytes = self.layer_kv_stride_elems * 2;
        let k_ptr = self.kv_cache_gpu.ptr_offset(layer_idx * layer_bytes);
        let v_ptr = self
            .kv_cache_gpu
            .ptr_offset(layer_idx * layer_bytes + half_bytes);
        (k_ptr, v_ptr)
    }

    fn scratch(&self) -> LinearScratch {
        LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        }
    }

    /// Prewarms all `M = 1` GEMV, Split-KV FlashDecode, and CuTe FA2 kernel attributes outside `CUgraph` capture!
    fn prewarm_decode_kernels(&self, head: &HeadHold) -> Result<()> {
        let scratch = self.scratch();
        if let Some(dummy_blob) = self.streamer.any_block_or_slot_ptr() {
            let sp = &self.specs[0];
            let base_u8 = dummy_blob as *const u8;
            unsafe {
                exec_linear_gemv_m1(
                    &self.backend,
                    &sp.qkv,
                    dummy_blob,
                    self.ws.ptr_offset(self.wsl.off_h),
                    InputAct::RmsNorm,
                    base_u8.add(sp.in_norm_off) as *const c_void,
                    self.cfg.rms_norm_eps,
                    std::ptr::null_mut(),
                    self.ws.ptr_offset(self.wsl.off_qkv),
                    &scratch,
                )?;
                exec_linear_gemv_m1(
                    &self.backend,
                    &sp.o_proj,
                    dummy_blob,
                    self.ws.ptr_offset(self.wsl.off_attn),
                    InputAct::None,
                    std::ptr::null(),
                    0.0,
                    self.ws.ptr_offset(self.wsl.off_h),
                    self.ws.ptr_offset(self.wsl.off_h),
                    &scratch,
                )?;
                exec_linear_gemv_m1(
                    &self.backend,
                    &sp.gate_up,
                    dummy_blob,
                    self.ws.ptr_offset(self.wsl.off_h),
                    InputAct::RmsNorm,
                    base_u8.add(sp.post_norm_off) as *const c_void,
                    self.cfg.rms_norm_eps,
                    std::ptr::null_mut(),
                    self.ws.ptr_offset(self.wsl.off_gate_up),
                    &scratch,
                )?;
                exec_linear_gemv_m1(
                    &self.backend,
                    &sp.down_proj,
                    dummy_blob,
                    self.ws.ptr_offset(self.wsl.off_gate_up),
                    InputAct::SwiGlu,
                    std::ptr::null(),
                    0.0,
                    self.ws.ptr_offset(self.wsl.off_h),
                    self.ws.ptr_offset(self.wsl.off_h),
                    &scratch,
                )?;

                let (kc0, vc0) = self.layer_kv_ptrs(0);
                let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
                let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                let q_ptr = self.ws.ptr_offset(self.wsl.off_qkv);
                let k_ptr = (q_ptr as *mut u8).add(q_dim * 2) as *const c_void;
                let v_ptr = (q_ptr as *mut u8).add((q_dim + kv_dim) * 2) as *const c_void;
                let _ = dk_fa2_splitkv_decode(
                    q_ptr,
                    kc0,
                    vc0,
                    (self.wsl.max_seq_len * kv_dim) as i64,
                    kv_dim as i64,
                    self.cfg.head_dim as i64,
                    k_ptr,
                    v_ptr,
                    kv_dim as i64,
                    kv_dim as i64,
                    self.cfg.head_dim as i64,
                    self.ws.ptr_offset(self.wsl.off_cache_pos) as *const i32,
                    self.ws.ptr_offset(self.wsl.off_attn),
                    self.ws.ptr_offset(self.wsl.off_splitkv),
                    1,
                    self.wsl.max_seq_len as i32,
                    self.cfg.num_q_heads as i32,
                    self.cfg.num_kv_heads as i32,
                    self.cfg.head_dim as i32,
                    0,
                    1,
                    self.backend.compute_stream(),
                );
            }
        }
        unsafe {
            let fn_ptr = head.embed.add(self.embed_spec.final_norm_off) as *const c_void;
            exec_linear_gemv_m1(
                &self.backend,
                &self.lm_head_spec,
                head.lm_head,
                self.ws.ptr_offset(self.wsl.off_h),
                InputAct::RmsNorm,
                fn_ptr,
                self.cfg.rms_norm_eps,
                std::ptr::null_mut(),
                self.ws.ptr_offset(self.wsl.off_logits),
                &scratch,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_one_decode_layer(
        be: &CudaBackend,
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

        // 1. Fused `RMSNorm + QKV GEMV` (`M = 1`)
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

        // 2. Fused `QK-RMSNorm + Split-Half RoPE` at `*cache_pos_dev`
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

        // 3. Tensor-Core GQA Split-KV FlashDecoding + Fused KV-Cache Append (`k_ptr`, `v_ptr` -> `kv_cache[*cache_pos_dev]`)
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

        // 4. Fused `O_proj GEMV + AddResidual` (`h += o_proj(attn_out)`)
        exec_linear_gemv_m1(
            be,
            &sp.o_proj,
            blob_ptr,
            attn_ptr,
            InputAct::None,
            std::ptr::null(),
            0.0,
            h_ptr,
            h_ptr,
            scratch,
        )?;

        // 5. Fused `RMSNorm + Gate_Up GEMV`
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

        // 6. Fused `SwiGLU + Down_proj GEMV + AddResidual` (`h += down_proj(SwiGLU(gate_up))`)
        exec_linear_gemv_m1(
            be,
            &sp.down_proj,
            blob_ptr,
            gate_up_ptr,
            InputAct::SwiGlu,
            std::ptr::null(),
            0.0,
            h_ptr,
            h_ptr,
            scratch,
        )
    }

    unsafe fn emit_embed_cur_token(
        &self,
        head: &HeadHold,
        token_ids_dev: *const i32,
        num_tokens: usize,
    ) {
        self.embed_spec.launch_gather(
            head.embed,
            token_ids_dev,
            self.ws.ptr_offset(self.wsl.off_h),
            num_tokens,
            self.cfg.vocab_size,
            self.cfg.hidden_size,
            self.backend.compute_stream(),
        );
    }

    unsafe fn emit_lm_head_and_sample(
        &self,
        head: &HeadHold,
        last_h_ptr: *const c_void,
        sampling: &LlmSamplingParams,
        scratch: &LinearScratch,
    ) -> Result<()> {
        let fn_ptr = head.embed.add(self.embed_spec.final_norm_off) as *const c_void;
        exec_linear_gemv_m1(
            &self.backend,
            &self.lm_head_spec,
            head.lm_head,
            last_h_ptr,
            InputAct::RmsNorm,
            fn_ptr,
            self.cfg.rms_norm_eps,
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
            self.cfg.vocab_size as i32,
            self.wsl.max_gen_steps as i32,
            i32::from(sampling.do_sample),
            sampling.temperature,
            sampling.top_k as i32,
            sampling.top_p,
            self.backend.compute_stream(),
        );
        Ok(())
    }

    /// Generates up to `sampling.max_new_tokens` tokens from `prompt_ids` (`i32` token IDs).
    pub fn generate(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        self.take_scratch()?;
        let out = self.generate_in_scratch(prompt_ids, sampling);
        self.leave_scratch_idle();
        out
    }

    fn generate_in_scratch(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        if prompt_ids.is_empty() {
            bail!("prompt_ids must contain at least 1 token");
        }
        let p_len = prompt_ids.len();
        let max_new = sampling.max_new_tokens;
        if max_new == 0 {
            bail!("max_new_tokens must be >= 1");
        }
        if p_len > self.wsl.max_prefill {
            bail!(
                "prompt length {p_len} exceeds max_prefill_len {}",
                self.wsl.max_prefill
            );
        }
        if p_len + max_new > self.wsl.max_seq_len {
            bail!(
                "prompt ({p_len}) + max_new_tokens ({max_new}) exceeds max_seq_len ({})",
                self.wsl.max_seq_len
            );
        }

        let stream = self.backend.compute_stream();
        let head = self.hold_head()?;
        let scratch = self.scratch();
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;

        // Prewarm prefill GEMM/CUTLASS plans for `p_len` outside any graph capture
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
                    self.ws.ptr_offset(self.wsl.off_h),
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
                    self.ws.ptr_offset(self.wsl.off_h),
                    &scratch,
                )?;
                let _ = prewarm_linear(&self.backend, &self.lm_head_spec, 1);
            }
        }
        // Build or reuse whole-model decode `CudaGraph` BEFORE timed execution if all layers reside in VMM!
        if !self.backend.is_capturing_graph()
            && self.streamer.govern_before_pointer_snapshot(64 << 20)? > 0
        {
            self.cached_decode_graph = None;
        }
        // A backend without command graphs decodes block by block through the streamer.
        let resident_ptrs = self
            .streamer
            .all_resident_ptrs()
            .filter(|_| self.backend.supports_command_graph());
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
                    self.emit_embed_cur_token(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_cur_tok) as *const i32,
                        1,
                    );
                    for (bi, &blob_ptr) in ptrs.iter().enumerate() {
                        let (kc, vc) = self.layer_kv_ptrs(bi);
                        Self::exec_one_decode_layer(
                            &self.backend,
                            &self.cfg,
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
                    self.emit_lm_head_and_sample(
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

        // ====================================================================
        // Timed Execution: Stage 1 (Batched Prompt Prefill + First Token Sample)
        // ====================================================================
        let t_wall0 = Instant::now();
        self.ev_prefill_start.record(stream)?;

        self.ws
            .upload_slice(self.wsl.off_prompt_ids, prompt_ids, stream)?;
        let init_step_idx = [0i32];
        let init_cache_pos = [(p_len as i32) - 1];
        let init_rng = [sampling.seed ^ 0x9e37_79b9_7f4a_7c15u64];
        self.ws
            .upload_slice(self.wsl.off_step_idx, &init_step_idx, stream)?;
        self.ws
            .upload_slice(self.wsl.off_cache_pos, &init_cache_pos, stream)?;
        self.ws
            .upload_slice(self.wsl.off_rng_state, &init_rng, stream)?;

        unsafe {
            self.emit_embed_cur_token(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_prompt_ids) as *const i32,
                p_len,
            );
        }

        let cfg_ref = &self.cfg;
        let specs_ref = &self.specs;
        let ws_ref = &self.ws;
        let wsl_ref = &self.wsl;
        let kv_ref = &self.kv_cache_gpu;
        let kv_stride_elems = self.layer_kv_stride_elems;

        self.streamer.run_all(None, |bi, blob_ptr, be| unsafe {
            let sp = &specs_ref[bi];
            let s_ptr = be.compute_stream();
            let base_u8 = blob_ptr as *const u8;
            let h_ptr = ws_ref.ptr_offset(wsl_ref.off_h);
            let qkv_ptr = ws_ref.ptr_offset(wsl_ref.off_qkv);
            let attn_ptr = ws_ref.ptr_offset(wsl_ref.off_attn);
            let gate_up_ptr = ws_ref.ptr_offset(wsl_ref.off_gate_up);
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
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &sc,
            )?;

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
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &sc,
            )
        })?;

        unsafe {
            let last_h = (self.ws.ptr_offset(self.wsl.off_h) as *const u8)
                .add((p_len - 1) * self.cfg.hidden_size * 2)
                as *const c_void;
            self.emit_lm_head_and_sample(
                        &head,
                        last_h, sampling, &scratch)?;
        }
        self.ev_prefill_end.record(stream)?;
        self.ev_prefill_end.synchronize()?;
        let prefill_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        // ====================================================================
        // Timed Execution: Stage 2 (Autoregressive Decode of `max_new - 1` tokens)
        // ====================================================================
        let decode_steps = max_new.saturating_sub(1);
        let t_dec0 = Instant::now();
        if decode_steps > 0 {
            if let Some((_, ref graph)) = self.cached_decode_graph {
                for _ in 0..decode_steps {
                    self.backend.launch_graph(graph)?;
                }
            } else {
                // Streaming `8 GiB` fallback: per-block `BlockStreamer` `CUgraph`s + async PCIe DMA!
                let max_seq = self.wsl.max_seq_len;
                for _ in 0..decode_steps {
                    unsafe {
                        self.emit_embed_cur_token(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_cur_tok) as *const i32,
                            1,
                        );
                    }
                    let cfg_r = &self.cfg;
                    let sp_r = &self.specs;
                    let ws_r = &self.ws;
                    let wsl_r = &self.wsl;
                    let kv_r = &self.kv_cache_gpu;
                    let kv_se = self.layer_kv_stride_elems;
                    self.streamer
                        .run_all(Some(0xDEC0_DE01), |bi, blob_ptr, be| unsafe {
                            let layer_bytes = 2 * kv_se * 2;
                            let kc = kv_r.ptr_offset(bi * layer_bytes);
                            let vc = kv_r.ptr_offset(bi * layer_bytes + kv_se * 2);
                            let sc = LinearScratch {
                                q_act_i8: ws_r.ptr_offset(wsl_r.off_qi8) as *mut i8,
                                row_scales: ws_r.ptr_offset(wsl_r.off_rsc) as *mut f32,
                                c_i32: ws_r.ptr_offset(wsl_r.off_ci32) as *mut i32,
                                act_buf: ws_r.ptr_offset(wsl_r.off_act),
                            };
                            Self::exec_one_decode_layer(
                                be, cfg_r, &sp_r[bi], blob_ptr, kc, vc, max_seq, ws_r, wsl_r, &sc,
                            )
                        })?;
                    unsafe {
                        self.emit_lm_head_and_sample(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_h),
                            sampling,
                            &scratch,
                        )?;
                    }
                }
            }
        }
        self.ev_decode_end.record(stream)?;
        self.ev_decode_end.synchronize()?;
        let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let total_gen_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        let mut gen_ids = self.ws.download_vec::<i32>(self.wsl.off_gen_ids, max_new)?;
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
            whole_model_cuda_graph: whole_model_graph,
            num_resident_layers: self.num_resident_layers(),
        })
    }

    /// Runs a single prefill pass over `prefix_ids` (e.g. a VLM / upsampler system template) and snapshots
    /// all layers' `[prefix_len, num_kv_heads * head_dim]` `BF16` KV cache so subsequent calls via
    /// `generate_with_prefix_kv` only prefill `suffix_ids`.
    pub fn capture_prefix_kv(&mut self, prefix_ids: &[i32]) -> Result<LlmPrefixKvSnapshot> {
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
        if p_len > self.wsl.max_prefill {
            bail!(
                "prefix length {p_len} exceeds max_prefill_len {}",
                self.wsl.max_prefill
            );
        }
        let stream = self.backend.compute_stream();
        let head = self.hold_head()?;
        self.ws
            .upload_slice(self.wsl.off_prompt_ids, prefix_ids, stream)?;
        unsafe {
            self.emit_embed_cur_token(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_prompt_ids) as *const i32,
                p_len,
            );
        }
        let cfg_ref = &self.cfg;
        let specs_ref = &self.specs;
        let ws_ref = &self.ws;
        let wsl_ref = &self.wsl;
        let kv_ref = &self.kv_cache_gpu;
        let kv_stride_elems = self.layer_kv_stride_elems;
        let q_dim = cfg_ref.num_q_heads * cfg_ref.head_dim;
        let kv_dim = cfg_ref.num_kv_heads * cfg_ref.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;

        self.streamer.run_all(None, |bi, blob_ptr, be| unsafe {
            let sp = &specs_ref[bi];
            let s_ptr = be.compute_stream();
            let base_u8 = blob_ptr as *const u8;
            let h_ptr = ws_ref.ptr_offset(wsl_ref.off_h);
            let qkv_ptr = ws_ref.ptr_offset(wsl_ref.off_qkv);
            let attn_ptr = ws_ref.ptr_offset(wsl_ref.off_attn);
            let gate_up_ptr = ws_ref.ptr_offset(wsl_ref.off_gate_up);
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
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &sc,
            )?;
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
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &sc,
            )
        })?;
        self.backend.sync_compute()?;

        let slice_bytes = p_len * kv_dim * 2;
        let layer_bytes = 2 * kv_stride_elems * 2;
        let mut layer_kv = Vec::with_capacity(self.cfg.num_layers);
        for bi in 0..self.cfg.num_layers {
            let k_vec = self
                .kv_cache_gpu
                .download_vec::<u8>(bi * layer_bytes, slice_bytes)?;
            let v_vec = self
                .kv_cache_gpu
                .download_vec::<u8>(bi * layer_bytes + kv_stride_elems * 2, slice_bytes)?;
            layer_kv.push((k_vec, v_vec));
        }
        Ok(LlmPrefixKvSnapshot {
            prefix_ids: prefix_ids.to_vec(),
            kv_dim,
            layer_kv,
        })
    }

    /// Restores `snap`'s prefix KV cache onto GPU, prefills ONLY `suffix_ids`, and generates `sampling.max_new_tokens`.
    pub fn generate_with_prefix_kv(
        &mut self,
        snap: &LlmPrefixKvSnapshot,
        suffix_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        self.take_scratch()?;
        let out = self.generate_with_prefix_kv_in_scratch(snap, suffix_ids, sampling);
        self.leave_scratch_idle();
        out
    }

    fn generate_with_prefix_kv_in_scratch(
        &mut self,
        snap: &LlmPrefixKvSnapshot,
        suffix_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
        if suffix_ids.is_empty() {
            bail!("suffix_ids must contain at least 1 token");
        }
        if snap.layer_kv.len() != self.cfg.num_layers {
            bail!(
                "Prefix KV snapshot layer count {} != model layers {}",
                snap.layer_kv.len(),
                self.cfg.num_layers
            );
        }
        let prefix_len = snap.prefix_ids.len();
        let s_len = suffix_ids.len();
        let total_p_len = prefix_len + s_len;
        let max_new = sampling.max_new_tokens;
        if s_len > self.wsl.max_prefill {
            bail!(
                "suffix length {s_len} exceeds max_prefill_len {}",
                self.wsl.max_prefill
            );
        }
        if total_p_len + max_new > self.wsl.max_seq_len {
            bail!(
                "prefix+suffix ({total_p_len}) + max_new ({max_new}) exceeds max_seq_len ({})",
                self.wsl.max_seq_len
            );
        }

        let stream = self.backend.compute_stream();
        let head = self.hold_head()?;
        let scratch = self.scratch();
        let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;

        // Ensure whole-model decode CUgraph is ready before timing
        if !self.backend.is_capturing_graph()
            && self.streamer.govern_before_pointer_snapshot(64 << 20)? > 0
        {
            self.cached_decode_graph = None;
        }
        // A backend without command graphs decodes block by block through the streamer.
        let resident_ptrs = self
            .streamer
            .all_resident_ptrs()
            .filter(|_| self.backend.supports_command_graph());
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
                    self.emit_embed_cur_token(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_cur_tok) as *const i32,
                        1,
                    );
                    for (bi, &blob_ptr) in ptrs.iter().enumerate() {
                        let (kc, vc) = self.layer_kv_ptrs(bi);
                        Self::exec_one_decode_layer(
                            &self.backend,
                            &self.cfg,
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
                    self.emit_lm_head_and_sample(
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

        let layer_bytes = 2 * self.layer_kv_stride_elems * 2;
        for (bi, (k_bytes, v_bytes)) in snap.layer_kv.iter().enumerate() {
            self.kv_cache_gpu
                .copy_from_host_async(bi * layer_bytes, k_bytes, stream)?;
            self.kv_cache_gpu.copy_from_host_async(
                bi * layer_bytes + self.layer_kv_stride_elems * 2,
                v_bytes,
                stream,
            )?;
        }
        self.backend.sync_all()?;

        let t_wall0 = Instant::now();
        self.ev_prefill_start.record(stream)?;
        self.ws
            .upload_slice(self.wsl.off_prompt_ids, suffix_ids, stream)?;
        let init_step_idx = [0i32];
        let init_cache_pos = [(total_p_len as i32) - 1];
        let init_rng = [sampling.seed ^ 0x9e37_79b9_7f4a_7c15u64];
        self.ws
            .upload_slice(self.wsl.off_step_idx, &init_step_idx, stream)?;
        self.ws
            .upload_slice(self.wsl.off_cache_pos, &init_cache_pos, stream)?;
        self.ws
            .upload_slice(self.wsl.off_rng_state, &init_rng, stream)?;
        unsafe {
            self.emit_embed_cur_token(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_prompt_ids) as *const i32,
                s_len,
            );
        }

        let cfg_ref = &self.cfg;
        let specs_ref = &self.specs;
        let ws_ref = &self.ws;
        let wsl_ref = &self.wsl;
        let kv_ref = &self.kv_cache_gpu;
        let kv_stride_elems = self.layer_kv_stride_elems;
        let rope_pair_off = prefix_len * (cfg_ref.head_dim / 2);

        self.streamer.run_all(None, |bi, blob_ptr, be| unsafe {
            let sp = &specs_ref[bi];
            let s_ptr = be.compute_stream();
            let base_u8 = blob_ptr as *const u8;
            let h_ptr = ws_ref.ptr_offset(wsl_ref.off_h);
            let qkv_ptr = ws_ref.ptr_offset(wsl_ref.off_qkv);
            let attn_ptr = ws_ref.ptr_offset(wsl_ref.off_attn);
            let gate_up_ptr = ws_ref.ptr_offset(wsl_ref.off_gate_up);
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
                s_len,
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
                (ws_ref.ptr_offset(wsl_ref.off_cos) as *const f32).add(rope_pair_off),
                (ws_ref.ptr_offset(wsl_ref.off_sin) as *const f32).add(rope_pair_off),
                s_len as i64,
                cfg_ref.num_q_heads as i32,
                cfg_ref.num_kv_heads as i32,
                cfg_ref.head_dim as i32,
                cfg_ref.head_dim as i32,
                cfg_ref.rms_norm_eps,
                0,
                s_ptr,
            );
            let kc_ptr = kv_ref.ptr_offset(bi * layer_bytes);
            let vc_ptr = kv_ref.ptr_offset(bi * layer_bytes + kv_stride_elems * 2);
            dk_kv_cache_write_prefill_bf16(
                k_ptr,
                v_ptr,
                qkv_dim as i64,
                kc_ptr,
                vc_ptr,
                prefix_len as i32,
                s_len as i32,
                kv_dim as i32,
                s_ptr,
            );
            flash_attn_bf16_checked(
                q_ptr,
                s_len * qkv_dim,
                qkv_dim,
                kc_ptr,
                total_p_len * kv_dim,
                kv_dim,
                vc_ptr,
                total_p_len * kv_dim,
                kv_dim,
                attn_ptr,
                1,
                s_len,
                total_p_len,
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
                s_len,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                0.0,
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &sc,
            )?;
            exec_linear(
                be,
                &sp.gate_up,
                blob_ptr,
                h_ptr,
                s_len,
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
                s_len,
                DType::BF16,
                InputAct::SwiGlu,
                std::ptr::null(),
                0.0,
                EpilogueMode::AddResidual,
                h_ptr,
                std::ptr::null(),
                std::ptr::null(),
                h_ptr,
                &sc,
            )
        })?;

        unsafe {
            let last_h = (self.ws.ptr_offset(self.wsl.off_h) as *const u8)
                .add((s_len - 1) * self.cfg.hidden_size * 2)
                as *const c_void;
            self.emit_lm_head_and_sample(
                        &head,
                        last_h, sampling, &scratch)?;
        }
        self.ev_prefill_end.record(stream)?;
        self.ev_prefill_end.synchronize()?;
        let prefill_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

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
                        self.emit_embed_cur_token(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_cur_tok) as *const i32,
                            1,
                        );
                    }
                    let cfg_r = &self.cfg;
                    let sp_r = &self.specs;
                    let ws_r = &self.ws;
                    let wsl_r = &self.wsl;
                    let kv_r = &self.kv_cache_gpu;
                    let kv_se = self.layer_kv_stride_elems;
                    self.streamer
                        .run_all(Some(0xDEC0_DE01), |bi, blob_ptr, be| unsafe {
                            let kc = kv_r.ptr_offset(bi * layer_bytes);
                            let vc = kv_r.ptr_offset(bi * layer_bytes + kv_se * 2);
                            let sc = LinearScratch {
                                q_act_i8: ws_r.ptr_offset(wsl_r.off_qi8) as *mut i8,
                                row_scales: ws_r.ptr_offset(wsl_r.off_rsc) as *mut f32,
                                c_i32: ws_r.ptr_offset(wsl_r.off_ci32) as *mut i32,
                                act_buf: ws_r.ptr_offset(wsl_r.off_act),
                            };
                            Self::exec_one_decode_layer(
                                be, cfg_r, &sp_r[bi], blob_ptr, kc, vc, max_seq, ws_r, wsl_r, &sc,
                            )
                        })?;
                    unsafe {
                        self.emit_lm_head_and_sample(
                        &head,
                        self.ws.ptr_offset(self.wsl.off_h),
                            sampling,
                            &scratch,
                        )?;
                    }
                }
            }
        }
        self.ev_decode_end.record(stream)?;
        self.ev_decode_end.synchronize()?;
        let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let total_gen_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

        let mut gen_ids = self.ws.download_vec::<i32>(self.wsl.off_gen_ids, max_new)?;
        if sampling.truncate_at_eos && !sampling.stop_tokens.is_empty() {
            if let Some(pos) = gen_ids
                .iter()
                .position(|t| sampling.stop_tokens.contains(t))
            {
                gen_ids.truncate(pos + 1);
            }
        }
        let prefill_tok_per_s = if prefill_ms > 0.0 {
            (s_len as f64) / (prefill_ms / 1000.0)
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
            prompt_tokens: s_len,
            load_s: self.load_s,
            prefill_ms,
            decode_ms,
            total_gen_ms,
            prefill_tok_per_s,
            decode_tok_per_s,
            decode_ms_per_tok,
            model_weight_bytes: self.cfg.model_weight_bytes,
            effective_gb_per_s,
            whole_model_cuda_graph: whole_model_graph,
            num_resident_layers: self.num_resident_layers(),
        })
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

fn pack_llm_block_tp(
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    bi: usize,
    rank: usize,
    world_size: usize,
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
    let qkv = pack_combined_linears_col_sharded(
        st,
        &[
            &format!("{pfx}.self_attn.q_proj"),
            &format!("{pfx}.self_attn.k_proj"),
            &format!("{pfx}.self_attn.v_proj"),
        ],
        rank,
        world_size,
        DType::BF16,
        b,
    )?;
    let o_proj = pack_linear_row_sharded(
        st,
        &format!("{pfx}.self_attn.o_proj"),
        rank,
        world_size,
        DType::BF16,
        b,
    )?;
    let gate_up = pack_combined_linears_col_sharded(
        st,
        &[
            &format!("{pfx}.mlp.gate_proj"),
            &format!("{pfx}.mlp.up_proj"),
        ],
        rank,
        world_size,
        DType::BF16,
        b,
    )?;
    let down_proj = pack_linear_row_sharded(
        st,
        &format!("{pfx}.mlp.down_proj"),
        rank,
        world_size,
        DType::BF16,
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

struct PpStageState {
    backend: Arc<CudaBackend>,
    cfg: LlmArchConfig,
    /// The embedding on the first stage and the output head on the last.
    head: LlmHeadPart,
    specs: Vec<LlmBlockSpec>,
    /// This stage's layers, with `head` attached as its stem when the stage holds any of it.
    streamer: BlockStreamer,
    /// Like `ws`, mapped while a call runs (`take_scratch`) and idle between calls, when it
    /// goes to whoever asks for device memory.
    kv_cache_gpu: ManagedWorkspace,
    layer_kv_stride_elems: usize,
    ws: ManagedWorkspace,
    wsl: LlmWorkspaceLayout,
    /// The stage's decode layers as one graph, with the addresses it was captured with.
    stage_decode_graph: Option<(Vec<usize>, CudaGraph)>,
    stage_done_ev: GpuEvent,
}

impl PpStageState {
    /// Maps the KV cache and the workspace for a call; see `Qwen3LlmModel::take_scratch`.
    fn take_scratch(&mut self) -> Result<()> {
        let stream = self.backend.compute_stream();
        let kv_bytes = (self.specs.len() * 2 * self.layer_kv_stride_elems * 2).max(4096);
        if self.kv_cache_gpu.fit(kv_bytes)? {
            self.kv_cache_gpu.zero_async(stream)?;
        }
        if self.ws.fit(self.wsl.total_bytes)? {
            self.ws.zero_async(stream)?;
            let (cos_tab, sin_tab) =
                build_rope_tables_1d(self.wsl.max_seq_len, self.cfg.head_dim, self.cfg.rope_theta);
            self.ws.upload_slice(self.wsl.off_cos, &cos_tab, stream)?;
            self.ws.upload_slice(self.wsl.off_sin, &sin_tab, stream)?;
        }
        Ok(())
    }

    fn leave_scratch_idle(&mut self) {
        self.kv_cache_gpu.leave_idle();
        self.ws.leave_idle();
    }

    /// Captures the stage's decode layers as one graph when they are all on the device, or
    /// keeps the graph it has when every address is still the one it was captured with.
    /// Returns the layers' addresses, which stay where they are while the value lives.
    fn ensure_decode_graph(&mut self) -> Result<Option<ResidentPtrs>> {
        if !self.backend.is_capturing_graph() {
            self.streamer.govern_before_pointer_snapshot(64 << 20)?;
        }
        let Some(ptrs) = self.streamer.all_resident_ptrs() else {
            self.stage_decode_graph = None;
            return Ok(None);
        };
        let addrs: Vec<usize> = ptrs
            .iter()
            .map(|p| *p as usize)
            .chain([
                self.ws.ptr_offset(0) as usize,
                self.kv_cache_gpu.ptr_offset(0) as usize,
            ])
            .collect();
        if self.stage_decode_graph.as_ref().map(|(a, _)| a) == Some(&addrs) {
            return Ok(Some(ptrs));
        }
        let scratch = LinearScratch {
            q_act_i8: self.ws.ptr_offset(self.wsl.off_qi8) as *mut i8,
            row_scales: self.ws.ptr_offset(self.wsl.off_rsc) as *mut f32,
            c_i32: self.ws.ptr_offset(self.wsl.off_ci32) as *mut i32,
            act_buf: self.ws.ptr_offset(self.wsl.off_act),
        };
        let layer_bytes = 2 * self.layer_kv_stride_elems * 2;
        self.backend.sync_all()?;
        self.backend.begin_graph_capture()?;
        unsafe {
            for (local_bi, &blob_ptr) in ptrs.iter().enumerate() {
                Qwen3LlmModel::exec_one_decode_layer(
                    &self.backend,
                    &self.cfg,
                    &self.specs[local_bi],
                    blob_ptr,
                    self.kv_cache_gpu.ptr_offset(local_bi * layer_bytes),
                    self.kv_cache_gpu
                        .ptr_offset(local_bi * layer_bytes + self.layer_kv_stride_elems * 2),
                    self.wsl.max_seq_len,
                    &self.ws,
                    &self.wsl,
                    &scratch,
                )?;
            }
        }
        self.stage_decode_graph = Some((addrs, self.backend.end_graph_capture()?));
        Ok(Some(ptrs))
    }
}

enum MultiGpuLlmBackend {
    TensorParallel {
        senders: Vec<std::sync::mpsc::Sender<TpWorkerCmd>>,
        handles: Vec<std::thread::JoinHandle<()>>,
        num_resident_min: usize,
    },
    PipelineParallel {
        clique: Arc<MultiGpuCommClique>,
        stages: Vec<PpStageState>,
        num_resident_sum: usize,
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
                                            pack_llm_block_tp(st, &cfg, bi, rank, num_gpus, sw)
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

                let mut num_resident_min = usize::MAX;
                let mut init_err: Option<anyhow::Error> = None;
                for _ in 0..num_gpus {
                    match ready_rx.recv() {
                        Ok((_, Ok(res))) => num_resident_min = num_resident_min.min(res),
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
                        num_resident_min: if num_resident_min == usize::MAX {
                            0
                        } else {
                            num_resident_min
                        },
                    },
                })
            }
            LlmParallelMode::PipelineParallel => {
                if cfg.num_layers < num_gpus {
                    bail!("PP={num_gpus} exceeds total layers {}", cfg.num_layers);
                }
                // Parallel stage initialization across all `num_gpus` devices!
                let stage_results: Vec<Result<PpStageState>> = std::thread::scope(|s| {
                    let mut jhs = Vec::with_capacity(num_gpus);
                    for rank in 0..num_gpus {
                        let be = Arc::clone(clique.backend(rank));
                        let cfg_c = cfg.clone();
                        let ckpt_c = ckpt_buf.clone();
                        jhs.push(s.spawn(move || -> Result<PpStageState> {
                            be.bind_thread();
                            let st = SafetensorsFile::open(&ckpt_c)?;
                            let l_start = (rank * cfg_c.num_layers) / num_gpus;
                            let l_end = ((rank + 1) * cfg_c.num_layers) / num_gpus;
                            let l_cnt = l_end - l_start;

                            let (head, stem) = LlmHeadPart::build(
                                &be,
                                &ckpt_c,
                                &st,
                                &cfg_c,
                                rank == 0,
                                rank + 1 == num_gpus,
                            )?;

                            let layer_kv_stride_elems =
                                max_seq_len * cfg_c.num_kv_heads * cfg_c.head_dim;
                            let kv_bytes = l_cnt * 2 * layer_kv_stride_elems * 2;
                            let mut kv_cache_gpu = ManagedWorkspace::new(&be);
                            kv_cache_gpu.fit(kv_bytes.max(4096))?;
                            kv_cache_gpu.zero_async(be.compute_stream())?;

                            let wsl = LlmWorkspaceLayout::plan(
                                &cfg_c,
                                max_prefill,
                                max_seq_len,
                                max_seq_len,
                            );
                            let mut ws = ManagedWorkspace::new(&be);
                            ws.fit(wsl.total_bytes)?;
                            ws.zero_async(be.compute_stream())?;

                            let (cos_tab, sin_tab) =
                                build_rope_tables_1d(max_seq_len, cfg_c.head_dim, cfg_c.rope_theta);
                            ws.upload_slice(wsl.off_cos, &cos_tab, be.compute_stream())?;
                            ws.upload_slice(wsl.off_sin, &sin_tab, be.compute_stream())?;

                            let q_dim = cfg_c.num_q_heads * cfg_c.head_dim;
                            let kv_dim = cfg_c.num_kv_heads * cfg_c.head_dim;
                            let mut block_caps = Vec::with_capacity(l_cnt);
                            for local_bi in 0..l_cnt {
                                let lp =
                                    format!("{}layers.{}", cfg_c.key_prefix, l_start + local_bi);
                                let lb = estimate_packed_linear_bytes(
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
                                block_caps.push(lb + (2 << 20));
                            }

                            // Built from the checkpoint by path, so a block given back when
                            // host memory runs short is packed again from the file.
                            let (specs, mut streamer) = {
                                let cfg = cfg_c.clone();
                                BlockStreamer::build_streaming_from_checkpoint(
                                    &be,
                                    &ckpt_c,
                                    &format!("qwen3_llm.pp{rank}of{num_gpus}.layers"),
                                    &block_caps,
                                    16 << 20,
                                    move |st, local_bi, sw| {
                                        pack_llm_block(st, &cfg, l_start + local_bi, sw)
                                    },
                                )?
                            };
                            if let Some(stem) = stem {
                                streamer.attach_stem(stem);
                            }

                            // Prewarm the decode kernels outside any graph capture. The stage's
                            // decode graph is captured by `ensure_decode_graph` at each call.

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
                                        cfg_c.rms_norm_eps,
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
                                        ws.ptr_offset(wsl.off_h),
                                        ws.ptr_offset(wsl.off_h),
                                        &scratch,
                                    )?;
                                    exec_linear_gemv_m1(
                                        &be,
                                        &sp0.gate_up,
                                        dummy_blob,
                                        ws.ptr_offset(wsl.off_h),
                                        InputAct::RmsNorm,
                                        b0.add(sp0.post_norm_off) as *const c_void,
                                        cfg_c.rms_norm_eps,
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
                                        ws.ptr_offset(wsl.off_h),
                                        ws.ptr_offset(wsl.off_h),
                                        &scratch,
                                    )?;
                                    let kc0 = kv_cache_gpu.ptr_offset(0);
                                    let vc0 = kv_cache_gpu.ptr_offset(layer_kv_stride_elems * 2);
                                    let q_ptr = ws.ptr_offset(wsl.off_qkv);
                                    let k_ptr = (q_ptr as *mut u8).add(q_dim * 2) as *const c_void;
                                    let v_ptr = (q_ptr as *mut u8).add((q_dim + kv_dim) * 2)
                                        as *const c_void;
                                    let _ = dk_fa2_splitkv_decode(
                                        q_ptr,
                                        kc0,
                                        vc0,
                                        (wsl.max_seq_len * kv_dim) as i64,
                                        kv_dim as i64,
                                        cfg_c.head_dim as i64,
                                        k_ptr,
                                        v_ptr,
                                        kv_dim as i64,
                                        kv_dim as i64,
                                        cfg_c.head_dim as i64,
                                        ws.ptr_offset(wsl.off_cache_pos) as *const i32,
                                        ws.ptr_offset(wsl.off_attn),
                                        ws.ptr_offset(wsl.off_splitkv),
                                        1,
                                        wsl.max_seq_len as i32,
                                        cfg_c.num_q_heads as i32,
                                        cfg_c.num_kv_heads as i32,
                                        cfg_c.head_dim as i32,
                                        0,
                                        1,
                                        be.compute_stream(),
                                    );
                                }
                            }
                            kv_cache_gpu.leave_idle();
                            ws.leave_idle();
                            let stage_done_ev = GpuEvent::new_on(&be)?;
                            be.sync_all()?;

                            Ok(PpStageState {
                                backend: be,
                                cfg: cfg_c,
                                head,
                                specs,
                                streamer,
                                kv_cache_gpu,
                                layer_kv_stride_elems,
                                ws,
                                wsl,
                                stage_decode_graph: None,
                                stage_done_ev,
                            })
                        }));
                    }
                    jhs.into_iter()
                        .map(|jh| jh.join().expect("PP init thread panicked"))
                        .collect()
                });

                let mut stages = Vec::with_capacity(num_gpus);
                let mut num_resident_sum = 0usize;
                for st_res in stage_results {
                    let st = st_res?;
                    num_resident_sum += st.streamer.num_resident();
                    stages.push(st);
                }

                Ok(Self {
                    mode,
                    world_size: num_gpus,
                    cfg,
                    max_prefill,
                    max_seq_len,
                    load_s: t0.elapsed().as_secs_f64(),
                    inner: MultiGpuLlmBackend::PipelineParallel {
                        clique,
                        stages,
                        num_resident_sum,
                    },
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
        let out = self.generate_in_scratch(prompt_ids, sampling);
        // The ranks of the tensor-parallel mode leave theirs idle themselves.
        if let MultiGpuLlmBackend::PipelineParallel { stages, .. } = &mut self.inner {
            for st in stages {
                st.leave_scratch_idle();
            }
        }
        out
    }

    fn generate_in_scratch(
        &mut self,
        prompt_ids: &[i32],
        sampling: &LlmSamplingParams,
    ) -> Result<LlmGenerateResult> {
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
            match &mut self.inner {
                MultiGpuLlmBackend::TensorParallel {
                    senders,
                    num_resident_min,
                    ..
                } => {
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
                    let r0 = r0_res?;
                    let _ = num_resident_min;
                    r0
                }
                MultiGpuLlmBackend::PipelineParallel {
                    clique,
                    stages,
                    num_resident_sum,
                } => {
                    let q_dim = self.cfg.num_q_heads * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                    let qkv_dim = q_dim + 2 * kv_dim;
                    let n_stages = stages.len();
                    // Each stage's scratch is mapped, its head placed and its layers' addresses
                    // kept for the call.
                    let mut heads = Vec::with_capacity(n_stages);
                    let mut layer_leases = Vec::with_capacity(n_stages);
                    for st in stages.iter_mut() {
                        st.backend.bind_thread();
                        st.take_scratch()?;
                        heads.push(st.head.hold(&st.streamer)?);
                        layer_leases.push(st.ensure_decode_graph()?);
                    }
                    let all_graphed = stages.iter().all(|s| s.stage_decode_graph.is_some());

                    for st in stages.iter() {
                        st.backend.bind_thread();
                        let s_ptr = st.backend.compute_stream();
                        st.ws.upload_slice(st.wsl.off_step_idx, &[0i32], s_ptr)?;
                        st.ws
                            .upload_slice(st.wsl.off_cache_pos, &[(p_len as i32) - 1], s_ptr)?;
                        st.ws.upload_slice(
                            st.wsl.off_rng_state,
                            &[sampling.seed ^ 0x9e37_79b9_7f4a_7c15u64],
                            s_ptr,
                        )?;
                        st.backend.sync_compute()?;
                    }

                    // Stage 1: Pipeline Prefill
                    let t_wall0 = Instant::now();
                    {
                        let st0 = &stages[0];
                        st0.backend.bind_thread();
                        let s0 = st0.backend.compute_stream();
                        st0.ws
                            .upload_slice(st0.wsl.off_prompt_ids, prompt_ids, s0)?;
                        unsafe {
                            let emb_base = heads[0].embed;
                            let (_, esp) = st0
                                .head
                                .embed
                                .as_ref()
                                .context("the first stage holds no embedding")?;
                            esp.launch_gather(
                                emb_base,
                                st0.ws.ptr_offset(st0.wsl.off_prompt_ids) as *const i32,
                                st0.ws.ptr_offset(st0.wsl.off_h),
                                p_len,
                                st0.cfg.vocab_size,
                                st0.cfg.hidden_size,
                                s0,
                            );
                        }
                    }

                    for r in 0..n_stages {
                        {
                            let st_r = &mut stages[r];
                            st_r.backend.bind_thread();
                            let cfg_r = &st_r.cfg;
                            let specs_r = &st_r.specs;
                            let ws_r = &st_r.ws;
                            let wsl_r = &st_r.wsl;
                            let kv_r = &st_r.kv_cache_gpu;
                            let kv_se = st_r.layer_kv_stride_elems;

                            st_r.streamer
                                .run_all(None, |local_bi, blob_ptr, be| unsafe {
                                    let sp = &specs_r[local_bi];
                                    let s_ptr = be.compute_stream();
                                    let base_u8 = blob_ptr as *const u8;
                                    let h_ptr = ws_r.ptr_offset(wsl_r.off_h);
                                    let qkv_ptr = ws_r.ptr_offset(wsl_r.off_qkv);
                                    let attn_ptr = ws_r.ptr_offset(wsl_r.off_attn);
                                    let gate_up_ptr = ws_r.ptr_offset(wsl_r.off_gate_up);
                                    let sc = LinearScratch {
                                        q_act_i8: ws_r.ptr_offset(wsl_r.off_qi8) as *mut i8,
                                        row_scales: ws_r.ptr_offset(wsl_r.off_rsc) as *mut f32,
                                        c_i32: ws_r.ptr_offset(wsl_r.off_ci32) as *mut i32,
                                        act_buf: ws_r.ptr_offset(wsl_r.off_act),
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
                                        cfg_r.rms_norm_eps,
                                        EpilogueMode::None,
                                        std::ptr::null_mut(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        qkv_ptr,
                                        &sc,
                                    )?;

                                    let q_ptr = qkv_ptr;
                                    let k_ptr = (qkv_ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                                    let v_ptr = (qkv_ptr as *const u8).add((q_dim + kv_dim) * 2)
                                        as *const c_void;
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
                                        ws_r.ptr_offset(wsl_r.off_cos) as *const f32,
                                        ws_r.ptr_offset(wsl_r.off_sin) as *const f32,
                                        p_len as i64,
                                        cfg_r.num_q_heads as i32,
                                        cfg_r.num_kv_heads as i32,
                                        cfg_r.head_dim as i32,
                                        cfg_r.head_dim as i32,
                                        cfg_r.rms_norm_eps,
                                        0,
                                        s_ptr,
                                    );

                                    let layer_bytes = 2 * kv_se * 2;
                                    let kc_ptr = kv_r.ptr_offset(local_bi * layer_bytes);
                                    let vc_ptr =
                                        kv_r.ptr_offset(local_bi * layer_bytes + kv_se * 2);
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
                                        cfg_r.num_q_heads,
                                        cfg_r.num_kv_heads,
                                        cfg_r.head_dim,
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
                                        EpilogueMode::AddResidual,
                                        h_ptr,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        h_ptr,
                                        &sc,
                                    )?;

                                    exec_linear(
                                        be,
                                        &sp.gate_up,
                                        blob_ptr,
                                        h_ptr,
                                        p_len,
                                        DType::BF16,
                                        InputAct::RmsNorm,
                                        base_u8.add(sp.post_norm_off) as *const c_void,
                                        cfg_r.rms_norm_eps,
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
                                        EpilogueMode::AddResidual,
                                        h_ptr,
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        h_ptr,
                                        &sc,
                                    )
                                })?;
                        }

                        if r + 1 < n_stages {
                            let src_h = stages[r].ws.ptr_offset(stages[r].wsl.off_h);
                            let dst_h = stages[r + 1].ws.ptr_offset(stages[r + 1].wsl.off_h);
                            unsafe {
                                clique.copy_between_ranks(
                                    dst_h,
                                    r + 1,
                                    src_h,
                                    r,
                                    p_len * self.cfg.hidden_size * 2,
                                    None,
                                )?;
                            }
                        }
                    }

                    // Final stage samples first token & syncs `cur_tok` + `cache_pos` to earlier stages!
                    {
                        let last = &stages[n_stages - 1];
                        last.backend.bind_thread();
                        let s_last = last.backend.compute_stream();
                        let sc = LinearScratch {
                            q_act_i8: last.ws.ptr_offset(last.wsl.off_qi8) as *mut i8,
                            row_scales: last.ws.ptr_offset(last.wsl.off_rsc) as *mut f32,
                            c_i32: last.ws.ptr_offset(last.wsl.off_ci32) as *mut i32,
                            act_buf: last.ws.ptr_offset(last.wsl.off_act),
                        };
                        let (_, lm_sp, _) = last
                            .head
                            .lm_head
                            .as_ref()
                            .context("the last stage holds no output head")?;
                        unsafe {
                            let (lm_base, fn_ptr) =
                                (heads[n_stages - 1].lm_head, heads[n_stages - 1].final_norm);
                            let last_h = (last.ws.ptr_offset(last.wsl.off_h) as *const u8)
                                .add((p_len - 1) * last.cfg.hidden_size * 2)
                                as *const c_void;
                            exec_linear_gemv_m1(
                                &last.backend,
                                lm_sp,
                                lm_base,
                                last_h,
                                InputAct::RmsNorm,
                                fn_ptr,
                                last.cfg.rms_norm_eps,
                                std::ptr::null_mut(),
                                last.ws.ptr_offset(last.wsl.off_logits),
                                &sc,
                            )?;
                            dk_llm_sample_token_bf16(
                                last.ws.ptr_offset(last.wsl.off_logits),
                                last.ws.ptr_offset(last.wsl.off_sampler_scratch),
                                last.ws.ptr_offset(last.wsl.off_cur_tok) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_gen_ids) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_step_idx) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_cache_pos) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_rng_state) as *mut u64,
                                last.cfg.vocab_size as i32,
                                last.wsl.max_gen_steps as i32,
                                i32::from(sampling.do_sample),
                                sampling.temperature,
                                sampling.top_k as i32,
                                sampling.top_p,
                                s_last,
                            );
                        }
                        last.backend.sync_compute()?;
                    }

                    // Propagate `cur_tok` to Stage 0 and `cache_pos` (`p_len`) to Stages `0..n_stages-1`
                    for r in 0..(n_stages - 1) {
                        if r == 0 {
                            unsafe {
                                clique.copy_between_ranks(
                                    stages[0].ws.ptr_offset(stages[0].wsl.off_cur_tok),
                                    0,
                                    stages[n_stages - 1]
                                        .ws
                                        .ptr_offset(stages[n_stages - 1].wsl.off_cur_tok),
                                    n_stages - 1,
                                    4,
                                    None,
                                )?;
                            }
                        }
                        stages[r].backend.bind_thread();
                        stages[r].ws.upload_slice(
                            stages[r].wsl.off_cache_pos,
                            &[p_len as i32],
                            stages[r].backend.compute_stream(),
                        )?;
                        stages[r].backend.sync_compute()?;
                    }
                    let prefill_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;

                    // Stage 2: Async Event-Chained Pipeline Decode (`0` CPU sync inside token loop when P2P active)
                    let t_dec0 = Instant::now();
                    let use_async_p2p = clique.has_direct_p2p() && all_graphed;
                    for _ in 0..decode_steps {
                        // 1. Stage 0 embed
                        {
                            let st0 = &stages[0];
                            st0.backend.bind_thread();
                            let s0 = st0.backend.compute_stream();
                            if use_async_p2p {
                                stages[n_stages - 1].stage_done_ev.wait_on(s0)?;
                            }
                            unsafe {
                                let emb_base = heads[0].embed;
                                let (_, esp) = st0
                                    .head
                                    .embed
                                    .as_ref()
                                    .context("the first stage holds no embedding")?;
                                esp.launch_gather(
                                    emb_base,
                                    st0.ws.ptr_offset(st0.wsl.off_cur_tok) as *const i32,
                                    st0.ws.ptr_offset(st0.wsl.off_h),
                                    1,
                                    st0.cfg.vocab_size,
                                    st0.cfg.hidden_size,
                                    s0,
                                );
                            }
                        }

                        // 2. Stages `0..n_stages`
                        for r in 0..n_stages {
                            stages[r].backend.bind_thread();
                            let sr = stages[r].backend.compute_stream();
                            if r > 0 && use_async_p2p {
                                stages[r - 1].stage_done_ev.wait_on(sr)?;
                            }
                            if let Some((_, ref g)) = stages[r].stage_decode_graph {
                                stages[r].backend.launch_graph(g)?;
                            } else {
                                let st_r = &mut stages[r];
                                let cfg_r = &st_r.cfg;
                                let sp_r = &st_r.specs;
                                let ws_r = &st_r.ws;
                                let wsl_r = &st_r.wsl;
                                let kv_r = &st_r.kv_cache_gpu;
                                let kv_se = st_r.layer_kv_stride_elems;
                                let max_seq = wsl_r.max_seq_len;
                                st_r.streamer.run_all(
                                    Some(0xDEC0_DE03),
                                    |local_bi, blob_ptr, be| unsafe {
                                        let layer_bytes = 2 * kv_se * 2;
                                        let kc = kv_r.ptr_offset(local_bi * layer_bytes);
                                        let vc =
                                            kv_r.ptr_offset(local_bi * layer_bytes + kv_se * 2);
                                        let sc = LinearScratch {
                                            q_act_i8: ws_r.ptr_offset(wsl_r.off_qi8) as *mut i8,
                                            row_scales: ws_r.ptr_offset(wsl_r.off_rsc) as *mut f32,
                                            c_i32: ws_r.ptr_offset(wsl_r.off_ci32) as *mut i32,
                                            act_buf: ws_r.ptr_offset(wsl_r.off_act),
                                        };
                                        Qwen3LlmModel::exec_one_decode_layer(
                                            be,
                                            cfg_r,
                                            &sp_r[local_bi],
                                            blob_ptr,
                                            kc,
                                            vc,
                                            max_seq,
                                            ws_r,
                                            wsl_r,
                                            &sc,
                                        )
                                    },
                                )?;
                            }

                            if r + 1 < n_stages {
                                let src_h = stages[r].ws.ptr_offset(stages[r].wsl.off_h);
                                let dst_h = stages[r + 1].ws.ptr_offset(stages[r + 1].wsl.off_h);
                                if use_async_p2p {
                                    unsafe {
                                        d2d_peer_copy_async(
                                            dst_h,
                                            &stages[r + 1].backend,
                                            src_h,
                                            &stages[r].backend,
                                            self.cfg.hidden_size * 2,
                                            sr,
                                        )?;
                                    }
                                    stages[r].stage_done_ev.record(sr)?;
                                } else {
                                    unsafe {
                                        clique.copy_between_ranks(
                                            dst_h,
                                            r + 1,
                                            src_h,
                                            r,
                                            self.cfg.hidden_size * 2,
                                            None,
                                        )?;
                                    }
                                }
                            }
                        }

                        // 3. Final stage `lm_head + sample`, then async P2P propagate `cur_tok` & `cache_pos`.
                        let last_idx = n_stages - 1;
                        stages[last_idx].backend.bind_thread();
                        let s_last = stages[last_idx].backend.compute_stream();
                        unsafe {
                            let last = &stages[last_idx];
                            let sc = LinearScratch {
                                q_act_i8: last.ws.ptr_offset(last.wsl.off_qi8) as *mut i8,
                                row_scales: last.ws.ptr_offset(last.wsl.off_rsc) as *mut f32,
                                c_i32: last.ws.ptr_offset(last.wsl.off_ci32) as *mut i32,
                                act_buf: last.ws.ptr_offset(last.wsl.off_act),
                            };
                            let (_, lm_sp, _) = last
                                .head
                                .lm_head
                                .as_ref()
                                .context("the last stage holds no output head")?;
                            let (lm_base, fn_ptr) =
                                (heads[n_stages - 1].lm_head, heads[n_stages - 1].final_norm);
                            exec_linear_gemv_m1(
                                &last.backend,
                                lm_sp,
                                lm_base,
                                last.ws.ptr_offset(last.wsl.off_h),
                                InputAct::RmsNorm,
                                fn_ptr,
                                last.cfg.rms_norm_eps,
                                std::ptr::null_mut(),
                                last.ws.ptr_offset(last.wsl.off_logits),
                                &sc,
                            )?;
                            dk_llm_sample_token_bf16(
                                last.ws.ptr_offset(last.wsl.off_logits),
                                last.ws.ptr_offset(last.wsl.off_sampler_scratch),
                                last.ws.ptr_offset(last.wsl.off_cur_tok) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_gen_ids) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_step_idx) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_cache_pos) as *mut i32,
                                last.ws.ptr_offset(last.wsl.off_rng_state) as *mut u64,
                                last.cfg.vocab_size as i32,
                                last.wsl.max_gen_steps as i32,
                                i32::from(sampling.do_sample),
                                sampling.temperature,
                                sampling.top_k as i32,
                                sampling.top_p,
                                s_last,
                            );

                            if use_async_p2p {
                                d2d_peer_copy_async(
                                    stages[0].ws.ptr_offset(stages[0].wsl.off_cur_tok),
                                    &stages[0].backend,
                                    stages[last_idx]
                                        .ws
                                        .ptr_offset(stages[last_idx].wsl.off_cur_tok),
                                    &stages[last_idx].backend,
                                    4,
                                    s_last,
                                )?;
                                for r in 0..last_idx {
                                    d2d_peer_copy_async(
                                        stages[r].ws.ptr_offset(stages[r].wsl.off_cache_pos),
                                        &stages[r].backend,
                                        stages[last_idx]
                                            .ws
                                            .ptr_offset(stages[last_idx].wsl.off_cache_pos),
                                        &stages[last_idx].backend,
                                        4,
                                        s_last,
                                    )?;
                                }
                                stages[last_idx].stage_done_ev.record(s_last)?;
                            } else {
                                clique.copy_between_ranks(
                                    stages[0].ws.ptr_offset(stages[0].wsl.off_cur_tok),
                                    0,
                                    stages[last_idx]
                                        .ws
                                        .ptr_offset(stages[last_idx].wsl.off_cur_tok),
                                    last_idx,
                                    4,
                                    None,
                                )?;
                                for r in 0..last_idx {
                                    clique.copy_between_ranks(
                                        stages[r].ws.ptr_offset(stages[r].wsl.off_cache_pos),
                                        r,
                                        stages[last_idx]
                                            .ws
                                            .ptr_offset(stages[last_idx].wsl.off_cache_pos),
                                        last_idx,
                                        4,
                                        None,
                                    )?;
                                }
                            }
                        }
                    }
                    let last = &stages[n_stages - 1];
                    last.backend.bind_thread();
                    last.backend.sync_compute()?;
                    let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
                    let total_gen_ms = t_wall0.elapsed().as_secs_f64() * 1000.0;
                    let gen_ids = last.ws.download_vec::<i32>(last.wsl.off_gen_ids, max_new)?;
                    (
                        gen_ids,
                        prefill_ms,
                        decode_ms,
                        total_gen_ms,
                        all_graphed,
                        *num_resident_sum,
                    )
                }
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
