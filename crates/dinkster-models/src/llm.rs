//! SOTA Native Autoregressive LLM / VLM Text Decode Engine (`Qwen3LlmModel`).
//!
//! Supports `Qwen3` (`0.6B` / `1.7B` / `4B` / `8B` / `14B` / `32B`), `Qwen3-VL` (`2B` / `4B` / `8B` / `32B`),
//! `Qwen2.5`, and `Llama-3` / `Mistral` architectures in both **Dense `BF16`** and **`INT8 ConvRot`**.
//!
//! Key performance innovations over ComfyUI / `dinkster-inference` (`llama.py`):
//! 1. **Sibling Weight Fusion (`[q_proj, k_proj, v_proj]` & `[gate_proj, up_proj]`)** for both `BF16` and `INT8 ConvRot`
//!    (whereas `dinkster-inference` falls back to 5 separate `cuBLAS` `M=1` GEMMs per layer on `BF16` `Qwen3-4B`).
//! 2. **Bandwidth-Optimal Fused `M=1` `BF16` & `INT8 ConvRot` GEMV Kernels** (`dk_bf16_gemv_fused` &
//!    `dk_int8_gemv_convrot_fused`), folding `RMSNorm` / `SwiGLU` prologues and `AddResidual` epilogues directly
//!    into shared-memory 128-bit `uint4`/`int4` streaming GEMVs (including fusing `final_norm` into `lm_head`!).
//! 3. **Tensor-Core GQA Split-KV FlashDecoding** (`dk_fa2_splitkv_decode`) with `seqlenq_ngroups_swapped`,
//!    device-resident `*cache_pos_dev`, and fused `K_new`/`V_new` KV-cache append (`0` LSE HBM writes).
//! 4. **On-Device Parallel Token Sampler** (`dk_llm_sample_token_bf16`: deterministic Greedy Argmax or
//!    `Temperature + Top-K + Top-P` nucleus sampling) updating `*cur_tok_dev`, `gen_ids_dev[*step]`, and `*cache_pos_dev += 1` on GPU.
//! 5. **Single Whole-Model `CudaGraph` Decode**: When all layers reside in VMM (`>= 12 GiB` for `4B`/`8B`),
//!    all 36 layers + embedding gather + `final_norm` + `lm_head` + token sampler capture into **ONE single `CUgraph`**
//!    replayed `N - 1` times back-to-back on the CUDA stream (`0` Python per-token overhead, `0` `.item()` stream stalls!).
//!    Under tight `8 GiB` VRAM budgets, `BlockStreamer` automatically streams tail blocks with per-block `CUgraph`s.

use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, CudaGraph, DType, GpuEvent, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_fa2_splitkv_decode, dk_fa2_splitkv_scratch_bytes, dk_gqa_decode_fallback_bf16,
    dk_kv_cache_write_prefill_bf16, dk_llm_embed_gather_bf16, dk_llm_sample_token_bf16,
    dk_qk_rms_rope_decode_bf16, dk_qk_rms_rope_split_half_bf16, flash_attn_bf16_checked,
    EpilogueMode, InputAct,
};
use dinkster_nn::{
    exec_linear, exec_linear_gemv_m1, pack_combined_linears, pack_linear, prewarm_linear,
    prewarm_linear_exec, BlobBuilder, BlobSink, BlockStreamer, LinearEncoding, LinearScratch,
    LinearSpec, SliceBlobWriter,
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
    convrot_group_size: usize,
    final_norm_off: usize,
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
    total_bytes: usize,
}

impl LlmWorkspaceLayout {
    fn plan(cfg: &LlmArchConfig, max_prefill: usize, max_seq_len: usize, max_gen_steps: usize) -> Self {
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
        let off_rsc = align(off_qi8 + max_prefill * max_k);
        let off_ci32 = align(off_rsc + max_prefill * 4);
        let off_act = align(off_ci32 + (32 << 20).max(max_n * 4));
        let total_bytes = align(off_act + max_prefill * gate_up_dim * 2 + 4096);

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
            total_bytes,
        }
    }
}

fn detect_llm_arch(st: &SafetensorsFile, opts: &LlmLoadOptions) -> Result<LlmArchConfig> {
    let key_prefix = if st.contains("model.embed_tokens.weight") {
        "model.".to_string()
    } else if st.contains("language_model.model.embed_tokens.weight") {
        "language_model.model.".to_string()
    } else if st.contains("embed_tokens.weight") {
        String::new()
    } else {
        bail!("Could not find `embed_tokens.weight` in {}", st.path().display());
    };

    let embed_meta = st.meta(&format!("{key_prefix}embed_tokens.weight"))?;
    let vocab_size = embed_meta.shape[0];
    let hidden_size = embed_meta.shape[1];

    let mut num_layers = 0usize;
    while st.contains(&format!("{key_prefix}layers.{num_layers}.self_attn.q_proj.weight")) {
        num_layers += 1;
    }
    if num_layers == 0 {
        bail!("Found 0 transformer layers under `{key_prefix}layers.*`");
    }

    let q_meta = st.meta(&format!("{key_prefix}layers.0.self_attn.q_proj.weight"))?;
    let k_meta = st.meta(&format!("{key_prefix}layers.0.self_attn.k_proj.weight"))?;
    let gate_meta = st.meta(&format!("{key_prefix}layers.0.mlp.gate_proj.weight"))?;
    let intermediate_size = gate_meta.shape[0];

    let qn_key = format!("{key_prefix}layers.0.self_attn.q_norm.weight");
    let has_qk_norm = st.contains(&qn_key);
    let head_dim = if has_qk_norm {
        st.meta(&qn_key)?.shape[0]
    } else {
        128
    };
    let num_q_heads = q_meta.shape[0] / head_dim;
    let num_kv_heads = k_meta.shape[0] / head_dim;

    let lm_head_exists = st.contains("lm_head.weight") || st.contains(&format!("{key_prefix}lm_head.weight"));
    let tie_word_embeddings = !lm_head_exists;

    let is_int8_blocks = matches!(
        st.module_quant_spec(&format!("{key_prefix}layers.0.self_attn.q_proj"))?,
        QuantSpec::Int8Tensorwise { .. }
    );

    let has_visual = st.contains("model.visual.patch_embed.proj.weight")
        || st.contains("visual.patch_embed.proj.weight");
    let rope_theta = opts
        .rope_theta_override
        .unwrap_or(if has_visual { 5_000_000.0 } else { 1_000_000.0 });
    let rms_norm_eps = opts.rms_norm_eps_override.unwrap_or(1e-6);

    // Compute exact active LLM parameter bytes (excluding any vision encoder weights in VLM checkpoints!)
    let elem_b = if is_int8_blocks { 1usize } else { 2usize };
    let q_dim = num_q_heads * head_dim;
    let kv_dim = num_kv_heads * head_dim;
    let per_layer_bytes = ((q_dim + 2 * kv_dim) * hidden_size
        + hidden_size * q_dim
        + 2 * intermediate_size * hidden_size
        + hidden_size * intermediate_size)
        * elem_b
        + (2 * hidden_size + 2 * head_dim) * 2;
    let embed_elem_b = match st.module_quant_spec(&format!("{key_prefix}embed_tokens"))? {
        QuantSpec::Int8Tensorwise { .. } => 1usize,
        _ => 2usize,
    };
    let embed_bytes = vocab_size * hidden_size * embed_elem_b;
    let lm_head_bytes = if tie_word_embeddings {
        0
    } else {
        let lh_pfx = if st.contains("lm_head.weight") {
            "lm_head".to_string()
        } else {
            format!("{key_prefix}lm_head")
        };
        let lh_b = match st.module_quant_spec(&lh_pfx)? {
            QuantSpec::Int8Tensorwise { .. } => 1usize,
            _ => 2usize,
        };
        vocab_size * hidden_size * lh_b
    };
    let model_weight_bytes = num_layers * per_layer_bytes + embed_bytes + lm_head_bytes;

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

fn build_rope_tables_1d(max_seq_len: usize, head_dim: usize, rope_theta: f32) -> (Vec<f32>, Vec<f32>) {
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

fn pack_llm_block(
    st: &SafetensorsFile,
    cfg: &LlmArchConfig,
    bi: usize,
    b: &mut impl BlobSink,
) -> Result<LlmBlockSpec> {
    let pfx = format!("{}layers.{bi}", cfg.key_prefix);
    let in_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.input_layernorm.weight"))?);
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
    embed_gpu: VmmAllocation,
    embed_spec: EmbedTableSpec,
    lm_head_gpu: Option<VmmAllocation>, // `None` when `tie_word_embeddings` (reuses `embed_gpu`!)
    lm_head_spec: LinearSpec,
    specs: Vec<LlmBlockSpec>,
    streamer: BlockStreamer,
    kv_cache_gpu: VmmAllocation, // [num_layers, 2, max_seq_len, num_kv_heads, head_dim] BF16
    layer_kv_stride_elems: usize,
    ws: VmmAllocation,
    wsl: LlmWorkspaceLayout,
    cached_decode_graph: Option<((bool, u32, usize, u32), CudaGraph)>,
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

        // 1. Pack `embed_tokens` + `final_norm` directly into pinned buffer -> `embed_gpu` VMM!
        let embed_pfx = format!("{}embed_tokens", cfg.key_prefix);
        let final_norm_bytes = st.read_bf16_bytes(&format!("{}norm.weight", cfg.key_prefix))?;
        let (embed_gpu, embed_spec, tied_lm_spec) = {
            let is_i8 = matches!(st.module_quant_spec(&embed_pfx)?, QuantSpec::Int8Tensorwise { .. });
            let cap = if is_i8 {
                cfg.vocab_size * cfg.hidden_size + cfg.vocab_size * 4 + (2 << 20)
            } else {
                cfg.vocab_size * cfg.hidden_size * 2 + (2 << 20)
            };
            let mut pinned = PinnedHostBuffer::alloc(cap)?;
            let mut sw = SliceBlobWriter::new(pinned.as_mut_slice());
            let lin_sp = pack_linear(&st, &embed_pfx, DType::BF16, None, &mut sw)?;
            let final_norm_off = sw.push_aligned(&final_norm_bytes);
            let used = sw.len();
            let vmm = VmmAllocation::alloc(backend, used)?;
            vmm.copy_from_host_async(0, &pinned.as_slice()[..used], backend.compute_stream())?;
            backend.sync_compute()?;

            let esp = match &lin_sp.encoding {
                LinearEncoding::Dense { w_off, .. } => EmbedTableSpec {
                    w_off: *w_off,
                    scale_off: None,
                    scale_is_scalar: false,
                    is_int8: false,
                    convrot_group_size: 0,
                    final_norm_off,
                },
                LinearEncoding::Int8ConvRot {
                    group_size,
                    w_off,
                    scale_off,
                    scale_is_scalar,
                    ..
                } => EmbedTableSpec {
                    w_off: *w_off,
                    scale_off: Some(*scale_off),
                    scale_is_scalar: *scale_is_scalar,
                    is_int8: true,
                    convrot_group_size: *group_size,
                    final_norm_off,
                },
            };
            (vmm, esp, lin_sp)
        };

        // 2. Pack untied `lm_head` (if present) into `lm_head_gpu` VMM (zero duplicate allocation when tied!)
        let (lm_head_gpu, lm_head_spec) = if cfg.tie_word_embeddings {
            (None, tied_lm_spec)
        } else {
            let lh_pfx = if st.contains("lm_head.weight") {
                "lm_head".to_string()
            } else {
                format!("{}lm_head", cfg.key_prefix)
            };
            let is_i8 = matches!(st.module_quant_spec(&lh_pfx)?, QuantSpec::Int8Tensorwise { .. });
            let cap = if is_i8 {
                cfg.vocab_size * cfg.hidden_size + cfg.vocab_size * 4 + (2 << 20)
            } else {
                cfg.vocab_size * cfg.hidden_size * 2 + (2 << 20)
            };
            let mut pinned = PinnedHostBuffer::alloc(cap)?;
            let mut sw = SliceBlobWriter::new(pinned.as_mut_slice());
            let sp = pack_linear(&st, &lh_pfx, DType::BF16, None, &mut sw)?;
            let used = sw.len();
            let vmm = VmmAllocation::alloc(backend, used)?;
            vmm.copy_from_host_async(0, &pinned.as_slice()[..used], backend.compute_stream())?;
            backend.sync_compute()?;
            (Some(vmm), sp)
        };

        // 3. Allocate static VMM KV-Cache (`[num_layers, 2, max_seq_len, num_kv_heads, head_dim]` BF16) + Workspace!
        let layer_kv_stride_elems = max_seq_len * cfg.num_kv_heads * cfg.head_dim;
        let kv_total_bytes = cfg.num_layers * 2 * layer_kv_stride_elems * 2;
        let kv_cache_gpu = VmmAllocation::alloc(backend, kv_total_bytes)?;
        kv_cache_gpu.zero_async(backend.compute_stream())?;

        let wsl = LlmWorkspaceLayout::plan(&cfg, max_prefill, max_seq_len, max_gen_steps);
        let ws = VmmAllocation::alloc(backend, wsl.total_bytes)?;
        ws.zero_async(backend.compute_stream())?;

        let (cos_tab, sin_tab) = build_rope_tables_1d(max_seq_len, cfg.head_dim, cfg.rope_theta);
        ws.upload_slice(wsl.off_cos, &cos_tab, backend.compute_stream())?;
        ws.upload_slice(wsl.off_sin, &sin_tab, backend.compute_stream())?;

        // 4. Stream-pack all `num_layers` Transformer blocks into VMM (or hybrid VMM + pinned DMA under tight 8 GiB budgets!)
        let q_dim = cfg.num_q_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let raw_layer_params = (q_dim + 2 * kv_dim) * cfg.hidden_size
            + cfg.hidden_size * q_dim
            + 2 * cfg.intermediate_size * cfg.hidden_size
            + cfg.hidden_size * cfg.intermediate_size;
        let elem_b = if cfg.is_int8_blocks { 1usize } else { 2usize };
        let block_cap = ((raw_layer_params * elem_b + (4 << 20)) + ((2 << 20) - 1)) & !((2 << 20) - 1);

        let (specs, streamer) = BlockStreamer::build_streaming(
            backend,
            cfg.num_layers,
            block_cap,
            16 << 20,
            |bi, sw| pack_llm_block(&st, &cfg, bi, sw),
            |bi| {
                let mut b = BlobBuilder::from_vec(vec![0u8; block_cap]);
                let sp = pack_llm_block(&st, &cfg, bi, &mut b)?;
                Ok((sp, b.finish_vec()))
            },
        )
        .context("Failed to stream-build LLM transformer blocks")?;

        let ev_prefill_start = GpuEvent::new()?;
        let ev_prefill_end = GpuEvent::new()?;
        let ev_decode_end = GpuEvent::new()?;

        let mut model = Self {
            backend: Arc::clone(backend),
            cfg,
            embed_gpu,
            embed_spec,
            lm_head_gpu,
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
        model.prewarm_decode_kernels()?;
        model.backend.sync_all()?;
        model.load_s = t0.elapsed().as_secs_f64();
        Ok(model)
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

    fn lm_head_base_ptr(&self) -> *const c_void {
        self.lm_head_gpu
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or_else(|| self.embed_gpu.as_ptr())
    }

    #[inline]
    fn layer_kv_ptrs(&self, layer_idx: usize) -> (*mut c_void, *mut c_void) {
        let layer_bytes = 2 * self.layer_kv_stride_elems * 2;
        let half_bytes = self.layer_kv_stride_elems * 2;
        let k_ptr = self.kv_cache_gpu.ptr_offset(layer_idx * layer_bytes);
        let v_ptr = self.kv_cache_gpu.ptr_offset(layer_idx * layer_bytes + half_bytes);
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
    fn prewarm_decode_kernels(&self) -> Result<()> {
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
            let fn_ptr = (self.embed_gpu.as_ptr() as *const u8).add(self.embed_spec.final_norm_off) as *const c_void;
            exec_linear_gemv_m1(
                &self.backend,
                &self.lm_head_spec,
                self.lm_head_base_ptr(),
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
        ws: &VmmAllocation,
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

    unsafe fn emit_embed_cur_token(&self, token_ids_dev: *const i32, num_tokens: usize) {
        let emb_base = self.embed_gpu.as_ptr() as *const u8;
        let sc_ptr = self
            .embed_spec
            .scale_off
            .map(|o| emb_base.add(o) as *const f32)
            .unwrap_or(std::ptr::null());
        dk_llm_embed_gather_bf16(
            emb_base.add(self.embed_spec.w_off) as *const c_void,
            sc_ptr,
            i32::from(self.embed_spec.scale_is_scalar),
            i32::from(self.embed_spec.is_int8),
            self.embed_spec.convrot_group_size as i32,
            token_ids_dev,
            self.ws.ptr_offset(self.wsl.off_h),
            num_tokens as i32,
            self.cfg.vocab_size as i32,
            self.cfg.hidden_size as i32,
            self.backend.compute_stream(),
        );
    }

    unsafe fn emit_lm_head_and_sample(&self, last_h_ptr: *const c_void, sampling: &LlmSamplingParams, scratch: &LinearScratch) -> Result<()> {
        let fn_ptr = (self.embed_gpu.as_ptr() as *const u8).add(self.embed_spec.final_norm_off) as *const c_void;
        exec_linear_gemv_m1(
            &self.backend,
            &self.lm_head_spec,
            self.lm_head_base_ptr(),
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
    pub fn generate(&mut self, prompt_ids: &[i32], sampling: &LlmSamplingParams) -> Result<LlmGenerateResult> {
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
        let resident_ptrs = self.streamer.all_resident_ptrs();
        let whole_model_graph = resident_ptrs.is_some();
        let g_key = (
            sampling.do_sample,
            sampling.temperature.to_bits(),
            sampling.top_k,
            sampling.top_p.to_bits(),
        );
        if let Some(ref ptrs) = resident_ptrs {
            if self.cached_decode_graph.as_ref().map(|(k, _)| *k) != Some(g_key) {
                self.backend.sync_all()?;
                self.backend.begin_graph_capture()?;
                unsafe {
                    self.emit_embed_cur_token(self.ws.ptr_offset(self.wsl.off_cur_tok) as *const i32, 1);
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
                    self.emit_lm_head_and_sample(self.ws.ptr_offset(self.wsl.off_h), sampling, &scratch)?;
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

        self.ws.upload_slice(self.wsl.off_prompt_ids, prompt_ids, stream)?;
        let init_step_idx = [0i32];
        let init_cache_pos = [(p_len as i32) - 1];
        let init_rng = [sampling.seed ^ 0x9e37_79b9_7f4a_7c15u64];
        self.ws.upload_slice(self.wsl.off_step_idx, &init_step_idx, stream)?;
        self.ws.upload_slice(self.wsl.off_cache_pos, &init_cache_pos, stream)?;
        self.ws.upload_slice(self.wsl.off_rng_state, &init_rng, stream)?;

        unsafe {
            self.emit_embed_cur_token(self.ws.ptr_offset(self.wsl.off_prompt_ids) as *const i32, p_len);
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
                .add((p_len - 1) * self.cfg.hidden_size * 2) as *const c_void;
            self.emit_lm_head_and_sample(last_h, sampling, &scratch)?;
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
                    self.streamer.run_all(Some(0xDEC0_DE01), |bi, blob_ptr, be| unsafe {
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
                            be,
                            cfg_r,
                            &sp_r[bi],
                            blob_ptr,
                            kc,
                            vc,
                            max_seq,
                            ws_r,
                            wsl_r,
                            &sc,
                        )
                    })?;
                    unsafe {
                        self.emit_lm_head_and_sample(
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
            if let Some(pos) = gen_ids.iter().position(|t| sampling.stop_tokens.contains(t)) {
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
}
