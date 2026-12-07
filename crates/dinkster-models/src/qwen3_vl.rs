//! Qwen3-VL-32B Text Conditioning Encoder (truncated 50-layer MiniMax H3 variant).
//!
//! Architectural highlights:
//! - Pure-Rust HuggingFace `tokenizers` BPE encoding (zero Python dependency).
//! - Direct zero-VRAM CPU mmap gather on `model.embed_tokens.weight` (`BF16 [151936, 5120]`),
//!   eliminating `1.55 GiB` of GPU embedding residency (`1.26 MB` uploaded instead).
//! - Automatic `pack_combined_linears` sibling fusion for `[q_proj, k_proj, v_proj]` (`[10240, 5120]`)
//!   and `[gate_proj, up_proj]` (`[51200, 5120]`), cutting linear launches and Hadamard quant passes in half.
//! - Strided in-place `dk_qk_rms_rope_split_half_bf16` + WMMA GQA `dk_flash_attn_bf16` (`Hq=64, Hkv=8`).
//! - Scoped `BlockStreamer` dropped immediately after returning `[1, L, 5120]`, leaving `0` bytes of VRAM behind.

use anyhow::{Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
use dinkster_kernels::{
    dk_cast_bf16_to_f32, dk_qk_rms_rope_split_half_bf16, flash_attn_bf16_checked, EpilogueMode, InputAct,
};
use dinkster_nn::{
    exec_linear, pack_combined_linears, pack_linear, prewarm_linear, BlobBuilder, BlobSink,
    BlockStreamer, LinearScratch, LinearSpec,
};
use dinkster_safetensors::{QuantSpec, SafetensorsFile};
use half::bf16;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use tokenizers::Tokenizer;

const HIDDEN_SIZE: usize = 5120;
const INTERMEDIATE_SIZE: usize = 25600;
const NUM_LAYERS: usize = 50;
const NUM_Q_HEADS: usize = 64;
const NUM_KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const Q_DIM: usize = NUM_Q_HEADS * HEAD_DIM; // 8192
const KV_DIM: usize = NUM_KV_HEADS * HEAD_DIM; // 1024
const QKV_DIM: usize = Q_DIM + 2 * KV_DIM; // 10240
const RMS_EPS: f32 = 1e-6;
const ROPE_THETA: f32 = 5_000_000.0;
const PAD_TOKEN_ID: i64 = 151643;

pub struct MiniMaxTokenizer {
    inner: Tokenizer,
}

impl MiniMaxTokenizer {
    pub fn from_file(tokenizer_json: impl AsRef<Path>) -> Result<Self> {
        let inner = Tokenizer::from_file(tokenizer_json.as_ref())
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {}: {e}", tokenizer_json.as_ref().display()))?;
        Ok(Self { inner })
    }

    /// Encodes raw T2VA prompt without chat template (matching `MiniMaxH3Tokenizer.tokenize_with_weights`).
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

struct QwenBlockSpec {
    in_norm_off: usize,
    post_norm_off: usize,
    q_norm_off: usize,
    k_norm_off: usize,
    qkv: LinearSpec,
    o_proj: LinearSpec,
    gate_up: LinearSpec,
    down_proj: LinearSpec,
}

pub struct TextEncodeOutput {
    pub token_ids: Vec<i64>,
    pub token_tags: Vec<i64>,
    pub hidden_states: Vec<f32>, // [1, seq_len, 5120]
    pub seq_len: usize,
}

fn gather_embeddings_bf16(st: &SafetensorsFile, token_ids: &[i64]) -> Result<Vec<u8>> {
    let prefix = "model.embed_tokens";
    let seq_len = token_ids.len();
    let mut out = vec![0u8; seq_len * HIDDEN_SIZE * 2];

    match st.module_quant_spec(prefix)? {
        QuantSpec::Unquantized(DType::BF16) => {
            let raw = st.bytes("model.embed_tokens.weight")?;
            let row_bytes = HIDDEN_SIZE * 2;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = tok as usize;
                let src = &raw[idx * row_bytes..(idx + 1) * row_bytes];
                out[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(src);
            }
        }
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes("model.embed_tokens.weight")?;
            let scales = st.read_f32_vec("model.embed_tokens.weight_scale")?;
            let scalar = scales.len() == 1;
            let dst_bf16 = bytemuck::cast_slice_mut::<u8, bf16>(&mut out);
            let mut grp = [0.0f32; 256];
            let mut nxt = [0.0f32; 256];
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = tok as usize;
                let sc = if scalar { scales[0] } else { scales[idx] };
                let row_q = &raw_q[idx * HIDDEN_SIZE..(idx + 1) * HIDDEN_SIZE];
                if convrot_groupsize == 256 && HIDDEN_SIZE % 256 == 0 {
                    for g in 0..(HIDDEN_SIZE / 256) {
                        for t in 0..256 {
                            grp[t] = (row_q[g * 256 + t] as i8 as f32) * sc;
                        }
                        for stride in [1usize, 4, 16, 64] {
                            for t in 0..256 {
                                let q = (t / stride) & 3;
                                let base = t - q * stride;
                                nxt[t] = (grp[base] + grp[base + stride] + grp[base + 2 * stride] + grp[base + 3 * stride])
                                    - 2.0 * grp[base + (3 - q) * stride];
                            }
                            grp = nxt;
                        }
                        for t in 0..256 {
                            dst_bf16[i * HIDDEN_SIZE + g * 256 + t] = bf16::from_f32(grp[t] * 0.0625);
                        }
                    }
                } else {
                    for d in 0..HIDDEN_SIZE {
                        dst_bf16[i * HIDDEN_SIZE + d] = bf16::from_f32((row_q[d] as i8 as f32) * sc);
                    }
                }
            }
        }
        _ => {
            let all_bf16 = st.read_bf16_bytes("model.embed_tokens.weight")?;
            let row_bytes = HIDDEN_SIZE * 2;
            for (i, &tok) in token_ids.iter().enumerate() {
                let idx = tok as usize;
                out[i * row_bytes..(i + 1) * row_bytes]
                    .copy_from_slice(&all_bf16[idx * row_bytes..(idx + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

fn build_rope_tables_1d(seq_len: usize) -> (Vec<f32>, Vec<f32>) {
    let pairs = HEAD_DIM / 2; // 64
    let mut inv_freq = vec![0.0f32; pairs];
    for p in 0..pairs {
        let exp = (2 * p) as f32 / HEAD_DIM as f32;
        inv_freq[p] = 1.0f32 / ROPE_THETA.powf(exp);
    }
    let mut cos_tab = vec![0.0f32; seq_len * pairs];
    let mut sin_tab = vec![0.0f32; seq_len * pairs];
    for s in 0..seq_len {
        let pos = s as f32;
        for p in 0..pairs {
            let ang = pos * inv_freq[p];
            cos_tab[s * pairs + p] = ang.cos();
            sin_tab[s * pairs + p] = ang.sin();
        }
    }
    (cos_tab, sin_tab)
}

/// Loads Qwen3-VL-32B, encodes `token_ids` through all 50 layers under `backend`'s hard VRAM budget,
/// and drops all model & scratch VMM allocations before returning!
pub fn encode_qwen3vl_tokens(
    backend: &Arc<CudaBackend>,
    ckpt_path: impl AsRef<Path>,
    token_ids: &[i64],
    token_tags: &[i64],
) -> Result<TextEncodeOutput> {
    let st = SafetensorsFile::open(ckpt_path.as_ref())?;
    let seq_len = token_ids.len();

    // 1. Gather embeddings directly from zero-copy CPU mmap (`1.26 MB` instead of `1.55 GiB` VRAM!)
    let embed_bf16 = gather_embeddings_bf16(&st, token_ids)?;

    // 2. Allocate compact GPU activation & scratch workspace FIRST so `BlockStreamer::build_streaming`
    //    uploads resident layers straight from `.safetensors` mmap -> pinned DMA -> VMM (0 heap Vec<u8> allocs!)
    let align = |x: usize| (x + 255) & !255;
    let max_k = INTERMEDIATE_SIZE; // 25600
    let max_n = 2 * INTERMEDIATE_SIZE; // 51200

    let off_h = 0usize;
    let off_qkv = align(off_h + seq_len * HIDDEN_SIZE * 2);
    let off_attn_out = align(off_qkv + seq_len * QKV_DIM * 2);
    let off_mlp_mid = align(off_attn_out + seq_len * Q_DIM * 2);
    let off_cos = align(off_mlp_mid + seq_len * max_n * 2);
    let off_sin = align(off_cos + seq_len * (HEAD_DIM / 2) * 4);
    let off_qi8 = align(off_sin + seq_len * (HEAD_DIM / 2) * 4);
    let off_row_sc = align(off_qi8 + seq_len * max_k);
    let off_ci32 = align(off_row_sc + seq_len * 4);
    let off_act_buf = align(off_ci32 + seq_len * max_n * 4);
    let off_out_f32 = align(off_act_buf + seq_len * max_k * 2);
    let total_ws = align(off_out_f32 + seq_len * HIDDEN_SIZE * 4);

    let ws = VmmAllocation::alloc(backend, total_ws)?;
    let stream = backend.compute_stream();
    ws.copy_from_host_async(off_h, &embed_bf16, stream)?;
    let (cos_tab, sin_tab) = build_rope_tables_1d(seq_len);
    ws.upload_slice(off_cos, &cos_tab, stream)?;
    ws.upload_slice(off_sin, &sin_tab, stream)?;

    fn pack_qwen_block(st: &SafetensorsFile, i: usize, b: &mut impl BlobSink) -> Result<QwenBlockSpec> {
        let pfx = format!("model.layers.{i}");
        let in_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.input_layernorm.weight"))?);
        let post_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.post_attention_layernorm.weight"))?);
        let q_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.self_attn.q_norm.weight"))?);
        let k_norm_off = b.push_aligned(&st.read_bf16_bytes(&format!("{pfx}.self_attn.k_norm.weight"))?);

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

    let qwen_is_int8 = matches!(
        st.module_quant_spec("model.layers.0.mlp.gate_proj")?,
        QuantSpec::Int8Tensorwise { .. }
    );
    let block_cap = if qwen_is_int8 { 468 << 20 } else { 912 << 20 };
    let (specs, mut streamer) = BlockStreamer::build_streaming(
        backend,
        NUM_LAYERS,
        block_cap,
        16 << 20,
        |i, sw| pack_qwen_block(&st, i, sw),
        |i| {
            let mut b = BlobBuilder::from_vec(vec![0u8; block_cap]);
            let sp = pack_qwen_block(&st, i, &mut b)?;
            Ok((sp, b.finish_vec()))
        },
    )
    .context("Failed to stream-build Qwen3-VL-32B layers")?;

    // Prewarm cuBLASLt plans
    prewarm_linear(backend, &specs[0].qkv, seq_len)?;
    prewarm_linear(backend, &specs[0].o_proj, seq_len)?;
    prewarm_linear(backend, &specs[0].gate_up, seq_len)?;
    prewarm_linear(backend, &specs[0].down_proj, seq_len)?;

    let scratch = LinearScratch {
        q_act_i8: ws.ptr_offset(off_qi8) as *mut i8,
        row_scales: ws.ptr_offset(off_row_sc) as *mut f32,
        c_i32: ws.ptr_offset(off_ci32) as *mut i32,
        act_buf: ws.ptr_offset(off_act_buf),
    };

    // 4. Execute all 50 layers (single-shot forward -> `graph_sig = None` avoids 50x graph instantiate overhead)
    streamer.run_all(None, |i, blob_ptr, be| unsafe {
        let sp = &specs[i];
        let s_ptr = be.compute_stream();
        let base_u8 = blob_ptr as *const u8;
        let h_ptr = ws.ptr_offset(off_h);
        let qkv_ptr = ws.ptr_offset(off_qkv);
        let attn_out_ptr = ws.ptr_offset(off_attn_out);
        let mlp_mid_ptr = ws.ptr_offset(off_mlp_mid);

        // 4a. Fused input_layernorm + Hadamard INT8 QKV projection -> [seq_len, 10240]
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

        // 4b. Strided in-place QK RMSNorm + Split-Half RoPE directly on `qkv_ptr`!
        let q_ptr = qkv_ptr;
        let k_ptr = (qkv_ptr as *mut u8).add(Q_DIM * 2) as *mut c_void;
        let v_ptr = (qkv_ptr as *const u8).add((Q_DIM + KV_DIM) * 2) as *const c_void;
        dk_qk_rms_rope_split_half_bf16(
            q_ptr,
            QKV_DIM as i64,
            k_ptr,
            QKV_DIM as i64,
            base_u8.add(sp.q_norm_off) as *const c_void,
            base_u8.add(sp.k_norm_off) as *const c_void,
            ws.ptr_offset(off_cos) as *const f32,
            ws.ptr_offset(off_sin) as *const f32,
            seq_len as i64,
            NUM_Q_HEADS as i32,
            NUM_KV_HEADS as i32,
            HEAD_DIM as i32,
            HEAD_DIM as i32,
            RMS_EPS,
            0,
            s_ptr,
        );

        // 4c. Strided WMMA GQA Causal FlashAttention-2 -> `attn_out_ptr` [seq_len, 8192]
        flash_attn_bf16_checked(
            q_ptr,
            seq_len * QKV_DIM,
            QKV_DIM,
            k_ptr,
            seq_len * QKV_DIM,
            QKV_DIM,
            v_ptr,
            seq_len * QKV_DIM,
            QKV_DIM,
            attn_out_ptr,
            1,
            seq_len,
            seq_len,
            NUM_Q_HEADS,
            NUM_KV_HEADS,
            HEAD_DIM,
            true,
            s_ptr,
        )?;

        // 4d. `o_proj` + fused residual add into `h_ptr`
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

        // 4e. Fused `post_attention_layernorm` + combined `[gate_proj, up_proj]` -> [seq_len, 51200]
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

        // 4f. Fused SwiGLU + Hadamard INT8 `down_proj` + residual add into `h_ptr`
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

    // 5. Cast unnormalized layer-50 BF16 hidden state to F32 and download to host
    unsafe {
        dk_cast_bf16_to_f32(
            ws.ptr_offset(off_h),
            ws.ptr_offset(off_out_f32) as *mut f32,
            (seq_len * HIDDEN_SIZE) as i64,
            backend.compute_stream(),
        );
    }
    let hidden_states = ws.download_vec::<f32>(off_out_f32, seq_len * HIDDEN_SIZE)?;

    // Explicitly drop streamer and workspace so 0 bytes of Qwen VRAM survive into DiT!
    drop(streamer);
    drop(ws);
    backend.sync_all()?;

    Ok(TextEncodeOutput {
        token_ids: token_ids.to_vec(),
        token_tags: token_tags.to_vec(),
        hidden_states,
        seq_len,
    })
}
