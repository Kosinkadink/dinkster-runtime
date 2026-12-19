//! Entries of autoregressive decoding over FP32 activations: the residual stream, each
//! projection's input and output and the logits are FP32, and attention reads its queries,
//! keys and values as FP16. Nothing between a projection's input and its output is rounded to
//! a 16-bit float. A projection over Q4_K or Q6_K weights reads its input as 16-bit integers
//! with a scale for each 16 or 32 of them (`PackedInput`).

use super::gguf::{row_blocks, row_dot, PackedInput};
use super::llm::{gqa_decode_16, sample_token};
use super::simd;
use super::{bf, for_each_run, gelu_tanh, silu, Shared, SharedConst};
use dinkster_safetensors::gguf::dequant_one_block_f32;
use half::f16;
use std::ffi::c_void;

fn f16_to_f32(x: u16) -> f32 {
    f16::from_bits(x).to_f32()
}

fn f32_to_f16(x: f32) -> u16 {
    f16::from_f32(x).to_bits()
}

/// The input of a fused one-row product after its activation. `x` is FP32, or FP16 when
/// `x_is_f16`.
///
/// `act_mode`: `0` none, `1` SwiGLU over `x[0..2k]`, `2` RMSNorm with `rms_w`, `3` tanh GELU.
unsafe fn fused_activation_f32(
    x: *const c_void,
    x_is_f16: bool,
    rms_w: *const u16,
    rms_eps: f32,
    k: usize,
    act_mode: i32,
) -> Vec<f32> {
    let len = if act_mode == 1 { 2 * k } else { k };
    let x: Vec<f32> = if x_is_f16 {
        std::slice::from_raw_parts(x as *const u16, len)
            .iter()
            .map(|&v| f16_to_f32(v))
            .collect()
    } else {
        std::slice::from_raw_parts(x as *const f32, len).to_vec()
    };
    match act_mode {
        2 => {
            let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
            let rstd = 1.0 / (sum_sq / k as f32 + rms_eps).sqrt();
            x.iter()
                .enumerate()
                .map(|(c, &v)| {
                    let w = if rms_w.is_null() { 1.0 } else { bf(*rms_w.add(c)) };
                    v * rstd * w
                })
                .collect()
        }
        1 | 3 => {
            // An exponential or a hyperbolic tangent for each value costs about as much as a
            // hundred multiply-adds.
            let mut out = vec![0f32; k];
            let (src, dst) = (&x, Shared(out.as_mut_ptr()));
            for_each_run(k, 256, k * 128, move |first, count| {
                let dst = dst;
                for c in first..first + count {
                    let v = if act_mode == 1 { silu(src[c]) * src[k + c] } else { gelu_tanh(src[c]) };
                    *dst.0.add(c) = v;
                }
            });
            out
        }
        _ => x,
    }
}

/// A fused one-row product's result for one output row: the sum with the bias and the
/// residual added where they are given.
#[inline(always)]
unsafe fn fused_epilogue_f32(mut acc: f32, row: usize, bias: *const u16, residual: *const f32) -> f32 {
    if !bias.is_null() {
        acc += bf(*bias.add(row));
    }
    if !residual.is_null() {
        acc += *residual.add(row);
    }
    acc
}

/// `out[n] = act(x) . weight[n, :] + bias[n] + residual[n]` with BF16 weights and bias, and
/// `x`, the residual and the output in FP32 (`x` in FP16 when `x_is_f16`). `out` may be `x`
/// or `residual`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gemv_fused_f32(
    x: *const c_void,
    x_is_f16: i32,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    weight_bf16: *const c_void,
    bias_bf16: *const c_void,
    residual_f32: *const f32,
    out_f32: *mut f32,
    n: i32,
    k: i32,
    act_mode: i32,
    _stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let (n, k) = (n as usize, k as usize);
    let act = fused_activation_f32(x, x_is_f16 != 0, rms_w_bf16 as *const u16, rms_eps, k, act_mode);
    let dot = simd::dot_bf16_f32();
    let act = &act;
    let (weight, bias, residual, out) = (
        SharedConst(weight_bf16 as *const u16),
        SharedConst(bias_bf16 as *const u16),
        SharedConst(residual_f32),
        Shared(out_f32),
    );
    // A run of rows covers at least `64 Ki` multiply-adds.
    let min_rows = ((64usize << 10) / k).max(1);
    for_each_run(n, min_rows, n * k, move |first, count| {
        let (weight, bias, residual, out) = (weight, bias, residual, out);
        for row in first..first + count {
            let acc = dot(weight.0.add(row * k), act.as_ptr(), k);
            *out.0.add(row) = fused_epilogue_f32(acc, row, bias.0, residual.0);
        }
    });
}

/// `dk_gemv_fused_f32` with the weight matrix in `ggml_type` blocks, multiplied as
/// `gguf::row_dot` multiplies a row. Returns `false`, having written nothing, for a type or
/// shape it does not take.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gguf_gemv_fused_f32(
    x: *const c_void,
    x_is_f16: i32,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    raw_blocks: *const u8,
    ggml_type: u32,
    bias_bf16: *const c_void,
    residual_f32: *const f32,
    out_f32: *mut f32,
    n: i32,
    k: i32,
    act_mode: i32,
    _stream: *mut c_void,
) -> bool {
    if k <= 0 {
        return false;
    }
    let k = k as usize;
    let Some((elems, bytes)) = row_blocks(ggml_type, k) else {
        return false;
    };
    if n <= 0 {
        return true;
    }
    let n = n as usize;
    let row_bytes = k / elems * bytes;
    let act = fused_activation_f32(x, x_is_f16 != 0, rms_w_bf16 as *const u16, rms_eps, k, act_mode);
    let act = &act;
    let packed = PackedInput::new(ggml_type, act);
    let packed = packed.as_ref();
    let (raw, bias, residual, out) = (
        SharedConst(raw_blocks),
        SharedConst(bias_bf16 as *const u16),
        SharedConst(residual_f32),
        Shared(out_f32),
    );
    // Decoding an element costs about four multiply-adds.
    let min_rows = ((16usize << 10) / k).max(1);
    for_each_run(n, min_rows, n * k * 4, move |first, count| {
        let (raw, bias, residual, out) = (raw, bias, residual, out);
        let mut vals = vec![0f32; elems];
        for row in first..first + count {
            let at = raw.0.add(row * row_bytes);
            let acc = row_dot(packed, ggml_type, at, row_bytes, bytes, act, &mut vals);
            *out.0.add(row) = fused_epilogue_f32(acc, row, bias.0, residual.0);
        }
    });
    true
}

/// One token's `h_q` query heads, `h_k` key heads and `h_k` value heads, FP32 in `qkv`, to
/// FP16 in `qkv_f16`: the queries and keys are normalised and rotated for the position
/// `*cache_pos_dev`, clamped into the tables, in FP32, and only the result is rounded.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_qkv_rms_rope_decode_f32_to_f16(
    qkv: *const f32,
    qkv_f16: *mut c_void,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    cache_pos_dev: *const i32,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    max_seq_len: i32,
    eps: f32,
    add_one: i32,
    _stream: *mut c_void,
) {
    if h_q + h_k <= 0 || head_dim <= 0 {
        return;
    }
    let (h_q, h_k, head_dim) = (h_q.max(0) as usize, h_k.max(0) as usize, head_dim as usize);
    let half = head_dim / 2;
    let pos = (*cache_pos_dev).clamp(0, max_seq_len - 1) as usize;
    let cos = std::slice::from_raw_parts(cos_table.add(pos * half), half);
    let sin = std::slice::from_raw_parts(sin_table.add(pos * half), half);
    let bump = if add_one != 0 { 1.0 } else { 0.0 };
    let out = qkv_f16 as *mut u16;
    let mut x = vec![0f32; head_dim];
    for head in 0..h_q + h_k {
        let src = std::slice::from_raw_parts(qkv.add(head * head_dim), head_dim);
        let dst = std::slice::from_raw_parts_mut(out.add(head * head_dim), head_dim);
        let norm_w = (if head < h_q { q_norm_w } else { k_norm_w }) as *const u16;
        x.copy_from_slice(src);
        if !norm_w.is_null() {
            let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
            let rstd = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
            for (d, v) in x.iter_mut().enumerate() {
                *v = *v * rstd * (bf(*norm_w.add(d)) + bump);
            }
        }
        for p in 0..half {
            let (x0, x1) = (x[p], x[half + p]);
            dst[p] = f32_to_f16(x0 * cos[p] - x1 * sin[p]);
            dst[half + p] = f32_to_f16(x1 * cos[p] + x0 * sin[p]);
        }
    }
    let values = (h_q + h_k) * head_dim;
    for i in values..values + h_k * head_dim {
        *out.add(i) = f32_to_f16(*qkv.add(i));
    }
}

/// `dk_gqa_decode_fallback_bf16` with the queries, the caches, the new key and value and the
/// output in FP16.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gqa_decode_fallback_f16(
    q: *const c_void,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    k_new: *const c_void,
    v_new: *const c_void,
    cache_pos_dev: *const i32,
    out: *mut c_void,
    max_kv_len: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    _stream: *mut c_void,
) {
    gqa_decode_16(
        q,
        k_cache,
        v_cache,
        k_new,
        v_new,
        cache_pos_dev,
        out,
        max_kv_len,
        hq,
        hkv,
        head_dim,
        simd::dot_f16_f32(),
        simd::axpy_f16(),
        f16_to_f32,
        f32_to_f16,
    );
}

/// `dk_llm_sample_token_bf16` over FP32 logits.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_llm_sample_token_f32(
    logits: *const f32,
    _sampler_scratch_dev: *mut c_void,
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
    _stream: *mut c_void,
) {
    if vocab_size <= 0 {
        return;
    }
    sample_token(
        std::slice::from_raw_parts(logits, vocab_size as usize).iter().copied(),
        cur_tok_dev,
        gen_ids_dev,
        step_idx_dev,
        cache_pos_dev,
        rng_state_dev,
        max_steps,
        do_sample,
        temperature,
        top_k,
        top_p,
        0.0,
    );
}

/// Row `token_ids_dev[t]` of a BF16 `[vocab_size, dim]` table into `out_f32[t, :]` as FP32,
/// a token id clamped into the table.
pub(crate) unsafe fn dk_llm_embed_gather_bf16_table_f32(
    weight_bf16: *const c_void,
    token_ids_dev: *const i32,
    out_f32: *mut f32,
    num_tokens: i32,
    vocab_size: i32,
    dim: i32,
    _stream: *mut c_void,
) {
    if num_tokens <= 0 || vocab_size <= 0 || dim <= 0 {
        return;
    }
    let dim = dim as usize;
    for t in 0..num_tokens as usize {
        let tok = (*token_ids_dev.add(t)).clamp(0, vocab_size - 1) as usize;
        let row = std::slice::from_raw_parts((weight_bf16 as *const u16).add(tok * dim), dim);
        let dst = std::slice::from_raw_parts_mut(out_f32.add(t * dim), dim);
        for (o, &v) in dst.iter_mut().zip(row) {
            *o = bf(v);
        }
    }
}

/// Row `token_ids_dev[t]` of a `[vocab_size, dim]` table of `ggml_type` blocks into
/// `out_f32[t, :]` as FP32. Returns `false`, having written nothing, for a type or shape it
/// does not take.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_llm_embed_gather_gguf_f32(
    raw_blocks: *const u8,
    ggml_type: u32,
    token_ids_dev: *const i32,
    out_f32: *mut f32,
    num_tokens: i32,
    vocab_size: i32,
    dim: i32,
    _stream: *mut c_void,
) -> bool {
    if dim <= 0 || vocab_size <= 0 {
        return false;
    }
    let dim = dim as usize;
    let Some((elems, bytes)) = row_blocks(ggml_type, dim) else {
        return false;
    };
    let row_bytes = dim / elems * bytes;
    for t in 0..num_tokens.max(0) as usize {
        let tok = (*token_ids_dev.add(t)).clamp(0, vocab_size - 1) as usize;
        let src = std::slice::from_raw_parts(raw_blocks.add(tok * row_bytes), row_bytes);
        let dst = std::slice::from_raw_parts_mut(out_f32.add(t * dim), dim);
        for (blk, vals) in src.chunks_exact(bytes).zip(dst.chunks_exact_mut(elems)) {
            dequant_one_block_f32(ggml_type, blk, vals);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::super::tests::{as_bf16, pattern};
    use super::*;

    fn as_f16(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| f32_to_f16(x)).collect()
    }

    /// The input of a product after `act_mode`, in double precision.
    fn activation_f64(x: &[f64], rms_w: &[u16], k: usize, act_mode: i32) -> Vec<f64> {
        match act_mode {
            2 => {
                let ss: f64 = x[..k].iter().map(|v| v * v).sum();
                let rstd = 1.0 / (ss / k as f64 + 1e-6).sqrt();
                (0..k).map(|c| x[c] * rstd * bf(rms_w[c]) as f64).collect()
            }
            1 => (0..k).map(|c| x[c] / (1.0 + (-x[c]).exp()) * x[k + c]).collect(),
            3 => (0..k)
                .map(|c| {
                    let v = x[c];
                    0.5 * v * (1.0 + (0.797_884_560_802_865_4 * (v + 0.044715 * v * v * v)).tanh())
                })
                .collect(),
            _ => x[..k].to_vec(),
        }
    }

    /// A row's result is the double-precision sum to seven digits, where rounding the
    /// activation or the sum to BF16 would leave three: for each activation, an FP32 and
    /// an FP16 input, and a residual that is also the output.
    #[test]
    fn fused_gemv_over_f32_rounds_nothing_between_input_and_output() {
        let (n, k) = (300usize, 520usize);
        let weight = as_bf16(&pattern(n * k, 21));
        let bias = as_bf16(&pattern(n, 22));
        let residual = pattern(n, 23);
        let rms_w = as_bf16(&pattern(k, 24).iter().map(|v| v + 1.0).collect::<Vec<_>>());
        let x32 = pattern(2 * k, 25);
        let x16 = as_f16(&x32);
        for act_mode in 0..4 {
            for x_is_f16 in [false, true] {
                let x64: Vec<f64> = if x_is_f16 {
                    x16.iter().map(|&v| f16_to_f32(v) as f64).collect()
                } else {
                    x32.iter().map(|&v| v as f64).collect()
                };
                let act = activation_f64(&x64, &rms_w, k, act_mode);
                let x_ptr = if x_is_f16 {
                    x16.as_ptr() as *const c_void
                } else {
                    x32.as_ptr() as *const c_void
                };
                let mut out = residual.clone();
                unsafe {
                    dk_gemv_fused_f32(
                        x_ptr,
                        i32::from(x_is_f16),
                        rms_w.as_ptr() as *const c_void,
                        1e-6,
                        weight.as_ptr() as *const c_void,
                        bias.as_ptr() as *const c_void,
                        out.as_ptr(),
                        out.as_mut_ptr(),
                        n as i32,
                        k as i32,
                        act_mode,
                        std::ptr::null_mut(),
                    );
                }
                for row in 0..n {
                    let want: f64 = (0..k)
                        .map(|c| bf(weight[row * k + c]) as f64 * act[c])
                        .sum::<f64>()
                        + bf(bias[row]) as f64
                        + residual[row] as f64;
                    let got = out[row] as f64;
                    assert!(
                        (got - want).abs() <= 2e-5 * (1.0 + want.abs()),
                        "act {act_mode} f16 {x_is_f16} row {row}: {got} vs {want}"
                    );
                }
            }
        }
    }

    /// `rows * blocks` Q8_0 blocks: a half-precision scale and 32 signed bytes each.
    fn q8_0_blocks(rows: usize, blocks: usize, seed: u32) -> (Vec<u8>, Vec<f64>) {
        let (mut raw, mut vals) = (Vec::new(), Vec::new());
        let q = pattern(rows * blocks * 32, seed);
        for b in 0..rows * blocks {
            let d = f16::from_f32(0.01 + 0.001 * (b % 7) as f32);
            raw.extend_from_slice(&d.to_bits().to_le_bytes());
            for i in 0..32 {
                let v = (q[b * 32 + i] * 250.0) as i8;
                raw.push(v as u8);
                vals.push(v as f64 * d.to_f32() as f64);
            }
        }
        (raw, vals)
    }

    /// A matrix in GGUF blocks gives the sums of its decoded values to within the rounding of
    /// the input to 16 bits, and a table in GGUF blocks the decoded rows of the tokens asked
    /// for.
    #[test]
    fn gguf_blocks_are_decoded_and_multiplied_in_f32() {
        let (n, k) = (40usize, 96usize);
        let (raw, w) = q8_0_blocks(n, k / 32, 31);
        let x = pattern(k, 32);
        let residual = pattern(n, 33);
        let mut out = vec![0f32; n];
        let ran = unsafe {
            dk_gguf_gemv_fused_f32(
                x.as_ptr() as *const c_void,
                0,
                std::ptr::null(),
                0.0,
                raw.as_ptr(),
                8,
                std::ptr::null(),
                residual.as_ptr(),
                out.as_mut_ptr(),
                n as i32,
                k as i32,
                0,
                std::ptr::null_mut(),
            )
        };
        assert!(ran);
        for row in 0..n {
            let terms = (0..k).map(|c| w[row * k + c] * x[c] as f64);
            let want: f64 = terms.clone().sum::<f64>() + residual[row] as f64;
            // Where the processor has the packed product, the input is rounded to 16 bits.
            let size: f64 = terms.map(f64::abs).sum();
            assert!((out[row] as f64 - want).abs() <= 3e-5 * size + 2e-5, "row {row}");
        }

        let ids = [7i32, 0, 39, 400, -3];
        let mut rows = vec![0f32; ids.len() * k];
        let ran = unsafe {
            dk_llm_embed_gather_gguf_f32(
                raw.as_ptr(),
                8,
                ids.as_ptr(),
                rows.as_mut_ptr(),
                ids.len() as i32,
                n as i32,
                k as i32,
                std::ptr::null_mut(),
            )
        };
        assert!(ran);
        for (t, &row) in [7usize, 0, 39, 39, 0].iter().enumerate() {
            for c in 0..k {
                assert_eq!(rows[t * k + c], w[row * k + c] as f32, "token {t} column {c}");
            }
        }
        // A width that is not whole blocks is refused.
        assert!(!unsafe {
            dk_llm_embed_gather_gguf_f32(
                raw.as_ptr(),
                8,
                ids.as_ptr(),
                rows.as_mut_ptr(),
                1,
                n as i32,
                k as i32 - 1,
                std::ptr::null_mut(),
            )
        });
    }

    #[test]
    fn a_bf16_table_is_gathered_as_f32() {
        let (vocab, dim) = (10usize, 6usize);
        let table = as_bf16(&pattern(vocab * dim, 35));
        let ids = [3i32, 0, 9, 42, -1];
        let mut out = vec![0f32; ids.len() * dim];
        unsafe {
            dk_llm_embed_gather_bf16_table_f32(
                table.as_ptr() as *const c_void,
                ids.as_ptr(),
                out.as_mut_ptr(),
                ids.len() as i32,
                vocab as i32,
                dim as i32,
                std::ptr::null_mut(),
            );
        }
        for (t, &row) in [3usize, 0, 9, 9, 0].iter().enumerate() {
            for c in 0..dim {
                assert_eq!(out[t * dim + c], bf(table[row * dim + c]));
            }
        }
    }

    /// The queries and keys are normed and rotated at the cache position in FP32 and are
    /// right to FP16's eleven bits, the values are only rounded, and a position past the
    /// tables reads their last row.
    #[test]
    fn a_decoded_tokens_queries_and_keys_are_normed_and_rotated_before_rounding() {
        let (h_q, h_k, head_dim, seq) = (3usize, 2usize, 16usize, 4usize);
        let half = head_dim / 2;
        let angles = pattern(seq * half, 41);
        let cos: Vec<f32> = angles.iter().map(|a| (a * 3.0).cos()).collect();
        let sin: Vec<f32> = angles.iter().map(|a| (a * 3.0).sin()).collect();
        let qkv = pattern((h_q + 2 * h_k) * head_dim, 42);
        let q_w = as_bf16(&pattern(head_dim, 43).iter().map(|v| v + 1.0).collect::<Vec<_>>());
        let k_w = as_bf16(&pattern(head_dim, 44).iter().map(|v| v + 2.0).collect::<Vec<_>>());
        for (cache_pos, row) in [(2i32, 2usize), (9, seq - 1)] {
            let mut out = vec![0u16; qkv.len()];
            unsafe {
                dk_qkv_rms_rope_decode_f32_to_f16(
                    qkv.as_ptr(),
                    out.as_mut_ptr() as *mut c_void,
                    q_w.as_ptr() as *const c_void,
                    k_w.as_ptr() as *const c_void,
                    cos.as_ptr(),
                    sin.as_ptr(),
                    &cache_pos,
                    h_q as i32,
                    h_k as i32,
                    head_dim as i32,
                    seq as i32,
                    1e-6,
                    0,
                    std::ptr::null_mut(),
                );
            }
            for head in 0..h_q + h_k {
                let at = head * head_dim;
                let w = if head < h_q { &q_w } else { &k_w };
                let ss: f64 = (0..head_dim).map(|d| (qkv[at + d] as f64).powi(2)).sum();
                let rstd = 1.0 / (ss / head_dim as f64 + 1e-6).sqrt();
                let normed = |d: usize| qkv[at + d] as f64 * rstd * bf(w[d]) as f64;
                for p in 0..half {
                    let (c, s) = (cos[row * half + p] as f64, sin[row * half + p] as f64);
                    let (x0, x1) = (normed(p), normed(half + p));
                    for (d, want) in [(p, x0 * c - x1 * s), (half + p, x1 * c + x0 * s)] {
                        let got = f16_to_f32(out[at + d]) as f64;
                        assert!(
                            (got - want).abs() <= 6e-4 * (1e-3 + want.abs()),
                            "position {cache_pos} head {head} d {d}: {got} vs {want}"
                        );
                    }
                }
            }
            let values = (h_q + h_k) * head_dim;
            assert_eq!(&out[values..], &as_f16(&qkv[values..])[..]);
        }
    }

    /// FP16 attention over a cache gives the softmax-weighted values to FP16's precision
    /// and appends the new key and value at the cache position.
    #[test]
    fn one_row_f16_attention_matches_softmax_over_the_cache() {
        let (hq, hkv, head_dim, max_len, pos) = (4usize, 2usize, 16usize, 9usize, 5usize);
        let kv_width = hkv * head_dim;
        let mut k_cache = as_f16(&pattern(max_len * kv_width, 51));
        let mut v_cache = as_f16(&pattern(max_len * kv_width, 52));
        let k_new = as_f16(&pattern(kv_width, 53));
        let v_new = as_f16(&pattern(kv_width, 54));
        let q = as_f16(&pattern(hq * head_dim, 55).iter().map(|v| v * 8.0).collect::<Vec<_>>());
        let mut out = vec![0u16; hq * head_dim];
        let cache_pos = [pos as i32];
        unsafe {
            dk_gqa_decode_fallback_f16(
                q.as_ptr() as *const c_void,
                k_cache.as_mut_ptr() as *mut c_void,
                v_cache.as_mut_ptr() as *mut c_void,
                k_new.as_ptr() as *const c_void,
                v_new.as_ptr() as *const c_void,
                cache_pos.as_ptr(),
                out.as_mut_ptr() as *mut c_void,
                max_len as i32,
                hq as i32,
                hkv as i32,
                head_dim as i32,
                std::ptr::null_mut(),
            );
        }
        assert_eq!(&k_cache[pos * kv_width..(pos + 1) * kv_width], &k_new[..]);
        assert_eq!(&v_cache[pos * kv_width..(pos + 1) * kv_width], &v_new[..]);
        let at = |buf: &[u16], t: usize, hk: usize, d: usize| {
            f16_to_f32(buf[t * kv_width + hk * head_dim + d]) as f64
        };
        for head in 0..hq {
            let hk = head / (hq / hkv);
            let scores: Vec<f64> = (0..=pos)
                .map(|t| {
                    (0..head_dim)
                        .map(|d| f16_to_f32(q[head * head_dim + d]) as f64 * at(&k_cache, t, hk, d))
                        .sum::<f64>()
                        / (head_dim as f64).sqrt()
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::MIN, f64::max);
            let total: f64 = scores.iter().map(|s| (s - max).exp()).sum();
            for d in 0..head_dim {
                let want: f64 = (0..=pos)
                    .map(|t| (scores[t] - max).exp() / total * at(&v_cache, t, hk, d))
                    .sum();
                let got = f16_to_f32(out[head * head_dim + d]) as f64;
                assert!((got - want).abs() < 4e-4, "head {head} d {d}: {got} vs {want}");
            }
        }
    }

    /// Greedy sampling tells apart two logits closer than BF16 could hold them.
    #[test]
    fn greedy_sampling_over_f32_logits_sees_differences_below_a_bf16_step() {
        let mut logits = pattern(40_000, 61);
        logits[17_003] = 9.0;
        logits[31_007] = 9.001;
        let (mut cur, mut gen, mut step, mut pos, mut rng) = (-7i32, [-1i32; 2], 1i32, 10i32, 1u64);
        unsafe {
            dk_llm_sample_token_f32(
                logits.as_ptr(),
                std::ptr::null_mut(),
                &mut cur,
                gen.as_mut_ptr(),
                &mut step,
                &mut pos,
                &mut rng,
                logits.len() as i32,
                2,
                0,
                1.0,
                50,
                0.9,
                std::ptr::null_mut(),
            );
        }
        assert_eq!((cur, gen, step, pos), (31_007, [-1, 31_007], 2, 11));
    }
}
