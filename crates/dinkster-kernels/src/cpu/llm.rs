//! Entries of autoregressive decoding: the fused one-row matrix-vector product, the embedding
//! gather, query and key normalisation with rotary positions, the key and value cache, the
//! one-row attention over that cache, and the token sampler.

use super::simd;
use super::{bf, for_each_run, gelu_tanh, round_bf, silu, to_bf, Shared, SharedConst};
use std::ffi::c_void;

/// The input of a fused one-row product after its activation, as FP32 values that are
/// exactly representable in BF16, which is how the CUDA kernels hold it.
///
/// `act_mode`: `0` none, `1` SwiGLU over `x[0..2k]`, `2` RMSNorm with `rms_w`, `3` tanh GELU.
pub(crate) unsafe fn fused_activation(
    x: *const u16,
    rms_w: *const u16,
    rms_eps: f32,
    k: usize,
    act_mode: i32,
) -> Vec<f32> {
    let mut act = vec![0f32; k];
    match act_mode {
        2 => {
            let x = std::slice::from_raw_parts(x, k);
            let sum_sq: f32 = x.iter().map(|&v| bf(v) * bf(v)).sum();
            let rstd = 1.0 / (sum_sq / k as f32 + rms_eps).sqrt();
            for (c, (a, &v)) in act.iter_mut().zip(x).enumerate() {
                let w = if rms_w.is_null() { 1.0 } else { bf(*rms_w.add(c)) };
                *a = round_bf(round_bf(bf(v) * rstd) * w);
            }
        }
        1 => {
            let gate = std::slice::from_raw_parts(x, k);
            let up = std::slice::from_raw_parts(x.add(k), k);
            for ((a, &g), &u) in act.iter_mut().zip(gate).zip(up) {
                *a = round_bf(round_bf(silu(bf(g))) * bf(u));
            }
        }
        3 => {
            let x = std::slice::from_raw_parts(x, k);
            for (a, &v) in act.iter_mut().zip(x) {
                *a = round_bf(gelu_tanh(bf(v)));
            }
        }
        _ => {
            let x = std::slice::from_raw_parts(x, k);
            for (a, &v) in act.iter_mut().zip(x) {
                *a = bf(v);
            }
        }
    }
    act
}

/// A fused one-row product's result for one output row: the bias added, then the residual
/// added to the rounded sum when there is one.
#[inline(always)]
pub(crate) unsafe fn fused_epilogue(
    mut acc: f32,
    row: usize,
    bias: *const u16,
    residual: *const u16,
) -> u16 {
    if !bias.is_null() {
        acc += bf(*bias.add(row));
    }
    if !residual.is_null() {
        acc = bf(*residual.add(row)) + round_bf(acc);
    }
    to_bf(acc)
}

/// `out[n] = round(act(x) . weight[n, :] + bias[n])`, or `residual[n]` plus that when
/// `residual` is given.
///
/// `act_mode`: `0` none, `1` SwiGLU over `x[0..2K]`, `2` RMSNorm with `rms_w`, `3` tanh GELU.
/// The activated vector is rounded to BF16 before the product, as the CUDA kernel stores it.
/// `out` may be `x` or `residual`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_bf16_gemv_fused(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    weight_bf16: *const c_void,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
    n: i32,
    k: i32,
    act_mode: i32,
    _stream: *mut c_void,
) {
    if n <= 0 || k <= 0 {
        return;
    }
    let (n, k) = (n as usize, k as usize);
    let act = fused_activation(x_bf16 as *const u16, rms_w_bf16 as *const u16, rms_eps, k, act_mode);

    let dot = simd::dot_bf16_f32();
    let act = &act;
    let (weight, bias, residual, out) = (
        SharedConst(weight_bf16 as *const u16),
        SharedConst(bias_bf16 as *const u16),
        SharedConst(residual_bf16 as *const u16),
        Shared(out_bf16 as *mut u16),
    );
    // A run of rows covers at least `64 Ki` multiply-adds.
    let min_rows = ((64usize << 10) / k).max(1);
    for_each_run(n, min_rows, n * k, move |first, count| {
        let (weight, bias, residual, out) = (weight, bias, residual, out);
        for row in first..first + count {
            let acc = dot(weight.0.add(row * k), act.as_ptr(), k);
            *out.0.add(row) = fused_epilogue(acc, row, bias.0, residual.0);
        }
    });
}

/// Undoes the rotation of one group of 256 values in place: four passes of the 4-point
/// transform `y = sum(group of 4) - 2 * mirrored element`, at strides 1, 4, 16 and 64, then
/// a scale of `1 / 16`.
fn unrotate_256(v: &mut [f32; 256]) {
    let mut stride = 1usize;
    while stride <= 64 {
        let prev = *v;
        for (i, out) in v.iter_mut().enumerate() {
            let q = (i / stride) & 3;
            let base = i - q * stride;
            let sum = prev[base] + prev[base + stride] + prev[base + 2 * stride] + prev[base + 3 * stride];
            *out = sum - 2.0 * prev[base + (3 - q) * stride];
        }
        stride *= 4;
    }
    for x in v.iter_mut() {
        *x *= 0.0625;
    }
}

/// Row `token_ids[t]` of the embedding table into `out[t, :]`, a token id clamped into the
/// table. An INT8 table is scaled by its row or table scale and, with
/// `convrot_group_size == 256`, un-rotated in groups of 256 columns.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_llm_embed_gather_bf16(
    weight: *const c_void,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    is_int8: i32,
    convrot_group_size: i32,
    token_ids_dev: *const i32,
    out_bf16: *mut c_void,
    num_tokens: i32,
    vocab_size: i32,
    dim: i32,
    _stream: *mut c_void,
) {
    if num_tokens <= 0 || dim <= 0 || vocab_size <= 0 {
        return;
    }
    let dim = dim as usize;
    let out = out_bf16 as *mut u16;
    for t in 0..num_tokens as usize {
        let tok = (*token_ids_dev.add(t)).clamp(0, vocab_size - 1) as usize;
        let out_row = std::slice::from_raw_parts_mut(out.add(t * dim), dim);
        if is_int8 == 0 {
            let src = std::slice::from_raw_parts((weight as *const u16).add(tok * dim), dim);
            out_row.copy_from_slice(src);
            continue;
        }
        let src = std::slice::from_raw_parts((weight as *const i8).add(tok * dim), dim);
        let scale = if w_scale_is_scalar != 0 { *w_scales } else { *w_scales.add(tok) };
        if convrot_group_size == 256 {
            for (g, out_group) in out_row.chunks_mut(256).enumerate() {
                let mut v = [0f32; 256];
                for (i, &q) in src[g * 256..].iter().take(256).enumerate() {
                    v[i] = q as f32 * scale;
                }
                unrotate_256(&mut v);
                for (o, &x) in out_group.iter_mut().zip(&v) {
                    *o = to_bf(x);
                }
            }
        } else {
            for (o, &q) in out_row.iter_mut().zip(src) {
                *o = to_bf(q as f32 * scale);
            }
        }
    }
}

/// Normalises one head in place by its root mean square and `norm_w (+ 1)`, when `norm` is
/// set, and rotates pairs `(p, pairs + p)` for `p < pairs` by `cos[p]`, `sin[p]` when the
/// tables are given. `double_round` rounds the normalised value before the weight is applied
/// as well as after, which is what the one-row decode kernel does.
#[allow(clippy::too_many_arguments)]
unsafe fn rms_rope_head(
    vec: *mut u16,
    norm: bool,
    norm_w: *const u16,
    bump: f32,
    eps: f32,
    head_dim: usize,
    pairs: usize,
    cos: *const f32,
    sin: *const f32,
    double_round: bool,
) {
    let v = std::slice::from_raw_parts_mut(vec, head_dim);
    let mut x = [0f32; 512];
    let x = &mut x[..head_dim];
    let mut sum_sq = 0f32;
    for (d, &raw) in x.iter_mut().zip(v.iter()) {
        *d = bf(raw);
        sum_sq += *d * *d;
    }
    if norm {
        let rstd = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
        for (d, xv) in x.iter_mut().enumerate() {
            let w = if norm_w.is_null() { 1.0 } else { bf(*norm_w.add(d)) } + bump;
            *xv = if double_round {
                round_bf(round_bf(*xv * rstd) * w)
            } else {
                round_bf(*xv * rstd * w)
            };
        }
    }
    if !cos.is_null() && !sin.is_null() && pairs > 0 {
        for p in 0..pairs {
            let (x0, x1) = (x[p], x[pairs + p]);
            let (c, s) = (*cos.add(p), *sin.add(p));
            v[p] = to_bf(c * x0 - s * x1);
            v[pairs + p] = to_bf(s * x0 + c * x1);
        }
        for d in 2 * pairs..head_dim {
            v[d] = to_bf(x[d]);
        }
    } else {
        for (o, &xv) in v.iter_mut().zip(x.iter()) {
            *o = to_bf(xv);
        }
    }
}

/// One token's query and key heads, normalised and rotated in place for the position
/// `*cache_pos_dev`, clamped into the tables.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_qk_rms_rope_decode_bf16(
    q_ptr: *mut c_void,
    k_ptr: *mut c_void,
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
    if h_q + h_k <= 0 || head_dim <= 0 || head_dim > 512 {
        return;
    }
    let head_dim = head_dim as usize;
    let half = head_dim / 2;
    let pos = (*cache_pos_dev).clamp(0, max_seq_len - 1) as usize;
    let (cos, sin) = (cos_table.add(pos * half), sin_table.add(pos * half));
    let bump = if add_one != 0 { 1.0 } else { 0.0 };
    for (base, heads, norm_w) in [
        (q_ptr as *mut u16, h_q, q_norm_w as *const u16),
        (k_ptr as *mut u16, h_k, k_norm_w as *const u16),
    ] {
        for h in 0..heads.max(0) as usize {
            rms_rope_head(
                base.add(h * head_dim),
                !norm_w.is_null(),
                norm_w,
                bump,
                eps,
                head_dim,
                half,
                cos,
                sin,
                true,
            );
        }
    }
}

/// Every position's query and key heads, normalised and rotated in place. Row `s` of the
/// queries starts `s * q_stride_s` elements into `q_base`, and likewise the keys; the
/// tables hold `rot_dim / 2` pairs for each position. Heads are normalised when a weight is
/// given or `eps > 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_qk_rms_rope_split_half_bf16(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    _stream: *mut c_void,
) {
    if seq_len <= 0 || head_dim <= 0 || head_dim > 512 {
        return;
    }
    let (seq_len, head_dim) = (seq_len as usize, head_dim as usize);
    let pairs = (rot_dim.max(0) as usize) / 2;
    let bump = if add_one != 0 { 1.0 } else { 0.0 };
    let (q, k) = (Shared(q_base as *mut u16), Shared(k_base as *mut u16));
    let (qw, kw) = (SharedConst(q_norm_w as *const u16), SharedConst(k_norm_w as *const u16));
    let (cos, sin) = (SharedConst(cos_table), SharedConst(sin_table));
    let heads = (h_q.max(0) + h_k.max(0)) as usize;
    for_each_run(seq_len, 1, seq_len * heads * head_dim * 4, move |first, count| {
        let (q, k, qw, kw, cos, sin) = (q, k, qw, kw, cos, sin);
        for s in first..first + count {
            let (c, sn) = if cos.0.is_null() || sin.0.is_null() {
                (std::ptr::null(), std::ptr::null())
            } else {
                (cos.0.add(s * pairs), sin.0.add(s * pairs))
            };
            for (base, stride, count_h, norm_w) in [
                (q.0, q_stride_s, h_q, qw.0),
                (k.0, k_stride_s, h_k, kw.0),
            ] {
                for h in 0..count_h.max(0) as usize {
                    rms_rope_head(
                        base.offset(s as isize * stride as isize).add(h * head_dim),
                        !norm_w.is_null() || eps > 0.0,
                        norm_w,
                        bump,
                        eps,
                        head_dim,
                        pairs,
                        c,
                        sn,
                        false,
                    );
                }
            }
        }
    });
}

/// Copies `seq_len` rows of `kv_width` keys and values, row `s` starting `s * src_row_stride`
/// elements into its source, to rows `start_pos + s` of the caches.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_kv_cache_write_prefill_bf16(
    k_src: *const c_void,
    v_src: *const c_void,
    src_row_stride: i64,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    start_pos: i32,
    seq_len: i32,
    kv_width: i32,
    _stream: *mut c_void,
) {
    if seq_len <= 0 || kv_width <= 0 {
        return;
    }
    let width = kv_width as usize;
    for s in 0..seq_len as usize {
        let src_off = s as isize * src_row_stride as isize;
        let dst_off = (start_pos as usize + s) * width;
        std::ptr::copy_nonoverlapping(
            (k_src as *const u16).offset(src_off),
            (k_cache as *mut u16).add(dst_off),
            width,
        );
        std::ptr::copy_nonoverlapping(
            (v_src as *const u16).offset(src_off),
            (v_cache as *mut u16).add(dst_off),
            width,
        );
    }
}

/// One token's attention over the cache. With `k_new` and `v_new` given they are first
/// written to the cache at `*cache_pos_dev` and attended to; query head `h` reads key and
/// value head `h / (hq / hkv)`. `out[h, :] = softmax(q[h] . K^T / sqrt(head_dim)) V`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gqa_decode_fallback_bf16(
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
        simd::dot_bf16_f32(),
        simd::axpy_bf16(),
        bf,
        to_bf,
    );
}

/// `dk_gqa_decode_fallback_bf16` over a 16-bit float type given by its inner loops and its
/// conversions to and from FP32.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gqa_decode_16(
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
    dot: simd::DotBf16F32,
    axpy: simd::AxpyBf16,
    widen: fn(u16) -> f32,
    narrow: fn(f32) -> u16,
) {
    if hq <= 0 || hkv <= 0 || head_dim <= 0 || max_kv_len <= 0 {
        return;
    }
    let (hq, hkv, head_dim) = (hq as usize, hkv as usize, head_dim as usize);
    let kv_width = hkv * head_dim;
    let pos = (*cache_pos_dev).clamp(0, max_kv_len - 1) as usize;
    let appended = !k_new.is_null() && !v_new.is_null();
    if appended {
        std::ptr::copy_nonoverlapping(
            k_new as *const u16,
            (k_cache as *mut u16).add(pos * kv_width),
            kv_width,
        );
        std::ptr::copy_nonoverlapping(
            v_new as *const u16,
            (v_cache as *mut u16).add(pos * kv_width),
            kv_width,
        );
    }
    let seq_len = if !k_new.is_null() { pos + 1 } else { pos };
    let scale = 1.0 / (head_dim as f32).sqrt();
    let groups = (hq / hkv).max(1);
    let (q, k_cache, v_cache, out) = (
        SharedConst(q as *const u16),
        SharedConst(k_cache as *const u16),
        SharedConst(v_cache as *const u16),
        Shared(out as *mut u16),
    );
    for_each_run(hq, 1, hq * seq_len * head_dim * 2, move |first, count| {
        let (q, k_cache, v_cache, out) = (q, k_cache, v_cache, out);
        let mut q_f32 = vec![0f32; head_dim];
        let mut scores = vec![0f32; seq_len];
        let mut acc = vec![0f32; head_dim];
        for head in first..first + count {
            let head_kv = (head / groups).min(hkv - 1);
            let q_h = std::slice::from_raw_parts(q.0.add(head * head_dim), head_dim);
            for (d, &v) in q_f32.iter_mut().zip(q_h) {
                *d = widen(v);
            }
            let mut max = f32::NEG_INFINITY;
            for (t, s) in scores.iter_mut().enumerate() {
                let k_t = k_cache.0.add(t * kv_width + head_kv * head_dim);
                *s = dot(k_t, q_f32.as_ptr(), head_dim) * scale;
                max = max.max(*s);
            }
            acc.fill(0.0);
            let mut total = 0f32;
            for (t, &s) in scores.iter().enumerate() {
                let p = (s - max).exp();
                total += p;
                let v_t = v_cache.0.add(t * kv_width + head_kv * head_dim);
                axpy(p, v_t, acc.as_mut_ptr(), head_dim);
            }
            let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
            let out_h = std::slice::from_raw_parts_mut(out.0.add(head * head_dim), head_dim);
            for (o, &a) in out_h.iter_mut().zip(&acc) {
                *o = narrow(a * inv);
            }
        }
    });
}

/// Picks the next token from `logits`, writes it to `*cur_tok_dev` and
/// `gen_ids_dev[*step_idx_dev]`, and advances `*step_idx_dev` and `*cache_pos_dev`.
///
/// Greedy when `do_sample == 0`, the temperature is zero or `top_k == 1`: the largest
/// logit, the lowest index among equals. Otherwise it samples from the `top_k` (zero means all)
/// best candidates after temperature and the `top_p` cutoff, with an xorshift64* draw from
/// `*rng_state_dev`. `sampler_scratch_dev` is not used.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_llm_sample_token_bf16(
    logits_bf16: *const c_void,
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
    let logits = std::slice::from_raw_parts(logits_bf16 as *const u16, vocab_size as usize);
    sample_token(
        logits.iter().map(|&raw| bf(raw)),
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

pub(crate) unsafe extern "C" fn sample_sorted(s: &crate::vtable::TokenSampling, _stream: *mut c_void) -> i32 {
    let n = s.vocab as usize;
    let seen = if s.repetition != 1.0 || s.presence != 0.0 {
        if s.scratch_bytes < n {
            return -1;
        }
        let mask = std::slice::from_raw_parts_mut(s.scratch.cast::<u8>(), n);
        mask.fill(0);
        for &id in std::slice::from_raw_parts(s.generated, *s.step as usize) {
            mask[id as usize] = 1;
        }
        Some(mask)
    } else {
        None
    };
    let logits = (0..n).map(|i| {
        let x = if s.fp32 != 0 {
            *s.logits.cast::<f32>().add(i)
        } else {
            bf(*s.logits.cast::<u16>().add(i))
        };
        if seen.as_ref().is_some_and(|mask| mask[i] != 0) {
            (if x < 0.0 { x * s.repetition } else { x / s.repetition }) - s.presence
        } else {
            x
        }
    });
    sample_token(logits, s.current, s.generated, s.step, s.position, s.rng, s.max_steps,
        1, s.temperature, s.top_k, s.top_p, s.min_p);
    0
}

/// `dk_llm_sample_token_bf16` over the logits `logits` yields in vocabulary order.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sample_token(
    logits: impl Iterator<Item = f32>,
    cur_tok_dev: *mut i32,
    gen_ids_dev: *mut i32,
    step_idx_dev: *mut i32,
    cache_pos_dev: *mut i32,
    rng_state_dev: *mut u64,
    max_steps: i32,
    do_sample: i32,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    min_p: f32,
) {
    let chosen = if do_sample == 0 || temperature <= 1e-5 || top_k == 1 {
        let mut best = f32::NEG_INFINITY;
        let mut token = 0;
        for (i, v) in logits.enumerate() {
            if v > best {
                best = v;
                token = i as i32;
            }
        }
        token
    } else {
        let mut candidates: Vec<_> = logits.enumerate().map(|(i, v)| (i as i32, v)).collect();
        let rank = |a: &(i32, f32), b: &(i32, f32)| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        };
        if top_k > 0 && (top_k as usize) < candidates.len() {
            candidates.select_nth_unstable_by(top_k as usize, rank);
            candidates.truncate(top_k as usize);
        }
        candidates.sort_unstable_by(rank);
        let max = candidates[0].1;
        for (_, v) in &mut candidates {
            *v = ((*v - max) / temperature).exp();
        }
        let keep = candidates.partition_point(|&(_, p)| p >= min_p);
        candidates.truncate(keep.max(1));
        let sum: f32 = candidates.iter().map(|&(_, p)| p).sum();
        let mut kept_sum = 0.0;
        for (k, &(_, p)) in candidates.iter().enumerate() {
            kept_sum += p;
            if top_p < 1.0 && kept_sum >= top_p * sum {
                candidates.truncate(k + 1);
                break;
            }
        }

        let mut st = *rng_state_dev;
        if st == 0 {
            st = 0x9e37_79b9_7f4a_7c15;
        }
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        *rng_state_dev = st;
        let rnd = st.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((rnd >> 40) as f32 * (1.0 / 16_777_216.0)) * kept_sum;

        let mut acc_p = 0f32;
        candidates
            .iter()
            .find(|(_, p)| {
                acc_p += p;
                u < acc_p
            })
            .unwrap_or_else(|| candidates.last().unwrap())
            .0
    };

    *cur_tok_dev = chosen;
    let step = *step_idx_dev;
    if step >= 0 && step < max_steps {
        *gen_ids_dev.add(step as usize) = chosen;
    }
    *step_idx_dev = step + 1;
    *cache_pos_dev += 1;
}

#[cfg(test)]
mod tests {
    use super::super::tests::{as_bf16, pattern};
    use super::*;

    /// The fused product equals activation, rounding, product, bias and residual done one
    /// after the other, for each activation, on rows enough to be shared out over threads.
    #[test]
    fn fused_gemv_matches_its_steps_done_separately() {
        let (n, k) = (700usize, 520usize);
        let weight = as_bf16(&pattern(n * k, 21));
        let bias = as_bf16(&pattern(n, 22));
        let residual = as_bf16(&pattern(n, 23));
        let rms_w = as_bf16(&pattern(k, 24).iter().map(|v| v + 1.0).collect::<Vec<_>>());
        let x = as_bf16(&pattern(2 * k, 25));
        for act_mode in 0..4 {
            let act: Vec<f32> = match act_mode {
                2 => {
                    let ss: f32 = x[..k].iter().map(|&v| bf(v) * bf(v)).sum();
                    let rstd = 1.0 / (ss / k as f32 + 1e-6).sqrt();
                    (0..k).map(|c| round_bf(round_bf(bf(x[c]) * rstd) * bf(rms_w[c]))).collect()
                }
                1 => (0..k).map(|c| round_bf(round_bf(silu(bf(x[c]))) * bf(x[k + c]))).collect(),
                3 => (0..k).map(|c| round_bf(gelu_tanh(bf(x[c])))).collect(),
                _ => (0..k).map(|c| bf(x[c])).collect(),
            };
            for with_residual in [false, true] {
                let mut out = vec![0u16; n];
                unsafe {
                    dk_bf16_gemv_fused(
                        x.as_ptr() as *const c_void,
                        rms_w.as_ptr() as *const c_void,
                        1e-6,
                        weight.as_ptr() as *const c_void,
                        bias.as_ptr() as *const c_void,
                        if with_residual { residual.as_ptr() as *const c_void } else { std::ptr::null() },
                        out.as_mut_ptr() as *mut c_void,
                        n as i32,
                        k as i32,
                        act_mode,
                        std::ptr::null_mut(),
                    );
                }
                for row in 0..n {
                    let mut acc = 0f64;
                    for c in 0..k {
                        acc += bf(weight[row * k + c]) as f64 * act[c] as f64;
                    }
                    let mut want = acc as f32 + bf(bias[row]);
                    if with_residual {
                        want = bf(residual[row]) + round_bf(want);
                    }
                    let got = bf(out[row]);
                    assert!(
                        (got - want).abs() <= 0.01 * (1.0 + want.abs()),
                        "act {act_mode} residual {with_residual} row {row}: {got} vs {want}"
                    );
                }
            }
        }
    }

    /// The four-pass transform is its own inverse up to the scale it applies, so applying
    /// it twice gives the input back.
    #[test]
    fn unrotating_a_group_twice_returns_it() {
        let src = pattern(256, 31);
        let mut v = [0f32; 256];
        v.copy_from_slice(&src);
        unrotate_256(&mut v);
        assert!(v.iter().zip(&src).any(|(a, b)| (a - b).abs() > 1e-3));
        unrotate_256(&mut v);
        for (a, b) in v.iter().zip(&src) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn embed_gather_copies_the_rows_of_the_tokens_asked_for() {
        let (vocab, dim) = (10usize, 6usize);
        let table: Vec<u16> = (0..vocab * dim).map(|i| i as u16).collect();
        let ids = [3i32, 0, 9, 42, -1];
        let mut out = vec![0u16; ids.len() * dim];
        unsafe {
            dk_llm_embed_gather_bf16(
                table.as_ptr() as *const c_void,
                std::ptr::null(),
                0,
                0,
                0,
                ids.as_ptr(),
                out.as_mut_ptr() as *mut c_void,
                ids.len() as i32,
                vocab as i32,
                dim as i32,
                std::ptr::null_mut(),
            );
        }
        for (t, &row) in [3usize, 0, 9, 9, 0].iter().enumerate() {
            assert_eq!(&out[t * dim..(t + 1) * dim], &table[row * dim..(row + 1) * dim]);
        }
    }

    /// A rotation keeps each pair's length, the angle is the table's, and the decode entry
    /// rotates a head as the prefill entry rotates the same head at the same position.
    #[test]
    fn rotary_positions_rotate_pairs_and_both_entries_agree() {
        let (h_q, h_k, head_dim, seq) = (2usize, 1usize, 8usize, 3usize);
        let half = head_dim / 2;
        let angles = pattern(seq * half, 41);
        let cos: Vec<f32> = angles.iter().map(|a| (a * 3.0).cos()).collect();
        let sin: Vec<f32> = angles.iter().map(|a| (a * 3.0).sin()).collect();
        let stride = (h_q + h_k) * head_dim;
        let rows = as_bf16(&pattern(seq * stride, 42));

        let mut prefill = rows.clone();
        unsafe {
            dk_qk_rms_rope_split_half_bf16(
                prefill.as_mut_ptr() as *mut c_void,
                stride as i64,
                prefill.as_mut_ptr().add(h_q * head_dim) as *mut c_void,
                stride as i64,
                std::ptr::null(),
                std::ptr::null(),
                cos.as_ptr(),
                sin.as_ptr(),
                seq as i64,
                h_q as i32,
                h_k as i32,
                head_dim as i32,
                head_dim as i32,
                0.0,
                0,
                std::ptr::null_mut(),
            );
        }
        for s in 0..seq {
            for h in 0..h_q + h_k {
                let at = s * stride + h * head_dim;
                for p in 0..half {
                    let (x0, x1) = (bf(rows[at + p]), bf(rows[at + half + p]));
                    let (y0, y1) = (bf(prefill[at + p]), bf(prefill[at + half + p]));
                    let (c, sn) = (cos[s * half + p], sin[s * half + p]);
                    assert!((y0 - (c * x0 - sn * x1)).abs() < 5e-3);
                    assert!((y1 - (sn * x0 + c * x1)).abs() < 5e-3);
                }
            }
        }

        for s in 0..seq {
            let mut row = rows[s * stride..(s + 1) * stride].to_vec();
            let pos = [s as i32];
            unsafe {
                dk_qk_rms_rope_decode_bf16(
                    row.as_mut_ptr() as *mut c_void,
                    row.as_mut_ptr().add(h_q * head_dim) as *mut c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    cos.as_ptr(),
                    sin.as_ptr(),
                    pos.as_ptr(),
                    h_q as i32,
                    h_k as i32,
                    head_dim as i32,
                    seq as i32,
                    1e-6,
                    0,
                    std::ptr::null_mut(),
                );
            }
            assert_eq!(row, prefill[s * stride..(s + 1) * stride]);
        }
    }

    /// Decoding one token over a cache gives the softmax-weighted values, reads the kv head
    /// its group shares, and appends the new key and value at the cache position.
    #[test]
    fn one_row_attention_matches_softmax_over_the_cache() {
        let (hq, hkv, head_dim, max_len, pos) = (4usize, 2usize, 16usize, 9usize, 5usize);
        let kv_width = hkv * head_dim;
        let mut k_cache = as_bf16(&pattern(max_len * kv_width, 51));
        let mut v_cache = as_bf16(&pattern(max_len * kv_width, 52));
        let k_new = as_bf16(&pattern(kv_width, 53));
        let v_new = as_bf16(&pattern(kv_width, 54));
        let q = as_bf16(&pattern(hq * head_dim, 55).iter().map(|v| v * 8.0).collect::<Vec<_>>());
        let mut out = vec![0u16; hq * head_dim];
        let cache_pos = [pos as i32];
        unsafe {
            dk_gqa_decode_fallback_bf16(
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
        for head in 0..hq {
            let hk = head / (hq / hkv);
            let scores: Vec<f64> = (0..=pos)
                .map(|t| {
                    (0..head_dim)
                        .map(|d| {
                            bf(q[head * head_dim + d]) as f64
                                * bf(k_cache[t * kv_width + hk * head_dim + d]) as f64
                        })
                        .sum::<f64>()
                        / (head_dim as f64).sqrt()
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::MIN, f64::max);
            let total: f64 = scores.iter().map(|s| (s - max).exp()).sum();
            for d in 0..head_dim {
                let want: f64 = (0..=pos)
                    .map(|t| {
                        (scores[t] - max).exp() / total
                            * bf(v_cache[t * kv_width + hk * head_dim + d]) as f64
                    })
                    .sum();
                let got = bf(out[head * head_dim + d]) as f64;
                assert!((got - want).abs() < 5e-3, "head {head} d {d}: {got} vs {want}");
            }
        }
    }

    fn sample(
        logits: &[u16],
        do_sample: bool,
        temperature: f32,
        top_k: i32,
        top_p: f32,
        rng: &mut u64,
    ) -> (i32, [i32; 2], i32, i32) {
        let (mut cur, mut gen, mut step, mut pos) = (-7i32, [-1i32; 2], 1i32, 10i32);
        unsafe {
            dk_llm_sample_token_bf16(
                logits.as_ptr() as *const c_void,
                std::ptr::null_mut(),
                &mut cur,
                gen.as_mut_ptr(),
                &mut step,
                &mut pos,
                rng,
                logits.len() as i32,
                2,
                i32::from(do_sample),
                temperature,
                top_k,
                top_p,
                std::ptr::null_mut(),
            );
        }
        (cur, gen, step, pos)
    }

    /// Greedy sampling takes the largest logit and the lowest index among equals, records
    /// the token at the step, and advances the step and the cache position.
    #[test]
    fn greedy_sampling_takes_the_first_largest_logit_and_advances_the_counters() {
        let mut logits = as_bf16(&pattern(40_000, 61));
        logits[31_007] = to_bf(9.0);
        logits[17_003] = to_bf(9.0);
        let mut rng = 1u64;
        let (cur, gen, step, pos) = sample(&logits, false, 1.0, 50, 0.9, &mut rng);
        assert_eq!((cur, gen, step, pos), (17_003, [-1, 17_003], 2, 11));
        assert_eq!(rng, 1, "greedy sampling drew a random number");
    }

    #[test]
    fn sampling_keeps_clustered_candidates_and_honors_unlimited_k() {
        // Seed 35 draws 0.994016, in the last bucket for each of these uniform sets.
        let logits = vec![to_bf(1.0); 100];
        for (k, expected) in [(5, 4), (80, 79), (0, 99)] {
            let (cur, ..) = sample(&logits, true, 1.0, k, 1.0, &mut 35);
            assert_eq!(cur, expected, "top_k={k}");
        }
    }

    #[test]
    fn penalties_apply_once_per_generated_token_before_filtering() {
        // Token 0 was generated twice. Its score becomes 4 / 2 - 0.5 = 1.5,
        // so it survives min-p 0.5 against 2.0, but not min-p 0.7.
        let logits = [4.0f32, 2.0, -3.0];
        for (min_p, expected) in [(0.5, 0), (0.7, 1)] {
            let mut mask = [0u8; 3];
            let mut ids = [0, 0, -1];
            let (mut current, mut step, mut position, mut rng) = (-1, 2, 12, 35);
            let params = crate::vtable::TokenSampling {
                logits: logits.as_ptr().cast(),
                scratch: mask.as_mut_ptr().cast(),
                scratch_bytes: mask.len(),
                current: &mut current,
                generated: ids.as_mut_ptr(),
                step: &mut step,
                position: &mut position,
                rng: &mut rng,
                vocab: 3,
                max_steps: 3,
                fp32: 1,
                top_k: 0,
                temperature: 1.0,
                top_p: 1.0,
                min_p,
                repetition: 2.0,
                presence: 0.5,
            };
            assert_eq!(unsafe { sample_sorted(&params, std::ptr::null_mut()) }, 0);
            assert_eq!((current, ids[2], step, position), (expected, expected, 3, 13));
        }
    }

    /// Sampling draws only from the top-k candidates, more often from the likelier ones,
    /// and a top-p below the best candidate's share leaves only that one.
    #[test]
    fn sampling_draws_from_the_top_candidates_in_proportion() {
        let mut logits = vec![to_bf(-20.0); 20_000];
        logits[5] = to_bf(3.0);
        logits[9_000] = to_bf(2.0);
        logits[19_999] = to_bf(1.0);
        logits[300] = to_bf(0.0);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut counts = std::collections::HashMap::new();
        for _ in 0..4000 {
            let (cur, ..) = sample(&logits, true, 1.0, 3, 1.0, &mut rng);
            *counts.entry(cur).or_insert(0usize) += 1;
        }
        assert_eq!(counts.len(), 3, "{counts:?}");
        assert!(!counts.contains_key(&300));
        // Shares of e^3 : e^2 : e^1 are 0.665 : 0.245 : 0.090.
        for (tok, share) in [(5, 0.665), (9_000, 0.245), (19_999, 0.090)] {
            let got = counts[&tok] as f64 / 4000.0;
            assert!((got - share).abs() < 0.03, "token {tok}: {got} vs {share}");
        }
        for _ in 0..50 {
            let (cur, ..) = sample(&logits, true, 1.0, 3, 0.5, &mut rng);
            assert_eq!(cur, 5);
        }
    }
}
