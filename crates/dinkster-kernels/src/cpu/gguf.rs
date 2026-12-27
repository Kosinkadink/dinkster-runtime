//! Entries over GGUF block-quantized weights, decoded where they lie: no dequantized copy of
//! a weight matrix is kept.

use super::llm::{fused_activation, fused_epilogue};
use super::{for_each_run, to_bf, Shared, SharedConst};
use dinkster_safetensors::gguf::{dequant_one_block_f32, ggml_type_block_info, is_quantized_ggml_type};
// Only the AVX2 paths and the tests tell the types apart.
#[cfg(any(target_arch = "x86_64", test))]
use dinkster_safetensors::gguf::{
    GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use std::ffi::c_void;

/// `(elements, bytes)` of one block of `ggml_type` when rows of `k` elements are made of
/// whole blocks of a quantized type; `None` otherwise.
pub(super) fn row_blocks(ggml_type: u32, k: usize) -> Option<(usize, usize)> {
    if !is_quantized_ggml_type(ggml_type) {
        return None;
    }
    let (elems, bytes) = ggml_type_block_info(ggml_type).ok()?;
    (k % elems == 0).then_some((elems, bytes))
}

/// Decodes rows `row_offset .. row_offset + row_count` of a `[rows, k]` matrix of
/// `ggml_type` blocks into `out_tile[row_count, k]`, BF16 for `dtype_code == 2` and FP16 for
/// `1`. Returns `false`, having written nothing, for a type or shape it does not take.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gguf_dequant_tile(
    raw_blocks: *const u8,
    ggml_type: u32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    _stream: *mut c_void,
) -> bool {
    if k <= 0 || row_offset < 0 || !(dtype_code == 1 || dtype_code == 2) {
        return false;
    }
    let k = k as usize;
    let Some((elems, bytes)) = row_blocks(ggml_type, k) else {
        return false;
    };
    if row_count <= 0 {
        return true;
    }
    let (row_offset, rows) = (row_offset as usize, row_count as usize);
    let row_bytes = k / elems * bytes;
    let narrow: fn(f32) -> u16 = if dtype_code == 2 {
        to_bf
    } else {
        |x| half::f16::from_f32(x).to_bits()
    };
    let (raw, out) = (SharedConst(raw_blocks), Shared(out_tile as *mut u16));
    for_each_run(rows, 1, rows * k * 4, move |first, count| {
        let (raw, out) = (raw, out);
        let mut vals = vec![0f32; elems];
        for r in first..first + count {
            let src = std::slice::from_raw_parts(raw.0.add((row_offset + r) * row_bytes), row_bytes);
            let dst = std::slice::from_raw_parts_mut(out.0.add(r * k), k);
            for (blk, d) in src.chunks_exact(bytes).zip(dst.chunks_exact_mut(elems)) {
                dequant_one_block_f32(ggml_type, blk, &mut vals);
                for (o, &v) in d.iter_mut().zip(&vals) {
                    *o = narrow(v);
                }
            }
        }
    });
    true
}

/// Decodes row `token_ids_dev[t]` of a `[vocab_size, dim]` table of `ggml_type` blocks into
/// `out_bf16[t, :]`, a token id clamped into the table. Returns `false`, having written
/// nothing, for a type or shape it does not take.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_llm_embed_gather_gguf_bf16(
    raw_blocks: *const u8,
    ggml_type: u32,
    token_ids_dev: *const i32,
    out_bf16: *mut c_void,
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
    let mut vals = vec![0f32; elems];
    for t in 0..num_tokens.max(0) as usize {
        let tok = (*token_ids_dev.add(t)).clamp(0, vocab_size - 1) as usize;
        let src = std::slice::from_raw_parts(raw_blocks.add(tok * row_bytes), row_bytes);
        let dst = std::slice::from_raw_parts_mut((out_bf16 as *mut u16).add(t * dim), dim);
        for (blk, d) in src.chunks_exact(bytes).zip(dst.chunks_exact_mut(elems)) {
            dequant_one_block_f32(ggml_type, blk, &mut vals);
            for (o, &v) in d.iter_mut().zip(&vals) {
                *o = to_bf(v);
            }
        }
    }
    true
}

/// `dk_bf16_gemv_fused` with the weight matrix in `ggml_type` blocks, multiplied as `row_dot`
/// multiplies a row. Returns `false`, having written nothing, for a type or shape it does
/// not take.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gguf_gemv_fused_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    rms_eps: f32,
    raw_blocks: *const u8,
    ggml_type: u32,
    bias_bf16: *const c_void,
    residual_bf16: *const c_void,
    out_bf16: *mut c_void,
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
    let act = fused_activation(x_bf16 as *const u16, rms_w_bf16 as *const u16, rms_eps, k, act_mode);
    let act = &act;
    let packed = PackedInput::new(ggml_type, act);
    let packed = packed.as_ref();
    let (raw, bias, residual, out) = (
        SharedConst(raw_blocks),
        SharedConst(bias_bf16 as *const u16),
        SharedConst(residual_bf16 as *const u16),
        Shared(out_bf16 as *mut u16),
    );
    // Decoding an element costs about four multiply-adds.
    let min_rows = ((16usize << 10) / k).max(1);
    for_each_run(n, min_rows, n * k * 4, move |first, count| {
        let (raw, bias, residual, out) = (raw, bias, residual, out);
        let mut vals = vec![0f32; elems];
        for row in first..first + count {
            let at = raw.0.add(row * row_bytes);
            let acc = row_dot(packed, ggml_type, at, row_bytes, bytes, act, &mut vals);
            *out.0.add(row) = fused_epilogue(acc, row, bias.0, residual.0);
        }
    });
    true
}

/// `out[m, n] = x[m, k] @ W[n, k]^T + beta * out (+ bias_f32[n])` over FP32 `x` and `out`,
/// with `W` in `ggml_type` blocks and the rows of `out` `out_stride` elements apart. Many
/// rows over a type that has an integer product are multiplied as integers (`gguf_gemm`).
/// Otherwise each thread decodes a tile of weight rows to FP32 and multiplies it, so a
/// decoded value is neither rounded nor written anywhere but the cache of the core that
/// uses it. Returns
/// `false`, having written nothing, for a type or shape it does not take and when `out`
/// overlaps `x`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_gguf_gemm_f32(
    x: *const f32,
    raw_blocks: *const u8,
    ggml_type: u32,
    bias_f32: *const f32,
    out_f32: *mut f32,
    out_stride: i64,
    m: i64,
    n: i64,
    k: i64,
    beta: f32,
    _stream: *mut c_void,
) -> bool {
    if k <= 0 || out_stride < n {
        return false;
    }
    let k = k as usize;
    let Some((elems, bytes)) = row_blocks(ggml_type, k) else {
        return false;
    };
    if m <= 0 || n <= 0 {
        return true;
    }
    let (m, n, out_stride) = (m as usize, n as usize, out_stride as usize);
    let (x_begin, out_begin) = (x as usize, out_f32 as usize);
    if x_begin < out_begin + ((m - 1) * out_stride + n) * 4 && out_begin < x_begin + m * k * 4 {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    if super::gguf_gemm::gemm_f32(x, raw_blocks, ggml_type, elems, bytes, bias_f32, out_f32, out_stride, m, n, k, beta) {
        return true;
    }
    let row_bytes = k / elems * bytes;
    let decode = block_decoder(ggml_type);
    let raw = SharedConst(raw_blocks);
    let fill = move |r0: usize, tile: &mut [f32]| {
        let raw = raw;
        let src = std::slice::from_raw_parts(raw.0.add(r0 * row_bytes), tile.len() / k * row_bytes);
        for (blk, vals) in src.chunks_exact(bytes).zip(tile.chunks_exact_mut(elems)) {
            match decode {
                Some(decode) => decode(blk.as_ptr(), vals.as_mut_ptr()),
                None => dequant_one_block_f32(ggml_type, blk, vals),
            }
        }
    };
    dinkster_hal::cpu::gemm_f32_by_weight_rows(x, bias_f32, out_f32, out_stride, m, n, k, beta, &fill);
    true
}

/// Decodes one block at `blk` into the FP32 values at `vals`.
type BlockDecode = unsafe fn(blk: *const u8, vals: *mut f32);

/// A `BlockDecode` that gives the values `dequant_one_block_f32` gives, eight at a time, for
/// the types that have one on this processor (`avx2::available`): Q4_0, Q8_0, Q4_K, Q5_K,
/// Q6_K, IQ4_NL and IQ4_XS.
fn block_decoder(ggml_type: u32) -> Option<BlockDecode> {
    #[cfg(target_arch = "x86_64")]
    if avx2::available() {
        return match ggml_type {
            GGML_TYPE_Q4_0 => Some(avx2::decode_q4_0),
            GGML_TYPE_Q8_0 => Some(avx2::decode_q8_0),
            GGML_TYPE_Q4_K => Some(avx2::decode_q4_k),
            GGML_TYPE_Q5_K => Some(avx2::decode_q5_k),
            GGML_TYPE_Q6_K => Some(avx2::decode_q6_k),
            GGML_TYPE_IQ4_NL => Some(avx2::decode_iq4_nl),
            GGML_TYPE_IQ4_XS => Some(avx2::decode_iq4_xs),
            _ => None,
        };
    }
    let _ = ggml_type;
    None
}

/// `sum(decoded(row)[i] * x[i])` for one row of `k` elements in a type's blocks, with `x` as
/// `PackedInput` holds it.
type RowDot = unsafe fn(row: *const u8, ints: *const i16, scales: *const f32, sums: *const f32, k: usize) -> f32;

/// The input of a one-row product in the form the packed products read: 16-bit integers with
/// a scale for each group of them, so `x[i]` is `ints[i] * scales[i / group]` to within
/// `max|x| / 65534` over its group, and the sum of each group of `x`. The weights are
/// multiplied 16 at a time as integers without being decoded to FP32. A group is the values
/// one weight scale covers, 16 or 32 by the type, so one large input coarsens only its own
/// group. `x` is finite.
pub(super) struct PackedInput {
    ints: Vec<i16>,
    scales: Vec<f32>,
    sums: Vec<f32>,
    dot: RowDot,
}

impl PackedInput {
    /// `x` for the packed product of `ggml_type`, where this processor has one
    /// (`avx2::available`): Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS and the
    /// codebook types (IQ1, IQ2 and IQ3). The other types decode each block and multiply it
    /// (`dequant_one_block_f32`).
    pub(super) fn new(ggml_type: u32, x: &[f32]) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        if avx2::available() {
            let (group, dot): (usize, RowDot) = match ggml_type {
                GGML_TYPE_Q4_0 => (32, avx2::row_dot_q4_0),
                GGML_TYPE_Q8_0 => (32, avx2::row_dot_q8_0),
                GGML_TYPE_Q4_K => (32, avx2::row_dot_q4_k),
                GGML_TYPE_Q5_K => (32, avx2::row_dot_q5_k),
                GGML_TYPE_Q6_K => (16, avx2::row_dot_q6_k),
                GGML_TYPE_Q2_K => (16, super::gguf_gemm::row_dot_q2_k),
                GGML_TYPE_Q3_K => (16, super::gguf_gemm::row_dot_q3_k),
                GGML_TYPE_IQ2_XXS => (32, super::gguf_gemm::row_dot_iq2_xxs),
                GGML_TYPE_IQ3_XXS => (32, super::gguf_gemm::row_dot_iq3_xxs),
                GGML_TYPE_IQ3_S => (32, super::gguf_gemm::row_dot_iq3_s),
                GGML_TYPE_IQ1_S => (32, super::gguf_gemm::row_dot_iq1_s),
                GGML_TYPE_IQ2_XS => (16, super::gguf_gemm::row_dot_iq2_xs),
                GGML_TYPE_IQ2_S => (16, super::gguf_gemm::row_dot_iq2_s),
                GGML_TYPE_IQ1_M => (16, super::gguf_gemm::row_dot_iq1_m),
                GGML_TYPE_IQ4_NL => (32, avx2::row_dot_iq4_nl),
                GGML_TYPE_IQ4_XS => (32, avx2::row_dot_iq4_xs),
                _ => return None,
            };
            let mut ints = vec![0i16; x.len()];
            let mut scales = vec![0f32; x.len() / group];
            // SAFETY: the processor has what `avx2` needs, and `x` is whole groups.
            unsafe { avx2::to_i16_groups(x, group, &mut ints, &mut scales) };
            let sums = x.chunks_exact(group).map(|c| c.iter().sum()).collect();
            return Some(Self { ints, scales, sums, dot });
        }
        let _ = (ggml_type, x);
        None
    }

    /// The product of the row of `k` elements at `row` with the input.
    #[inline(always)]
    unsafe fn row_dot(&self, row: *const u8, k: usize) -> f32 {
        (self.dot)(row, self.ints.as_ptr(), self.scales.as_ptr(), self.sums.as_ptr(), k)
    }
}

/// One row's product: the packed product where the type has one, else a block decoded into
/// `vals` and multiplied at a time.
#[inline(always)]
pub(super) unsafe fn row_dot(
    packed: Option<&PackedInput>,
    ggml_type: u32,
    row: *const u8,
    row_bytes: usize,
    block_bytes: usize,
    x: &[f32],
    vals: &mut [f32],
) -> f32 {
    if let Some(packed) = packed {
        return packed.row_dot(row, x.len());
    }
    let src = std::slice::from_raw_parts(row, row_bytes);
    let mut acc = 0f32;
    for (blk, x) in src.chunks_exact(block_bytes).zip(x.chunks_exact(vals.len())) {
        dequant_one_block_f32(ggml_type, blk, vals);
        acc += dot_f32(vals, x);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
pub(super) mod avx2 {
    use std::arch::x86_64::*;

    /// Whether this processor runs this module: AVX2, FMA and F16C.
    pub(in crate::cpu) fn available() -> bool {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("f16c")
    }

    #[inline(always)]
    pub(in crate::cpu) unsafe fn f16_at(p: *const u8) -> f32 {
        let bits = u16::from_le_bytes([*p, *p.add(1)]);
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
    }

    #[inline(always)]
    pub(in crate::cpu) unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }

    /// Bytes `0..8` of `q` as eight floats.
    #[inline(always)]
    unsafe fn low8_ps(q: __m128i) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q))
    }

    /// `x` as 16-bit integers with a scale for each `group` of them (16 or 32): `x[i]` is
    /// `ints[i] * scales[i / group]` to within half of `max|x| / 32767` over its group. A
    /// group that is all zeros, or holds a value that is not finite, gets zeros.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn to_i16_groups(x: &[f32], group: usize, ints: &mut [i16], scales: &mut [f32]) {
        let sign = _mm256_set1_ps(-0.0);
        for g in 0..x.len() / group {
            let p = x.as_ptr().add(g * group);
            let mut largest = _mm256_setzero_ps();
            for i in (0..group).step_by(8) {
                largest = _mm256_max_ps(largest, _mm256_andnot_ps(sign, _mm256_loadu_ps(p.add(i))));
            }
            let m4 = _mm_max_ps(_mm256_castps256_ps128(largest), _mm256_extractf128_ps(largest, 1));
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let m = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
            let (to_int, scale) = if m > 0.0 && m.is_finite() { (32767.0 / m, m / 32767.0) } else { (0.0, 0.0) };
            *scales.get_unchecked_mut(g) = scale;
            let to_int = _mm256_set1_ps(to_int);
            let out = ints.as_mut_ptr().add(g * group);
            for i in (0..group).step_by(16) {
                let a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(i)), to_int));
                let b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(i + 8)), to_int));
                // Packing interleaves the halves of its operands; the permute undoes it.
                let packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0b11011000);
                _mm256_storeu_si256(out.add(i) as *mut __m256i, packed);
            }
        }
    }

    /// The eight 6-bit scales and the eight 6-bit minimums a Q4_K block packs into twelve
    /// bytes, each as eight floats.
    #[inline(always)]
    pub(in crate::cpu) unsafe fn q4_k_scales(s: *const u8) -> (__m256, __m256) {
        let lo = (s as *const u32).read_unaligned();
        let hi = (s.add(4) as *const u32).read_unaligned();
        let ext = (s.add(8) as *const u32).read_unaligned();
        let scales = (lo & 0x3f3f_3f3f) as u64
            | ((((ext & 0x0f0f_0f0f) | (((lo >> 6) & 0x0303_0303) << 4)) as u64) << 32);
        let minimums = (hi & 0x3f3f_3f3f) as u64
            | (((((ext >> 4) & 0x0f0f_0f0f) | (((hi >> 6) & 0x0303_0303) << 4)) as u64) << 32);
        (
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(scales as i64))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(minimums as i64))),
        )
    }

    /// The 32 unsigned bytes of `q` times the 32 integers at `x`, as eight partial sums.
    #[inline(always)]
    unsafe fn dot32(q: __m256i, x: *const __m256i) -> __m256i {
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(q)), _mm256_loadu_si256(x)),
            _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(q, 1)), _mm256_loadu_si256(x.add(1))),
        )
    }

    /// Q4_K: a block of 256 elements is `d` and `dmin` (FP16), twelve bytes that pack eight
    /// 6-bit scales and eight 6-bit minimums, and 128 bytes whose low nibbles are the even
    /// sub-blocks of 32 and whose high nibbles are the odd ones. An element is
    /// `d * scale * q - dmin * minimum`. `ints` has a scale for each 32.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_dot_q4_k(row: *const u8, ints: *const i16, scales: *const f32, sums: *const f32, k: usize) -> f32 {
        let nibble = _mm256_set1_epi8(0x0F);
        let mut acc = _mm256_setzero_ps();
        let mut min_acc = _mm256_setzero_ps();
        let mut factor = [0f32; 8];
        for b in 0..k / 256 {
            let blk = row.add(b * 144);
            let (d, dmin) = (f16_at(blk), f16_at(blk.add(2)));
            let (sub_scales, minimums) = q4_k_scales(blk.add(4));
            // What turns each sub-block's integer sum into its share of the product.
            let per_sub = _mm256_mul_ps(_mm256_mul_ps(sub_scales, _mm256_set1_ps(d)), _mm256_loadu_ps(scales.add(b * 8)));
            _mm256_storeu_ps(factor.as_mut_ptr(), per_sub);
            min_acc = _mm256_fmadd_ps(
                _mm256_mul_ps(minimums, _mm256_set1_ps(dmin)),
                _mm256_loadu_ps(sums.add(b * 8)),
                min_acc,
            );
            let x = ints.add(b * 256) as *const __m256i;
            for c in 0..4 {
                let v = _mm256_loadu_si256(blk.add(16 + 32 * c) as *const __m256i);
                let even = dot32(_mm256_and_si256(v, nibble), x.add(4 * c));
                let odd = dot32(_mm256_and_si256(_mm256_srli_epi16(v, 4), nibble), x.add(4 * c + 2));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(even), _mm256_broadcast_ss(&factor[2 * c]), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(odd), _mm256_broadcast_ss(&factor[2 * c + 1]), acc);
            }
        }
        hsum(_mm256_sub_ps(acc, min_acc))
    }

    /// The 32 signed bytes of `q` times the 32 integers at `x`, as eight partial sums.
    #[inline(always)]
    unsafe fn dot32_signed(q: __m256i, x: *const __m256i) -> __m256i {
        _mm256_add_epi32(
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)), _mm256_loadu_si256(x)),
            _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(q, 1)), _mm256_loadu_si256(x.add(1))),
        )
    }

    /// The low nibbles of sixteen bytes, then their high nibbles.
    #[inline(always)]
    pub(in crate::cpu) unsafe fn nibbles32(p: *const u8) -> __m256i {
        let v = _mm_loadu_si128(p as *const __m128i);
        let nibble = _mm256_set1_epi8(0x0F);
        _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(v, 4), v), nibble)
    }

    /// Each IQ4 code of `codes` as the signed byte it stands for.
    #[inline(always)]
    pub(in crate::cpu) unsafe fn iq4_values(codes: __m256i) -> __m256i {
        let table = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ));
        _mm256_shuffle_epi8(table, codes)
    }

    /// A Q5_K block's sub-blocks `2c` and `2c + 1` as bytes: nibbles laid out as in Q4_K
    /// at `blk + 48`, with a fifth bit for each from bits `2c` and `2c + 1` of the 32 bytes
    /// `fifth` at `blk + 16`.
    #[inline(always)]
    pub(in crate::cpu) unsafe fn q5_k_pair(blk: *const u8, fifth: __m256i, c: usize) -> (__m256i, __m256i) {
        let nibble = _mm256_set1_epi8(0x0F);
        let one = _mm256_set1_epi8(1);
        let v = _mm256_loadu_si256(blk.add(48 + 32 * c) as *const __m256i);
        let top = |bit: usize| {
            let shifted = _mm256_srl_epi16(fifth, _mm_cvtsi32_si128(bit as i32));
            _mm256_slli_epi16(_mm256_and_si256(shifted, one), 4)
        };
        (
            _mm256_or_si256(_mm256_and_si256(v, nibble), top(2 * c)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(v, 4), nibble), top(2 * c + 1)),
        )
    }

    /// Q5_K: a block of 256 elements is `d`, `dmin` and twelve bytes of scales as in Q4_K,
    /// 32 bytes of fifth bits, and 128 bytes of nibbles (`q5_k_pair`). An element is
    /// `d * scale * q - dmin * minimum`. `ints` has a scale for each 32.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_dot_q5_k(row: *const u8, ints: *const i16, scales: *const f32, sums: *const f32, k: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mut min_acc = _mm256_setzero_ps();
        let mut factor = [0f32; 8];
        for b in 0..k / 256 {
            let blk = row.add(b * 176);
            let (d, dmin) = (f16_at(blk), f16_at(blk.add(2)));
            let (sub_scales, minimums) = q4_k_scales(blk.add(4));
            let per_sub = _mm256_mul_ps(_mm256_mul_ps(sub_scales, _mm256_set1_ps(d)), _mm256_loadu_ps(scales.add(b * 8)));
            _mm256_storeu_ps(factor.as_mut_ptr(), per_sub);
            min_acc = _mm256_fmadd_ps(
                _mm256_mul_ps(minimums, _mm256_set1_ps(dmin)),
                _mm256_loadu_ps(sums.add(b * 8)),
                min_acc,
            );
            let fifth = _mm256_loadu_si256(blk.add(16) as *const __m256i);
            let x = ints.add(b * 256) as *const __m256i;
            for c in 0..4 {
                let (q_even, q_odd) = q5_k_pair(blk, fifth, c);
                let even = dot32(q_even, x.add(4 * c));
                let odd = dot32(q_odd, x.add(4 * c + 2));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(even), _mm256_broadcast_ss(&factor[2 * c]), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(odd), _mm256_broadcast_ss(&factor[2 * c + 1]), acc);
            }
        }
        hsum(_mm256_sub_ps(acc, min_acc))
    }

    /// Q8_0: a block of 32 elements is `d` (FP16) and 32 signed bytes. An element is `d * q`.
    /// `ints` has a scale for each 32.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_dot_q8_0(row: *const u8, ints: *const i16, scales: *const f32, _sums: *const f32, k: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for b in 0..k / 32 {
            let blk = row.add(b * 34);
            let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
            let sum = dot32_signed(q, ints.add(b * 32) as *const __m256i);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(f16_at(blk) * *scales.add(b)), acc);
        }
        hsum(acc)
    }

    /// Q4_0: a block of 32 elements is `d` (FP16) and 16 bytes whose low nibbles are
    /// elements `0..16` and whose high nibbles are elements `16..32`. An element is
    /// `d * (q - 8)`. `ints` has a scale for each 32.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_dot_q4_0(row: *const u8, ints: *const i16, scales: *const f32, _sums: *const f32, k: usize) -> f32 {
        let eight = _mm256_set1_epi8(8);
        let mut acc = _mm256_setzero_ps();
        for b in 0..k / 32 {
            let blk = row.add(b * 18);
            let q = _mm256_sub_epi8(nibbles32(blk.add(2)), eight);
            let sum = dot32_signed(q, ints.add(b * 32) as *const __m256i);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(f16_at(blk) * *scales.add(b)), acc);
        }
        hsum(acc)
    }

    /// IQ4_NL: a block laid out as Q4_0's whose nibbles are codes. An element is `d` times
    /// the value its code stands for (`iq4_values`). `ints` has a scale for each 32.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_dot_iq4_nl(row: *const u8, ints: *const i16, scales: *const f32, _sums: *const f32, k: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for b in 0..k / 32 {
            let blk = row.add(b * 18);
            let q = iq4_values(nibbles32(blk.add(2)));
            let sum = dot32_signed(q, ints.add(b * 32) as *const __m256i);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(f16_at(blk) * *scales.add(b)), acc);
        }
        hsum(acc)
    }

    /// The eight scales of an IQ4_XS block, each less 32, as floats: the low four bits of
    /// scale `ib` are nibble `ib` of the four bytes at `blk + 4` and its top two bits are
    /// bits `2 ib` and `2 ib + 1` of the two bytes at `blk + 2`.
    #[inline(always)]
    pub(in crate::cpu) unsafe fn iq4_xs_scales(blk: *const u8) -> [f32; 8] {
        let high = (blk.add(2) as *const u16).read_unaligned() as u32;
        let low = (blk.add(4) as *const u32).read_unaligned();
        std::array::from_fn(|ib| {
            let scale = ((low >> (4 * ib)) & 15) | (((high >> (2 * ib)) & 3) << 4);
            scale as f32 - 32.0
        })
    }

    /// IQ4_XS: a block of 256 elements is `d` (FP16), six bytes of scales (`iq4_xs_scales`)
    /// and 128 bytes of codes, sixteen bytes a sub-block of 32 laid out as an IQ4_NL
    /// block's. An element is `d * (scale - 32)` times the value its code stands for. `ints`
    /// has a scale for each 32.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_dot_iq4_xs(row: *const u8, ints: *const i16, scales: *const f32, _sums: *const f32, k: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        for b in 0..k / 256 {
            let blk = row.add(b * 136);
            let d = f16_at(blk);
            let sub_scales = iq4_xs_scales(blk);
            for (ib, sub_scale) in sub_scales.into_iter().enumerate() {
                let q = iq4_values(nibbles32(blk.add(8 + 16 * ib)));
                let sum = dot32_signed(q, ints.add(b * 256 + ib * 32) as *const __m256i);
                let factor = d * sub_scale * *scales.add(b * 8 + ib);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(factor), acc);
            }
        }
        hsum(acc)
    }

    /// Q6_K: a block of 256 elements is 128 bytes of low nibbles, 64 bytes of high bit
    /// pairs, sixteen signed scales, one for each 16 elements, and `d` (FP16). Of each half's
    /// 128 elements, the first 32 low bytes hold elements `0..32` (low nibbles) and
    /// `64..96` (high), the second 32 hold `32..64` and `96..128`, and the half's 32 high
    /// bytes hold their top two bits, two bits for each of the four. An element is
    /// `d * scale * (q - 32)`. `ints` has a scale for each 16.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn row_dot_q6_k(row: *const u8, ints: *const i16, scales: *const f32, _sums: *const f32, k: usize) -> f32 {
        let nibble = _mm256_set1_epi8(0x0F);
        let pair = _mm256_set1_epi8(3);
        let bias = _mm256_set1_epi16(32);
        let mut acc = _mm256_setzero_ps();
        let mut factor = [0f32; 16];
        for b in 0..k / 256 {
            let blk = row.add(b * 210);
            let d = _mm256_set1_ps(f16_at(blk.add(208)));
            // What turns each 16 elements' integer sum into its share of the product.
            let sc = _mm_loadu_si128(blk.add(192) as *const __m128i);
            let s0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(sc));
            let s1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(sc, 8)));
            _mm256_storeu_ps(factor.as_mut_ptr(), _mm256_mul_ps(_mm256_mul_ps(s0, d), _mm256_loadu_ps(scales.add(b * 16))));
            _mm256_storeu_ps(
                factor.as_mut_ptr().add(8),
                _mm256_mul_ps(_mm256_mul_ps(s1, d), _mm256_loadu_ps(scales.add(b * 16 + 8))),
            );
            for nh in 0..2 {
                let la = _mm256_loadu_si256(blk.add(64 * nh) as *const __m256i);
                let lb = _mm256_loadu_si256(blk.add(64 * nh + 32) as *const __m256i);
                let hi = _mm256_loadu_si256(blk.add(128 + 32 * nh) as *const __m256i);
                // The top two bits of each group's elements, at bits 4 and 5.
                let top = [
                    _mm256_slli_epi16(_mm256_and_si256(hi, pair), 4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 2), pair), 4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), pair), 4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), pair), 4),
                ];
                let groups = [
                    _mm256_or_si256(_mm256_and_si256(la, nibble), top[0]),
                    _mm256_or_si256(_mm256_and_si256(lb, nibble), top[1]),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), nibble), top[2]),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), nibble), top[3]),
                ];
                for (g, q) in groups.into_iter().enumerate() {
                    let x = ints.add(b * 256 + nh * 128 + g * 32) as *const __m256i;
                    let at = nh * 8 + g * 2;
                    let first = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(q)), bias);
                    let second = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256(q, 1)), bias);
                    let p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(first, _mm256_loadu_si256(x)));
                    let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(second, _mm256_loadu_si256(x.add(1))));
                    acc = _mm256_fmadd_ps(p0, _mm256_broadcast_ss(&factor[at]), acc);
                    acc = _mm256_fmadd_ps(p1, _mm256_broadcast_ss(&factor[at + 1]), acc);
                }
            }
        }
        hsum(acc)
    }

    /// The 32 bytes of `q` as FP32, each times `scale` less `offset`, to `vals`. The product
    /// is rounded before the subtraction, as the one-value decoder rounds it.
    #[inline(always)]
    unsafe fn store32(q: __m256i, scale: __m256, offset: __m256, vals: *mut f32) {
        let (lo, hi) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        for (i, part) in [lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)].into_iter().enumerate() {
            let v = _mm256_sub_ps(_mm256_mul_ps(low8_ps(part), scale), offset);
            _mm256_storeu_ps(vals.add(8 * i), v);
        }
    }

    /// One Q4_K block (see `row_dot_q4_k`) to 256 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn decode_q4_k(blk: *const u8, vals: *mut f32) {
        let nibble = _mm256_set1_epi8(0x0F);
        let (d, dmin) = (f16_at(blk), f16_at(blk.add(2)));
        let s = std::slice::from_raw_parts(blk.add(4), 12);
        let scale_min = |j: usize| -> (f32, f32) {
            if j < 4 {
                ((s[j] & 63) as f32, (s[j + 4] & 63) as f32)
            } else {
                (
                    ((s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4)) as f32,
                    ((s[j + 4] >> 4) | ((s[j] >> 6) << 4)) as f32,
                )
            }
        };
        for c in 0..4 {
            let v = _mm256_loadu_si256(blk.add(16 + 32 * c) as *const __m256i);
            let halves = [
                _mm256_and_si256(v, nibble),
                _mm256_and_si256(_mm256_srli_epi16(v, 4), nibble),
            ];
            for (h, q) in halves.into_iter().enumerate() {
                let j = 2 * c + h;
                let (scale, minimum) = scale_min(j);
                store32(q, _mm256_set1_ps(d * scale), _mm256_set1_ps(dmin * minimum), vals.add(32 * j));
            }
        }
    }

    /// The 32 signed bytes of `q` as FP32, each times `scale`, to `vals`.
    #[inline(always)]
    unsafe fn store32_signed(q: __m256i, scale: __m256, vals: *mut f32) {
        let (lo, hi) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1));
        for (i, part) in [lo, _mm_srli_si128(lo, 8), hi, _mm_srli_si128(hi, 8)].into_iter().enumerate() {
            let v = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(part)), scale);
            _mm256_storeu_ps(vals.add(8 * i), v);
        }
    }

    /// One Q5_K block (see `row_dot_q5_k`) to 256 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn decode_q5_k(blk: *const u8, vals: *mut f32) {
        let (d, dmin) = (f16_at(blk), f16_at(blk.add(2)));
        let (sub_scales, minimums) = q4_k_scales(blk.add(4));
        let (mut scale, mut offset) = ([0f32; 8], [0f32; 8]);
        _mm256_storeu_ps(scale.as_mut_ptr(), _mm256_mul_ps(sub_scales, _mm256_set1_ps(d)));
        _mm256_storeu_ps(offset.as_mut_ptr(), _mm256_mul_ps(minimums, _mm256_set1_ps(dmin)));
        let fifth = _mm256_loadu_si256(blk.add(16) as *const __m256i);
        for c in 0..4 {
            let (q_even, q_odd) = q5_k_pair(blk, fifth, c);
            for (j, q) in [(2 * c, q_even), (2 * c + 1, q_odd)] {
                store32(q, _mm256_set1_ps(scale[j]), _mm256_set1_ps(offset[j]), vals.add(32 * j));
            }
        }
    }

    /// One Q8_0 block (see `row_dot_q8_0`) to 32 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn decode_q8_0(blk: *const u8, vals: *mut f32) {
        let q = _mm256_loadu_si256(blk.add(2) as *const __m256i);
        store32_signed(q, _mm256_set1_ps(f16_at(blk)), vals);
    }

    /// One Q4_0 block (see `row_dot_q4_0`) to 32 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn decode_q4_0(blk: *const u8, vals: *mut f32) {
        let q = _mm256_sub_epi8(nibbles32(blk.add(2)), _mm256_set1_epi8(8));
        store32_signed(q, _mm256_set1_ps(f16_at(blk)), vals);
    }

    /// One IQ4_NL block (see `row_dot_iq4_nl`) to 32 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn decode_iq4_nl(blk: *const u8, vals: *mut f32) {
        store32_signed(iq4_values(nibbles32(blk.add(2))), _mm256_set1_ps(f16_at(blk)), vals);
    }

    /// One IQ4_XS block (see `row_dot_iq4_xs`) to 256 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn decode_iq4_xs(blk: *const u8, vals: *mut f32) {
        let d = f16_at(blk);
        for (ib, sub_scale) in iq4_xs_scales(blk).into_iter().enumerate() {
            let q = iq4_values(nibbles32(blk.add(8 + 16 * ib)));
            store32_signed(q, _mm256_set1_ps(d * sub_scale), vals.add(32 * ib));
        }
    }

    /// One Q6_K block (see `row_dot_q6_k`) to 256 values.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub(super) unsafe fn decode_q6_k(blk: *const u8, vals: *mut f32) {
        let nibble = _mm256_set1_epi8(0x0F);
        let pair = _mm256_set1_epi8(3);
        let d = f16_at(blk.add(208));
        for nh in 0..2 {
            let la = _mm256_loadu_si256(blk.add(64 * nh) as *const __m256i);
            let lb = _mm256_loadu_si256(blk.add(64 * nh + 32) as *const __m256i);
            let hi = _mm256_loadu_si256(blk.add(128 + 32 * nh) as *const __m256i);
            let top = [
                _mm256_slli_epi16(_mm256_and_si256(hi, pair), 4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 2), pair), 4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), pair), 4),
                _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), pair), 4),
            ];
            let groups = [
                _mm256_or_si256(_mm256_and_si256(la, nibble), top[0]),
                _mm256_or_si256(_mm256_and_si256(lb, nibble), top[1]),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), nibble), top[2]),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), nibble), top[3]),
            ];
            for (g, q) in groups.into_iter().enumerate() {
                let sc = blk.add(192 + nh * 8 + g * 2) as *const i8;
                let out = vals.add(nh * 128 + g * 32);
                // Sixteen values a scale: `d * scale * (q - 32)`.
                for (i, half) in [_mm256_castsi256_si128(q), _mm256_extracti128_si256(q, 1)].into_iter().enumerate() {
                    let scale = _mm256_set1_ps(d * *sc.add(i) as f32);
                    for (e, part) in [half, _mm_srli_si128(half, 8)].into_iter().enumerate() {
                        let v = _mm256_mul_ps(scale, _mm256_sub_ps(low8_ps(part), _mm256_set1_ps(32.0)));
                        _mm256_storeu_ps(out.add(16 * i + 8 * e), v);
                    }
                }
            }
        }
    }
}

/// `sum(a[i] * b[i])` over independent lanes the compiler vectorises.
#[inline(always)]
pub(super) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let mut acc = [0f32; LANES];
    let mut ac = a.chunks_exact(LANES);
    let mut bc = b.chunks_exact(LANES);
    for (x, y) in (&mut ac).zip(&mut bc) {
        for lane in 0..LANES {
            acc[lane] += x[lane] * y[lane];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for (x, y) in ac.remainder().iter().zip(bc.remainder()) {
        sum += x * y;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::super::tests::{as_bf16, finite_scales, pattern};
    use super::super::{bf, dk_bf16_gemv_fused};
    use super::*;

    const Q8_0: u32 = 8;

    /// The block types with a packed product and a vector decoder: the type, a block's
    /// elements and bytes, and where its FP16 scales are. Any bytes are a block of any of
    /// them once those scales are finite.
    const PACKED_TYPES: [(u32, usize, usize, &[usize]); 7] = [
        (GGML_TYPE_Q4_0, 32, 18, &[0]),
        (GGML_TYPE_Q8_0, 32, 34, &[0]),
        (GGML_TYPE_Q4_K, 256, 144, &[0, 2]),
        (GGML_TYPE_Q5_K, 256, 176, &[0, 2]),
        (GGML_TYPE_Q6_K, 256, 210, &[208]),
        (GGML_TYPE_IQ4_NL, 32, 18, &[0]),
        (GGML_TYPE_IQ4_XS, 256, 136, &[0]),
    ];

    /// The packed products of rows are the products of the values the rows decode to, to
    /// within the rounding of the input to 16 bits, with inputs a hundred times the rest
    /// among them.
    #[test]
    fn packed_row_products_match_the_decoded_rows() {
        // Q2_K, Q3_K and the codebook types have a packed product and no vector decoder to
        // FP32.
        let more = [
            (GGML_TYPE_Q2_K, 256, 84, &[80usize, 82][..]),
            (GGML_TYPE_Q3_K, 256, 110, &[108usize][..]),
            (GGML_TYPE_IQ2_XXS, 256, 66, &[0usize][..]),
            (GGML_TYPE_IQ2_XS, 256, 74, &[0usize][..]),
            (GGML_TYPE_IQ2_S, 256, 82, &[0usize][..]),
            (GGML_TYPE_IQ3_XXS, 256, 98, &[0usize][..]),
            (GGML_TYPE_IQ3_S, 256, 110, &[0usize][..]),
            (GGML_TYPE_IQ1_S, 256, 50, &[0usize][..]),
            (GGML_TYPE_IQ1_M, 256, 56, &[][..]),
        ];
        for (ggml_type, elems, bytes, scales_at) in PACKED_TYPES.into_iter().chain(more) {
            let k = 768usize;
            let mut row: Vec<u8> = pattern(k / elems * bytes, 71 + ggml_type)
                .iter()
                .map(|v| ((v + 0.5) * 255.9) as u8)
                .collect();
            finite_scales(&mut row, ggml_type, bytes, scales_at);
            let mut x = pattern(k, 72);
            for v in x.iter_mut().step_by(97) {
                *v *= 100.0;
            }
            let Some(packed) = PackedInput::new(ggml_type, &x) else {
                continue;
            };
            let got = unsafe { packed.row_dot(row.as_ptr(), k) } as f64;
            let mut vals = vec![0f32; elems];
            let (mut want, mut size) = (0f64, 0f64);
            for (blk, xs) in row.chunks_exact(bytes).zip(x.chunks_exact(elems)) {
                dequant_one_block_f32(ggml_type, blk, &mut vals);
                for (v, x) in vals.iter().zip(xs) {
                    want += *v as f64 * *x as f64;
                    size += (*v as f64 * *x as f64).abs();
                }
            }
            assert!(
                (got - want).abs() <= 3e-5 * size,
                "type {ggml_type}: {got} vs {want} of terms adding up to {size}"
            );
        }
    }

    /// The product over packed weights is the product over the values they decode to, for a
    /// type with a vector decoder and one without, into columns of a wider matrix and on top
    /// of what the columns hold.
    #[test]
    fn a_product_over_many_rows_decodes_each_block_as_the_one_value_decoder_does() {
        // Q2_K has no vector decoder.
        for (ggml_type, elems, bytes, scales_at) in PACKED_TYPES.into_iter().chain([(10, 256, 84, &[80usize, 82][..])]) {
            let (m, n, k, stride, c0) = (5usize, 40usize, 512usize, 47usize, 3usize);
            let mut raw: Vec<u8> = pattern(n * k / elems * bytes, 91 + ggml_type)
                .iter()
                .map(|v| ((v + 0.5) * 255.9) as u8)
                .collect();
            for (b, blk) in raw.chunks_exact_mut(bytes).enumerate() {
                for (i, &at) in scales_at.iter().enumerate() {
                    let d = half::f16::from_f32(0.004 + 0.0001 * ((b + i) % 50) as f32);
                    blk[at..at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
                }
            }
            let mut w = vec![0f32; n * k];
            for (blk, vals) in raw.chunks_exact(bytes).zip(w.chunks_exact_mut(elems)) {
                dequant_one_block_f32(ggml_type, blk, vals);
            }
            if let Some(decode) = block_decoder(ggml_type) {
                let mut vals = vec![0f32; elems];
                for (blk, want) in raw.chunks_exact(bytes).zip(w.chunks_exact(elems)) {
                    unsafe { decode(blk.as_ptr(), vals.as_mut_ptr()) };
                    assert_eq!(&vals[..], want, "type {ggml_type}");
                }
            }
            let x = pattern(m * k, 92);
            let bias = pattern(n, 93);
            let before = pattern(m * stride, 94);
            let mut out = before.clone();
            assert!(unsafe {
                dk_gguf_gemm_f32(
                    x.as_ptr(),
                    raw.as_ptr(),
                    ggml_type,
                    bias.as_ptr(),
                    out.as_mut_ptr().add(c0),
                    stride as i64,
                    m as i64,
                    n as i64,
                    k as i64,
                    1.0,
                    std::ptr::null_mut(),
                )
            });
            for i in 0..m {
                for c in 0..stride {
                    let got = out[i * stride + c] as f64;
                    if c < c0 || c >= c0 + n {
                        assert_eq!(got, before[i * stride + c] as f64, "outside the columns");
                        continue;
                    }
                    let j = c - c0;
                    let (mut dot, mut size) = (0f64, 0f64);
                    for l in 0..k {
                        let term = x[i * k + l] as f64 * w[j * k + l] as f64;
                        dot += term;
                        size += term.abs();
                    }
                    let want = dot + bias[j] as f64 + before[i * stride + c] as f64;
                    assert!((got - want).abs() <= 1e-5 * (size + 1.0), "type {ggml_type} [{i}, {j}]: {got} vs {want}");
                }
            }
        }
    }

    /// A `[rows, k]` matrix as Q8_0 blocks (a half-precision scale and 32 signed bytes), and
    /// the values those blocks decode to. The scales are powers of two, so every value is
    /// exact in BF16 and a BF16 copy of the matrix holds the same numbers.
    fn q8_0_matrix(rows: usize, k: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
        let quants = pattern(rows * k, seed);
        let mut raw = Vec::with_capacity(rows * k / 32 * 34);
        let mut vals = Vec::with_capacity(rows * k);
        for (b, chunk) in quants.chunks(32).enumerate() {
            let scale = half::f16::from_f32(if b % 2 == 0 { 1.0 / 64.0 } else { 1.0 / 128.0 });
            raw.extend_from_slice(&scale.to_bits().to_le_bytes());
            for &q in chunk {
                let byte = (q * 250.0) as i8;
                raw.push(byte as u8);
                vals.push(byte as f32 * scale.to_f32());
            }
        }
        (raw, vals)
    }

    /// A tile of rows out of the middle of a matrix decodes to the values of those rows.
    #[test]
    fn a_tile_decodes_to_the_rows_it_names() {
        let (rows, k) = (9usize, 96usize);
        let (raw, vals) = q8_0_matrix(rows, k, 81);
        let (first, count) = (3usize, 4usize);
        let mut tile = vec![0u16; count * k];
        let ran = unsafe {
            dk_gguf_dequant_tile(
                raw.as_ptr(),
                Q8_0,
                tile.as_mut_ptr() as *mut c_void,
                2,
                first as i64,
                count as i64,
                k as i64,
                std::ptr::null_mut(),
            )
        };
        assert!(ran);
        for (i, &t) in tile.iter().enumerate() {
            assert_eq!(t, to_bf(vals[first * k + i]), "element {i}");
        }
        // A row that is not whole blocks is refused.
        assert!(!unsafe {
            dk_gguf_dequant_tile(raw.as_ptr(), Q8_0, tile.as_mut_ptr() as *mut c_void, 2, 0, 1, 40, std::ptr::null_mut())
        });
    }

    /// Gathering tokens decodes the rows of those tokens, an id past the table taking its
    /// last row.
    #[test]
    fn gathering_tokens_decodes_their_rows() {
        let (vocab, dim) = (6usize, 64usize);
        let (raw, vals) = q8_0_matrix(vocab, dim, 85);
        let ids = [4i32, 0, 99];
        let mut out = vec![0u16; ids.len() * dim];
        assert!(unsafe {
            dk_llm_embed_gather_gguf_bf16(
                raw.as_ptr(),
                Q8_0,
                ids.as_ptr(),
                out.as_mut_ptr() as *mut c_void,
                ids.len() as i32,
                vocab as i32,
                dim as i32,
                std::ptr::null_mut(),
            )
        });
        for (t, &row) in [4usize, 0, 5].iter().enumerate() {
            for c in 0..dim {
                assert_eq!(out[t * dim + c], to_bf(vals[row * dim + c]), "token {t} column {c}");
            }
        }
    }

    /// The product over quantized blocks equals the BF16 product over the same weights
    /// decoded.
    #[test]
    fn the_product_over_blocks_matches_the_product_over_decoded_weights() {
        let (n, k) = (300usize, 256usize);
        let (raw, vals) = q8_0_matrix(n, k, 82);
        let dense = as_bf16(&vals);
        let x = as_bf16(&pattern(k, 83));
        let rms_w = as_bf16(&vec![1.0f32; k]);
        let residual = as_bf16(&pattern(n, 84));
        let mut got = vec![0u16; n];
        let mut want = vec![0u16; n];
        unsafe {
            assert!(dk_gguf_gemv_fused_bf16(
                x.as_ptr() as *const c_void,
                rms_w.as_ptr() as *const c_void,
                1e-6,
                raw.as_ptr(),
                Q8_0,
                std::ptr::null(),
                residual.as_ptr() as *const c_void,
                got.as_mut_ptr() as *mut c_void,
                n as i32,
                k as i32,
                2,
                std::ptr::null_mut(),
            ));
            dk_bf16_gemv_fused(
                x.as_ptr() as *const c_void,
                rms_w.as_ptr() as *const c_void,
                1e-6,
                dense.as_ptr() as *const c_void,
                std::ptr::null(),
                residual.as_ptr() as *const c_void,
                want.as_mut_ptr() as *mut c_void,
                n as i32,
                k as i32,
                2,
                std::ptr::null_mut(),
            );
        }
        for row in 0..n {
            let (g, w) = (bf(got[row]), bf(want[row]));
            // One BF16 step of the result: the two sums differ in the order they add in.
            assert!((g - w).abs() <= 0.008 * (1.0 + w.abs()), "row {row}: {g} vs {w}");
        }
    }
}
