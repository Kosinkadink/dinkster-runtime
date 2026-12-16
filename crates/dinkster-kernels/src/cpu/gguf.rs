//! Entries over GGUF block-quantized weights, decoded where they lie: no dequantized copy of
//! a weight matrix is kept.

use super::llm::{fused_activation, fused_epilogue};
use super::{for_each_run, to_bf, Shared, SharedConst};
use dinkster_safetensors::gguf::{
    dequant_one_block_f32, ggml_type_block_info, is_quantized_ggml_type, GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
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

/// `dk_bf16_gemv_fused` with the weight matrix in `ggml_type` blocks: each row is decoded a
/// block at a time into FP32 and multiplied as it is decoded. Returns `false`, having
/// written nothing, for a type or shape it does not take.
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
    let packed = packed_row_dot(ggml_type);
    let sums = if packed.is_some() { sums_of_32(act) } else { Vec::new() };
    let sums = &sums;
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
            let acc = row_dot(packed, ggml_type, at, row_bytes, bytes, act, sums, &mut vals);
            *out.0.add(row) = fused_epilogue(acc, row, bias.0, residual.0);
        }
    });
    true
}

/// `sum(decoded(row)[i] * x[i])` for one row of `k` elements in a type's blocks, with
/// `x_sums[j]` the sum of `x[32 j .. 32 j + 32]` (`sums_of_32`).
pub(super) type RowDot = unsafe fn(row: *const u8, x: *const f32, x_sums: *const f32, k: usize) -> f32;

/// A `RowDot` that multiplies the packed weights 32 at a time without decoding a block to
/// memory first, for the types that have one on this processor: Q4_K and Q6_K with AVX2 and
/// FMA. The other types decode each block and multiply it (`dequant_one_block_f32`).
pub(super) fn packed_row_dot(ggml_type: u32) -> Option<RowDot> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        return match ggml_type {
            GGML_TYPE_Q4_K => Some(avx2::row_dot_q4_k),
            GGML_TYPE_Q6_K => Some(avx2::row_dot_q6_k),
            _ => None,
        };
    }
    let _ = ggml_type;
    None
}

/// The sums of `x` over each 32 elements; `x` is whole groups of 32.
pub(super) fn sums_of_32(x: &[f32]) -> Vec<f32> {
    x.chunks_exact(32).map(|c| c.iter().sum()).collect()
}

/// One row's product: `packed` where the type has one, else a block decoded into `vals` and
/// multiplied at a time.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn row_dot(
    packed: Option<RowDot>,
    ggml_type: u32,
    row: *const u8,
    row_bytes: usize,
    block_bytes: usize,
    x: &[f32],
    x_sums: &[f32],
    vals: &mut [f32],
) -> f32 {
    if let Some(dot) = packed {
        return dot(row, x.as_ptr(), x_sums.as_ptr(), x.len());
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
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn f16_at(p: *const u8) -> f32 {
        half::f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32()
    }

    #[inline(always)]
    unsafe fn hsum(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }

    /// Bytes `0..8` of `q` as eight floats.
    #[inline(always)]
    unsafe fn low8_ps(q: __m128i) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q))
    }

    /// Sixteen unsigned bytes, each less `bias`, times sixteen floats, as eight partial sums.
    #[inline(always)]
    unsafe fn dot16(q: __m128i, bias: __m256, x: *const f32) -> __m256 {
        let a = _mm256_sub_ps(low8_ps(q), bias);
        let b = _mm256_sub_ps(low8_ps(_mm_srli_si128(q, 8)), bias);
        _mm256_fmadd_ps(a, _mm256_loadu_ps(x), _mm256_mul_ps(b, _mm256_loadu_ps(x.add(8))))
    }

    /// Q4_K: a block of 256 elements is `d` and `dmin` (FP16), twelve bytes that pack eight
    /// 6-bit scales and eight 6-bit minimums, and 128 bytes whose low nibbles are the even
    /// sub-blocks of 32 and whose high nibbles are the odd ones. An element is
    /// `d * scale * q - dmin * minimum`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn row_dot_q4_k(row: *const u8, x: *const f32, x_sums: *const f32, k: usize) -> f32 {
        let nibble = _mm256_set1_epi8(0x0F);
        let zero = _mm256_setzero_ps();
        let mut acc = _mm256_setzero_ps();
        let mut minimums = 0f32;
        for b in 0..k / 256 {
            let blk = row.add(b * 144);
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
            let mut min_dot = 0f32;
            for c in 0..4 {
                let v = _mm256_loadu_si256(blk.add(16 + 32 * c) as *const __m256i);
                let halves = [
                    _mm256_and_si256(v, nibble),
                    _mm256_and_si256(_mm256_srli_epi16(v, 4), nibble),
                ];
                for (h, q) in halves.into_iter().enumerate() {
                    let j = 2 * c + h;
                    let (scale, minimum) = scale_min(j);
                    let xs = x.add(b * 256 + j * 32);
                    let dot = _mm256_add_ps(
                        dot16(_mm256_castsi256_si128(q), zero, xs),
                        dot16(_mm256_extracti128_si256(q, 1), zero, xs.add(16)),
                    );
                    acc = _mm256_fmadd_ps(dot, _mm256_set1_ps(d * scale), acc);
                    min_dot += minimum * *x_sums.add(b * 8 + j);
                }
            }
            minimums += dmin * min_dot;
        }
        hsum(acc) - minimums
    }

    /// Q6_K: a block of 256 elements is 128 bytes of low nibbles, 64 bytes of high bit
    /// pairs, sixteen signed scales, one for each 16 elements, and `d` (FP16). Of each half's
    /// 128 elements, the first 32 low bytes hold elements `0..32` (low nibbles) and
    /// `64..96` (high), the second 32 hold `32..64` and `96..128`, and the half's 32 high
    /// bytes hold their top two bits, two bits for each of the four. An element is
    /// `d * scale * (q - 32)`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn row_dot_q6_k(row: *const u8, x: *const f32, _x_sums: *const f32, k: usize) -> f32 {
        let nibble = _mm256_set1_epi8(0x0F);
        let pair = _mm256_set1_epi8(3);
        let bias = _mm256_set1_ps(32.0);
        let mut acc = _mm256_setzero_ps();
        for b in 0..k / 256 {
            let blk = row.add(b * 210);
            let d = f16_at(blk.add(208));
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
                    let xs = x.add(b * 256 + nh * 128 + g * 32);
                    let sc = blk.add(192 + nh * 8 + g * 2) as *const i8;
                    let first = dot16(_mm256_castsi256_si128(q), bias, xs);
                    let second = dot16(_mm256_extracti128_si256(q, 1), bias, xs.add(16));
                    acc = _mm256_fmadd_ps(first, _mm256_set1_ps(d * *sc as f32), acc);
                    acc = _mm256_fmadd_ps(second, _mm256_set1_ps(d * *sc.add(1) as f32), acc);
                }
            }
        }
        hsum(acc)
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
    use super::super::tests::{as_bf16, pattern};
    use super::super::{bf, dk_bf16_gemv_fused};
    use super::*;

    const Q8_0: u32 = 8;

    /// The packed products of Q4_K and Q6_K rows are the products of the values the rows
    /// decode to. Any bytes are a block of either type once its FP16 scales are finite.
    #[test]
    fn packed_row_products_match_the_decoded_rows() {
        for (ggml_type, bytes, scales_at) in [(12u32, 144usize, &[0usize, 2][..]), (14, 210, &[208][..])] {
            let Some(dot) = packed_row_dot(ggml_type) else {
                continue;
            };
            let k = 768usize;
            let mut row: Vec<u8> = pattern(k / 256 * bytes, 71 + ggml_type)
                .iter()
                .map(|v| ((v + 0.5) * 255.9) as u8)
                .collect();
            for (b, blk) in row.chunks_exact_mut(bytes).enumerate() {
                for (i, &at) in scales_at.iter().enumerate() {
                    let d = half::f16::from_f32(0.004 + 0.001 * (b + i) as f32);
                    blk[at..at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
                }
            }
            let x = pattern(k, 72);
            let sums = sums_of_32(&x);
            let got = unsafe { dot(row.as_ptr(), x.as_ptr(), sums.as_ptr(), k) } as f64;
            let mut vals = vec![0f32; 256];
            let (mut want, mut size) = (0f64, 0f64);
            for (blk, xs) in row.chunks_exact(bytes).zip(x.chunks_exact(256)) {
                dequant_one_block_f32(ggml_type, blk, &mut vals);
                for (v, x) in vals.iter().zip(xs) {
                    want += *v as f64 * *x as f64;
                    size += (*v as f64 * *x as f64).abs();
                }
            }
            assert!(
                (got - want).abs() <= 1e-5 * size,
                "type {ggml_type}: {got} vs {want} of terms adding up to {size}"
            );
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
