//! Entries over GGUF block-quantized weights, decoded where they lie: no dequantized copy of
//! a weight matrix is kept.

use super::llm::{fused_activation, fused_epilogue};
use super::{for_each_run, to_bf, Shared, SharedConst};
use dinkster_safetensors::gguf::{dequant_one_block_f32, ggml_type_block_info, is_quantized_ggml_type};
use std::ffi::c_void;

/// `(elements, bytes)` of one block of `ggml_type` when rows of `k` elements are made of
/// whole blocks of a quantized type; `None` otherwise.
fn row_blocks(ggml_type: u32, k: usize) -> Option<(usize, usize)> {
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
            let src = std::slice::from_raw_parts(raw.0.add(row * row_bytes), row_bytes);
            let mut acc = 0f32;
            for (blk, x) in src.chunks_exact(bytes).zip(act.chunks_exact(elems)) {
                dequant_one_block_f32(ggml_type, blk, &mut vals);
                acc += dot_f32(&vals, x);
            }
            *out.0.add(row) = fused_epilogue(acc, row, bias.0, residual.0);
        }
    });
    true
}

/// `sum(a[i] * b[i])` over independent lanes the compiler vectorises.
#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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
