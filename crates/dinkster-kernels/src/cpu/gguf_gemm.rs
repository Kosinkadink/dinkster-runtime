//! Products of many FP32 rows with GGUF block-quantized weights, multiplied as integers.
//!
//! A quantized weight is a small integer times a scale that its group of 16 or 32 elements
//! shares, plus, for some types, an offset the group shares. Each input row is rounded to
//! 16-bit integers with a scale for its share of every weight group, which keeps a value to
//! within `max|x| / 65534` over its 16 or 32 neighbours. A group's products are then sums of
//! 16-bit multiplies, sixteen multiply-adds an instruction where an FP32 multiply-add does
//! eight, and exact until the one conversion to FP32 for each group and row.
//!
//! The integers of a block of rows lie column pair by column pair with the rows side by
//! side (`pack_groups`). One weight pair, broadcast, multiplies the same two columns of
//! eight rows, and each of an instruction's eight sums belongs to one row, so nothing is
//! added across a register. A thread decodes a tile of weight rows to bytes once and passes
//! it over every block of rows (`tile_pass`).

use super::gguf::avx2::{available, f16_at, hsum, iq4_values, iq4_xs_scales, nibbles32, q4_k_scales, q5_k_pair};
use super::{Shared, SharedConst};
use dinkster_safetensors::gguf::{
    codebook_block_as_bytes, codebook_sub_block, GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use std::arch::x86_64::*;
use std::cell::RefCell;

/// Input rows below which the FP32 product is the faster one: the integer product works
/// eight rows to a register, and rounding the rows is a cost of its own.
const MIN_ROWS: usize = 16;

/// Registers of eight input rows a tile of weights is passed over at a time. With sixteen,
/// a group's integers for the block are 8 KiB or less and stay in a core's first cache.
const BLOCK_VECS: usize = 16;

/// Bytes of weight rows, one byte an element, that one task decodes and multiplies.
const TILE_BYTES: usize = 128 << 10;

/// Input elements one task rounds to integers.
const PACK_TASK_ELEMS: usize = 16 << 10;

/// Memory on a 64-byte boundary, so that a 32-byte load from a multiple of 32 bytes into it
/// does not straddle two cache lines. What it holds is not kept from one use to the next.
struct Scratch<T>(Vec<T>);

impl<T: Copy + Default> Scratch<T> {
    const fn new() -> Self {
        Self(Vec::new())
    }

    /// `len` elements, grown when there are fewer.
    fn get(&mut self, len: usize) -> *mut T {
        let pad = 64 / std::mem::size_of::<T>();
        if self.0.len() < len + pad {
            self.0 = vec![T::default(); len + pad];
        }
        let skip = (64 - self.0.as_ptr() as usize % 64) % 64 / std::mem::size_of::<T>();
        // SAFETY: `skip` is less than `pad`.
        unsafe { self.0.as_mut_ptr().add(skip) }
    }
}

thread_local! {
    /// The input rows of a call as integers, their scales and their sums.
    static INPUT: RefCell<(Scratch<i16>, Scratch<f32>, Scratch<f32>)> =
        const { RefCell::new((Scratch::new(), Scratch::new(), Scratch::new())) };
    /// A task's tile of weights as bytes, the scales and offsets of its groups, and its sums.
    static TILE: RefCell<(Scratch<i8>, Scratch<f32>, Scratch<f32>, Scratch<f32>)> =
        const { RefCell::new((Scratch::new(), Scratch::new(), Scratch::new(), Scratch::new())) };
}

/// Writes the block at `blk` as signed bytes with a scale, and for a type that has one an
/// offset, for each group of its elements: an element is `scale * byte + offset`. Group `t`
/// of the block goes `t * q_step` bytes after `q` and `t * s_step` floats after `scale` and
/// `offset`.
type BlockToInts =
    unsafe fn(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, offset: *mut f32, s_step: usize);

/// `tile_pass` for one group size, with or without offsets.
#[allow(clippy::type_complexity)]
type TilePass = unsafe fn(
    xi: *const __m256i,
    xs: *const f32,
    xsum: *const f32,
    q: *const i8,
    wscale: *const f32,
    woff: *const f32,
    groups: usize,
    nt: usize,
    vecs: usize,
    acc: *mut f32,
    acc_stride: usize,
);

/// How a block type is multiplied as integers.
struct Ints {
    /// Elements one scale covers: 16 or 32.
    group: usize,
    has_offset: bool,
    decode: BlockToInts,
    pass: TilePass,
}

/// The types multiplied as integers: Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL,
/// IQ4_XS and the codebook types (IQ1, IQ2 and IQ3).
fn ints_of(ggml_type: u32) -> Option<Ints> {
    let scaled_32 = |decode| Ints { group: 32, has_offset: false, decode, pass: tile_pass_32 };
    let scaled_16 = |decode| Ints { group: 16, has_offset: false, decode, pass: tile_pass_16 };
    Some(match ggml_type {
        GGML_TYPE_IQ2_XXS => scaled_32(ints_iq2_xxs),
        GGML_TYPE_IQ3_XXS => scaled_32(ints_iq3_xxs),
        GGML_TYPE_IQ3_S => scaled_32(ints_iq3_s),
        GGML_TYPE_IQ1_S => scaled_32(ints_iq1_s),
        GGML_TYPE_IQ2_XS => scaled_16(ints_iq2_xs),
        GGML_TYPE_IQ2_S => scaled_16(ints_iq2_s),
        GGML_TYPE_IQ1_M => scaled_16(ints_iq1_m),
        GGML_TYPE_Q4_0 => scaled_32(ints_q4_0),
        GGML_TYPE_Q8_0 => scaled_32(ints_q8_0),
        GGML_TYPE_IQ4_NL => scaled_32(ints_iq4_nl),
        GGML_TYPE_IQ4_XS => scaled_32(ints_iq4_xs),
        GGML_TYPE_Q4_K => Ints { group: 32, has_offset: true, decode: ints_q4_k, pass: tile_pass_32_offset },
        GGML_TYPE_Q5_K => Ints { group: 32, has_offset: true, decode: ints_q5_k, pass: tile_pass_32_offset },
        GGML_TYPE_Q6_K => scaled_16(ints_q6_k),
        GGML_TYPE_Q3_K => scaled_16(ints_q3_k),
        GGML_TYPE_Q2_K => Ints { group: 16, has_offset: true, decode: ints_q2_k, pass: tile_pass_16_offset },
        _ => return None,
    })
}

/// `out[m, n] = x[m, k] @ W[n, k]^T + beta * out (+ bias[n])` over FP32 `x` and `out`, with
/// `W` in blocks of `block_elems` elements and `block_bytes` bytes of `ggml_type` and the
/// rows of `out` `out_stride` elements apart. Returns `false`, having written nothing, for
/// a type that is not multiplied as integers, on a processor without AVX2, FMA and F16C,
/// and for fewer than `MIN_ROWS` rows.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn gemm_f32(
    x: *const f32,
    raw_blocks: *const u8,
    ggml_type: u32,
    block_elems: usize,
    block_bytes: usize,
    bias: *const f32,
    out: *mut f32,
    out_stride: usize,
    m: usize,
    n: usize,
    k: usize,
    beta: f32,
) -> bool {
    if m < MIN_ROWS || !available() {
        return false;
    }
    let Some(ty) = ints_of(ggml_type) else {
        return false;
    };
    let group = ty.group;
    if block_elems % group != 0 {
        return false;
    }
    let groups = k / group;
    // Blocks of rows of one size, each a whole number of registers; rows past `m` are zeros.
    let total_vecs = m.div_ceil(8);
    let blocks = total_vecs.div_ceil(BLOCK_VECS);
    let vecs = total_vecs.div_ceil(blocks);
    let block_rows = vecs * 8;
    let m_pad = blocks * block_rows;

    INPUT.with(|input| {
        let mut input = input.borrow_mut();
        let (ints, scales, sums) = &mut *input;
        let ints = Shared(ints.get(m_pad * k));
        let scales = Shared(scales.get(m_pad * groups));
        let sums = Shared(sums.get(m_pad * groups));
        let x = SharedConst(x);
        let groups_per_task = (PACK_TASK_ELEMS / (m * group)).max(1);
        dinkster_hal::cpu::parallel_for(groups.div_ceil(groups_per_task), &|task| {
            let (x, ints, scales, sums) = (x, ints, scales, sums);
            let first = task * groups_per_task;
            let count = groups_per_task.min(groups - first);
            // SAFETY: the processor has what `pack_groups` needs, and a task writes the
            // groups no other task writes.
            unsafe {
                pack_groups(
                    x.0, m, k, group, groups, first, count, blocks, block_rows, ints.0, scales.0, sums.0,
                    ty.has_offset,
                )
            };
        });

        let tile_rows = (TILE_BYTES / k).min(n.div_ceil(dinkster_hal::cpu::num_threads())).max(1);
        let row_bytes = k / block_elems * block_bytes;
        let groups_per_block = block_elems / group;
        let (raw, bias, out) = (SharedConst(raw_blocks), SharedConst(bias), Shared(out));
        let ty = &ty;
        // Each task multiplies its weights by all of the input, which every thread reads.
        dinkster_hal::cpu::parallel_for_balanced(n.div_ceil(tile_rows), &|task| {
            let (raw, bias, out, ints, scales, sums) = (raw, bias, out, ints, scales, sums);
            let n0 = task * tile_rows;
            let nt = tile_rows.min(n - n0);
            TILE.with(|tile| {
                let mut tile = tile.borrow_mut();
                let (q, wscale, woff, acc) = &mut *tile;
                let q = q.get(groups * nt * group);
                let wscale = wscale.get(groups * nt);
                let woff = woff.get(groups * nt);
                let acc = acc.get(nt * m_pad);
                // SAFETY: the tile's rows are whole blocks of the type, the scratch holds
                // what the tile and its sums take, and a task writes the columns of `out`
                // no other task writes.
                unsafe {
                    for j in 0..nt {
                        let row = raw.0.add((n0 + j) * row_bytes);
                        for b in 0..k / block_elems {
                            let at = b * groups_per_block * nt + j;
                            (ty.decode)(
                                row.add(b * block_bytes),
                                q.add(at * group),
                                nt * group,
                                wscale.add(at),
                                woff.add(at),
                                nt,
                            );
                        }
                    }
                    std::ptr::write_bytes(acc, 0, nt * m_pad);
                    for rb in 0..blocks {
                        let at = rb * groups * block_rows;
                        (ty.pass)(
                            ints.0.add(at * group) as *const __m256i,
                            scales.0.add(at),
                            sums.0.add(at),
                            q,
                            wscale,
                            woff,
                            groups,
                            nt,
                            vecs,
                            acc.add(rb * block_rows),
                            m_pad,
                        );
                    }
                    for i in 0..m {
                        let dst = out.0.add(i * out_stride + n0);
                        for j in 0..nt {
                            let mut v = *acc.add(j * m_pad + i);
                            if beta != 0.0 {
                                v += beta * *dst.add(j);
                            }
                            if !bias.0.is_null() {
                                v += *bias.0.add(n0 + j);
                            }
                            *dst.add(j) = v;
                        }
                    }
                }
            });
        });
    });
    true
}

/// Rounds groups `g_first .. g_first + g_count` of every row of `x[m, k]` to 16-bit
/// integers. Row `r` is row `r % block_rows` of block `r / block_rows`, and a block holds
/// its groups one after another. For group `g` of block `b`, at `(b * groups + g) *
/// block_rows`, `ints` holds `group / 2` column pairs of `block_rows` rows each, a row's
/// two integers side by side, and `scales` holds a row's scale: `x[r][c]` is its integer
/// times that scale to within half of the scale, which is the group's largest magnitude in
/// the row over 32767. `sums` holds the sum of the row's group when `want_sums`. A row past
/// `m`, a group that is all zeros and one that holds a value that is not finite get zeros.
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_groups(
    x: *const f32,
    m: usize,
    k: usize,
    group: usize,
    groups: usize,
    g_first: usize,
    g_count: usize,
    blocks: usize,
    block_rows: usize,
    ints: *mut i16,
    scales: *mut f32,
    sums: *mut f32,
    want_sums: bool,
) {
    let pairs = group / 2;
    let sign = _mm256_set1_ps(-0.0);
    let mut rounded = [0i16; 32];
    for g in g_first..g_first + g_count {
        for rb in 0..blocks {
            let base = (rb * groups + g) * block_rows;
            let dst = ints.add(base * group) as *mut u32;
            for rr in 0..block_rows {
                let r = rb * block_rows + rr;
                if r >= m {
                    for p in 0..pairs {
                        *dst.add(p * block_rows + rr) = 0;
                    }
                    *scales.add(base + rr) = 0.0;
                    *sums.add(base + rr) = 0.0;
                    continue;
                }
                let v = x.add(r * k + g * group);
                let mut largest = _mm256_setzero_ps();
                let mut total = _mm256_setzero_ps();
                for i in (0..group).step_by(8) {
                    let e = _mm256_loadu_ps(v.add(i));
                    largest = _mm256_max_ps(largest, _mm256_andnot_ps(sign, e));
                    total = _mm256_add_ps(total, e);
                }
                let l4 = _mm_max_ps(_mm256_castps256_ps128(largest), _mm256_extractf128_ps(largest, 1));
                let l2 = _mm_max_ps(l4, _mm_movehl_ps(l4, l4));
                let big = _mm_cvtss_f32(_mm_max_ss(l2, _mm_shuffle_ps(l2, l2, 1)));
                let (to_int, scale) =
                    if big > 0.0 && big.is_finite() { (32767.0 / big, big / 32767.0) } else { (0.0, 0.0) };
                *scales.add(base + rr) = scale;
                if want_sums {
                    let t4 = _mm_add_ps(_mm256_castps256_ps128(total), _mm256_extractf128_ps(total, 1));
                    let t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));
                    *sums.add(base + rr) = _mm_cvtss_f32(_mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1)));
                }
                let to_int = _mm256_set1_ps(to_int);
                for i in (0..group).step_by(16) {
                    let a = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v.add(i)), to_int));
                    let b = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v.add(i + 8)), to_int));
                    // Packing interleaves the halves of its operands; the permute undoes it.
                    let packed = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0b11011000);
                    _mm256_storeu_si256(rounded.as_mut_ptr().add(i) as *mut __m256i, packed);
                }
                let pair = rounded.as_ptr() as *const u32;
                for p in 0..pairs {
                    *dst.add(p * block_rows + rr) = pair.add(p).read_unaligned();
                }
            }
        }
    }
}

/// Adds to `acc` the products of a tile of `nt` weight rows with a block of `vecs * 8`
/// input rows: `acc[j * acc_stride + r] += sum over groups g of wscale[g][j] * xs[g][r] *
/// sum over the group's columns c of q[g][j][c] * xi[g][c][r] (+ woff[g][j] * xsum[g][r])`.
/// `xi` is the block as `pack_groups` lays it out, `PAIRS` column pairs a group, and `q`,
/// `wscale` and `woff` hold the tile group by group, row by row.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn tile_pass<const PAIRS: usize, const OFFSET: bool>(
    xi: *const __m256i,
    xs: *const f32,
    xsum: *const f32,
    q: *const i8,
    wscale: *const f32,
    woff: *const f32,
    groups: usize,
    nt: usize,
    vecs: usize,
    acc: *mut f32,
    acc_stride: usize,
) {
    let rows = vecs * 8;
    for g in 0..groups {
        let xg = xi.add(g * PAIRS * vecs);
        let (xs, xsum) = (xs.add(g * rows), xsum.add(g * rows));
        for j in 0..nt {
            // The group's weight pairs, each as the 32 bits one multiply takes.
            let qj = q.add((g * nt + j) * 2 * PAIRS);
            let mut pairs = [0i32; 16];
            _mm256_storeu_si256(
                pairs.as_mut_ptr() as *mut __m256i,
                _mm256_cvtepi8_epi16(_mm_loadu_si128(qj as *const __m128i)),
            );
            if PAIRS == 16 {
                _mm256_storeu_si256(
                    pairs.as_mut_ptr().add(8) as *mut __m256i,
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(qj.add(16) as *const __m128i)),
                );
            }
            let ws = _mm256_set1_ps(*wscale.add(g * nt + j));
            let wo = if OFFSET { _mm256_set1_ps(*woff.add(g * nt + j)) } else { _mm256_setzero_ps() };
            let out = acc.add(j * acc_stride);
            let mut v0 = 0;
            while v0 + 8 <= vecs {
                rows_pass::<PAIRS, OFFSET, 8>(&pairs, xg.add(v0), vecs, ws, wo, xs.add(v0 * 8), xsum.add(v0 * 8), out.add(v0 * 8));
                v0 += 8;
            }
            if v0 + 4 <= vecs {
                rows_pass::<PAIRS, OFFSET, 4>(&pairs, xg.add(v0), vecs, ws, wo, xs.add(v0 * 8), xsum.add(v0 * 8), out.add(v0 * 8));
                v0 += 4;
            }
            while v0 < vecs {
                rows_pass::<PAIRS, OFFSET, 1>(&pairs, xg.add(v0), vecs, ws, wo, xs.add(v0 * 8), xsum.add(v0 * 8), out.add(v0 * 8));
                v0 += 1;
            }
        }
    }
}

/// One weight row's group against `N` registers of input rows: `x` is the first column
/// pair's registers, the next pair's are `vecs` further on, and `xs`, `xsum` and `out` are
/// the rows' scales, sums and running products.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rows_pass<const PAIRS: usize, const OFFSET: bool, const N: usize>(
    pairs: &[i32; 16],
    x: *const __m256i,
    vecs: usize,
    ws: __m256,
    wo: __m256,
    xs: *const f32,
    xsum: *const f32,
    out: *mut f32,
) {
    let mut sums = [_mm256_setzero_si256(); N];
    let mut row = x;
    for pair in pairs.iter().take(PAIRS) {
        let w = _mm256_set1_epi32(*pair);
        for (i, sum) in sums.iter_mut().enumerate() {
            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(w, _mm256_loadu_si256(row.add(i))));
        }
        row = row.add(vecs);
    }
    for (i, sum) in sums.iter().enumerate() {
        let factor = _mm256_mul_ps(ws, _mm256_loadu_ps(xs.add(8 * i)));
        let mut o = _mm256_fmadd_ps(_mm256_cvtepi32_ps(*sum), factor, _mm256_loadu_ps(out.add(8 * i)));
        if OFFSET {
            o = _mm256_fmadd_ps(wo, _mm256_loadu_ps(xsum.add(8 * i)), o);
        }
        _mm256_storeu_ps(out.add(8 * i), o);
    }
}

macro_rules! tile_pass_for {
    ($name:ident, $pairs:literal, $offset:literal) => {
        #[allow(clippy::too_many_arguments)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $name(
            xi: *const __m256i,
            xs: *const f32,
            xsum: *const f32,
            q: *const i8,
            wscale: *const f32,
            woff: *const f32,
            groups: usize,
            nt: usize,
            vecs: usize,
            acc: *mut f32,
            acc_stride: usize,
        ) {
            tile_pass::<$pairs, $offset>(xi, xs, xsum, q, wscale, woff, groups, nt, vecs, acc, acc_stride)
        }
    };
}
tile_pass_for!(tile_pass_16, 8, false);
tile_pass_for!(tile_pass_16_offset, 8, true);
tile_pass_for!(tile_pass_32, 16, false);
tile_pass_for!(tile_pass_32_offset, 16, true);

/// The eight floats of `v`, `step` apart from `dst` on.
#[inline(always)]
unsafe fn spread8(v: __m256, dst: *mut f32, step: usize) {
    let mut each = [0f32; 8];
    _mm256_storeu_ps(each.as_mut_ptr(), v);
    for (i, e) in each.into_iter().enumerate() {
        *dst.add(i * step) = e;
    }
}

/// Q4_K (see `row_dot_q4_k` in `gguf.rs`): eight groups of 32, `d * scale * q - dmin * minimum`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_q4_k(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, offset: *mut f32, s_step: usize) {
    let nibble = _mm256_set1_epi8(0x0F);
    let (d, dmin) = (f16_at(blk), f16_at(blk.add(2)));
    let (sub_scales, minimums) = q4_k_scales(blk.add(4));
    spread8(_mm256_mul_ps(sub_scales, _mm256_set1_ps(d)), scale, s_step);
    spread8(_mm256_mul_ps(minimums, _mm256_set1_ps(-dmin)), offset, s_step);
    for c in 0..4 {
        let v = _mm256_loadu_si256(blk.add(16 + 32 * c) as *const __m256i);
        _mm256_storeu_si256(q.add(2 * c * q_step) as *mut __m256i, _mm256_and_si256(v, nibble));
        _mm256_storeu_si256(
            q.add((2 * c + 1) * q_step) as *mut __m256i,
            _mm256_and_si256(_mm256_srli_epi16(v, 4), nibble),
        );
    }
}

/// Q5_K (see `row_dot_q5_k`): eight groups of 32, `d * scale * q - dmin * minimum`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_q5_k(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, offset: *mut f32, s_step: usize) {
    let (d, dmin) = (f16_at(blk), f16_at(blk.add(2)));
    let (sub_scales, minimums) = q4_k_scales(blk.add(4));
    spread8(_mm256_mul_ps(sub_scales, _mm256_set1_ps(d)), scale, s_step);
    spread8(_mm256_mul_ps(minimums, _mm256_set1_ps(-dmin)), offset, s_step);
    let fifth = _mm256_loadu_si256(blk.add(16) as *const __m256i);
    for c in 0..4 {
        let (q_even, q_odd) = q5_k_pair(blk, fifth, c);
        _mm256_storeu_si256(q.add(2 * c * q_step) as *mut __m256i, q_even);
        _mm256_storeu_si256(q.add((2 * c + 1) * q_step) as *mut __m256i, q_odd);
    }
}

/// Q6_K (see `row_dot_q6_k`): sixteen groups of 16, `d * scale * (q - 32)`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_q6_k(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, _offset: *mut f32, s_step: usize) {
    let nibble = _mm256_set1_epi8(0x0F);
    let pair = _mm256_set1_epi8(3);
    let middle = _mm256_set1_epi8(32);
    for nh in 0..2 {
        let la = _mm256_loadu_si256(blk.add(64 * nh) as *const __m256i);
        let lb = _mm256_loadu_si256(blk.add(64 * nh + 32) as *const __m256i);
        let hi = _mm256_loadu_si256(blk.add(128 + 32 * nh) as *const __m256i);
        // The top two bits of each 32 elements, at bits 4 and 5.
        let top = [
            _mm256_slli_epi16(_mm256_and_si256(hi, pair), 4),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 2), pair), 4),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), pair), 4),
            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), pair), 4),
        ];
        let each_32 = [
            _mm256_or_si256(_mm256_and_si256(la, nibble), top[0]),
            _mm256_or_si256(_mm256_and_si256(lb, nibble), top[1]),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), nibble), top[2]),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), nibble), top[3]),
        ];
        for (g, v) in each_32.into_iter().enumerate() {
            let t = nh * 8 + g * 2;
            let v = _mm256_sub_epi8(v, middle);
            _mm_storeu_si128(q.add(t * q_step) as *mut __m128i, _mm256_castsi256_si128(v));
            _mm_storeu_si128(q.add((t + 1) * q_step) as *mut __m128i, _mm256_extracti128_si256(v, 1));
        }
    }
    let d = f16_at(blk.add(208));
    let sc = blk.add(192) as *const i8;
    for t in 0..16 {
        *scale.add(t * s_step) = d * *sc.add(t) as f32;
    }
}

/// The 32 bytes of `v` to two groups of 16: the first 16 bytes `t * q_step` after `q`, the
/// rest a step further.
#[inline(always)]
unsafe fn store_two_groups(v: __m256i, q: *mut i8, t: usize, q_step: usize) {
    _mm_storeu_si128(q.add(t * q_step) as *mut __m128i, _mm256_castsi256_si128(v));
    _mm_storeu_si128(q.add((t + 1) * q_step) as *mut __m128i, _mm256_extracti128_si256(v, 1));
}

/// Q3_K: a block of 256 elements is 32 bytes of high bits, 64 bytes of low bit pairs, twelve
/// bytes that pack sixteen 6-bit scales, one for each 16 elements, and `d` (FP16). Element
/// `32 j + l` of half `h` has its low two bits at bits `2 j` and `2 j + 1` of the half's
/// low byte `l` and its high bit at bit `4 h + j` of high byte `l`. An element is
/// `d * (scale - 32) * (q - 4)`, `q` being the three bits.
///
/// This is elements `32 j .. 32 j + 32` of half `h` as `q - 4`, given the half's low bytes
/// and the block's high bytes.
#[inline(always)]
unsafe fn q3_k_bytes(low: __m256i, high: __m256i, h: usize, j: usize) -> __m256i {
    let (one, three, four) = (_mm256_set1_epi8(1), _mm256_set1_epi8(3), _mm256_set1_epi8(4));
    let low_bits = _mm256_and_si256(_mm256_srl_epi16(low, _mm_cvtsi32_si128(2 * j as i32)), three);
    let high_bit = _mm256_and_si256(_mm256_srl_epi16(high, _mm_cvtsi32_si128((4 * h + j) as i32)), one);
    _mm256_sub_epi8(_mm256_or_si256(low_bits, _mm256_slli_epi16(high_bit, 2)), four)
}

/// `d * (scale - 32)` for the first eight and the last eight groups of 16 of a Q3_K block.
/// Scale `t` has its low four bits in nibble `t` of the first eight scale bytes and its top
/// two bits at bits `2 t` and `2 t + 1` of the last four, counting the scales as ggml lays
/// them out: `0..4`, `8..12`, `4..8`, `12..16`.
#[inline(always)]
unsafe fn q3_k_scales(blk: *const u8) -> (__m256, __m256) {
    let s = blk.add(96);
    let a0 = (s as *const u32).read_unaligned();
    let a1 = (s.add(4) as *const u32).read_unaligned();
    let top = (s.add(8) as *const u32).read_unaligned();
    let (low4, two) = (0x0f0f_0f0fu32, 0x0303_0303u32);
    let first = ((a0 & low4) | ((top & two) << 4)) as u64 | ((((a1 & low4) | (((top >> 2) & two) << 4)) as u64) << 32);
    let last = (((a0 >> 4) & low4) | (((top >> 4) & two) << 4)) as u64
        | (((((a1 >> 4) & low4) | (((top >> 6) & two) << 4)) as u64) << 32);
    let d = _mm256_set1_ps(f16_at(blk.add(108)));
    let scaled = |bytes: u64| {
        let sc = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes as i64)));
        _mm256_mul_ps(_mm256_sub_ps(sc, _mm256_set1_ps(32.0)), d)
    };
    (scaled(first), scaled(last))
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_q3_k(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, _offset: *mut f32, s_step: usize) {
    let high = _mm256_loadu_si256(blk as *const __m256i);
    for h in 0..2 {
        let low = _mm256_loadu_si256(blk.add(32 + 32 * h) as *const __m256i);
        for j in 0..4 {
            store_two_groups(q3_k_bytes(low, high, h, j), q, h * 8 + j * 2, q_step);
        }
    }
    let (first, last) = q3_k_scales(blk);
    spread8(first, scale, s_step);
    spread8(last, scale.add(8 * s_step), s_step);
}

/// One Q3_K row's product. `ints` has a scale for each 16.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn row_dot_q3_k(row: *const u8, ints: *const i16, scales: *const f32, _sums: *const f32, k: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut factor = [0f32; 16];
    for b in 0..k / 256 {
        let blk = row.add(b * 110);
        // What turns each 16 elements' integer sum into its share of the product.
        let (first, last) = q3_k_scales(blk);
        _mm256_storeu_ps(factor.as_mut_ptr(), _mm256_mul_ps(first, _mm256_loadu_ps(scales.add(b * 16))));
        _mm256_storeu_ps(factor.as_mut_ptr().add(8), _mm256_mul_ps(last, _mm256_loadu_ps(scales.add(b * 16 + 8))));
        let high = _mm256_loadu_si256(blk as *const __m256i);
        let x = ints.add(b * 256) as *const __m256i;
        for h in 0..2 {
            let low = _mm256_loadu_si256(blk.add(32 + 32 * h) as *const __m256i);
            for j in 0..4 {
                acc = two_groups_dot(q3_k_bytes(low, high, h, j), x, &factor, h * 8 + j * 2, acc);
            }
        }
    }
    hsum(acc)
}

/// `acc` plus the products of groups `t` and `t + 1` of 16 with the integers at `x`: the
/// first and the last 16 signed bytes of `v`, each sum times its `factor`.
#[inline(always)]
unsafe fn two_groups_dot(v: __m256i, x: *const __m256i, factor: &[f32; 16], t: usize, acc: __m256) -> __m256 {
    let p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)), _mm256_loadu_si256(x.add(t)));
    let p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1)), _mm256_loadu_si256(x.add(t + 1)));
    let acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_broadcast_ss(&factor[t]), acc);
    _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_broadcast_ss(&factor[t + 1]), acc)
}

/// Q2_K: a block of 256 elements is sixteen bytes, each a 4-bit scale and above it a 4-bit
/// minimum for 16 elements, 64 bytes of bit pairs laid out as Q3_K's low bits, and `d` and
/// `dmin` (FP16). An element is `d * scale * q - dmin * minimum`.
///
/// This is `d * scale` and `dmin * minimum` for the first eight and the last eight groups.
#[inline(always)]
unsafe fn q2_k_scales(blk: *const u8) -> ([__m256; 2], [__m256; 2]) {
    let nibble = _mm_set1_epi8(0x0F);
    let sc = _mm_loadu_si128(blk as *const __m128i);
    let (scale, minimum) = (_mm_and_si128(sc, nibble), _mm_and_si128(_mm_srli_epi16(sc, 4), nibble));
    let (d, dmin) = (_mm256_set1_ps(f16_at(blk.add(80))), _mm256_set1_ps(f16_at(blk.add(82))));
    let halves = |bytes: __m128i, by: __m256| {
        [
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes)), by),
            _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8))), by),
        ]
    };
    (halves(scale, d), halves(minimum, dmin))
}

/// Elements `32 j .. 32 j + 32` of the half of a Q2_K block whose bit pairs are `pairs`.
#[inline(always)]
unsafe fn q2_k_bytes(pairs: __m256i, j: usize) -> __m256i {
    _mm256_and_si256(_mm256_srl_epi16(pairs, _mm_cvtsi32_si128(2 * j as i32)), _mm256_set1_epi8(3))
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_q2_k(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, offset: *mut f32, s_step: usize) {
    for h in 0..2 {
        let pairs = _mm256_loadu_si256(blk.add(16 + 32 * h) as *const __m256i);
        for j in 0..4 {
            store_two_groups(q2_k_bytes(pairs, j), q, h * 8 + j * 2, q_step);
        }
    }
    let (scales, minimums) = q2_k_scales(blk);
    let negative = _mm256_set1_ps(-0.0);
    for half in 0..2 {
        spread8(scales[half], scale.add(8 * half * s_step), s_step);
        spread8(_mm256_xor_ps(minimums[half], negative), offset.add(8 * half * s_step), s_step);
    }
}

/// One Q2_K row's product. `ints` has a scale and a sum for each 16.
#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn row_dot_q2_k(row: *const u8, ints: *const i16, scales: *const f32, sums: *const f32, k: usize) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut min_acc = _mm256_setzero_ps();
    let mut factor = [0f32; 16];
    for b in 0..k / 256 {
        let blk = row.add(b * 84);
        let (sub_scales, minimums) = q2_k_scales(blk);
        for half in 0..2 {
            let at = b * 16 + 8 * half;
            _mm256_storeu_ps(factor.as_mut_ptr().add(8 * half), _mm256_mul_ps(sub_scales[half], _mm256_loadu_ps(scales.add(at))));
            min_acc = _mm256_fmadd_ps(minimums[half], _mm256_loadu_ps(sums.add(at)), min_acc);
        }
        let x = ints.add(b * 256) as *const __m256i;
        for h in 0..2 {
            let pairs = _mm256_loadu_si256(blk.add(16 + 32 * h) as *const __m256i);
            for j in 0..4 {
                acc = two_groups_dot(q2_k_bytes(pairs, j), x, &factor, h * 8 + j * 2, acc);
            }
        }
    }
    hsum(_mm256_sub_ps(acc, min_acc))
}

/// One row's product for a codebook type of `block_bytes`-byte blocks, with the input as
/// `PackedInput` holds it, a scale for each `GROUP` elements: 32 elements at a time come from
/// the codebook as bytes (`codebook_sub_block`), take their signs and are multiplied as
/// integers.
#[inline(always)]
unsafe fn row_dot_codebook<const GROUP: usize>(
    ggml_type: u32,
    block_bytes: usize,
    row: *const u8,
    ints: *const i16,
    scales: *const f32,
    k: usize,
) -> f32 {
    // Byte `8 l + j` of a register takes byte `l` of the marks and keeps its bit `j`.
    let spread = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let one = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_ps();
    for b in 0..k / 256 {
        let blk = std::slice::from_raw_parts(row.add(b * block_bytes), block_bytes);
        for ib in 0..8 {
            let Some((groups, negate, scale)) = codebook_sub_block(ggml_type, blk, ib) else {
                unreachable!("not a codebook type: {ggml_type}")
            };
            let values = _mm256_set_epi64x(groups[3] as i64, groups[2] as i64, groups[1] as i64, groups[0] as i64);
            let marked = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(negate as i32), spread), bit);
            // Minus one where an element is marked and one where it is not.
            let q = _mm256_sign_epi8(values, _mm256_or_si256(_mm256_cmpeq_epi8(marked, bit), one));
            let sub = b * 8 + ib;
            let x = ints.add(sub * 32) as *const __m256i;
            let first = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_castsi256_si128(q)), _mm256_loadu_si256(x));
            let second =
                _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm256_extracti128_si256(q, 1)), _mm256_loadu_si256(x.add(1)));
            if GROUP == 32 {
                let sum = _mm256_cvtepi32_ps(_mm256_add_epi32(first, second));
                acc = _mm256_fmadd_ps(sum, _mm256_set1_ps(scale[0] * *scales.add(sub)), acc);
            } else {
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(first), _mm256_set1_ps(scale[0] * *scales.add(2 * sub)), acc);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(second), _mm256_set1_ps(scale[1] * *scales.add(2 * sub + 1)), acc);
            }
        }
    }
    hsum(acc)
}

/// A codebook type's block decoder and one-row product: a block of `$bytes` bytes is decoded
/// by `codebook_block_as_bytes`, which gives a scale for each `$group` elements.
macro_rules! codebook_type {
    ($ints:ident, $row_dot:ident, $ggml_type:expr, $bytes:literal, $group:literal) => {
        unsafe fn $ints(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, _offset: *mut f32, s_step: usize) {
            let (mut bytes, mut scales) = ([0i8; 256], [0f32; 16]);
            let group = codebook_block_as_bytes($ggml_type, std::slice::from_raw_parts(blk, $bytes), &mut bytes, &mut scales);
            debug_assert_eq!(group, Some($group));
            for t in 0..256 / $group {
                std::ptr::copy_nonoverlapping(bytes.as_ptr().add(t * $group), q.add(t * q_step), $group);
                *scale.add(t * s_step) = scales[t];
            }
        }

        #[target_feature(enable = "avx2,fma,f16c")]
        pub(super) unsafe fn $row_dot(row: *const u8, ints: *const i16, scales: *const f32, _sums: *const f32, k: usize) -> f32 {
            row_dot_codebook::<$group>($ggml_type, $bytes, row, ints, scales, k)
        }
    };
}
codebook_type!(ints_iq2_xxs, row_dot_iq2_xxs, GGML_TYPE_IQ2_XXS, 66, 32);
codebook_type!(ints_iq2_xs, row_dot_iq2_xs, GGML_TYPE_IQ2_XS, 74, 16);
codebook_type!(ints_iq2_s, row_dot_iq2_s, GGML_TYPE_IQ2_S, 82, 16);
codebook_type!(ints_iq3_xxs, row_dot_iq3_xxs, GGML_TYPE_IQ3_XXS, 98, 32);
codebook_type!(ints_iq3_s, row_dot_iq3_s, GGML_TYPE_IQ3_S, 110, 32);
codebook_type!(ints_iq1_s, row_dot_iq1_s, GGML_TYPE_IQ1_S, 50, 32);
codebook_type!(ints_iq1_m, row_dot_iq1_m, GGML_TYPE_IQ1_M, 56, 16);

/// Q8_0 (see `row_dot_q8_0`): one group of 32, `d * q`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_q8_0(blk: *const u8, q: *mut i8, _q_step: usize, scale: *mut f32, _offset: *mut f32, _s_step: usize) {
    _mm256_storeu_si256(q as *mut __m256i, _mm256_loadu_si256(blk.add(2) as *const __m256i));
    *scale = f16_at(blk);
}

/// Q4_0 (see `row_dot_q4_0`): one group of 32, `d * (q - 8)`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_q4_0(blk: *const u8, q: *mut i8, _q_step: usize, scale: *mut f32, _offset: *mut f32, _s_step: usize) {
    _mm256_storeu_si256(q as *mut __m256i, _mm256_sub_epi8(nibbles32(blk.add(2)), _mm256_set1_epi8(8)));
    *scale = f16_at(blk);
}

/// IQ4_NL (see `row_dot_iq4_nl`): one group of 32, `d` times the value a code stands for.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_iq4_nl(blk: *const u8, q: *mut i8, _q_step: usize, scale: *mut f32, _offset: *mut f32, _s_step: usize) {
    _mm256_storeu_si256(q as *mut __m256i, iq4_values(nibbles32(blk.add(2))));
    *scale = f16_at(blk);
}

/// IQ4_XS (see `row_dot_iq4_xs`): eight groups of 32, `d * (scale - 32)` times the value a
/// code stands for.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn ints_iq4_xs(blk: *const u8, q: *mut i8, q_step: usize, scale: *mut f32, _offset: *mut f32, s_step: usize) {
    let d = f16_at(blk);
    for (ib, sub_scale) in iq4_xs_scales(blk).into_iter().enumerate() {
        _mm256_storeu_si256(q.add(ib * q_step) as *mut __m256i, iq4_values(nibbles32(blk.add(8 + 16 * ib))));
        *scale.add(ib * s_step) = d * sub_scale;
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{finite_scales, pattern};
    use super::*;
    use dinkster_safetensors::gguf::dequant_one_block_f32;

    /// The type, a block's elements and bytes, and where its FP16 scales are. Any bytes are
    /// a block of any of these types once `finite_scales` has set them.
    const TYPES: [(u32, usize, usize, &[usize]); 16] = [
        (GGML_TYPE_IQ2_XXS, 256, 66, &[0]),
        (GGML_TYPE_IQ2_XS, 256, 74, &[0]),
        (GGML_TYPE_IQ2_S, 256, 82, &[0]),
        (GGML_TYPE_IQ3_XXS, 256, 98, &[0]),
        (GGML_TYPE_IQ3_S, 256, 110, &[0]),
        (GGML_TYPE_IQ1_S, 256, 50, &[0]),
        (GGML_TYPE_IQ1_M, 256, 56, &[]),
        (GGML_TYPE_Q4_0, 32, 18, &[0]),
        (GGML_TYPE_Q8_0, 32, 34, &[0]),
        (GGML_TYPE_Q2_K, 256, 84, &[80, 82]),
        (GGML_TYPE_Q3_K, 256, 110, &[108]),
        (GGML_TYPE_Q4_K, 256, 144, &[0, 2]),
        (GGML_TYPE_Q5_K, 256, 176, &[0, 2]),
        (GGML_TYPE_Q6_K, 256, 210, &[208]),
        (GGML_TYPE_IQ4_NL, 32, 18, &[0]),
        (GGML_TYPE_IQ4_XS, 256, 136, &[0]),
    ];

    /// The integer product is the product over the values the blocks decode to, to within
    /// what rounding the input to 16 bits can change, for row counts that fill a register, leave
    /// part of one, and take more than one block of rows, with inputs a hundred times the
    /// rest among them, into columns of a wider matrix and on top of what they hold.
    #[test]
    fn the_integer_product_matches_the_product_over_decoded_weights() {
        if !available() {
            return;
        }
        for (ggml_type, elems, bytes, scales_at) in TYPES {
            let group = ints_of(ggml_type).unwrap().group;
            for m in [16usize, 37, 130, 300] {
                let (n, k, stride, c0) = (70usize, 512usize, 75usize, 2usize);
                let mut raw: Vec<u8> = pattern(n * k / elems * bytes, 31 + ggml_type)
                    .iter()
                    .map(|v| ((v + 0.5) * 255.9) as u8)
                    .collect();
                finite_scales(&mut raw, ggml_type, bytes, scales_at);
                let mut w = vec![0f32; n * k];
                for (blk, vals) in raw.chunks_exact(bytes).zip(w.chunks_exact_mut(elems)) {
                    dequant_one_block_f32(ggml_type, blk, vals);
                }
                let mut x = pattern(m * k, 32 + m as u32);
                for v in x.iter_mut().step_by(97) {
                    *v *= 100.0;
                }
                let bias = pattern(n, 33);
                let before = pattern(m * stride, 34);
                let mut out = before.clone();
                assert!(unsafe {
                    gemm_f32(
                        x.as_ptr(),
                        raw.as_ptr(),
                        ggml_type,
                        elems,
                        bytes,
                        bias.as_ptr(),
                        out.as_mut_ptr().add(c0),
                        stride,
                        m,
                        n,
                        k,
                        0.5,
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
                        // An input is off by at most half of its group's largest over 32767.
                        let (mut dot, mut size, mut rounding) = (0f64, 0f64, 0f64);
                        for (xs, ws) in x[i * k..(i + 1) * k].chunks_exact(group).zip(w[j * k..(j + 1) * k].chunks_exact(group)) {
                            let largest = xs.iter().fold(0f64, |a, &v| a.max(v.abs() as f64));
                            for (&xv, &wv) in xs.iter().zip(ws) {
                                dot += xv as f64 * wv as f64;
                                size += (xv as f64 * wv as f64).abs();
                                rounding += largest / 65534.0 * wv.abs() as f64;
                            }
                        }
                        let want = dot + bias[j] as f64 + 0.5 * before[i * stride + c] as f64;
                        assert!(
                            (got - want).abs() <= 1.01 * rounding + 2e-6 * (size + 1.0),
                            "type {ggml_type} m {m} [{i}, {j}]: {got} vs {want}, rounding allows {rounding}"
                        );
                    }
                }
            }
        }
    }

    /// Fewer rows than the integer product takes are left to the caller's other product.
    #[test]
    fn a_few_rows_are_declined() {
        let (x, raw) = (vec![0f32; 4 * 32], vec![0u8; 34]);
        let mut out = [7f32; 4];
        assert!(!unsafe {
            gemm_f32(x.as_ptr(), raw.as_ptr(), GGML_TYPE_Q8_0, 32, 34, std::ptr::null(), out.as_mut_ptr(), 1, 4, 1, 32, 0.0)
        });
        assert_eq!(out, [7f32; 4]);
    }
}
