//! Inner loops over BF16 and FP16 data: AVX2 with FMA where the processor has them, and otherwise
//! loops over independent lanes that the compiler turns into the target's vectors (NEON on
//! arm64).

use super::bf;
use half::f16;

/// `sum(w[i] * x[i])` over `k` elements, `w` in BF16.
pub(crate) type DotBf16F32 = unsafe fn(w: *const u16, x: *const f32, k: usize) -> f32;

/// `o[i] += p * v[i]` over `n` elements, `v` in BF16.
pub(crate) type AxpyBf16 = unsafe fn(p: f32, v: *const u16, o: *mut f32, n: usize);

/// The fastest `DotBf16F32` this processor runs.
#[inline]
pub(crate) fn dot_bf16_f32() -> DotBf16F32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return dot_bf16_f32_avx2;
    }
    dot_bf16_f32_lanes
}

/// The fastest `AxpyBf16` this processor runs.
#[inline]
pub(crate) fn axpy_bf16() -> AxpyBf16 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        return axpy_bf16_avx2;
    }
    axpy_bf16_lanes
}

/// The fastest `DotBf16F32` over FP16 `w` this processor runs.
#[inline]
pub(crate) fn dot_f16_f32() -> DotBf16F32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
    {
        return dot_f16_f32_avx2;
    }
    dot_f16_f32_lanes
}

/// The fastest `AxpyBf16` over FP16 `v` this processor runs.
#[inline]
pub(crate) fn axpy_f16() -> AxpyBf16 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c")
    {
        return axpy_f16_avx2;
    }
    axpy_f16_lanes
}

unsafe fn dot_f16_f32_lanes(w: *const u16, x: *const f32, k: usize) -> f32 {
    const LANES: usize = 16;
    let mut acc = [0f32; LANES];
    let whole = k / LANES * LANES;
    let mut i = 0;
    while i < whole {
        for (lane, a) in acc.iter_mut().enumerate() {
            *a += f16::from_bits(*w.add(i + lane)).to_f32() * *x.add(i + lane);
        }
        i += LANES;
    }
    let mut sum: f32 = acc.iter().sum();
    while i < k {
        sum += f16::from_bits(*w.add(i)).to_f32() * *x.add(i);
        i += 1;
    }
    sum
}

unsafe fn axpy_f16_lanes(p: f32, v: *const u16, o: *mut f32, n: usize) {
    for i in 0..n {
        *o.add(i) += p * f16::from_bits(*v.add(i)).to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_f32_avx2(w: *const u16, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0;
    while i + 16 <= k {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w.add(i + 8) as *const __m128i));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x.add(i)), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x.add(i + 8)), a1);
        i += 16;
    }
    let acc = _mm256_add_ps(a0, a1);
    let quad = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
    while i < k {
        sum += f16::from_bits(*w.add(i)).to_f32() * *x.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_avx2(p: f32, v: *const u16, o: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let pv = _mm256_set1_ps(p);
    let mut i = 0;
    while i + 8 <= n {
        let vf = _mm256_cvtph_ps(_mm_loadu_si128(v.add(i) as *const __m128i));
        _mm256_storeu_ps(o.add(i), _mm256_fmadd_ps(pv, vf, _mm256_loadu_ps(o.add(i))));
        i += 8;
    }
    while i < n {
        *o.add(i) += p * f16::from_bits(*v.add(i)).to_f32();
        i += 1;
    }
}

unsafe fn dot_bf16_f32_lanes(w: *const u16, x: *const f32, k: usize) -> f32 {
    const LANES: usize = 16;
    let mut acc = [0f32; LANES];
    let whole = k / LANES * LANES;
    let mut i = 0;
    while i < whole {
        for (lane, a) in acc.iter_mut().enumerate() {
            *a += bf(*w.add(i + lane)) * *x.add(i + lane);
        }
        i += LANES;
    }
    let mut sum: f32 = acc.iter().sum();
    while i < k {
        sum += bf(*w.add(i)) * *x.add(i);
        i += 1;
    }
    sum
}

unsafe fn axpy_bf16_lanes(p: f32, v: *const u16, o: *mut f32, n: usize) {
    for i in 0..n {
        *o.add(i) += p * bf(*v.add(i));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_bf16_f32_avx2(w: *const u16, x: *const f32, k: usize) -> f32 {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn widen(w: *const u16) -> __m256 {
        let half = _mm_loadu_si128(w as *const __m128i);
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(half), 16))
    }
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0;
    while i + 32 <= k {
        a0 = _mm256_fmadd_ps(widen(w.add(i)), _mm256_loadu_ps(x.add(i)), a0);
        a1 = _mm256_fmadd_ps(widen(w.add(i + 8)), _mm256_loadu_ps(x.add(i + 8)), a1);
        a2 = _mm256_fmadd_ps(widen(w.add(i + 16)), _mm256_loadu_ps(x.add(i + 16)), a2);
        a3 = _mm256_fmadd_ps(widen(w.add(i + 24)), _mm256_loadu_ps(x.add(i + 24)), a3);
        i += 32;
    }
    while i + 8 <= k {
        a0 = _mm256_fmadd_ps(widen(w.add(i)), _mm256_loadu_ps(x.add(i)), a0);
        i += 8;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let quad = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    let mut sum = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps(pair, pair, 1)));
    while i < k {
        sum += bf(*w.add(i)) * *x.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_bf16_avx2(p: f32, v: *const u16, o: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let pv = _mm256_set1_ps(p);
    let mut i = 0;
    while i + 8 <= n {
        let half = _mm_loadu_si128(v.add(i) as *const __m128i);
        let vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(half), 16));
        _mm256_storeu_ps(o.add(i), _mm256_fmadd_ps(pv, vf, _mm256_loadu_ps(o.add(i))));
        i += 8;
    }
    while i < n {
        *o.add(i) += p * bf(*v.add(i));
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{as_bf16, pattern};
    use super::*;

    /// The vector paths agree with a plain loop at lengths that leave every size of tail.
    #[test]
    fn vector_inner_loops_match_plain_loops() {
        for k in [0usize, 1, 7, 8, 9, 31, 32, 33, 127, 128, 1000] {
            let w = as_bf16(&pattern(k, 11));
            let x = pattern(k, 12);
            let want: f64 = w.iter().zip(&x).map(|(&a, &b)| bf(a) as f64 * b as f64).sum();
            for dot in [dot_bf16_f32(), dot_bf16_f32_lanes as DotBf16F32] {
                let got = unsafe { dot(w.as_ptr(), x.as_ptr(), k) } as f64;
                assert!((got - want).abs() <= 1e-4 * (1.0 + want.abs()), "dot k={k}");
            }
            for axpy in [axpy_bf16(), axpy_bf16_lanes as AxpyBf16] {
                let mut o = pattern(k, 13);
                let before = o.clone();
                unsafe { axpy(0.75, w.as_ptr(), o.as_mut_ptr(), k) };
                for i in 0..k {
                    let want = before[i] + 0.75 * bf(w[i]);
                    assert!((o[i] - want).abs() <= 1e-5, "axpy k={k} i={i}");
                }
            }
        }
    }
}
