//! 4-bit weight GEMM parity: dk_w4a8_mma_gemm, dk_nvfp4_gemm and dk_nvfp4_w4a16_mma_gemm
//! against host references written from the CUDA kernels in `cuda/quant4.cu`
//! (`w4a8_mma_gemm_kernel`, `nvfp4_gemm_sm120_kernel`, `nvfp4_w4a16_*mma_gemm_kernel`).
//!
//! The references decode every weight and activation on the host, sum in FP64 (exact INT64 for
//! W4A8), and apply each kernel's epilogue with its rounding points; the comparison is on the
//! output bits. Wherever the inputs make every FP32 partial sum exact, the device must match
//! bit for bit; otherwise a few elements may land one unit in the last place apart, because the
//! device sums in FP32 in another order.

use dinkster_metal_parity::*;
use std::ffi::c_void;
use std::ptr::null;

const F16: i32 = 1;
const BF16: i32 = 2;

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// An asymmetric codebook, so a swapped nibble or a reversed table changes the result.
const CODEBOOK: [f32; 16] = [
    -1.0, -0.7, -0.52, -0.39, -0.28, -0.18, -0.09, 0.0, 0.08, 0.17, 0.27, 0.38, 0.5, 0.66, 0.84,
    1.0,
];

/// OCP E4M3FN with its sign bit (the CUDA `ue4m3_byte_to_f32` goes through `__nv_fp8_e4m3`).
fn e4m3(b: u8) -> f32 {
    let e = ((b >> 3) & 15) as i32;
    let m = (b & 7) as f32;
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    let v = if e == 0 {
        m / 512.0
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// Element `c` of row `r` of a packed [rows, K / 2] 4-bit matrix: the even column in the low nibble.
fn nibble(q: &[u8], k: usize, r: usize, c: usize) -> usize {
    let b = q[r * (k / 2) + c / 2];
    (if c % 2 == 1 { b >> 4 } else { b & 15 }) as usize
}

fn rnd(v: f32, dt: i32) -> f32 {
    if dt == F16 {
        rh(v)
    } else {
        rb(v)
    }
}

fn bits(v: f32, dt: i32) -> u16 {
    if dt == F16 {
        f32_to_f16(v)
    } else {
        f32_to_bf16(v)
    }
}

fn from_bits(b: u16, dt: i32) -> f32 {
    if dt == F16 {
        f16_to_f32(b)
    } else {
        bf16_to_f32(b)
    }
}

fn upload16(gpu: &Gpu, v: &[f32], dt: i32) -> Buf {
    gpu.u16s(&v.iter().map(|&x| bits(x, dt)).collect::<Vec<u16>>())
}

/// Values already representable in `dt`.
fn vec16(rng: &mut Rng, n: usize, scale: f32, dt: i32) -> Vec<f32> {
    (0..n).map(|_| rnd(rng.f32(scale), dt)).collect()
}

fn rand_u8(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u32() as u8).collect()
}

/// Bytes drawn from `set`.
fn pick(rng: &mut Rng, n: usize, set: &[u8]) -> Vec<u8> {
    (0..n)
        .map(|_| set[rng.next_u32() as usize % set.len()])
        .collect()
}

/// Positive values in [lo, hi).
fn positive(rng: &mut Rng, n: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..n)
        .map(|_| lo + (hi - lo) * (rng.f32(0.5) + 0.5))
        .collect()
}

/// Adjacent 16-bit float values differ by one in this order (both zeros map to 0).
fn ord16(b: u16) -> i32 {
    let mag = (b & 0x7fff) as i32;
    if b & 0x8000 != 0 {
        -mag
    } else {
        mag
    }
}

/// Asserts each output equals the host value (already rounded to `dt`), allowing at most
/// `budget` elements to differ, each by one unit in the last place or by at most `slack[i]`
/// (the FP32 sum-order error bound where a sum cancels).
fn assert_out(
    what: &str,
    got: &[u16],
    want: &[f32],
    dt: i32,
    budget: usize,
    slack: Option<&[f32]>,
) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let mut off = 0;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let gv = from_bits(g, dt);
        if gv.is_nan() && w.is_nan() {
            continue;
        }
        let wb = bits(w, dt);
        if ord16(g) == ord16(wb) {
            continue;
        }
        let near =
            (ord16(g) - ord16(wb)).abs() == 1 || slack.is_some_and(|s| (gv - w).abs() <= s[i]);
        assert!(
            !w.is_nan() && !gv.is_nan() && near,
            "{what}: element {i} got {gv}, want {w}"
        );
        off += 1;
    }
    assert!(
        off <= budget,
        "{what}: {off} of {} elements off by one ulp (budget {budget})",
        got.len()
    );
}

// ---------------------------------------------------------------------------------------------
// Epilogues (CUDA `write_elem`)
// ---------------------------------------------------------------------------------------------

/// Residual [M, N] in the output dtype, gate [segments, N] in FP32 (mode 2 reads row 0), the
/// mode-4 gate as BF16 [N], and optional segment ids [M].
struct Epi {
    mode: i32,
    res: Vec<f32>,
    gate: Vec<f32>,
    gate_bf16: Vec<f32>,
    seg: Option<Vec<i32>>,
}

struct EpiBufs {
    res: Buf,
    gate: Buf,
    gate_bf16: Buf,
    seg: Buf,
}

impl Epi {
    fn new(rng: &mut Rng, mode: i32, m: usize, n: usize, dt: i32, with_seg: bool) -> Self {
        let segs = 3;
        Self {
            mode,
            res: vec16(rng, m * n, 2.0, dt),
            gate: rng.vec(segs * n, 1.5),
            gate_bf16: rng.vec_bf16(n, 1.5),
            seg: with_seg.then(|| (0..m).map(|_| (rng.next_u32() % 3) as i32).collect()),
        }
    }

    fn upload(&self, gpu: &Gpu, dt: i32) -> EpiBufs {
        EpiBufs {
            res: upload16(gpu, &self.res, dt),
            gate: gpu.f32s(&self.gate),
            gate_bf16: gpu.u16s(&bf16s(&self.gate_bf16)),
            seg: gpu.i32s(self.seg.as_deref().unwrap_or(&[0])),
        }
    }

    fn gate_ptr(&self, b: &EpiBufs) -> *const f32 {
        match self.mode {
            1 | 2 => b.gate.ptr() as *const f32,
            4 => b.gate_bf16.ptr() as *const f32,
            _ => null(),
        }
    }

    fn seg_ptr(&self, b: &EpiBufs) -> *const i32 {
        if self.mode == 1 && self.seg.is_some() {
            b.seg.ptr() as *const i32
        } else {
            null()
        }
    }

    fn res_ptr(&self, b: &EpiBufs) -> *const c_void {
        if self.mode == 0 {
            null()
        } else {
            b.res.ptr()
        }
    }

    /// The stored value for output (gm, gn) given the scaled sum plus bias `val`. nvcc fuses
    /// `res + val * g` into one FMA, so the reference does too.
    fn apply(&self, val: f32, gm: usize, gn: usize, n: usize, dt: i32) -> f32 {
        let idx = gm * n + gn;
        let r = match self.mode {
            0 => val,
            1 => {
                let s = self.seg.as_ref().map_or(0, |s| s[gm]) as usize;
                let qv = rnd(val, dt);
                self.res[idx] + rnd(qv * self.gate[s * n + gn], dt)
            }
            2 => val.mul_add(self.gate[gn], self.res[idx]),
            3 => self.res[idx] + rnd(val, dt),
            4 => rnd(val, dt).mul_add(self.gate_bf16[gn], self.res[idx]),
            _ => unreachable!(),
        };
        rnd(r, dt)
    }
}

/// `d * s (+ bias)` with the bias add fused, as nvcc compiles the CUDA epilogue.
fn scaled(d: f32, s: f32, bias: Option<f32>) -> f32 {
    match bias {
        Some(b) => d.mul_add(s, b),
        None => d * s,
    }
}

// ---------------------------------------------------------------------------------------------
// W4A8
// ---------------------------------------------------------------------------------------------

fn i8_rn_sat(v: f32) -> i32 {
    if v.is_nan() {
        0
    } else {
        v.round_ties_even().clamp(-128.0, 127.0) as i32
    }
}

struct W4a8Case {
    m: usize,
    n: usize,
    k: usize,
    a: Vec<i8>,
    rs: Vec<f32>,
    wq: Vec<u8>,
    sr: Vec<u8>,
    sch: Vec<f32>,
    bias: Vec<f32>,
}

impl W4a8Case {
    fn random(rng: &mut Rng, m: usize, n: usize, k: usize) -> Self {
        // Every scale byte, NaN codes and negative scales included: the INT8 conversion maps
        // NaN to 0 and saturates large products at -128 / 127.
        let scale = 1.0 / (128.0 * (k as f32).sqrt());
        Self {
            m,
            n,
            k,
            a: (0..m * k).map(|_| rng.next_u32() as u8 as i8).collect(),
            rs: positive(rng, m, 0.5 * scale, 1.5 * scale),
            wq: rand_u8(rng, n * k / 2),
            sr: rand_u8(rng, n * k / 16),
            sch: positive(rng, n, 0.002, 0.02),
            bias: rng.vec(n, 0.5),
        }
    }

    /// Scaled sums plus optional bias, [M, N].
    fn host(&self, with_bias: bool) -> Vec<f32> {
        let (m, n, k) = (self.m, self.n, self.k);
        let w: Vec<i64> = (0..n * k)
            .map(|i| {
                let (r, c) = (i / k, i % k);
                let s = e4m3(self.sr[r * (k / 16) + c / 16]);
                i8_rn_sat(CODEBOOK[nibble(&self.wq, k, r, c)] * s) as i64
            })
            .collect();
        let mut out = vec![0.0f32; m * n];
        for gm in 0..m {
            for gn in 0..n {
                let acc: i64 = (0..k)
                    .map(|c| self.a[gm * k + c] as i64 * w[gn * k + c])
                    .sum();
                let bias = with_bias.then(|| self.bias[gn]);
                out[gm * n + gn] = scaled(acc as i32 as f32, self.rs[gm] * self.sch[gn], bias);
            }
        }
        out
    }
}

struct W4a8Bufs {
    a: Buf,
    rs: Buf,
    wq: Buf,
    sr: Buf,
    sch: Buf,
    lut: Buf,
    bias: Buf,
}

impl W4a8Bufs {
    fn new(gpu: &Gpu, c: &W4a8Case) -> Self {
        Self {
            a: gpu.bytes(&c.a.iter().map(|&x| x as u8).collect::<Vec<u8>>()),
            rs: gpu.f32s(&c.rs),
            wq: gpu.bytes(&c.wq),
            sr: gpu.bytes(&c.sr),
            sch: gpu.f32s(&c.sch),
            lut: gpu.f32s(&CODEBOOK),
            bias: gpu.f32s(&c.bias),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gpu: &Gpu,
        with_bias: bool,
        res: *const c_void,
        gate: *const f32,
        seg: *const i32,
        out: &Buf,
        dt: i32,
        (m, n, k): (usize, usize, usize),
        group_size: i32,
        mode: i32,
    ) -> bool {
        let ran = unsafe {
            kernels::dk_w4a8_mma_gemm(
                self.a.ptr() as *const i8,
                self.rs.ptr() as *const f32,
                self.wq.ptr() as *const u8,
                self.sr.ptr() as *const u8,
                self.sch.ptr() as *const f32,
                self.lut.ptr() as *const f32,
                if with_bias {
                    self.bias.ptr() as *const f32
                } else {
                    null()
                },
                res,
                gate,
                seg,
                out.ptr(),
                dt,
                m as i64,
                n as i64,
                k as i64,
                group_size,
                mode,
                gpu.stream(),
            )
        };
        gpu.sync();
        ran
    }
}

#[test]
fn w4a8_mma_gemm_matches_exact_integer_reference() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(0x4a8);
    // M = 1 and the 8/16/32/64-row tiles with row tails; N tails; K = 32 (one step) up to
    // 2080, which crosses two 1024-column INT32 flushes and ends on a partial chunk.
    for &(m, n, k) in &[
        (1usize, 72usize, 64usize),
        (5, 130, 96),
        (16, 64, 32),
        (29, 77, 160),
        (67, 200, 2080),
    ] {
        let c = W4a8Case::random(&mut rng, m, n, k);
        let b = W4a8Bufs::new(&gpu, &c);
        for dt in [F16, BF16] {
            for mode in 0..5 {
                let with_bias = mode % 2 == 0;
                let epi = Epi::new(&mut rng, mode, m, n, dt, dt == BF16);
                let eb = epi.upload(&gpu, dt);
                let out = gpu.zeros(m * n * 2);
                let ran = b.run(
                    &gpu,
                    with_bias,
                    epi.res_ptr(&eb),
                    epi.gate_ptr(&eb),
                    epi.seg_ptr(&eb),
                    &out,
                    dt,
                    (m, n, k),
                    16,
                    mode,
                );
                assert!(ran, "w4a8 m={m} n={n} k={k} should run");
                let vals = c.host(with_bias);
                let want: Vec<f32> = (0..m * n)
                    .map(|i| epi.apply(vals[i], i / n, i % n, n, dt))
                    .collect();
                assert_out(
                    &format!("w4a8 m={m} n={n} k={k} dt={dt} mode={mode}"),
                    &out.read_u16(m * n),
                    &want,
                    dt,
                    0,
                    None,
                );
            }
        }
    }
}

/// A row whose running sum passes 2^24 and cancels back to 127: FP32 accumulation over the
/// whole K loses the odd units past 2^24, the INT32 flush every 1024 columns keeps it exact.
/// K = 9600 takes each split-K simdgroup (M <= 16) past 2^24 as well as the 64-row tile.
/// Also runs the residual add in place (residual and output the same buffer).
#[test]
fn w4a8_mma_gemm_sum_past_fp32_integer_range_stays_exact() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(0x24);
    for m in [3usize, 40] {
        let (n, k) = (9usize, 9600usize);
        let mut c = W4a8Case::random(&mut rng, m, n, k);
        // Codebook entry 15 (1.0) times scale 448 saturates every weight of rows 0..4 at 127.
        for r in 0..4 {
            c.wq[r * k / 2..(r + 1) * k / 2].fill(0xff);
            c.sr[r * k / 16..(r + 1) * k / 16].fill(0x7e);
        }
        let half = k / 2;
        for i in 0..half {
            let v = 100 + (rng.next_u32() % 28) as i8;
            c.a[i] = v;
            c.a[half + i] = -v;
        }
        c.a[k - 1] += 1;
        c.rs[0] = 1.0;
        c.sch[..4].fill(1.0);
        let b = W4a8Bufs::new(&gpu, &c);
        let vals = c.host(false);
        assert_eq!(vals[0], 127.0, "host reference of the cancelling row");
        for dt in [F16, BF16] {
            let epi = Epi::new(&mut rng, 3, m, n, dt, false);
            let eb = epi.upload(&gpu, dt);
            let ran = b.run(
                &gpu,
                false,
                eb.res.ptr(),
                null(),
                null(),
                &eb.res,
                dt,
                (m, n, k),
                16,
                3,
            );
            assert!(ran);
            let want: Vec<f32> = (0..m * n)
                .map(|i| epi.apply(vals[i], i / n, i % n, n, dt))
                .collect();
            assert_out(
                &format!("w4a8 2^24 cancel m={m} dt={dt}"),
                &eb.res.read_u16(m * n),
                &want,
                dt,
                0,
                None,
            );
        }
    }
}

#[test]
fn w4a8_mma_gemm_accepts_and_rejects_like_cuda() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(7);
    let c = W4a8Case::random(&mut rng, 4, 8, 64);
    let b = W4a8Bufs::new(&gpu, &c);
    let out = gpu.bytes(&[0x5a; 64]);
    let run = |dt, (m, n, k), gs, mode| {
        b.run(
            &gpu,
            false,
            null(),
            null(),
            null(),
            &out,
            dt,
            (m, n, k),
            gs,
            mode,
        )
    };
    assert!(!run(BF16, (4, 8, 64), 32, 0), "group_size 32");
    assert!(!run(BF16, (4, 8, 48), 16, 0), "K % 32 != 0");
    assert!(!run(0, (4, 8, 64), 16, 0), "FP32 output");
    assert!(run(BF16, (0, 8, 64), 16, 0), "M = 0 runs nothing");
    assert!(
        run(0, (4, 0, 64), 16, 0),
        "N = 0 runs nothing before the dtype check"
    );
    assert!(
        run(BF16, (4, 8, 64), 16, 7),
        "unknown epilogue mode stores nothing"
    );
    assert_eq!(out.read_u8(64), vec![0x5a; 64], "output untouched");
}

// ---------------------------------------------------------------------------------------------
// NVFP4 x NVFP4
// ---------------------------------------------------------------------------------------------

struct Fp4Case {
    m: usize,
    n: usize,
    k: usize,
    aq: Vec<u8>,
    sfa: Vec<u8>,
    as2: Vec<f32>,
    bq: Vec<u8>,
    sfb: Vec<u8>,
    ws2: Vec<f32>,
    bias: Vec<f32>,
}

/// Power-of-two block scales 2^-2 .. 2^1: every product is a multiple of 2^-6 below 144, so
/// FP32 sums over K <= 256 are exact in any order.
const POW2_E4M3: [u8; 4] = [0x28, 0x30, 0x38, 0x40];

impl Fp4Case {
    fn new(rng: &mut Rng, (m, m_pad, n, k): (usize, usize, usize, usize), exact: bool) -> Self {
        let full: Vec<u8> = (0u8..0x7f).collect();
        let set: &[u8] = if exact { &POW2_E4M3 } else { &full };
        // Full-range scales reach 2688 per decoded value; the smaller row scale keeps FP16
        // outputs finite.
        let scale = if exact { 1.0 } else { 1e-4 } / (k as f32).sqrt();
        Self {
            m,
            n,
            k,
            // Rows from m_real to m_pad hold data the kernel must not mix into real rows.
            aq: rand_u8(rng, m_pad * k / 2),
            sfa: pick(rng, m_pad * k / 16, set),
            as2: positive(rng, m_pad, 0.5 * scale, 1.5 * scale),
            bq: rand_u8(rng, n * k / 2),
            sfb: pick(rng, n * k / 16, set),
            ws2: positive(rng, n, 0.01, 0.1),
            bias: rng.vec(n, 0.5),
        }
    }

    fn dec(q: &[u8], sf: &[u8], k: usize, r: usize, c: usize) -> f64 {
        (E2M1[nibble(q, k, r, c)] * e4m3(sf[r * (k / 16) + c / 16])) as f64
    }

    fn host(&self, with_bias: bool) -> Vec<f32> {
        let (m, n, k) = (self.m, self.n, self.k);
        let mut out = vec![0.0f32; m * n];
        for gm in 0..m {
            for gn in 0..n {
                let d: f64 = (0..k)
                    .map(|c| {
                        Self::dec(&self.aq, &self.sfa, k, gm, c)
                            * Self::dec(&self.bq, &self.sfb, k, gn, c)
                    })
                    .sum();
                let bias = with_bias.then(|| self.bias[gn]);
                out[gm * n + gn] = scaled(d as f32, self.as2[gm] * self.ws2[gn], bias);
            }
        }
        out
    }
}

struct Fp4Bufs {
    aq: Buf,
    sfa: Buf,
    as2: Buf,
    bq: Buf,
    sfb: Buf,
    ws2: Buf,
    bias: Buf,
}

impl Fp4Bufs {
    fn new(gpu: &Gpu, c: &Fp4Case) -> Self {
        Self {
            aq: gpu.bytes(&c.aq),
            sfa: gpu.bytes(&c.sfa),
            as2: gpu.f32s(&c.as2),
            bq: gpu.bytes(&c.bq),
            sfb: gpu.bytes(&c.sfb),
            ws2: gpu.f32s(&c.ws2),
            bias: gpu.f32s(&c.bias),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        gpu: &Gpu,
        with_bias: bool,
        res: *const c_void,
        gate: *const f32,
        seg: *const i32,
        out: &Buf,
        dt: i32,
        (m, m_pad, n, k): (usize, usize, usize, usize),
        mode: i32,
    ) -> bool {
        let ran = unsafe {
            kernels::dk_nvfp4_gemm(
                self.aq.ptr() as *const u8,
                self.bq.ptr() as *const u8,
                self.sfa.ptr() as *const u8,
                self.sfb.ptr() as *const u8,
                self.as2.ptr() as *const f32,
                self.ws2.ptr() as *const f32,
                if with_bias {
                    self.bias.ptr() as *const f32
                } else {
                    null()
                },
                res,
                gate,
                seg,
                out.ptr(),
                dt,
                m as i64,
                m_pad as i64,
                n as i64,
                k as i64,
                mode,
                gpu.stream(),
            )
        };
        gpu.sync();
        ran
    }
}

#[test]
fn nvfp4_gemm_matches_block_scaled_reference() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(0xf4f4);
    // (m_real, m_pad, n, k): M = 1 and every tile height with row tails, N tails, K = 64 (one
    // block pair) to 256.
    let shapes = [
        (1usize, 64usize, 72usize, 64usize),
        (7, 64, 130, 128),
        (16, 64, 64, 192),
        (30, 64, 77, 64),
        (67, 128, 200, 256),
    ];
    for &shape in &shapes {
        let (m, _, n, _) = shape;
        // Power-of-two scales make every FP32 partial sum exact, so all epilogues must match
        // bit for bit; the full UE4M3 range allows a few one-ulp differences from sum order.
        for exact in [true, false] {
            let c = Fp4Case::new(&mut rng, shape, exact);
            let b = Fp4Bufs::new(&gpu, &c);
            for dt in [F16, BF16] {
                let modes: &[i32] = if exact { &[0, 1, 2, 3, 4] } else { &[0, 3] };
                for &mode in modes {
                    let with_bias = mode % 2 == 0;
                    let epi = Epi::new(&mut rng, mode, m, n, dt, dt == BF16);
                    let eb = epi.upload(&gpu, dt);
                    let out = gpu.zeros(m * n * 2);
                    let ran = b.run(
                        &gpu,
                        with_bias,
                        epi.res_ptr(&eb),
                        epi.gate_ptr(&eb),
                        epi.seg_ptr(&eb),
                        &out,
                        dt,
                        shape,
                        mode,
                    );
                    assert!(ran, "nvfp4 gemm {shape:?} should run");
                    let vals = c.host(with_bias);
                    let want: Vec<f32> = (0..m * n)
                        .map(|i| epi.apply(vals[i], i / n, i % n, n, dt))
                        .collect();
                    assert_out(
                        &format!("nvfp4 gemm {shape:?} exact={exact} dt={dt} mode={mode}"),
                        &out.read_u16(m * n),
                        &want,
                        dt,
                        if exact { 0 } else { m * n / 200 + 1 },
                        None,
                    );
                }
            }
        }
    }
}

#[test]
fn nvfp4_gemm_accepts_and_rejects_like_cuda() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(9);
    let c = Fp4Case::new(&mut rng, (4, 64, 8, 128), true);
    let b = Fp4Bufs::new(&gpu, &c);
    let out = gpu.bytes(&[0x5a; 64]);
    let run = |dt, shape, mode| b.run(&gpu, false, null(), null(), null(), &out, dt, shape, mode);
    assert!(!run(BF16, (4, 64, 8, 96), 0), "K % 64 != 0");
    assert!(!run(0, (4, 64, 8, 128), 0), "FP32 output");
    assert!(run(BF16, (0, 64, 8, 128), 0), "M = 0 runs nothing");
    assert!(run(BF16, (4, 64, 8, 0), 0), "K = 0 runs nothing");
    assert!(
        run(BF16, (4, 64, 8, 128), -1),
        "unknown epilogue mode stores nothing"
    );
    assert_eq!(out.read_u8(64), vec![0x5a; 64], "output untouched");
}

// ---------------------------------------------------------------------------------------------
// NVFP4 W4A16
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_w4a16(
    gpu: &Gpu,
    a: &Buf,
    bq: &Buf,
    sfb: &Buf,
    ws2: &Buf,
    bias: Option<&Buf>,
    out: &Buf,
    dt: i32,
    (m, n, k): (usize, usize, usize),
) -> bool {
    let ran = unsafe {
        kernels::dk_nvfp4_w4a16_mma_gemm(
            a.ptr(),
            bq.ptr() as *const u8,
            sfb.ptr() as *const u8,
            ws2.ptr() as *const f32,
            bias.map_or(null(), |b| b.ptr() as *const f32),
            out.ptr(),
            dt,
            m as i64,
            n as i64,
            k as i64,
            gpu.stream(),
        )
    };
    gpu.sync();
    ran
}

#[test]
fn nvfp4_w4a16_mma_gemm_matches_rounded_weight_reference() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(0xa16);
    // M = 1 and every tile height with row tails; N tails; K % 32 == 16 tails (16, 48, 80).
    for &(m, n, k) in &[
        (1usize, 72usize, 16usize),
        (6, 130, 48),
        (16, 64, 80),
        (19, 77, 64),
        (67, 200, 96),
        (130, 65, 128),
    ] {
        let bq = rand_u8(&mut rng, n * k / 2);
        // Every positive UE4M3 code, subnormals included, and a non-power-of-two per-row scale,
        // so the weights need the BF16/FP16 rounding the CUDA kernel applies.
        let sfb = pick(&mut rng, n * k / 16, &(0u8..0x7f).collect::<Vec<u8>>());
        let ws2 = positive(&mut rng, n, 0.003, 0.03);
        let bias = rng.vec(n, 0.5);
        let (dbq, dsfb, dws2, dbias) = (
            gpu.bytes(&bq),
            gpu.bytes(&sfb),
            gpu.f32s(&ws2),
            gpu.f32s(&bias),
        );
        for dt in [F16, BF16] {
            let mut a = vec16(&mut rng, m * k, 2.0, dt);
            // One 64x outlier per row past column 16, so a per-row range taken from only part of
            // the row would overflow when M1/M2 stage BF16 rows as scaled half.
            if k > 16 {
                for gm in 0..m {
                    let c = 16 + rng.next_u32() as usize % (k - 16);
                    a[gm * k + c] *= 64.0;
                }
            }
            let da = upload16(&gpu, &a, dt);
            let w: Vec<f64> = (0..n * k)
                .map(|i| {
                    let (r, c) = (i / k, i % k);
                    let sc = e4m3(sfb[r * (k / 16) + c / 16]) * ws2[r];
                    rnd(E2M1[nibble(&bq, k, r, c)] * sc, dt) as f64
                })
                .collect();
            for with_bias in [false, true] {
                let out = gpu.zeros(m * n * 2);
                let ran = run_w4a16(
                    &gpu,
                    &da,
                    &dbq,
                    &dsfb,
                    &dws2,
                    with_bias.then_some(&dbias),
                    &out,
                    dt,
                    (m, n, k),
                );
                assert!(ran, "w4a16 m={m} n={n} k={k} should run");
                let mut want = vec![0.0f32; m * n];
                let mut slack = vec![0.0f32; m * n];
                for i in 0..m * n {
                    let (gm, gn) = (i / n, i % n);
                    let terms = (0..k).map(|c| a[gm * k + c] as f64 * w[gn * k + c]);
                    let acc: f64 = terms.clone().sum();
                    let mag: f64 = terms.map(f64::abs).sum();
                    let b = if with_bias { bias[gn] } else { 0.0 };
                    want[i] = rnd(acc as f32 + b, dt);
                    // Worst-case error of a K-term FP32 sum, plus the rounding of the result.
                    slack[i] = (mag * (k + 1) as f64 * f32::EPSILON as f64) as f32;
                }
                assert_out(
                    &format!("w4a16 m={m} n={n} k={k} dt={dt} bias={with_bias}"),
                    &out.read_u16(m * n),
                    &want,
                    dt,
                    m * n / 200 + 1,
                    Some(&slack),
                );
            }
        }
    }
}

#[test]
fn nvfp4_w4a16_mma_gemm_accepts_and_rejects_like_cuda() {
    let Some(gpu) = Gpu::open() else { return };
    let buf = gpu.zeros(1024);
    let out = gpu.bytes(&[0x5a; 64]);
    let run = |dt, shape| run_w4a16(&gpu, &buf, &buf, &buf, &buf, None, &out, dt, shape);
    assert!(!run(BF16, (4, 8, 24)), "K % 16 != 0");
    assert!(!run(0, (4, 8, 32)), "FP32 activations");
    assert!(run(BF16, (0, 8, 32)), "M = 0 runs nothing");
    assert!(
        run(0, (4, 0, 32)),
        "N = 0 runs nothing before the dtype check"
    );
    assert_eq!(out.read_u8(64), vec![0x5a; 64], "output untouched");
}
