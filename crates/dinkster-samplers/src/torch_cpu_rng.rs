//! Bit-Identical PyTorch CPU `MT19937` + Box-Muller Normal Generator (`comfy_cpu_torch`).
//!
//! Matches `torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32)`
//! and ComfyUI `comfy.sample.prepare_noise` to `0` ULP (`uint32` IEEE-754 bit-exact equality), including:
//! - `< 16` elements: `at::normal_distribution<double>` scalar `f64` Box-Muller with `next_double_normal` cache.
//! - `>= 16` elements: `ATen/native/cpu/DistributionTemplates.h` 16-wide `f32` Box-Muller with the overlapping
//!   `[numel - 16 .. numel]` 16-uniform tail redraw and Cephes `AVX2` `log_ps` / `sincos_ps` polynomials.
//! - `batch_inds` (`noise_inds`) sorted-unique skip draws and chained multi-stream (`NestedTensor` / AV) state.

use anyhow::{bail, Result};

/// Noise generation backend for diffusion sampling (`"comfy_cpu_torch"` default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SeedNoiseMode {
    /// Bit-identical to ComfyUI `comfy.sample.prepare_noise` (`torch.Generator("cpu").manual_seed(seed)`).
    #[default]
    ComfyCpuTorch,
    /// Stateless counter-based Philox4x32-10 normal noise (`"gpu_philox"` explicit opt-in).
    GpuPhilox,
}

impl SeedNoiseMode {
    pub fn from_str_opt(s: Option<&str>) -> Result<Self> {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            None | Some("") | Some("comfy_cpu_torch") | Some("cpu_torch") | Some("comfy") | Some("cpu") => {
                Ok(Self::ComfyCpuTorch)
            }
            Some("gpu_philox") | Some("philox") | Some("gpu") => Ok(Self::GpuPhilox),
            Some(other) => bail!(
                "Unsupported seed_mode '{other}' (expected 'comfy_cpu_torch' or 'gpu_philox')"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::ComfyCpuTorch => "comfy_cpu_torch",
            Self::GpuPhilox => "gpu_philox",
        }
    }
}

/// Bit-exact replica of PyTorch `at::CPUGeneratorImpl` (`MT19937` + cached `double` normal slot).
#[derive(Clone)]
pub struct TorchCpuGenerator {
    state: [u32; 624],
    left: usize,
    next_idx: usize,
    next_double_normal: Option<f64>,
}

impl TorchCpuGenerator {
    pub fn manual_seed(seed: u64) -> Self {
        let mut state = [0u32; 624];
        state[0] = (seed & 0xFFFF_FFFF) as u32;
        for j in 1..624 {
            let prev = state[j - 1] ^ (state[j - 1] >> 30);
            state[j] = 1812433253u32
                .wrapping_mul(prev)
                .wrapping_add(j as u32);
        }
        Self {
            state,
            left: 1,
            next_idx: 0,
            next_double_normal: None,
        }
    }

    #[inline]
    fn next_state(&mut self) {
        #[inline(always)]
        fn twist(u: u32, v: u32) -> u32 {
            let mix = (u & 0x8000_0000) | (v & 0x7FFF_FFFF);
            (mix >> 1) ^ if (v & 1) != 0 { 0x9908_B0DF } else { 0 }
        }
        for i in 0..227 {
            self.state[i] = self.state[i + 397] ^ twist(self.state[i], self.state[i + 1]);
        }
        for i in 227..623 {
            self.state[i] = self.state[i - 227] ^ twist(self.state[i], self.state[i + 1]);
        }
        self.state[623] = self.state[396] ^ twist(self.state[623], self.state[0]);
        self.left = 624;
        self.next_idx = 0;
    }

    #[inline]
    pub fn random32(&mut self) -> u32 {
        self.left -= 1;
        if self.left == 0 {
            self.next_state();
        }
        let mut y = self.state[self.next_idx];
        self.next_idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    #[inline]
    pub fn random64(&mut self) -> u64 {
        let hi = self.random32() as u64;
        let lo = self.random32() as u64;
        (hi << 32) | lo
    }

    #[inline]
    pub fn uniform_f32(&mut self) -> f32 {
        ((self.random32() & 0x00FF_FFFF) as f32) * (1.0f32 / ((1u32 << 24) as f32))
    }

    #[inline]
    pub fn uniform_f64(&mut self) -> f64 {
        ((self.random64() & ((1u64 << 53) - 1)) as f64) * (1.0f64 / ((1u64 << 53) as f64))
    }

    /// Fills `out` identically to `torch.randn(out.len(), generator=self, dtype=torch.float32)`.
    pub fn fill_randn_f32(&mut self, out: &mut [f32]) {
        let numel = out.len();
        if numel == 0 {
            return;
        }
        if numel < 16 {
            for slot in out.iter_mut() {
                if let Some(cached) = self.next_double_normal.take() {
                    *slot = cached as f32;
                } else {
                    let u1 = self.uniform_f64();
                    let u2 = self.uniform_f64();
                    let r = (-2.0f64 * (-u2).ln_1p()).sqrt();
                    let theta = 2.0f64 * std::f64::consts::PI * u1;
                    self.next_double_normal = Some(r * theta.sin());
                    *slot = (r * theta.cos()) as f32;
                }
            }
            return;
        }

        for slot in out.iter_mut() {
            *slot = self.uniform_f32();
        }
        let mut i = 0usize;
        while i + 16 <= numel {
            normal_fill_16((&mut out[i..i + 16]).try_into().unwrap());
            i += 16;
        }
        if i < numel {
            let tail_start = numel - 16;
            for slot in &mut out[tail_start..numel] {
                *slot = self.uniform_f32();
            }
            normal_fill_16((&mut out[tail_start..numel]).try_into().unwrap());
        }
    }

    pub fn randn_vec_f32(&mut self, numel: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; numel];
        self.fill_randn_f32(&mut out);
        out
    }

    /// Replicates `comfy.sample.prepare_noise_inner(latent_shape, self, batch_inds)` on `self`.
    pub fn prepare_noise_stream_f32(
        &mut self,
        shape: &[usize],
        batch_inds: Option<&[i64]>,
    ) -> Result<Vec<f32>> {
        if shape.is_empty() {
            bail!("prepare_noise_stream_f32 requires non-empty tensor shape");
        }
        let total_numel: usize = shape.iter().copied().product();
        let Some(inds) = batch_inds else {
            return Ok(self.randn_vec_f32(total_numel));
        };
        let batch = shape[0];
        if inds.len() != batch {
            bail!(
                "batch_inds length ({}) does not match batch dimension ({batch})",
                inds.len()
            );
        }
        if batch == 0 || total_numel == 0 {
            return Ok(Vec::new());
        }
        let slice_numel = total_numel / batch;
        let mut unique_sorted: Vec<i64> = inds.to_vec();
        unique_sorted.sort_unstable();
        unique_sorted.dedup();
        if unique_sorted[0] < 0 {
            bail!("batch_inds must be non-negative, got {}", unique_sorted[0]);
        }
        let max_ind = *unique_sorted.last().unwrap() as usize;
        let mut unique_draws: Vec<Option<Vec<f32>>> = vec![None; max_ind + 1];
        let mut u_cursor = 0usize;
        let mut scratch_discard = vec![0.0f32; slice_numel];
        for draw_idx in 0..=max_ind {
            if u_cursor < unique_sorted.len() && unique_sorted[u_cursor] as usize == draw_idx {
                unique_draws[draw_idx] = Some(self.randn_vec_f32(slice_numel));
                u_cursor += 1;
            } else {
                self.fill_randn_f32(&mut scratch_discard);
            }
        }
        let mut out = Vec::with_capacity(total_numel);
        for &b_ind in inds {
            let src = unique_draws[b_ind as usize]
                .as_ref()
                .expect("unique batch_ind draw must exist");
            out.extend_from_slice(src);
        }
        Ok(out)
    }
}

#[inline]
fn log_avx2_f32(mut x: f32) -> f32 {
    let invalid = x <= 0.0f32;
    let min_norm = f32::from_bits(0x0080_0000);
    if x < min_norm {
        x = min_norm;
    }
    let mut xi = x.to_bits();
    let imm0 = ((xi >> 23) as i32) - 0x7f;
    xi = (xi & !0x7f80_0000) | 0.5f32.to_bits();
    x = f32::from_bits(xi);
    let mut e = (imm0 as f32) + 1.0f32;
    if x < (0.707_106_781_186_547_5_f64 as f32) {
        let tmp = x;
        x -= 1.0f32;
        e -= 1.0f32;
        x += tmp;
    } else {
        x -= 1.0f32;
    }
    let z = x * x;
    let mut y = 7.037_683_629_2E-2_f64 as f32;
    const POLY: [f32; 8] = [
        -1.151_461_031_0E-1_f64 as f32,
        1.167_699_874_0E-1_f64 as f32,
        -1.242_014_084_6E-1_f64 as f32,
        1.424_932_278_7E-1_f64 as f32,
        -1.666_805_766_5E-1_f64 as f32,
        2.000_071_476_5E-1_f64 as f32,
        -2.499_999_399_3E-1_f64 as f32,
        3.333_333_117_4E-1_f64 as f32,
    ];
    for &c in &POLY {
        y = y.mul_add(x, c);
    }
    y *= x;
    let tmp_q1 = e * (-2.121_944_40e-4_f64 as f32);
    y = y.mul_add(z, tmp_q1);
    y = z.mul_add(-0.5f32, y);
    x += y;
    x = e.mul_add(0.693_359_375_f32, x);
    if invalid {
        f32::from_bits(0xFFFF_FFFF)
    } else {
        x
    }
}

#[inline]
fn sincos_avx2_f32(mut x: f32) -> (f32, f32) {
    let xi = x.to_bits();
    let mut sign_bit_sin = xi & 0x8000_0000;
    x = f32::from_bits(xi & 0x7FFF_FFFF);
    let y0 = x * (1.273_239_544_735_16_f64 as f32);
    let mut imm2 = y0 as i32;
    imm2 = (imm2 + 1) & !1;
    let y = imm2 as f32;
    let swap_sign_bit_sin = ((imm2 & 4) as u32) << 29;
    let poly_mask = (imm2 & 2) == 0;

    x = y.mul_add(-0.785_156_25_f32, x);
    x = y.mul_add(-2.418_756_484_985_351_6e-4_f64 as f32, x);
    x = y.mul_add(-3.774_894_977_445_941e-8_f64 as f32, x);

    let imm4 = imm2 - 2;
    let sign_bit_cos = (((!imm4) & 4) as u32) << 29;
    sign_bit_sin ^= swap_sign_bit_sin;

    let z = x * x;
    let tmp_half_z = 0.5f32 * z;
    let mut yc = 2.443_315_711_809_948E-5_f64 as f32;
    yc = yc.mul_add(z, -1.388_731_625_493_765E-3_f64 as f32);
    yc = yc.mul_add(z, 4.166_664_568_298_827E-2_f64 as f32);
    yc *= z;
    yc = yc.mul_add(z, -tmp_half_z);
    yc += 1.0f32;

    let mut ys = -1.951_529_589_1E-4_f64 as f32;
    ys = ys.mul_add(z, 8.332_160_873_6E-3_f64 as f32);
    ys = ys.mul_add(z, -1.666_665_461_1E-1_f64 as f32);
    ys *= z;
    ys = ys.mul_add(x, x);

    let (s_mag, c_mag) = if poly_mask { (ys, yc) } else { (yc, ys) };
    let s = f32::from_bits(s_mag.to_bits() ^ sign_bit_sin);
    let c = f32::from_bits(c_mag.to_bits() ^ sign_bit_cos);
    (s, c)
}

#[inline]
fn normal_fill_16(buf: &mut [f32; 16]) {
    const TWO_PI_F32: f32 = (2.0f32 as f64 * std::f64::consts::PI) as f32;
    let mut u1 = [0.0f32; 8];
    let mut u2 = [0.0f32; 8];
    for j in 0..8 {
        u1[j] = 1.0f32 - buf[j];
        u2[j] = buf[j + 8];
    }
    for j in 0..8 {
        let radius = (-2.0f32 * log_avx2_f32(u1[j])).sqrt();
        let theta = TWO_PI_F32 * u2[j];
        let (sin_t, cos_t) = sincos_avx2_f32(theta);
        buf[j] = radius * cos_t;
        buf[j + 8] = radius * sin_t;
    }
}

/// Stateless counter-based Philox4x32-10 normal noise (`SeedNoiseMode::GpuPhilox`).
pub fn fill_philox_randn_f32(out: &mut [f32], seed: u64, stream_offset: u64) {
    let k0 = (seed & 0xFFFF_FFFF) as u32;
    let k1 = (seed >> 32) as u32;
    let n = out.len();
    let blocks = (n + 3) / 4;
    for blk in 0..blocks {
        let ctr = (blk as u64).wrapping_add(stream_offset);
        let mut c0 = (ctr & 0xFFFF_FFFF) as u32;
        let mut c1 = (ctr >> 32) as u32;
        let mut c2 = 0x1234_5678u32;
        let mut c3 = 0x9ABC_DEF0u32;
        let mut rk0 = k0;
        let mut rk1 = k1;
        for _ in 0..10 {
            let p0 = (c0 as u64).wrapping_mul(0xD251_1F53);
            let p1 = (c2 as u64).wrapping_mul(0xCD9E_8D57);
            let hi0 = (p0 >> 32) as u32;
            let lo0 = p0 as u32;
            let hi1 = (p1 >> 32) as u32;
            let lo1 = p1 as u32;
            c0 = hi1 ^ c1 ^ rk0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ rk1;
            c3 = lo0;
            rk0 = rk0.wrapping_add(0x9E37_79B9);
            rk1 = rk1.wrapping_add(0xBB67_AE85);
        }
        let u0 = ((c0 >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
        let u1 = ((c1 >> 8) as f32) * (1.0 / 16_777_216.0);
        let u2 = ((c2 >> 8) as f32 + 0.5) * (1.0 / 16_777_216.0);
        let u3 = ((c3 >> 8) as f32) * (1.0 / 16_777_216.0);
        let r0 = (-2.0f32 * u0.ln()).sqrt();
        let t0 = 2.0f32 * std::f32::consts::PI * u1;
        let r1 = (-2.0f32 * u2.ln()).sqrt();
        let t1 = 2.0f32 * std::f32::consts::PI * u3;
        let vals = [r0 * t0.cos(), r0 * t0.sin(), r1 * t1.cos(), r1 * t1.sin()];
        let base = blk * 4;
        let rem = (n - base).min(4);
        out[base..base + rem].copy_from_slice(&vals[..rem]);
    }
}

/// Generates single-stream initial noise matching `comfy.sample.prepare_noise` by default.
pub fn prepare_seed_noise_f32(
    shape: &[usize],
    seed: u64,
    mode: SeedNoiseMode,
    batch_inds: Option<&[i64]>,
) -> Result<Vec<f32>> {
    match mode {
        SeedNoiseMode::ComfyCpuTorch => {
            let mut gen = TorchCpuGenerator::manual_seed(seed);
            gen.prepare_noise_stream_f32(shape, batch_inds)
        }
        SeedNoiseMode::GpuPhilox => {
            if shape.is_empty() {
                bail!("prepare_seed_noise_f32 requires non-empty tensor shape");
            }
            let numel: usize = shape.iter().copied().product();
            let mut out = vec![0.0f32; numel];
            fill_philox_randn_f32(&mut out, seed, 0);
            Ok(out)
        }
    }
}

/// Reuse shuffled frames from the preceding context, including a short final window.
/// Each modality restarts the CPU generator and scales time against the primary stream.
pub fn apply_freenoise(
    noise: &mut [f32],
    frames: usize,
    frame_size: usize,
    primary_frames: usize,
    context_length: usize,
    context_overlap: usize,
    seed: u64,
) -> Result<()> {
    if frames == 0 || primary_frames == 0 || frame_size == 0
        || frames.checked_mul(frame_size).is_none_or(|n| noise.len() % n != 0)
    {
        bail!("Invalid FreeNoise stream shape");
    }
    let ratio = frames as f64 / primary_frames as f64;
    let scale = |n: usize| (n as f64 * ratio).round_ties_even() as usize;
    let length = scale(context_length).max(1);
    let overlap = scale(context_overlap);
    if overlap >= length {
        bail!("FreeNoise overlap must be smaller than the scaled context length");
    }
    let delta = length - overlap;
    let mut rng = TorchCpuGenerator::manual_seed(seed);
    for target in (length..frames).step_by(delta) {
        let count = delta.min(frames - target);
        let mut order: Vec<_> = (0..count).collect();
        // torch.randperm on CPU uses a forward shuffle and skips the last draw.
        for i in 0..count - 1 {
            order.swap(i, i + rng.random32() as usize % (count - i));
        }
        for lane in noise.chunks_exact_mut(frames * frame_size) {
            for (i, &offset) in order.iter().enumerate() {
                let src = (target - length + offset) * frame_size;
                lane.copy_within(src..src + frame_size, (target + i) * frame_size);
            }
        }
    }
    Ok(())
}

/// Generates multi-stream (`NestedTensor` / AV dual-stream) initial noise sharing one generator
/// state across streams in exact ComfyUI `prepare_noise` order.
pub fn prepare_multistream_seed_noise_f32(
    shapes: &[&[usize]],
    seed: u64,
    mode: SeedNoiseMode,
    batch_inds: Option<&[i64]>,
) -> Result<Vec<Vec<f32>>> {
    match mode {
        SeedNoiseMode::ComfyCpuTorch => {
            let mut gen = TorchCpuGenerator::manual_seed(seed);
            let mut streams = Vec::with_capacity(shapes.len());
            for sh in shapes {
                streams.push(gen.prepare_noise_stream_f32(sh, batch_inds)?);
            }
            Ok(streams)
        }
        SeedNoiseMode::GpuPhilox => {
            let mut streams = Vec::with_capacity(shapes.len());
            let mut off = 0u64;
            for sh in shapes {
                if sh.is_empty() {
                    bail!("prepare_multistream_seed_noise_f32 requires non-empty tensor shape");
                }
                let numel: usize = sh.iter().copied().product();
                let mut out = vec![0.0f32; numel];
                fill_philox_randn_f32(&mut out, seed, off);
                off = off.wrapping_add(((numel + 3) / 4) as u64);
                streams.push(out);
            }
            Ok(streams)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(slice: &[f32]) -> Vec<u32> {
        slice.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn freenoise_matches_torch_across_lanes_and_partial_windows() {
        let mut noise: Vec<_> = (0..2 * 19 * 3).map(|i| i as f32).collect();
        apply_freenoise(&mut noise, 19, 3, 19, 7, 2, 42).unwrap();
        let frames = [0, 1, 2, 3, 4, 5, 6, 2, 4, 3, 0, 1, 6, 3, 4, 2, 5, 0, 1];
        for (i, &value) in noise.iter().enumerate() {
            assert_eq!(value, ((i / 57) * 57 + frames[i / 3 % 19] * 3 + i % 3) as f32);
        }
        let mut audio: Vec<_> = (0..31).map(|i| i as f32).collect();
        apply_freenoise(&mut audio, 31, 1, 19, 7, 2, 4294967305).unwrap();
        let tail = [6, 0, 2, 5, 1, 7, 3, 4, 5, 1, 9, 8, 0, 2, 6, 10, 4, 5, 7, 3];
        assert_eq!(&audio[11..], &tail.map(|i| i as f32));
        assert!(apply_freenoise(&mut audio, 31, 1, 19, 7, 7, 42).is_err());
    }

    #[test]
    fn test_default_seed_mode_is_comfy_cpu_torch() {
        assert_eq!(SeedNoiseMode::default(), SeedNoiseMode::ComfyCpuTorch);
        assert_eq!(
            SeedNoiseMode::from_str_opt(None).unwrap(),
            SeedNoiseMode::ComfyCpuTorch
        );
        assert_eq!(
            SeedNoiseMode::from_str_opt(Some("gpu_philox")).unwrap(),
            SeedNoiseMode::GpuPhilox
        );
    }

    #[test]
    fn test_torch_cpu_randn_bit_exact_small_and_vector_and_tail() {
        // seed = 0, shape = (5,) (< 16 scalar double Box-Muller branch)
        let v0_5 = prepare_seed_noise_f32(&[5], 0, SeedNoiseMode::ComfyCpuTorch, None).unwrap();
        assert_eq!(
            bits(&v0_5),
            vec![0x3fc53f5c, 0xbe963c50, 0xc00b7149, 0x3f1184b6, 0xbf8ad1a1]
        );

        // seed = 0, shape = (16,) (exact 16-element AVX2 Cephes Box-Muller block)
        let v0_16 = prepare_seed_noise_f32(&[16], 0, SeedNoiseMode::ComfyCpuTorch, None).unwrap();
        assert_eq!(
            bits(&v0_16[0..8]),
            vec![
                0xbf901b85, 0xbf93808a, 0xbe804bd6, 0xbede255d,
                0x3f594515, 0x3f312783, 0xbea1cc6d, 0xc0075fc1
            ]
        );
        assert_eq!(
            bits(&v0_16[12..16]),
            vec![0x3df56f77, 0x3f9e6b93, 0x3f8ef28e, 0xbe7d367c]
        );

        // seed = 0, shape = (17,) (overlapping tail redraw of [1..17])
        let v0_17 = prepare_seed_noise_f32(&[17], 0, SeedNoiseMode::ComfyCpuTorch, None).unwrap();
        assert_eq!(
            bits(&v0_17[0..6]),
            vec![0xbf901b85, 0xbfd91446, 0x3f111004, 0x3f4b235d, 0x3f194d8b, 0xbfc70d5b]
        );
        assert_eq!(
            bits(&v0_17[13..17]),
            vec![0x3fcb0d00, 0x3f72409c, 0xbf57fb33, 0x3f6e8c30]
        );

        // seed = 42 across (5,), (16,), (17,)
        let v42_5 = prepare_seed_noise_f32(&[5], 42, SeedNoiseMode::ComfyCpuTorch, None).unwrap();
        assert_eq!(
            bits(&v42_5),
            vec![0x3eac62ae, 0x3e03e69d, 0x3e7016e7, 0x3e6bdc6c, 0xbf8fb9c2]
        );
        let v42_16 = prepare_seed_noise_f32(&[16], 42, SeedNoiseMode::ComfyCpuTorch, None).unwrap();
        assert_eq!(
            bits(&v42_16[0..8]),
            vec![
                0x3ff6a529, 0x3fbe5f53, 0x3f669567, 0xc006c0db,
                0x3f2dacd5, 0xbf9e0591, 0xbd306786, 0xbfcd65ba
            ]
        );
        assert_eq!(
            bits(&v42_16[12..16]),
            vec![0xbf3a566e, 0xbf0f36d1, 0xbf44d2a0, 0x3f432f9f]
        );
        let v42_17 = prepare_seed_noise_f32(&[17], 42, SeedNoiseMode::ComfyCpuTorch, None).unwrap();
        assert_eq!(
            bits(&v42_17[0..6]),
            vec![0x3ff6a529, 0xbe236d85, 0xbefeaae4, 0x3ee111d8, 0xbf4214e2, 0x3f8a0650]
        );
        assert_eq!(
            bits(&v42_17[13..17]),
            vec![0x3d2b0c00, 0xbe80ce7a, 0x3f5c1fb0, 0xbe9e9482]
        );
    }

    #[test]
    fn test_comfy_batch_inds_and_multistream_nested() {
        // Duplicate batch_inds [2, 0, 2] must draw indices 0, 1 (discarded), 2 and gather [draw2, draw0, draw2].
        let mut ref_gen = TorchCpuGenerator::manual_seed(1234);
        let d0 = ref_gen.randn_vec_f32(32);
        let _d1 = ref_gen.randn_vec_f32(32);
        let d2 = ref_gen.randn_vec_f32(32);
        let gathered =
            prepare_seed_noise_f32(&[3, 32], 1234, SeedNoiseMode::ComfyCpuTorch, Some(&[2, 0, 2]))
                .unwrap();
        assert_eq!(&gathered[0..32], d2.as_slice());
        assert_eq!(&gathered[32..64], d0.as_slice());
        assert_eq!(&gathered[64..96], d2.as_slice());

        // Multi-stream (e.g. TripoSplat [(1, 8192, 16), (1, 1, 5)] or LTXAV [video, audio])
        let ms = prepare_multistream_seed_noise_f32(
            &[&[1, 33], &[1, 5]],
            99,
            SeedNoiseMode::ComfyCpuTorch,
            None,
        )
        .unwrap();
        let mut g2 = TorchCpuGenerator::manual_seed(99);
        let s0 = g2.randn_vec_f32(33);
        let s1 = g2.randn_vec_f32(5);
        assert_eq!(bits(&ms[0]), bits(&s0));
        assert_eq!(bits(&ms[1]), bits(&s1));
    }
}
