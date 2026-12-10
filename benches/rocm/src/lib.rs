//! Device helpers and host references for the ROCm single-op parity tests in `tests/`.
//!
//! Every test builds inputs on the host, runs one `dinkster_kernels::dk_*` entry point on the
//! AMD GPU through the HAL, and compares against a host reference written from the CUDA
//! kernel's definition (FP32 math, with the same BF16/FP16 rounding points).

use dinkster_hal::{BackendKind, CudaBackend, VmmAllocation};
use std::ffi::c_void;
use std::sync::Arc;

/// The HIP device and its compute stream, or `None` (test skipped with a note) when the
/// machine has no HIP device or ROCm runtime.
pub struct Gpu {
    pub be: Arc<CudaBackend>,
}

impl Gpu {
    pub fn open() -> Option<Self> {
        if CudaBackend::device_count_for(BackendKind::Rocm) == 0 {
            eprintln!("no HIP device; skipping");
            return None;
        }
        Some(Self {
            be: CudaBackend::open_kind(BackendKind::Rocm, 0, 4 << 30).expect("open HIP device"),
        })
    }

    pub fn stream(&self) -> *mut c_void {
        self.be.compute_stream()
    }

    pub fn sync(&self) {
        self.be.sync_compute().expect("sync compute stream");
    }

    /// A device buffer holding `bytes` (at least 256 bytes, zero-filled).
    pub fn zeros(&self, bytes: usize) -> Buf {
        let mem = VmmAllocation::alloc(&self.be, bytes.max(256)).expect("device alloc");
        let zero = vec![0u8; bytes.max(256)];
        mem.copy_from_host_async(0, &zero, self.stream())
            .expect("zero fill");
        self.sync();
        Buf { mem }
    }

    pub fn bytes(&self, data: &[u8]) -> Buf {
        let b = self.zeros(data.len());
        b.mem
            .copy_from_host_async(0, data, self.stream())
            .expect("upload");
        self.sync();
        b
    }

    pub fn u16s(&self, data: &[u16]) -> Buf {
        self.bytes(
            &data
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    }

    pub fn f32s(&self, data: &[f32]) -> Buf {
        self.bytes(
            &data
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    }

    pub fn i32s(&self, data: &[i32]) -> Buf {
        self.bytes(
            &data
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
    }
}

pub struct Buf {
    pub mem: VmmAllocation,
}

impl Buf {
    pub fn ptr(&self) -> *mut c_void {
        self.mem.as_mut_ptr()
    }

    /// Pointer `bytes` past the start, for kernels that take interior pointers.
    pub fn at(&self, bytes: usize) -> *mut c_void {
        self.mem.ptr_offset(bytes)
    }

    pub fn read_u8(&self, n: usize) -> Vec<u8> {
        self.mem.download_vec::<u8>(0, n).expect("download")
    }

    pub fn read_u16(&self, n: usize) -> Vec<u16> {
        self.mem.download_vec::<u16>(0, n).expect("download")
    }

    pub fn read_f32(&self, n: usize) -> Vec<f32> {
        self.mem.download_vec::<f32>(0, n).expect("download")
    }

    pub fn read_i32(&self, n: usize) -> Vec<i32> {
        self.mem.download_vec::<i32>(0, n).expect("download")
    }

    pub fn read_bf16(&self, n: usize) -> Vec<f32> {
        self.read_u16(n).into_iter().map(bf16_to_f32).collect()
    }

    pub fn read_f16(&self, n: usize) -> Vec<f32> {
        self.read_u16(n).into_iter().map(f16_to_f32).collect()
    }
}

/// FP32 -> BF16 bits, round to nearest even (NaN stays NaN).
pub fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Rounds an FP32 value through BF16.
pub fn rb(v: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(v))
}

/// FP32 -> IEEE half bits, round to nearest even, overflow to infinity.
pub fn f32_to_f16(v: f32) -> u16 {
    let u = v.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let a = u & 0x7fff_ffff;
    if a > 0x7f80_0000 {
        return sign | 0x7e00;
    }
    if a >= 0x4780_0000 {
        // >= 65536 before rounding: infinity (65520 and up also round to infinity below).
        return sign | 0x7c00;
    }
    if a < 0x3880_0000 {
        // Subnormal half: value = m * 2^-24.
        let f = f32::from_bits(a) * 16_777_216.0;
        let m = f.round_ties_even() as u32;
        return sign | m as u16;
    }
    let mut r = a + 0x0fff + ((a >> 13) & 1);
    r -= 112 << 23;
    if r >= 0x0f80_0000 {
        return sign | 0x7c00;
    }
    sign | (r >> 13) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let mag = if e == 0 {
        (m as f32) * (1.0 / 16_777_216.0)
    } else if e == 31 {
        if m == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        f32::from_bits(((e + 112) << 23) | (m << 13))
    };
    f32::from_bits(mag.to_bits() | sign)
}

/// Rounds an FP32 value through FP16.
pub fn rh(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
}

pub fn bf16s(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_bf16(x)).collect()
}

pub fn f16s(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16(x)).collect()
}

/// Deterministic xorshift values in [-scale, scale).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    pub fn f32(&mut self, scale: f32) -> f32 {
        ((self.next_u32() >> 8) as f32 / 8_388_608.0 - 1.0) * scale
    }

    pub fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }

    /// `n` values already rounded through BF16, so device and host start from the same inputs.
    pub fn vec_bf16(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rb(self.f32(scale))).collect()
    }

    pub fn vec_f16(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rh(self.f32(scale))).collect()
    }
}

pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

pub fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        ab += x as f64 * y as f64;
        aa += x as f64 * x as f64;
        bb += y as f64 * y as f64;
    }
    if aa == 0.0 && bb == 0.0 {
        return 1.0;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-300)
}

/// Asserts every element is within `atol + rtol * |want|`, naming the first offender.
pub fn assert_close(what: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let ok = (g - w).abs() <= atol + rtol * w.abs() || (g.is_nan() && w.is_nan());
        assert!(
            ok,
            "{what}: element {i} got {g}, want {w} (max_abs_diff {})",
            max_abs_diff(got, want)
        );
    }
}

/// The kernel crate under test, re-exported so tests name entry points as `kernels::dk_*`.
pub use dinkster_kernels as kernels;
