//! Device helpers for the kernel tests: they open the first Vulkan device (Mesa lavapipe in
//! CI via `VK_ICD_FILENAMES`), move FP32 values in and out in any element type, and compare
//! against FP32 references with a tolerance of one unit in the last place of the output type.

use super::{DT_F16, DT_F32};
use dinkster_hal::vulkan::{device_count, DeviceContext};
use std::cell::RefCell;
use std::ffi::c_void;
use std::sync::Arc;

pub struct Dev {
    pub ctx: Arc<DeviceContext>,
    allocs: RefCell<Vec<(u64, usize)>>,
}

impl Dev {
    /// The first Vulkan device, or `None` (the test then passes vacuously) without one.
    pub fn open() -> Option<Self> {
        if device_count() == 0 {
            return None;
        }
        Some(Self {
            ctx: DeviceContext::open(0, 2 << 30).expect("open Vulkan device 0"),
            allocs: RefCell::new(Vec::new()),
        })
    }

    pub fn stream(&self) -> *mut c_void {
        self.ctx.compute.as_raw()
    }

    pub fn alloc(&self, bytes: usize) -> u64 {
        let (p, m) = self.ctx.alloc(bytes.max(4)).expect("device allocation");
        self.allocs.borrow_mut().push((p, m));
        p
    }

    pub fn upload_bytes(&self, bytes: &[u8]) -> u64 {
        let p = self.alloc(bytes.len());
        unsafe { self.ctx.compute.memcpy_h2d(p, bytes.as_ptr(), bytes.len()) }.unwrap();
        p
    }

    pub fn upload(&self, vals: &[f32], dt: i32) -> u64 {
        self.upload_bytes(&encode(vals, dt))
    }

    pub fn upload_i32(&self, vals: &[i32]) -> u64 {
        self.upload_bytes(bytemuck::cast_slice(vals))
    }

    pub fn download_bytes(&self, p: u64, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        unsafe { self.ctx.compute.memcpy_d2h(out.as_mut_ptr(), p, len) }.unwrap();
        self.ctx.compute.synchronize().unwrap();
        out
    }

    pub fn download(&self, p: u64, n: usize, dt: i32) -> Vec<f32> {
        decode(&self.download_bytes(p, n * size(dt)), dt)
    }
}

impl Drop for Dev {
    fn drop(&mut self) {
        let _ = self.ctx.compute.synchronize();
        for (p, m) in self.allocs.borrow_mut().drain(..) {
            self.ctx.free(p, m);
        }
    }
}

pub fn size(dt: i32) -> usize {
    if dt == DT_F32 {
        4
    } else {
        2
    }
}

pub fn encode(vals: &[f32], dt: i32) -> Vec<u8> {
    match dt {
        DT_F32 => bytemuck::cast_slice(vals).to_vec(),
        DT_F16 => vals
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
        _ => vals
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
            .collect(),
    }
}

pub fn decode(bytes: &[u8], dt: i32) -> Vec<f32> {
    match dt {
        DT_F32 => bytemuck::cast_slice::<u8, f32>(bytes).to_vec(),
        DT_F16 => bytes
            .chunks_exact(2)
            .map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        _ => bytes
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
    }
}

/// Rounds FP32 values to `dt` and back.
pub fn round(vals: &[f32], dt: i32) -> Vec<f32> {
    decode(&encode(vals, dt), dt)
}

/// Deterministic values uniform in `[-scale, scale)`.
pub fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// `erf` to about 1e-9, independent of the shader's approximation.
pub fn erf(x: f32) -> f32 {
    let x = x as f64;
    if x.abs() >= 4.0 {
        return x.signum() as f32;
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / n as f64;
        let t = term / (2 * n + 1) as f64;
        sum += t;
        if t.abs() < 1e-17 {
            break;
        }
    }
    (sum * 2.0 / std::f64::consts::PI.sqrt()) as f32
}

/// Relative spacing of `dt` values: one unit in the last place at 1.0.
pub fn ulp(dt: i32) -> f32 {
    match dt {
        DT_F32 => 1.0 / (1 << 20) as f32,
        DT_F16 => 1.0 / 1024.0,
        _ => 1.0 / 128.0,
    }
}

/// Asserts each `got` is within one `dt` unit in the last place (plus `abs_tol`) of the
/// FP32 reference `want`.
pub fn assert_close(got: &[f32], want: &[f32], dt: i32, abs_tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let tol = w.abs() * ulp(dt) + abs_tol + 1e-6;
        assert!(
            (g - w).abs() <= tol,
            "element {i}: got {g}, want {w} (tolerance {tol})"
        );
    }
}
