//! Device harness for the XPU kernel tests: a Level Zero context, an in-order stream in the
//! seam's C layout, and device buffers on the first GPU. `Gpu::open` returns `None` on a
//! machine without an Intel GPU, so the tests pass there without running kernels.

// Shared by every kernel group; each group uses a different subset.
#![allow(dead_code)]

use super::runtime::{XpuStream, STREAM_MAGIC};
use super::ze::*;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicPtr, AtomicU32};
use std::sync::{Mutex, MutexGuard, OnceLock};

pub struct Gpu {
    api: ZeApi,
    stream: Box<XpuStream>,
    allocs: Mutex<Vec<*mut c_void>>,
    _serial: MutexGuard<'static, ()>,
}

/// Kernel tests share one device; running them one at a time keeps their VRAM use bounded.
fn serial() -> MutexGuard<'static, ()> {
    static M: OnceLock<Mutex<()>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

pub struct DevBuf<T> {
    ptr: *mut c_void,
    len: usize,
    _t: PhantomData<T>,
}

impl<T> DevBuf<T> {
    pub fn ptr(&self) -> *const c_void {
        self.ptr
    }
    pub fn ptr_mut(&self) -> *mut c_void {
        self.ptr
    }
    pub fn len(&self) -> usize {
        self.len
    }
}

impl Gpu {
    pub fn open() -> Option<Gpu> {
        let guard = serial();
        let api = ZeApi::load(Library::open(LOADER_NAMES)?)?;
        unsafe {
            if (api.zeInit)(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS {
                return None;
            }
            let mut n = 1u32;
            let mut driver = std::ptr::null_mut();
            if (api.zeDriverGet)(&mut n, &mut driver) != ZE_RESULT_SUCCESS || n == 0 {
                return None;
            }
            let mut nd = 1u32;
            let mut device = std::ptr::null_mut();
            if (api.zeDeviceGet)(driver, &mut nd, &mut device) != ZE_RESULT_SUCCESS || nd == 0 {
                return None;
            }
            let cdesc = ContextDesc {
                stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
                p_next: std::ptr::null(),
                flags: 0,
            };
            let mut context = std::ptr::null_mut();
            if (api.zeContextCreate)(driver, &cdesc, &mut context) != ZE_RESULT_SUCCESS {
                return None;
            }
            let qdesc = CommandQueueDesc {
                stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
                p_next: std::ptr::null(),
                ordinal: 0,
                index: 0,
                flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
                mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                priority: 0,
            };
            let mut imm = std::ptr::null_mut();
            if (api.zeCommandListCreateImmediate)(context, device, &qdesc, &mut imm)
                != ZE_RESULT_SUCCESS
            {
                let _ = (api.zeContextDestroy)(context);
                return None;
            }
            dinkster_hal::bind_thread_backend_kind(dinkster_hal::BackendKind::Xpu);
            let stream = Box::new(XpuStream {
                magic: STREAM_MAGIC,
                lock: AtomicU32::new(0),
                queue_ordinal: 0,
                context,
                device,
                list: AtomicPtr::new(imm),
                immediate: imm,
            });
            Some(Gpu {
                api,
                stream,
                allocs: Mutex::new(Vec::new()),
                _serial: guard,
            })
        }
    }

    pub fn stream(&self) -> *mut c_void {
        &*self.stream as *const XpuStream as *mut c_void
    }

    pub fn sync(&self) {
        let rc =
            unsafe { (self.api.zeCommandListHostSynchronize)(self.stream.immediate, u64::MAX) };
        assert_eq!(rc, ZE_RESULT_SUCCESS, "stream synchronize failed");
    }

    pub fn alloc<T>(&self, len: usize) -> DevBuf<T> {
        let desc = DeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        let bytes = (len * std::mem::size_of::<T>()).max(256);
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe {
            (self.api.zeMemAllocDevice)(
                self.stream.context,
                &desc,
                bytes,
                256,
                self.stream.device,
                &mut ptr,
            )
        };
        assert_eq!(rc, ZE_RESULT_SUCCESS, "zeMemAllocDevice({bytes}) failed");
        self.allocs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(ptr);
        DevBuf {
            ptr,
            len,
            _t: PhantomData,
        }
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> DevBuf<T> {
        let buf = self.alloc::<T>(data.len());
        self.write(&buf, data);
        buf
    }

    pub fn write<T: Copy>(&self, buf: &DevBuf<T>, data: &[T]) {
        assert!(data.len() <= buf.len);
        let bytes = std::mem::size_of_val(data);
        let rc = unsafe {
            (self.api.zeCommandListAppendMemoryCopy)(
                self.stream.immediate,
                buf.ptr,
                data.as_ptr().cast(),
                bytes,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, ZE_RESULT_SUCCESS);
        self.sync();
    }

    pub fn download<T: Copy + Default>(&self, buf: &DevBuf<T>) -> Vec<T> {
        self.sync();
        let mut out = vec![T::default(); buf.len];
        let rc = unsafe {
            (self.api.zeCommandListAppendMemoryCopy)(
                self.stream.immediate,
                out.as_mut_ptr().cast(),
                buf.ptr,
                std::mem::size_of_val(&out[..]),
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(rc, ZE_RESULT_SUCCESS);
        self.sync();
        out
    }

    /// Downloads BF16 bits and widens them to f32.
    pub fn download_bf16(&self, buf: &DevBuf<u16>) -> Vec<f32> {
        self.download(buf).into_iter().map(bf16_val).collect()
    }

    /// Downloads FP16 bits and widens them to f32.
    pub fn download_f16(&self, buf: &DevBuf<u16>) -> Vec<f32> {
        self.download(buf).into_iter().map(f16_val).collect()
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.zeCommandListHostSynchronize)(self.stream.immediate, u64::MAX);
            let _ = (self.api.zeCommandListDestroy)(self.stream.immediate);
            let allocs = self.allocs.lock().unwrap_or_else(|e| e.into_inner());
            for &ptr in allocs.iter() {
                if !ptr.is_null() {
                    let _ = (self.api.zeMemFree)(self.stream.context, ptr);
                }
            }
            drop(allocs);
            let _ = (self.api.zeContextDestroy)(self.stream.context);
        }
    }
}

/// Deterministic values in [-scale, scale) that vary with position.
pub fn signed(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(0x9e37_79b9);
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// f32 -> BF16 bits, round to nearest even (NaN stays NaN).
pub fn bf16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    let lsb = (u >> 16) & 1;
    ((u + 0x7fff + lsb) >> 16) as u16
}

pub fn bf16_val(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// FP16 bits -> f32 (normal, subnormal, zero, infinity and NaN).
pub fn f16_val(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = ((h >> 10) & 0x1f) as i32;
    let m = (h & 0x3ff) as f32;
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                s * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(e - 15),
    }
}

/// f32 -> FP16 bits, IEEE-754 round to nearest even.
pub fn f16_bits(v: f32) -> u16 {
    let u = v.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let abs = u & 0x7fff_ffff;
    if abs > 0x7f80_0000 {
        return sign | 0x7e00 | (((abs >> 13) as u16) & 0x01ff);
    }
    if abs >= 0x477f_f000 {
        return sign | if abs == 0x7f80_0000 { 0x7c00 } else { 0x7bff };
    }
    if abs >= 0x3880_0000 {
        let biased = abs - 0x3800_0000;
        let lsb = (biased >> 13) & 1;
        return sign | (((biased + 0x0fff + lsb) >> 13) as u16);
    }
    if abs < 0x3300_0000 {
        return sign;
    }
    let shift = 126 - (abs >> 23);
    let sig = 0x0080_0000 | (abs & 0x007f_ffff);
    let half_bit = 1u32 << (shift - 1);
    let rem = sig & ((1u32 << shift) - 1);
    let lsb = (sig >> shift) & 1;
    let mut h = (sig >> shift) as u16;
    if rem > half_bit || (rem == half_bit && lsb == 1) {
        h += 1;
    }
    sign | h
}

#[track_caller]
pub fn close(got: f64, want: f64, rel: f64, abs: f64, what: &str) {
    assert!(
        (got - want).abs() <= abs + rel * want.abs(),
        "{what}: got {got}, want {want}"
    );
}
