//! Vulkan implementations of the `dk_*` kernel entry points (`--features vulkan`).
//!
//! Each function keeps the signature and semantics of its CUDA counterpart in
//! `crates/dinkster-kernels/cuda`, with the CUDA kernel as the mathematical reference. Device
//! pointers are buffer device addresses and `stream` is a `dinkster_hal::vulkan::Stream` handle,
//! which is what the Vulkan HAL hands out for `CudaBackend` streams. Shaders live next to this
//! file as `*.comp` and are compiled to SPIR-V at build time, each prefixed with `common.glsl`
//! (the same prelude as the HAL's own shaders). Like CUDA launches, the entry points
//! return nothing; a dispatch that cannot be recorded is a programming error and panics.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use dinkster_hal::vulkan::{grid, Kernel, Stream};
use std::ffi::c_void;

mod pointwise;
pub use pointwise::*;
mod norm;
pub use norm::*;
mod layout;
pub use layout::*;
mod window;
pub use window::*;
mod attn;
pub use attn::*;
mod quanta;
pub use quanta::*;
mod quantb;
pub use quantb::*;
mod mgpu;
pub use mgpu::*;

/// SPIR-V kernels compiled from this directory.
pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/vk_kernels.rs"));
}

/// Reborrows the stream behind a `stream` argument.
pub(crate) unsafe fn stream<'a>(raw: *mut c_void) -> &'a Stream {
    assert!(!raw.is_null(), "Vulkan kernels need a stream");
    Stream::from_raw(raw)
}

/// Records `k` over `groups` workgroups with `args` as push constants.
pub(crate) fn launch<T: bytemuck::Pod>(s: &Stream, k: &'static Kernel, args: &T, groups: [u32; 3]) {
    if let Err(e) = s.run(k, args, groups) {
        panic!("Vulkan kernel {} failed: {e:#}", k.name);
    }
}

/// Grid for a grid-stride loop over `n` elements with 256-wide workgroups.
pub(crate) fn elems(n: u64) -> [u32; 3] {
    grid(n.div_ceil(256))
}

/// Grid with one workgroup per row.
pub(crate) fn rows(n: u64) -> [u32; 3] {
    grid(n)
}

pub(crate) fn addr<T>(p: *const T) -> u64 {
    p as u64
}

/// Element type codes of the shaders (`DT_*` in `common.glsl`).
pub(crate) const DT_F32: i32 = 0;
pub(crate) const DT_F16: i32 = 1;
pub(crate) const DT_BF16: i32 = 2;

/// Maps the `dtype_code` convention of `kernels.cu` (0 FP32, 1 FP16, otherwise BF16).
pub(crate) fn dt_kernels(code: i32) -> i32 {
    match code {
        0 => DT_F32,
        1 => DT_F16,
        _ => DT_BF16,
    }
}

/// Maps the `dtype_code` convention of `vae3d_dit_te.cu` (1 BF16, 2 FP16, otherwise FP32).
pub(crate) fn dt_vae3d(code: i32) -> i32 {
    match code {
        1 => DT_BF16,
        2 => DT_F16,
        _ => DT_F32,
    }
}

#[cfg(test)]
pub(crate) mod testutil;
