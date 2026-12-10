//! Intel XPU backend (Level Zero) for `--features xpu` builds.
//!
//! The Level Zero loader is opened at runtime, so a machine without Intel GPU drivers reports
//! zero devices and opening an XPU device returns a clean error instead of failing at startup.
//!
//! Every device shares one Level Zero context per driver. Each context owns an in-order compute
//! queue and a DMA queue on a copy engine (both immediate command lists), device memory mapped
//! from physical pages under the VRAM budget, and a 64 MiB workspace. Graph capture records the
//! compute queue into a regular command list and replays it with
//! `zeCommandListImmediateAppendCommandListsExp`.
//!
//! Streams cross the seam as `*mut c_void` pointing at a C-layout [`device::XpuStream`], and
//! `dinkster-kernels` shares the same [`runtime`] and [`ze`] modules directly from this crate.

mod backend;
pub(crate) mod device;
pub(crate) mod gemm;
#[allow(dead_code)]
pub mod runtime;
mod wddm;
#[allow(dead_code)]
pub mod ze;

pub use backend::{driver_hooks, XpuBackend};
pub use device::{XpuStream, STREAM_MAGIC};

#[cfg(test)]
pub(crate) mod tests;
