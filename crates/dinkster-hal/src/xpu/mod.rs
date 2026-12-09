//! Intel XPU backend (Level Zero) for `--no-default-features --features xpu` builds.
//!
//! The Level Zero loader is opened at runtime, so a machine without Intel GPU drivers reports
//! zero devices and `CudaBackend::new` returns an error instead of failing at startup.
//!
//! Every device shares one Level Zero context per driver. Each `CudaBackend` context owns an
//! in-order compute queue and a DMA queue on a copy engine (both immediate command lists),
//! device memory mapped from physical pages under the CUDA-equivalent budget, and a 64 MiB
//! workspace. Graph capture records the compute queue into a regular command list and replays
//! it with `zeCommandListImmediateAppendCommandListsExp`.
//!
//! Streams cross the seam as `*mut c_void` pointing at a C-layout [`device::XpuStream`], so
//! the kernel crate can append launches to the same queues without depending on this crate.

mod backend;
pub(crate) mod device;
pub(crate) mod gemm;
// Shared with the kernel crate, which uses the parts the HAL does not.
#[allow(dead_code)]
#[path = "../../xpu/runtime.rs"]
pub(crate) mod runtime;
mod wddm;
mod ze;

pub use backend::{driver_hooks, XpuBackend};
pub use device::{XpuStream, STREAM_MAGIC};

#[cfg(test)]
pub(crate) mod tests;
