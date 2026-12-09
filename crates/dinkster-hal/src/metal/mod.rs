//! Apple Metal backend (`--no-default-features --features metal` on macOS).
//!
//! `metal/metal_hal.m` implements the same `dk_*` C ABI as `cuda/hal.cu`, so in a Metal build a
//! `CudaBackend` context drives two Metal command queues and shared-storage buffers on Apple
//! Silicon unified memory, and `VmmAllocation`, `BlockStreamer` and every model run unchanged.
//! `MetalBackend` wraps that context to report it to `BackendRegistry` as `BackendKind::Metal`
//! with Apple GPU capabilities.

use crate::{
    BackendCapabilities, BackendDriverHooks, BackendKind, BackendMemoryTelemetry, ComputeBackend,
    CudaBackend, DeviceBackend, RawCudaCtx,
};
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::Arc;

extern "C" {
    fn dk_metal_device_info(
        ctx: *mut RawCudaCtx,
        out_apple_family: *mut i32,
        out_unified_memory: *mut i32,
    ) -> i32;
    fn dk_metal_max_buffer_length(ctx: *mut RawCudaCtx) -> usize;
}

/// `maxBufferLength` of the context's device: no single allocation can be larger.
pub(crate) fn max_buffer_length(ctx: *mut RawCudaCtx) -> usize {
    unsafe { dk_metal_max_buffer_length(ctx) }
}

/// One Metal device context, exposed through the hardware-neutral `DeviceBackend` seam.
pub struct MetalBackend {
    inner: Arc<CudaBackend>,
    apple_family: i32,
}

impl MetalBackend {
    /// Opens Metal device `device_ordinal` with a `vram_budget_bytes` allocation budget, clamped
    /// to `recommendedMaxWorkingSetSize` and to the RAM macOS can hand out above its headroom.
    pub fn open(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<Self>> {
        let inner = CudaBackend::new_on_device(device_ordinal, vram_budget_bytes)?;
        let (mut family, mut unified) = (0i32, 0i32);
        let rc = unsafe { dk_metal_device_info(inner.raw.as_ptr(), &mut family, &mut unified) };
        if rc != 0 {
            bail!("dk_metal_device_info failed ({rc}) on Metal device {device_ordinal}");
        }
        Ok(Arc::new(Self {
            inner,
            apple_family: family,
        }))
    }

    /// The context handle that `VmmAllocation`, `BlockStreamer` and the kernels take.
    #[inline]
    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.inner
    }

    /// Highest supported `MTLGPUFamilyAppleN`: 7 = M1, 8 = M2, 9 = M3 and M4.
    #[inline]
    pub fn apple_gpu_family(&self) -> i32 {
        self.apple_family
    }
}

impl ComputeBackend for MetalBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Metal
    }

    fn vram_budget_bytes(&self) -> usize {
        self.inner.vram_budget_bytes()
    }

    fn allocated_vram_bytes(&self) -> usize {
        self.inner.allocated_vram_bytes()
    }

    fn peak_vram_bytes(&self) -> usize {
        self.inner.peak_vram_bytes()
    }

    fn hardware_used_delta_bytes(&self) -> usize {
        self.inner.hardware_used_delta_bytes()
    }

    fn reset_peak_stats(&self) {
        self.inner.reset_peak_stats();
    }

    fn sync_all(&self) -> Result<()> {
        self.inner.sync_all()
    }

    fn max_single_alloc_bytes(&self) -> usize {
        self.inner.max_single_alloc_bytes()
    }
}

impl DeviceBackend for MetalBackend {
    fn device_ordinal(&self) -> usize {
        self.inner.device_ordinal()
    }

    fn bind_thread(&self) {}

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: BackendKind::Metal,
            device_ordinal: self.inner.device_ordinal(),
            is_unified_memory: self.inner.memory_telemetry().is_integrated,
            is_wddm: false,
            supports_vmm: true,
            supports_command_graph: true,
            supports_cross_process_ipc: true,
            supports_bf16_matrix: self.apple_family >= 9,
            supports_int8_matrix: false,
            supports_fp8_matrix: false,
            supports_fp4_matrix: false,
        }
    }

    fn unified_memory_telemetry(&self) -> BackendMemoryTelemetry {
        BackendMemoryTelemetry::from(self.inner.memory_telemetry())
    }

    fn vram_pressure_deficit(&self, min_free_headroom: usize) -> usize {
        self.inner.vram_pressure_deficit(min_free_headroom)
    }

    fn free_hardware_vram_bytes(&self) -> usize {
        self.inner.free_hardware_vram_bytes()
    }

    fn vmm_granularity(&self) -> usize {
        self.inner.vmm_granularity()
    }

    fn workspace_ptr_and_cap(&self) -> (*mut c_void, usize) {
        self.inner.workspace_ptr_and_cap()
    }

    fn compute_queue_raw(&self) -> *mut c_void {
        self.inner.compute_stream()
    }

    fn dma_queue_raw(&self) -> *mut c_void {
        self.inner.dma_stream()
    }

    fn sync_compute(&self) -> Result<()> {
        self.inner.sync_compute()
    }

    fn sync_dma(&self) -> Result<()> {
        self.inner.sync_dma()
    }

    unsafe fn copy_h2d_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        self.inner.h2d_copy_sync(dst, src)
    }

    unsafe fn copy_d2h_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        self.inner.d2h_copy_sync(dst, src)
    }
}

fn open_dyn(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<dyn DeviceBackend>> {
    let be: Arc<dyn DeviceBackend> = MetalBackend::open(device_ordinal, vram_budget_bytes)?;
    Ok(be)
}

/// Registry hooks: zero devices (and a clean `open_device` error) on a Mac without Metal.
pub(crate) fn driver_hooks() -> BackendDriverHooks {
    BackendDriverHooks {
        kind: BackendKind::Metal,
        device_count: CudaBackend::device_count,
        open_device: open_dyn,
    }
}

#[cfg(test)]
mod tests;
