//! Vulkan hardware backend (`--features vulkan`).
//!
//! Devices are opened through a loader found at run time (`libvulkan.so.1`, `vulkan-1.dll`),
//! so a machine without Vulkan reports zero devices instead of failing to start. Device
//! pointers are 64-bit buffer device addresses (`bufferDeviceAddress`), the same raw-pointer
//! model the CUDA path uses; a per-device table maps an address back to its `VkBuffer` for
//! copies. Each device has a compute stream and a DMA stream (a dedicated transfer queue
//! when the device has one) ordered by timeline semaphores, events, and replayable command
//! buffers for graph capture. Allocations follow the same budget and zero-spill admission as
//! `cuda/hal.cu`: `VK_EXT_memory_budget` heap telemetry everywhere, WDDM `D3DKMT` segment
//! telemetry on Windows and WSL2, and the host-RAM ceiling on unified-memory devices.

mod context;
mod instance;
mod stream;
#[cfg(test)]
mod tests;
mod wddm;

pub use context::{
    contexts, host_ram, unified_ram_safe_avail, DeviceContext, DeviceShared, GRANULARITY,
};
pub use instance::{device_count, instance, PhysicalDeviceInfo, VulkanInstance};
pub use stream::{BufRef, Event, Graph, Stream};

use crate::{
    BackendCapabilities, BackendDriverHooks, BackendKind, BackendMemoryTelemetry, ComputeBackend,
    DeviceBackend,
};
use anyhow::{anyhow, bail, Result};
use context::{register_pinned_range, unregister_pinned_range, PINNED_ALIGN, PINNED_HOST_BYTES};
use std::alloc::Layout;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;

impl Stream {
    /// Enqueues a host-to-device copy of `len` bytes into device address `dst`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes; pinned sources must stay valid until the copy
    /// completes, pageable ones only for the duration of this call.
    pub unsafe fn memcpy_h2d(&self, dst: u64, src: *const u8, len: usize) -> Result<()> {
        let d = self.resolve(dst, len)?;
        self.copy_h2d(d, src, len)
    }

    /// Enqueues a device-to-host copy of `len` bytes from device address `src`.
    ///
    /// # Safety
    /// `dst` must be writable for `len` bytes until the stream or a later event is synchronized.
    pub unsafe fn memcpy_d2h(&self, dst: *mut u8, src: u64, len: usize) -> Result<()> {
        let s = self.resolve(src, len)?;
        self.copy_d2h(dst, s, len)
    }

    pub fn memcpy_d2d(&self, dst: u64, src: u64, len: usize) -> Result<()> {
        if len == 0 || dst == src {
            return Ok(());
        }
        let (d, s) = (self.resolve(dst, len)?, self.resolve(src, len)?);
        self.copy_d2d(d, s, &[(0, 0, len as u64)])
    }

    /// Copies `height` rows of `width` bytes between pitched device ranges.
    pub fn memcpy_2d(
        &self,
        dst: u64,
        dpitch: usize,
        src: u64,
        spitch: usize,
        width: usize,
        height: usize,
    ) -> Result<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let d = self.resolve(dst, dpitch * (height - 1) + width)?;
        let s = self.resolve(src, spitch * (height - 1) + width)?;
        let regions: Vec<(u64, u64, u64)> = (0..height)
            .map(|r| ((r * spitch) as u64, (r * dpitch) as u64, width as u64))
            .collect();
        self.copy_d2d(d, s, &regions)
    }

    pub fn memset(&self, dst: u64, byte: u8, len: usize) -> Result<()> {
        let d = self.resolve(dst, len)?;
        self.fill(d, byte, len)
    }

    fn resolve(&self, address: u64, len: usize) -> Result<BufRef> {
        self.shared.resolve(address, len).ok_or_else(|| {
            anyhow!(
                "0x{address:x}+{len} is not inside a live allocation on Vulkan device '{}'",
                self.shared.info.name
            )
        })
    }
}

/// Page-locked host memory. Every device imports it with `VK_EXT_external_memory_host` on
/// first use, so copies to and from it run on the GPU without staging and may be captured in
/// a graph; devices without the extension stage through their own host-visible memory.
pub struct PinnedHost {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: plain host memory owned by this value.
unsafe impl Send for PinnedHost {}
unsafe impl Sync for PinnedHost {}

impl PinnedHost {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let len = bytes.max(1).div_ceil(PINNED_ALIGN) * PINNED_ALIGN;
        let layout = Layout::from_size_align(len, PINNED_ALIGN)?;
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            bail!("pinned host allocation of {len} bytes failed");
        }
        register_pinned_range(ptr as usize, len);
        PINNED_HOST_BYTES.fetch_add(len, Ordering::Relaxed);
        Ok(Self { ptr, len })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        unregister_pinned_range(self.ptr as usize);
        PINNED_HOST_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        unsafe {
            std::alloc::dealloc(
                self.ptr,
                Layout::from_size_align_unchecked(self.len, PINNED_ALIGN),
            )
        };
    }
}

/// `DeviceBackend` for one Vulkan device.
pub struct VulkanBackend {
    ctx: Arc<DeviceContext>,
}

impl VulkanBackend {
    pub fn device_count() -> usize {
        device_count()
    }

    pub fn open(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<Self>> {
        let ctx = DeviceContext::open(device_ordinal, vram_budget_bytes)?;
        if ctx.is_unified_memory() {
            crate::HAS_INTEGRATED_GPU_ACTIVE.store(true, Ordering::Relaxed);
        }
        Ok(Arc::new(Self { ctx }))
    }

    pub fn context(&self) -> &Arc<DeviceContext> {
        &self.ctx
    }

    pub fn set_budget_bytes(&self, bytes: usize) {
        self.ctx.set_budget(bytes);
    }
}

impl ComputeBackend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn vram_budget_bytes(&self) -> usize {
        self.ctx.budget_bytes()
    }

    fn allocated_vram_bytes(&self) -> usize {
        self.ctx.allocated_bytes()
    }

    fn peak_vram_bytes(&self) -> usize {
        self.ctx.peak_bytes()
    }

    fn hardware_used_delta_bytes(&self) -> usize {
        self.ctx.hardware_used_delta_bytes()
    }

    fn reset_peak_stats(&self) {
        self.ctx.reset_peak();
    }

    fn sync_all(&self) -> Result<()> {
        self.ctx.synchronize_all()
    }
}

impl DeviceBackend for VulkanBackend {
    fn device_ordinal(&self) -> usize {
        self.ctx.ordinal()
    }

    /// Vulkan has no per-thread current context.
    fn bind_thread(&self) {}

    fn capabilities(&self) -> BackendCapabilities {
        let tel = self.ctx.telemetry();
        BackendCapabilities {
            kind: BackendKind::Vulkan,
            device_ordinal: self.ctx.ordinal(),
            is_unified_memory: tel.is_integrated,
            is_wddm: tel.wddm_mode.is_wddm(),
            supports_vmm: true,
            supports_command_graph: true,
            supports_cross_process_ipc: false,
            supports_bf16_matrix: false,
            supports_int8_matrix: false,
            supports_fp8_matrix: false,
            supports_fp4_matrix: false,
        }
    }

    fn unified_memory_telemetry(&self) -> BackendMemoryTelemetry {
        BackendMemoryTelemetry::from(self.ctx.telemetry())
    }

    fn vram_pressure_deficit(&self, min_free_headroom: usize) -> usize {
        self.ctx.pressure_deficit(min_free_headroom)
    }

    fn free_hardware_vram_bytes(&self) -> usize {
        self.ctx.free_hardware_bytes()
    }

    fn vmm_granularity(&self) -> usize {
        self.ctx.granularity()
    }

    fn workspace_ptr_and_cap(&self) -> (*mut c_void, usize) {
        let (addr, cap) = self.ctx.workspace();
        (addr as *mut c_void, cap)
    }

    fn compute_queue_raw(&self) -> *mut c_void {
        self.ctx.compute.as_raw()
    }

    fn dma_queue_raw(&self) -> *mut c_void {
        self.ctx.dma.as_raw()
    }

    fn sync_compute(&self) -> Result<()> {
        self.ctx.compute.synchronize()
    }

    fn sync_dma(&self) -> Result<()> {
        self.ctx.dma.synchronize()
    }

    unsafe fn copy_h2d_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        self.ctx
            .compute
            .memcpy_h2d(dst as u64, src.as_ptr(), src.len())?;
        self.ctx.compute.synchronize()
    }

    unsafe fn copy_d2h_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        self.ctx
            .compute
            .memcpy_d2h(dst.as_mut_ptr(), src as u64, dst.len())?;
        self.ctx.compute.synchronize()
    }
}

fn open_dyn(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<dyn DeviceBackend>> {
    let be: Arc<dyn DeviceBackend> = VulkanBackend::open(device_ordinal, vram_budget_bytes)?;
    Ok(be)
}

/// Probe and factory hooks registered with `BackendRegistry`.
pub fn driver_hooks() -> BackendDriverHooks {
    BackendDriverHooks {
        kind: BackendKind::Vulkan,
        device_count,
        open_device: open_dyn,
    }
}
