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
pub mod gemm;
mod instance;
mod kernel;
/// Compute kernels the HAL itself dispatches (GEMM), compiled from `crates/dinkster-hal/vulkan`.
pub mod shaders {
    use super::Kernel;
    include!(concat!(env!("OUT_DIR"), "/vk_kernels.rs"));
}
mod stream;
#[cfg(test)]
mod tests;
mod wddm;

pub use context::{
    contexts, host_ram, unified_ram_safe_avail, DeviceContext, DeviceShared, GRANULARITY,
};
pub use instance::{device_count, instance, PhysicalDeviceInfo, VulkanInstance};
pub use kernel::{grid, Kernel, ShaderCaps, MAX_GROUPS, PUSH_BYTES};
pub use stream::{BufRef, Event, Graph, Stream};

use crate::{
    BackendCapabilities, BackendDriverHooks, BackendKind, BackendMemoryTelemetry, ComputeBackend,
    CudaBackend, DeviceBackend,
};
use anyhow::{anyhow, bail, Result};
use context::{
    pinned_quota_bytes, register_pinned_range, unregister_pinned_range, PINNED_ALIGN,
    PINNED_HOST_BYTES,
};
use std::alloc::Layout;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[inline]
pub(crate) fn pinned_align() -> usize {
    PINNED_ALIGN
}

#[inline]
pub(crate) fn pinned_host_used_bytes() -> usize {
    PINNED_HOST_BYTES.load(Ordering::Relaxed)
}

#[inline]
pub(crate) fn pinned_host_quota_bytes() -> usize {
    let any_wddm = contexts().iter().any(|c| c.wddm_mode().is_wddm());
    pinned_quota_bytes(any_wddm)
}

pub(crate) fn register_host_pinned(base: usize, len: usize) {
    register_pinned_range(base, len);
    PINNED_HOST_BYTES.fetch_add(len, Ordering::Relaxed);
}

pub(crate) fn try_register_host_pinned(base: usize, len: usize) -> bool {
    let quota = pinned_host_quota_bytes();
    let used = PINNED_HOST_BYTES.load(Ordering::Relaxed);
    if used.saturating_add(len) > quota {
        return false;
    }
    register_host_pinned(base, len);
    true
}

pub(crate) fn unregister_host_pinned(base: usize) {
    let removed = context::take_pinned_range_len(base);
    unregister_pinned_range(base);
    if removed > 0 {
        let mut cur = PINNED_HOST_BYTES.load(Ordering::Relaxed);
        while let Err(seen) = PINNED_HOST_BYTES.compare_exchange_weak(
            cur,
            cur.saturating_sub(removed),
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            cur = seen;
        }
    }
}

impl Stream {
    /// Enqueues a host-to-device copy of `len` bytes into device address `dst`.
    ///
    /// # Safety
    /// `src` must be readable for `len` bytes; pinned sources must stay valid until the copy
    /// completes, pageable ones only for the duration of this call.
    pub unsafe fn memcpy_h2d(&self, dst: u64, src: *const u8, len: usize) -> Result<()> {
        self.for_each_segment(dst, len, |d, at, n| self.copy_h2d(d, src.add(at), n))
    }

    /// Enqueues a device-to-host copy of `len` bytes from device address `src`.
    ///
    /// # Safety
    /// `dst` must be writable for `len` bytes until the stream or a later event is synchronized.
    pub unsafe fn memcpy_d2h(&self, dst: *mut u8, src: u64, len: usize) -> Result<()> {
        self.for_each_segment(src, len, |s, at, n| self.copy_d2h(dst.add(at), s, n))
    }

    pub fn memcpy_d2d(&self, dst: u64, src: u64, len: usize) -> Result<()> {
        if len == 0 || dst == src {
            return Ok(());
        }
        let mut at = 0;
        while at < len {
            let (d, nd) = self.segment(dst + at as u64, len - at)?;
            let (s, ns) = self.segment(src + at as u64, len - at)?;
            let n = nd.min(ns);
            self.copy_d2d(d, s, &[(0, 0, n as u64)])?;
            at += n;
        }
        Ok(())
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
        self.for_each_segment(dst, len, |d, _, n| self.fill(d, byte, n))
    }

    /// Calls `f(buffer, offset into the range, bytes)` for each buffer that the `len` bytes at
    /// `address` span; allocations above the buffer size limit have several.
    fn for_each_segment(
        &self,
        address: u64,
        len: usize,
        mut f: impl FnMut(BufRef, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let mut at = 0;
        loop {
            let (b, n) = self.segment(address + at as u64, len - at)?;
            f(b, at, n)?;
            at += n;
            if at >= len {
                return Ok(());
            }
        }
    }

    fn segment(&self, address: u64, len: usize) -> Result<(BufRef, usize)> {
        self.shared.segment(address, len).ok_or_else(|| self.not_live(address, len))
    }

    fn resolve(&self, address: u64, len: usize) -> Result<BufRef> {
        self.shared.resolve(address, len).ok_or_else(|| self.not_live(address, len))
    }

    fn not_live(&self, address: u64, len: usize) -> anyhow::Error {
        anyhow!(
            "0x{address:x}+{len} is not inside one buffer of a live allocation on Vulkan device '{}'",
            self.shared.info.name
        )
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
        let quota = pinned_host_quota_bytes();
        let used = pinned_host_used_bytes();
        if used.saturating_add(len) > quota {
            bail!("pinned host allocation of {len} bytes exceeds pinned quota ({quota} bytes)");
        }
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

/// `DeviceBackend` for one Vulkan device, backed by a `BackendKind::Vulkan` [`CudaBackend`]
/// handle so `VmmAllocation`, `PinnedHostBuffer`, `GpuEvent`, `CudaGraph`, and `BlockStreamer`
/// run unchanged on Vulkan devices.
pub struct VulkanBackend {
    inner: Arc<CudaBackend>,
}

impl VulkanBackend {
    pub fn device_count() -> usize {
        device_count()
    }

    pub fn open(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<Self>> {
        let inner = CudaBackend::open_kind(BackendKind::Vulkan, device_ordinal, vram_budget_bytes)?;
        Ok(Arc::new(Self { inner }))
    }

    #[inline]
    pub fn compute_handle(&self) -> &Arc<CudaBackend> {
        &self.inner
    }

    #[inline]
    pub fn context(&self) -> &Arc<DeviceContext> {
        unsafe { &*(self.inner.raw.as_ptr() as *const Arc<DeviceContext>) }
    }

    pub fn set_budget_bytes(&self, bytes: usize) {
        self.context().set_budget(bytes);
    }
}

impl ComputeBackend for VulkanBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Vulkan
    }

    fn vram_budget_bytes(&self) -> usize {
        self.context().budget_bytes()
    }

    fn allocated_vram_bytes(&self) -> usize {
        self.context().allocated_bytes()
    }

    fn peak_vram_bytes(&self) -> usize {
        self.context().peak_bytes()
    }

    fn hardware_used_delta_bytes(&self) -> usize {
        self.context().hardware_used_delta_bytes()
    }

    fn reset_peak_stats(&self) {
        self.context().reset_peak();
    }

    fn sync_all(&self) -> Result<()> {
        self.context().synchronize_all()
    }

    fn max_single_alloc_bytes(&self) -> usize {
        self.context().max_single_alloc_bytes()
    }
}

impl DeviceBackend for VulkanBackend {
    fn device_ordinal(&self) -> usize {
        self.context().ordinal()
    }

    fn bind_thread(&self) {
        self.inner.bind_thread();
    }

    fn capabilities(&self) -> BackendCapabilities {
        let ctx = self.context();
        let tel = ctx.telemetry();
        BackendCapabilities {
            kind: BackendKind::Vulkan,
            device_ordinal: ctx.ordinal(),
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
        BackendMemoryTelemetry::from(self.context().telemetry())
    }

    fn vram_pressure_deficit(&self, min_free_headroom: usize) -> usize {
        self.context().pressure_deficit(min_free_headroom)
    }

    fn free_hardware_vram_bytes(&self) -> usize {
        self.context().free_hardware_bytes()
    }

    fn vmm_granularity(&self) -> usize {
        self.context().granularity()
    }

    fn workspace_ptr_and_cap(&self) -> (*mut c_void, usize) {
        let (addr, cap) = self.context().workspace();
        (addr as *mut c_void, cap)
    }

    fn compute_queue_raw(&self) -> *mut c_void {
        self.context().compute.as_raw()
    }

    fn dma_queue_raw(&self) -> *mut c_void {
        self.context().dma.as_raw()
    }

    fn sync_compute(&self) -> Result<()> {
        self.context().compute.synchronize()
    }

    fn sync_dma(&self) -> Result<()> {
        self.context().dma.synchronize()
    }

    unsafe fn copy_h2d_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        let ctx = self.context();
        ctx.compute.memcpy_h2d(dst as u64, src.as_ptr(), src.len())?;
        ctx.compute.synchronize()
    }

    unsafe fn copy_d2h_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        let ctx = self.context();
        ctx.compute
            .memcpy_d2h(dst.as_mut_ptr(), src as u64, dst.len())?;
        ctx.compute.synchronize()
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
