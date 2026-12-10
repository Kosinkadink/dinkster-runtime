//! `XpuBackend`: the `DeviceBackend` registered for `BackendKind::Xpu`.

use super::device::{self, XpuCtx};
use crate::{
    BackendCapabilities, BackendDriverHooks, BackendKind, BackendMemoryTelemetry, ComputeBackend,
    CudaBackend, DeviceBackend,
};
use anyhow::Result;
use std::ffi::c_void;
use std::sync::Arc;

/// Intel GPU opened through Level Zero.
///
/// It wraps the `CudaBackend` handle that `dinkster-nn` and `dinkster-models` already take,
/// which an xpu build backs with the same Level Zero context, so registry users and existing
/// callers share one device context, budget and queue pair.
pub struct XpuBackend {
    inner: Arc<CudaBackend>,
}

impl XpuBackend {
    pub fn device_count() -> usize {
        CudaBackend::device_count_for(BackendKind::Xpu)
    }

    pub fn open(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<Self>> {
        let inner = CudaBackend::open_kind(BackendKind::Xpu, device_ordinal, vram_budget_bytes)?;
        Ok(Arc::new(Self { inner }))
    }

    /// The handle model and NN code accepts.
    #[inline]
    pub fn compute_handle(&self) -> &Arc<CudaBackend> {
        &self.inner
    }

    #[inline]
    fn ctx(&self) -> &XpuCtx {
        unsafe { &*(self.inner.raw.as_ptr() as *const XpuCtx) }
    }

    /// Marketing name reported by the driver, for example `Intel(R) Arc(TM) B570 Graphics`.
    pub fn device_name(&self) -> String {
        let name = &self.ctx().props.name;
        let bytes: Vec<u8> = name
            .iter()
            .take_while(|&&c| c != 0)
            .map(|&c| c as u8)
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Level Zero device IP version (`architecture << 22 | release << 14 | revision`).
    #[inline]
    pub fn ip_version(&self) -> u32 {
        self.ctx().ip_version
    }

    /// Native subgroup width of the execution units (16 on Xe2, 8 on Xe-HPG).
    #[inline]
    pub fn subgroup_width(&self) -> u32 {
        self.ctx().props.physical_eu_simd_width
    }

    /// Device-local memory reported by the driver (shared system RAM on integrated GPUs).
    #[inline]
    pub fn total_device_bytes(&self) -> usize {
        self.ctx().total_device_bytes
    }
}

impl ComputeBackend for XpuBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Xpu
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
        self.inner.reset_peak_stats()
    }
    fn sync_all(&self) -> Result<()> {
        self.inner.sync_all()
    }
    fn max_single_alloc_bytes(&self) -> usize {
        self.inner.max_single_alloc_bytes()
    }
}

impl DeviceBackend for XpuBackend {
    fn device_ordinal(&self) -> usize {
        self.inner.device_ordinal()
    }

    fn bind_thread(&self) {
        self.inner.bind_thread();
    }

    fn capabilities(&self) -> BackendCapabilities {
        let c = self.ctx();
        let xmx = device::ip_has_xmx16(c.ip_version, c.props.physical_eu_simd_width);
        BackendCapabilities {
            kind: BackendKind::Xpu,
            device_ordinal: c.device_ordinal.max(0) as usize,
            is_unified_memory: c.is_integrated,
            is_wddm: c.wddm_mode != 0,
            supports_vmm: true,
            supports_command_graph: true,
            supports_cross_process_ipc: c.wddm_mode == 0,
            supports_bf16_matrix: xmx,
            supports_int8_matrix: xmx,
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
    let be: Arc<dyn DeviceBackend> = XpuBackend::open(device_ordinal, vram_budget_bytes)?;
    Ok(be)
}

/// Registry hooks for `BackendKind::Xpu`.
pub fn driver_hooks() -> BackendDriverHooks {
    BackendDriverHooks {
        kind: BackendKind::Xpu,
        device_count: XpuBackend::device_count,
        open_device: open_dyn,
    }
}
