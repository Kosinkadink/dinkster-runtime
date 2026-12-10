//! AMD ROCm / HIP backend (`--no-default-features --features rocm`).
//!
//! The `dk_*` HAL entry points route to HIP (see `hal`), so `CudaBackend`, `VmmAllocation`,
//! `PinnedHostBuffer`, `GpuEvent` and `CudaGraph` run unchanged on Radeon and Instinct GPUs.
//! `RocmBackend` is the `DeviceBackend` registered with `BackendRegistry` for `BackendKind::Rocm`,
//! carrying capabilities derived from the device architecture.

pub(crate) mod blaslt;
pub(crate) mod hal;
pub mod hip;
pub(crate) mod host;
pub(crate) mod wddm;

#[cfg(test)]
mod tests;

use crate::{
    BackendCapabilities, BackendDriverHooks, BackendKind, BackendMemoryTelemetry, ComputeBackend, CudaBackend,
    DeviceBackend,
};
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::Arc;

/// FP8 encoding consumed by a device's matrix cores.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8Format {
    /// No hardware FP8 matrix instructions.
    None,
    /// OCP `E4M3FN` (exponent bias 7), the byte format of NVIDIA and OCP checkpoints.
    OcpE4M3Fn,
    /// `E4M3FNUZ` (exponent bias 8, no negative zero) used by `gfx94x` MFMA. Checkpoint bytes need
    /// conversion (or a 2x scale) before use.
    FnuzE4M3,
}

/// Properties of one HIP device read at context creation.
#[derive(Debug, Clone)]
pub struct RocmDeviceInfo {
    pub device_ordinal: i32,
    pub name: String,
    /// Full target name, such as `gfx1201` or `gfx942:sramecc+:xnack-`.
    pub gfx_arch: String,
    /// Wavefront width: 32 on RDNA (`gfx10xx`-`gfx12xx`), 64 on GCN / CDNA (`gfx9xx`).
    pub wave_size: u32,
    pub is_integrated: bool,
    pub total_vram_bytes: usize,
    pub pci_bus_id: String,
    pub pci_bus: i32,
    pub pci_device: i32,
    pub luid: [u8; 8],
}

impl RocmDeviceInfo {
    /// Architecture without target features (`gfx942:sramecc+:xnack-` -> `gfx942`).
    pub fn base_arch(&self) -> &str {
        base_arch(&self.gfx_arch)
    }
}

fn base_arch(arch: &str) -> &str {
    arch.split(':').next().unwrap_or(arch).trim()
}

/// Matrix-core capabilities of a `gfx` target: `(bf16, int8, fp8 format, fp4)`.
pub fn arch_matrix_support(arch: &str) -> (bool, bool, Fp8Format, bool) {
    let a = base_arch(arch);
    let digits = a.strip_prefix("gfx").unwrap_or("");
    match digits {
        "942" | "940" | "941" => (true, true, Fp8Format::FnuzE4M3, false),
        "950" => (true, true, Fp8Format::OcpE4M3Fn, true),
        "90a" | "908" => (true, true, Fp8Format::None, false),
        d if d.starts_with("12") && d.len() == 4 => (true, true, Fp8Format::OcpE4M3Fn, false),
        d if d.starts_with("11") && d.len() == 4 => (true, true, Fp8Format::None, false),
        _ => (false, false, Fp8Format::None, false),
    }
}

/// `CudaBackend` running on a HIP device, reported as `BackendKind::Rocm`.
pub struct RocmBackend {
    inner: Arc<CudaBackend>,
    info: RocmDeviceInfo,
    vmm_supported: bool,
    wddm_mode: i32,
}

impl RocmBackend {
    /// Number of visible HIP devices (`0` when no AMD runtime or GPU is present).
    pub fn device_count() -> usize {
        CudaBackend::device_count_for(BackendKind::Rocm)
    }

    /// Why the HIP runtime cannot be used on this machine, or `None` when it loaded.
    pub fn runtime_unavailable_reason() -> Option<&'static str> {
        hip::api().err()
    }

    pub fn open(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<Self>> {
        if let Err(why) = hip::api() {
            bail!("ROCm backend unavailable: {why}");
        }
        let inner = CudaBackend::open_kind(BackendKind::Rocm, device_ordinal, vram_budget_bytes)?;
        let Some(ctx) = (unsafe { hal::ctx_ref(inner.raw.as_ptr()) }) else {
            bail!("HIP context for device {device_ordinal} is missing");
        };
        Ok(Arc::new(Self {
            info: ctx.info.clone(),
            vmm_supported: ctx.vmm_supported,
            wddm_mode: ctx.wddm_mode,
            inner,
        }))
    }

    /// The device backend used by `VmmAllocation`, `PinnedHostBuffer`, `GpuEvent` and kernels.
    pub fn cuda_compat(&self) -> &Arc<CudaBackend> {
        &self.inner
    }

    pub fn device_info(&self) -> &RocmDeviceInfo {
        &self.info
    }

    pub fn fp8_format(&self) -> Fp8Format {
        arch_matrix_support(&self.info.gfx_arch).2
    }
}

impl ComputeBackend for RocmBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Rocm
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

impl DeviceBackend for RocmBackend {
    fn device_ordinal(&self) -> usize {
        self.inner.device_ordinal()
    }

    fn bind_thread(&self) {
        self.inner.bind_thread()
    }

    fn capabilities(&self) -> BackendCapabilities {
        let (bf16, int8, _fp8, fp4) = arch_matrix_support(&self.info.gfx_arch);
        BackendCapabilities {
            kind: BackendKind::Rocm,
            device_ordinal: self.inner.device_ordinal(),
            is_unified_memory: self.info.is_integrated,
            is_wddm: self.wddm_mode != 0,
            supports_vmm: self.vmm_supported,
            supports_command_graph: true,
            supports_cross_process_ipc: self.wddm_mode == 0,
            supports_bf16_matrix: bf16,
            supports_int8_matrix: int8,
            supports_fp8_matrix: false,
            supports_fp4_matrix: fp4,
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
    let be: Arc<dyn DeviceBackend> = RocmBackend::open(device_ordinal, vram_budget_bytes)?;
    Ok(be)
}

/// Registry hooks for `BackendKind::Rocm`.
pub(crate) fn driver_hooks() -> BackendDriverHooks {
    BackendDriverHooks {
        kind: BackendKind::Rocm,
        device_count: RocmBackend::device_count,
        open_device: open_dyn,
    }
}
