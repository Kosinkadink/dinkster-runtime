//! Hardware-neutral backend registry, device capability descriptors, and `DeviceBackend` seam.
//!
//! Hardware backends (`cuda`, `rocm`, `metal`, `xpu`, `vulkan`) implement `DeviceBackend` and
//! register their device probes with `BackendRegistry` so higher-level crates (`dinkster-nn`,
//! `dinkster-models`, `dinkster-samplers`, `dinkster-cli`) execute without vendor-specific forks.

use crate::{BackendKind, ComputeBackend, CudaBackend, CudaMemoryTelemetry};
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock, RwLock};

impl BackendKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Rocm => "rocm",
            Self::Metal => "metal",
            Self::Xpu => "xpu",
            Self::Vulkan => "vulkan",
            Self::Cpu => "cpu",
        }
    }

    pub fn from_name(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cuda" | "nvidia" => Ok(Self::Cuda),
            "rocm" | "hip" | "amd" => Ok(Self::Rocm),
            "metal" | "mps" | "apple" => Ok(Self::Metal),
            "xpu" | "level_zero" | "sycl" | "intel" => Ok(Self::Xpu),
            "vulkan" | "vk" => Ok(Self::Vulkan),
            "cpu" | "stub" => Ok(Self::Cpu),
            other => bail!(
                "Unsupported backend '{other}' (expected cuda, rocm, metal, xpu, vulkan, or cpu)"
            ),
        }
    }
}

/// Static + runtime capability snapshot for one hardware compute device.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct BackendCapabilities {
    pub kind: BackendKind,
    pub device_ordinal: usize,
    pub is_unified_memory: bool,
    pub is_wddm: bool,
    pub supports_vmm: bool,
    pub supports_command_graph: bool,
    pub supports_cross_process_ipc: bool,
    pub supports_bf16_matrix: bool,
    pub supports_int8_matrix: bool,
    pub supports_fp8_matrix: bool,
    pub supports_fp4_matrix: bool,
}

/// Hardware-neutral live memory telemetry across discrete VRAM, Windows/WSL2 WDDM segments,
/// and unified-memory architectures (`DGX Spark`, `RTX Spark`, `Apple Silicon`, `Strix Halo`).
#[derive(Debug, Clone, Copy, Default)]
pub struct BackendMemoryTelemetry {
    pub is_unified_memory: bool,
    pub is_wddm: bool,
    pub local_budget_bytes: usize,
    pub local_usage_bytes: usize,
    pub nonlocal_budget_bytes: usize,
    pub nonlocal_spill_bytes: usize,
    pub free_hardware_vram_bytes: usize,
    pub process_vram_bytes: Option<usize>,
    pub pinned_host_bytes: usize,
    pub pinned_quota_bytes: usize,
}

impl From<CudaMemoryTelemetry> for BackendMemoryTelemetry {
    #[inline]
    fn from(t: CudaMemoryTelemetry) -> Self {
        Self {
            is_unified_memory: t.is_integrated,
            is_wddm: t.wddm_mode.is_wddm(),
            local_budget_bytes: t.local_budget_bytes,
            local_usage_bytes: t.local_usage_bytes,
            nonlocal_budget_bytes: t.nonlocal_budget_bytes,
            nonlocal_spill_bytes: t.nonlocal_spill_bytes,
            free_hardware_vram_bytes: t.free_hardware_vram_bytes,
            process_vram_bytes: t.process_vram_bytes,
            pinned_host_bytes: t.pinned_host_bytes,
            pinned_quota_bytes: t.pinned_quota_bytes,
        }
    }
}

/// Extended hardware-neutral device execution, DMA queue, and zero-spill governance contract.
pub trait DeviceBackend: ComputeBackend {
    fn device_ordinal(&self) -> usize;
    fn bind_thread(&self);
    fn capabilities(&self) -> BackendCapabilities;
    fn unified_memory_telemetry(&self) -> BackendMemoryTelemetry;
    fn vram_pressure_deficit(&self, min_free_headroom: usize) -> usize;
    fn free_hardware_vram_bytes(&self) -> usize;
    fn vmm_granularity(&self) -> usize;
    fn workspace_ptr_and_cap(&self) -> (*mut c_void, usize);
    fn compute_queue_raw(&self) -> *mut c_void;
    fn dma_queue_raw(&self) -> *mut c_void;
    fn sync_compute(&self) -> Result<()>;
    fn sync_dma(&self) -> Result<()>;

    /// Synchronous host-to-device copy on the active compute queue.
    ///
    /// # Safety
    /// `dst` must be a valid device allocation with at least `src.len()` writable bytes.
    unsafe fn copy_h2d_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()>;

    /// Synchronous device-to-host copy on the active compute queue.
    ///
    /// # Safety
    /// `src` must be a valid device allocation with at least `dst.len()` readable bytes.
    unsafe fn copy_d2h_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()>;
}

impl DeviceBackend for CudaBackend {
    #[inline]
    fn device_ordinal(&self) -> usize {
        CudaBackend::device_ordinal(self)
    }

    #[inline]
    fn bind_thread(&self) {
        CudaBackend::bind_thread(self);
    }

    #[inline]
    fn capabilities(&self) -> BackendCapabilities {
        unsafe { (self.hal.capabilities)(self.raw.as_ptr()) }
    }

    #[inline]
    fn unified_memory_telemetry(&self) -> BackendMemoryTelemetry {
        BackendMemoryTelemetry::from(self.memory_telemetry())
    }

    #[inline]
    fn vram_pressure_deficit(&self, min_free_headroom: usize) -> usize {
        CudaBackend::vram_pressure_deficit(self, min_free_headroom)
    }

    #[inline]
    fn free_hardware_vram_bytes(&self) -> usize {
        CudaBackend::free_hardware_vram_bytes(self)
    }

    #[inline]
    fn vmm_granularity(&self) -> usize {
        CudaBackend::vmm_granularity(self)
    }

    #[inline]
    fn workspace_ptr_and_cap(&self) -> (*mut c_void, usize) {
        CudaBackend::workspace_ptr_and_cap(self)
    }

    #[inline]
    fn compute_queue_raw(&self) -> *mut c_void {
        CudaBackend::compute_stream(self)
    }

    #[inline]
    fn dma_queue_raw(&self) -> *mut c_void {
        CudaBackend::dma_stream(self)
    }

    #[inline]
    fn sync_compute(&self) -> Result<()> {
        CudaBackend::sync_compute(self)
    }

    #[inline]
    fn sync_dma(&self) -> Result<()> {
        CudaBackend::sync_dma(self)
    }

    #[inline]
    unsafe fn copy_h2d_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        CudaBackend::h2d_copy_sync(self, dst, src)
    }

    #[inline]
    unsafe fn copy_d2h_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        CudaBackend::d2h_copy_sync(self, dst, src)
    }
}

/// Pluggable factory hooks registered by each compiled hardware backend (`rocm`, `metal`, `xpu`, `vulkan`).
#[derive(Clone, Copy)]
pub struct BackendDriverHooks {
    pub kind: BackendKind,
    pub device_count: fn() -> usize,
    pub open_device: fn(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<dyn DeviceBackend>>,
}

fn extra_drivers() -> &'static RwLock<Vec<BackendDriverHooks>> {
    static DRIVERS: OnceLock<RwLock<Vec<BackendDriverHooks>>> = OnceLock::new();
    DRIVERS.get_or_init(|| {
        #[allow(unused_mut)]
        let mut drivers = Vec::new();
        #[cfg(feature = "rocm")]
        drivers.push(crate::rocm::driver_hooks());
        #[cfg(dk_has_metal_hal)]
        drivers.push(crate::metal::driver_hooks());
        #[cfg(feature = "xpu")]
        drivers.push(crate::xpu::driver_hooks());
        #[cfg(feature = "vulkan")]
        drivers.push(crate::vulkan::driver_hooks());
        RwLock::new(drivers)
    })
}

fn cuda_open_dyn(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<dyn DeviceBackend>> {
    let be = CudaBackend::open_kind(BackendKind::Cuda, device_ordinal, vram_budget_bytes)?;
    Ok(be)
}

/// Central discovery and creation registry across all compiled hardware backends.
pub struct BackendRegistry;

impl BackendRegistry {
    /// Registers or replaces the runtime probe and factory hooks for a non-CUDA backend.
    pub fn register_driver(hooks: BackendDriverHooks) {
        if let Ok(mut list) = extra_drivers().write() {
            if let Some(slot) = list.iter_mut().find(|h| h.kind == hooks.kind) {
                *slot = hooks;
            } else {
                list.push(hooks);
            }
        }
    }

    /// Lists every `BackendKind` enabled at Cargo compile time in priority order.
    pub fn compiled_backends() -> Vec<BackendKind> {
        let mut out = Vec::with_capacity(6);
        if cfg!(feature = "cuda") || crate::has_compiled_hal_driver(BackendKind::Cuda) {
            out.push(BackendKind::Cuda);
        }
        if cfg!(feature = "rocm") {
            out.push(BackendKind::Rocm);
        }
        if cfg!(feature = "metal") {
            out.push(BackendKind::Metal);
        }
        if cfg!(feature = "xpu") {
            out.push(BackendKind::Xpu);
        }
        if cfg!(feature = "vulkan") {
            out.push(BackendKind::Vulkan);
        }
        out.push(BackendKind::Cpu);
        out
    }

    /// Returns the number of visible hardware devices for `kind` (`0` when the driver is absent).
    pub fn device_count(kind: BackendKind) -> usize {
        if kind == BackendKind::Cuda {
            return if cfg!(feature = "cuda") || crate::has_compiled_hal_driver(BackendKind::Cuda) {
                CudaBackend::device_count_for(BackendKind::Cuda)
            } else {
                0
            };
        }
        if kind == BackendKind::Cpu {
            return 1;
        }
        if let Ok(list) = extra_drivers().read() {
            if let Some(h) = list.iter().find(|h| h.kind == kind) {
                return (h.device_count)();
            }
        }
        0
    }

    /// Resolves the active default backend (`DK_BACKEND` override if set, otherwise first compiled
    /// backend with `device_count > 0`, falling back to `BackendKind::Cpu`).
    pub fn resolve_default_kind() -> Result<BackendKind> {
        if let Ok(raw) = std::env::var("DK_BACKEND") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("auto") {
                return BackendKind::from_name(trimmed);
            }
        }
        for kind in Self::compiled_backends() {
            if kind != BackendKind::Cpu && Self::device_count(kind) > 0 {
                return Ok(kind);
            }
        }
        Ok(BackendKind::Cpu)
    }

    /// Opens device `device_ordinal` on `kind` with `vram_budget_bytes`.
    pub fn open_device(
        kind: BackendKind,
        device_ordinal: usize,
        vram_budget_bytes: usize,
    ) -> Result<Arc<dyn DeviceBackend>> {
        if kind == BackendKind::Cuda {
            if !cfg!(feature = "cuda") && !crate::has_compiled_hal_driver(BackendKind::Cuda) {
                bail!("dinkster-hal has neither compiled nor dynamically loaded the CUDA driver");
            }
            return cuda_open_dyn(device_ordinal, vram_budget_bytes);
        }
        if let Ok(list) = extra_drivers().read() {
            if let Some(h) = list.iter().find(|h| h.kind == kind) {
                return (h.open_device)(device_ordinal, vram_budget_bytes);
            }
        }
        bail!(
            "Backend '{}' is not registered or not compiled into this binary (compiled: {:?})",
            kind.as_str(),
            Self::compiled_backends()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_kind_roundtrip_and_registry() {
        for kind in [
            BackendKind::Cuda,
            BackendKind::Rocm,
            BackendKind::Metal,
            BackendKind::Xpu,
            BackendKind::Vulkan,
            BackendKind::Cpu,
        ] {
            assert_eq!(BackendKind::from_name(kind.as_str()).unwrap(), kind);
        }
        assert_eq!(BackendKind::from_name("hip").unwrap(), BackendKind::Rocm);
        assert_eq!(BackendKind::from_name("mps").unwrap(), BackendKind::Metal);
        assert_eq!(BackendKind::from_name("vk").unwrap(), BackendKind::Vulkan);
        assert!(BackendKind::from_name("unknown_vendor").is_err());

        let compiled = BackendRegistry::compiled_backends();
        assert!(compiled.contains(&BackendKind::Cpu));
        if cfg!(feature = "cuda") {
            assert!(compiled.contains(&BackendKind::Cuda));
        }
        assert_eq!(BackendRegistry::device_count(BackendKind::Cpu), 1);
    }

    #[test]
    fn test_multi_backend_coexistence_in_single_process() {
        let _device = crate::device_test_guard();
        let mut opened: Vec<Arc<CudaBackend>> = Vec::new();
        for kind in BackendRegistry::compiled_backends() {
            if kind == BackendKind::Cpu || CudaBackend::device_count_for(kind) == 0 {
                continue;
            }
            let be = CudaBackend::open_kind(kind, 0, 1 << 30).unwrap();
            assert_eq!(be.kind(), kind);
            assert_eq!(be.capabilities().kind, kind);
            opened.push(be);
        }
        for (idx, be) in opened.iter().enumerate() {
            be.bind_thread();
            let before = be.allocated_vram_bytes();
            let src: Vec<u8> = (0..65536)
                .map(|i| ((i * 13 + idx * 37 + 5) & 0xFF) as u8)
                .collect();
            let a = crate::VmmAllocation::alloc(be, src.len()).unwrap();
            let b = crate::VmmAllocation::alloc(be, src.len()).unwrap();
            a.copy_from_host_async(0, &src, be.dma_stream()).unwrap();
            let ev = crate::GpuEvent::new_on(be).unwrap();
            ev.record(be.dma_stream()).unwrap();
            ev.wait_on(be.compute_stream()).unwrap();
            unsafe {
                crate::d2d_copy_async(b.as_mut_ptr(), a.as_ptr(), src.len(), be.compute_stream())
                    .unwrap();
            }
            assert_eq!(b.download_vec::<u8>(0, src.len()).unwrap(), src);
            drop((a, b, ev));
            be.sync_all().unwrap();
            assert_eq!(be.allocated_vram_bytes(), before);
        }
    }
}
