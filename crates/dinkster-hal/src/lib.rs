//! Multi-backend Hardware Abstraction Layer (`dinkster-hal`).
//.
//! Provides unified traits for Virtual Memory Management (`VmmBuffer`), Double-Buffered
//! Block Streaming, Async Streams/Events, Command-Graph Replay (`CUDA Graph`, `HIP Graph`,
//! `Level Zero CommandList`, `MTL4CommandBuffer`), and Tensor Core GEMMs across
//! `CUDA`, `ROCm`, `Intel XPU`, `Apple Metal`, and `CPU`.

use anyhow::{bail, Result};
use half::{bf16, f16};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

pub const CANCELLED_ERROR_MARKER: &str = "DK_REQUEST_CANCELLED";

static HAS_INTEGRATED_GPU_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Returns `true` when at least one active unified-memory / integrated GPU (`DGX Spark`, `RTX Spark`,
/// `Jetson`, APU, or `DK_EVICT_MMAP_ON_DROP=1`) has been initialized in this process.
#[inline]
pub fn has_integrated_gpu_active() -> bool {
    HAS_INTEGRATED_GPU_ACTIVE.load(Ordering::Relaxed)
        || std::env::var("DK_EVICT_MMAP_ON_DROP").as_deref() == Ok("1")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestCancelledError;

impl std::fmt::Display for RequestCancelledError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Request cancelled ({CANCELLED_ERROR_MARKER})")
    }
}

impl std::error::Error for RequestCancelledError {}

thread_local! {
    // A node can share a backend with other invocations. Its host cancellation
    // callback belongs to this call and its scoped ranks, never to the device.
    static CANCEL_PROBE: std::cell::Cell<Option<extern "C" fn() -> bool>> =
        const { std::cell::Cell::new(None) };
    // Whether this thread is asking a call's cancellation check now.
    static IN_CANCEL_PROBE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the calling thread is inside the cancellation check of a call, which a rank
/// asks on its own thread while the thread that started the call waits for the rank.
/// What the check does there must not wait for that call.
pub fn in_cancel_probe() -> bool {
    IN_CANCEL_PROBE.get()
}

fn ask_cancel_probe(cancelled: extern "C" fn() -> bool) -> bool {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            IN_CANCEL_PROBE.set(self.0);
        }
    }
    let _restore = Restore(IN_CANCEL_PROBE.replace(true));
    cancelled()
}

pub fn with_cancel_probe<T>(probe: Option<extern "C" fn() -> bool>, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<extern "C" fn() -> bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CANCEL_PROBE.set(self.0);
        }
    }
    let _restore = Restore(CANCEL_PROBE.replace(probe));
    run()
}

/// Pass the calling invocation's cancellation check to a scoped rank thread.
pub fn inherit_cancel_probe<T>(run: impl FnOnce() -> T) -> impl FnOnce() -> T {
    let probe = CANCEL_PROBE.get();
    move || with_cancel_probe(probe, run)
}

#[inline]
pub fn is_cancelled_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<RequestCancelledError>().is_some()
        || format!("{err:#}").contains(CANCELLED_ERROR_MARKER)
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cuda = 0,
    Rocm = 1,
    Xpu = 2,
    Metal = 3,
    Vulkan = 4,
    Cpu = 5,
}

pub mod traits;
pub use traits::*;

pub mod pool;
pub use pool::{
    DeviceMemoryRefused, PhysicalVmmPool, PoolStats, PoolUse, StreamingPassGuard, POOL_PAGE_BYTES,
};
use pool::PoolSpan;

pub mod host_ram_pool;
pub use host_ram_pool::{
    any_page_out_of_memory, query_os_host_memory_snapshot, HostRamPool, HostRamPoolStats,
    HostRamReclaimer, HostWeightHold, HostWeightOwner, OsHostMemorySnapshot, RequiredHostBytes,
};

mod workspace;
pub use workspace::{HostWorkspace, ManagedWorkspace, WorkspaceLayout, WorkspacePlacement};

pub mod cpu;

pub mod vtable;
pub use vtable::{
    active_hal_vtable, active_thread_backend_kind, bind_thread_backend_kind, hal_vtable_for,
    has_compiled_hal_driver, install_external_hal_vtable, HalDriverVtable, ThreadBinding,
};

#[cfg(feature = "rocm")]
pub mod rocm;

#[cfg(feature = "xpu")]
pub mod xpu;

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(dk_has_metal_hal)]
pub mod metal;

/// Alignment and size rounding of the Vulkan driver's pinned host allocations, a
/// multiple of every Vulkan implementation's `minImportedHostPointerAlignment`.
pub(crate) const VULKAN_PINNED_ALIGN: usize = 64 << 10;

/// Bytes the Vulkan driver's `host_alloc_huge_unpinned(bytes)` allocates: whole multiples
/// of the alignment it imports host memory at. The rule is kept outside the driver so
/// that a binary built without it counts a buffer as a driver loaded from a library
/// allocates it.
pub(crate) fn vulkan_host_huge_mapped_bytes(bytes: usize) -> usize {
    bytes.max(4096).div_ceil(VULKAN_PINNED_ALIGN) * VULKAN_PINNED_ALIGN
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    F8E4M3,
}

impl DType {
    pub fn byte_size(self) -> usize {
        match self {
            DType::F32 | DType::I32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::I8 | DType::U8 | DType::F8E4M3 => 1,
        }
    }

    pub fn gemm_code(self) -> i32 {
        match self {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::BF16 => 2,
            _ => -1,
        }
    }
}

/// Hardware-neutral backend capability & memory telemetry contract.
pub trait ComputeBackend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn vram_budget_bytes(&self) -> usize;
    fn allocated_vram_bytes(&self) -> usize;
    fn peak_vram_bytes(&self) -> usize;
    fn hardware_used_delta_bytes(&self) -> usize;
    fn reset_peak_stats(&self);
    fn sync_all(&self) -> Result<()>;

    /// Largest single device allocation the backend can map at one contiguous address range.
    /// Callers that pack many blocks into one allocation split it at this size.
    fn max_single_alloc_bytes(&self) -> usize {
        usize::MAX
    }
}

/// Windows / WSL2 WDDM kernel-mode (`D3DKMT`) Local vs NonLocal (Shared GPU Memory) pressure telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct WddmMemoryPressure {
    pub local_budget_bytes: usize,
    pub local_usage_bytes: usize,
    pub nonlocal_spill_bytes: usize,
}

impl WddmMemoryPressure {
    #[inline]
    pub fn is_pressured(&self, headroom_bytes: usize) -> bool {
        self.nonlocal_spill_bytes > (2 << 20)
            || (self.local_budget_bytes > 0
                && self.local_usage_bytes.saturating_add(headroom_bytes) > self.local_budget_bytes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WddmDriverMode {
    #[default]
    None,
    WindowsD3dkmt,
    Wsl2DxgD3dkmt,
}

impl WddmDriverMode {
    #[inline]
    pub fn from_code(code: i32) -> Self {
        match code {
            1 => Self::WindowsD3dkmt,
            2 => Self::Wsl2DxgD3dkmt,
            _ => Self::None,
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::WindowsD3dkmt => "windows_d3dkmt",
            Self::Wsl2DxgD3dkmt => "wsl2_dxg_d3dkmt",
        }
    }

    #[inline]
    pub fn is_wddm(self) -> bool {
        !matches!(self, Self::None)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct CudaMemoryTelemetry {
    pub wddm_mode: WddmDriverMode,
    pub is_integrated: bool,
    pub is_tcc: bool,
    pub local_budget_bytes: usize,
    pub local_usage_bytes: usize,
    pub nonlocal_budget_bytes: usize,
    pub nonlocal_spill_bytes: usize,
    pub free_hardware_vram_bytes: usize,
    /// Process-wide device usage, including other allocators. None if the probe failed.
    pub process_vram_bytes: Option<usize>,
    pub pinned_host_bytes: usize,
    pub pinned_quota_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct HostRamInfo {
    pub total_bytes: usize,
    pub avail_bytes: usize,
    pub pinned_used_bytes: usize,
    pub pinned_quota_bytes: usize,
}

#[repr(C)]
pub struct RawCudaCtx {
    _opaque: [u8; 0],
}

#[allow(dead_code)]
pub(crate) mod cpu_stubs {
    use super::RawCudaCtx;
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::ffi::c_void;

    pub unsafe fn dk_cuda_device_count() -> i32 { 0 }
    pub unsafe fn dk_cuda_bind_thread(_ctx: *mut RawCudaCtx) {}
    pub unsafe fn dk_cuda_device_ordinal(_ctx: *mut RawCudaCtx) -> i32 { 0 }
    pub unsafe fn dk_cuda_init(_budget_bytes: usize, out_ctx: *mut *mut RawCudaCtx) -> i32 {
        if !out_ctx.is_null() {
            *out_ctx = std::ptr::null_mut();
        }
        -1
    }
    pub unsafe fn dk_cuda_init_device(_ord: i32, _budget_bytes: usize, out_ctx: *mut *mut RawCudaCtx) -> i32 {
        if !out_ctx.is_null() {
            *out_ctx = std::ptr::null_mut();
        }
        -1
    }
    pub unsafe fn dk_cuda_enable_p2p_clique(_ctxs: *const *mut RawCudaCtx, _n: i32, out_p2p: *mut i32) -> i32 {
        if !out_p2p.is_null() {
            *out_p2p = 0;
        }
        0
    }
    pub unsafe fn dk_vmm_grant_peers(_ctx: *mut RawCudaCtx, _p: *mut c_void, _m: usize) -> i32 { 0 }
    pub unsafe fn dk_memcpy_peer_async(_d: *mut c_void, _dc: *mut RawCudaCtx, _s: *const c_void, _sc: *mut RawCudaCtx, _b: usize, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_ipc_open_handle(_ctx: *mut RawCudaCtx, _h: *const u8, _out: *mut *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_ipc_close_handle(_ctx: *mut RawCudaCtx, _p: *mut c_void) -> i32 { 0 }
    pub unsafe fn dk_ipc_alloc_exportable(_ctx: *mut RawCudaCtx, _req: usize, _p: *mut *mut c_void, _ab: *mut usize, _h: *mut u8) -> i32 { -1 }
    pub unsafe fn dk_ipc_free_exportable(_ctx: *mut RawCudaCtx, _p: *mut c_void, _ab: usize) -> i32 { 0 }
    pub unsafe fn dk_host_alloc_mapped_portable(bytes: usize, out_h: *mut *mut c_void, out_d: *mut *mut c_void) -> i32 {
        let rc = dk_host_alloc_pinned(bytes, out_h);
        if rc == 0 && !out_d.is_null() {
            *out_d = *out_h;
        }
        rc
    }
    pub unsafe fn dk_event_create_on_ctx(_ctx: *mut RawCudaCtx, _ev: *mut *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_cuda_destroy(_ctx: *mut RawCudaCtx) {}
    pub unsafe fn dk_cuda_nvml_delta_bytes(_ctx: *mut RawCudaCtx) -> usize { 0 }
    pub unsafe fn dk_cuda_wddm_pressure(_ctx: *mut RawCudaCtx, lb: *mut usize, lu: *mut usize, nlu: *mut usize) {
        if !lb.is_null() { *lb = 0; }
        if !lu.is_null() { *lu = 0; }
        if !nlu.is_null() { *nlu = 0; }
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_cuda_memory_telemetry(
        _ctx: *mut RawCudaCtx,
        wm: *mut i32,
        integ: *mut i32,
        tcc: *mut i32,
        lb: *mut usize,
        lu: *mut usize,
        nlb: *mut usize,
        nls: *mut usize,
        fh: *mut usize,
        ph: *mut usize,
        pq: *mut usize,
    ) {
        if !wm.is_null() { *wm = 0; }
        if !integ.is_null() { *integ = 0; }
        if !tcc.is_null() { *tcc = 0; }
        if !lb.is_null() { *lb = 0; }
        if !lu.is_null() { *lu = 0; }
        if !nlb.is_null() { *nlb = 0; }
        if !nls.is_null() { *nls = 0; }
        if !fh.is_null() { *fh = 0; }
        if !ph.is_null() { *ph = 0; }
        if !pq.is_null() { *pq = 0; }
    }
    pub unsafe fn dk_host_ram_info(tb: *mut usize, ab: *mut usize, pu: *mut usize, pq: *mut usize) {
        let (mut total_b, mut avail_b): (usize, usize) = (0, 0);
        #[cfg(target_os = "linux")]
        {
            if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
                for line in txt.lines() {
                    if let Some(rest) = line.strip_prefix("MemTotal:") {
                        if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()) {
                            total_b = kb.saturating_mul(1024);
                        }
                    } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                        if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<usize>().ok()) {
                            avail_b = kb.saturating_mul(1024);
                        }
                    }
                }
            }
        }
        #[cfg(target_os = "macos")]
        {
            extern "C" {
                fn sysctlbyname(
                    name: *const u8,
                    oldp: *mut c_void,
                    oldlenp: *mut usize,
                    newp: *const c_void,
                    newlen: usize,
                ) -> i32;
            }
            let mut memsize: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            if sysctlbyname(
                b"hw.memsize\0".as_ptr(),
                (&mut memsize as *mut u64) as *mut c_void,
                &mut len,
                std::ptr::null(),
                0,
            ) == 0
                && memsize > 0
            {
                total_b = memsize as usize;
                avail_b = (total_b / 4) * 3;
            }
        }
        #[cfg(windows)]
        {
            #[repr(C)]
            struct MemoryStatusEx {
                dw_length: u32,
                dw_memory_load: u32,
                ull_total_phys: u64,
                ull_avail_phys: u64,
                ull_total_page_file: u64,
                ull_avail_page_file: u64,
                ull_total_virtual: u64,
                ull_avail_virtual: u64,
                ull_avail_extended_virtual: u64,
            }
            extern "system" {
                fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
            }
            let mut ms = std::mem::zeroed::<MemoryStatusEx>();
            ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
            if GlobalMemoryStatusEx(&mut ms) != 0 {
                total_b = ms.ull_total_phys as usize;
                avail_b = ms.ull_avail_phys as usize;
            }
        }
        if total_b == 0 {
            total_b = 16usize << 30;
            avail_b = 12usize << 30;
        } else if avail_b == 0 {
            avail_b = total_b / 2;
        }
        let quota_b = ((total_b / 4) * 3).max(128usize << 20);
        if !tb.is_null() { *tb = total_b; }
        if !ab.is_null() { *ab = avail_b; }
        if !pu.is_null() { *pu = 0; }
        if !pq.is_null() { *pq = quota_b; }
    }
    pub unsafe fn dk_cuda_set_budget_bytes(_ctx: *mut RawCudaCtx, _new_budget: usize) {}
    pub unsafe fn dk_cuda_allocated_bytes(_ctx: *mut RawCudaCtx) -> usize { 0 }
    pub unsafe fn dk_cuda_free_hw_bytes(_ctx: *mut RawCudaCtx) -> usize { 0 }
    pub unsafe fn dk_cuda_peak_bytes(_ctx: *mut RawCudaCtx) -> usize { 0 }
    pub unsafe fn dk_cuda_budget_bytes(_ctx: *mut RawCudaCtx) -> usize { 0 }
    pub unsafe fn dk_cuda_vmm_granularity(_ctx: *mut RawCudaCtx) -> usize { 2 << 20 }
    pub unsafe fn dk_cuda_reset_peak(_ctx: *mut RawCudaCtx) {}
    pub unsafe fn dk_cuda_compute_stream(_ctx: *mut RawCudaCtx) -> *mut c_void { std::ptr::null_mut() }
    pub unsafe fn dk_cuda_dma_stream(_ctx: *mut RawCudaCtx) -> *mut c_void { std::ptr::null_mut() }
    pub unsafe fn dk_cuda_lt_workspace(_ctx: *mut RawCudaCtx, out_bytes: *mut usize) -> *mut c_void {
        if !out_bytes.is_null() {
            *out_bytes = 0;
        }
        std::ptr::null_mut()
    }
    pub unsafe fn dk_cuda_set_lt_workspace(_ctx: *mut RawCudaCtx, _ptr: *mut c_void) -> i32 {
        -1
    }
    pub unsafe fn dk_vmm_alloc(
        _ctx: *mut RawCudaCtx,
        _req: usize,
        _p: *mut *mut c_void,
        _m: *mut usize,
        _h: *mut u64,
    ) -> i32 {
        -1
    }
    pub unsafe fn dk_vmm_free(_ctx: *mut RawCudaCtx, _p: *mut c_void, _m: usize, _h: u64) -> i32 {
        0
    }
    pub unsafe fn dk_vmm_range_reserve(
        _ctx: *mut RawCudaCtx,
        _b: usize,
        _p: *mut *mut c_void,
    ) -> i32 {
        -1
    }
    pub unsafe fn dk_vmm_range_free(_ctx: *mut RawCudaCtx, _p: *mut c_void, _b: usize) -> i32 {
        0
    }
    pub unsafe fn dk_vmm_page_map(
        _ctx: *mut RawCudaCtx,
        _p: *mut c_void,
        _b: usize,
        _h: *mut u64,
    ) -> i32 {
        -1
    }
    pub unsafe fn dk_vmm_page_unmap(
        _ctx: *mut RawCudaCtx,
        _p: *mut c_void,
        _b: usize,
        _h: u64,
        _r: i32,
    ) -> i32 {
        0
    }

    pub unsafe fn dk_host_alloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> i32 {
        let total = bytes.max(64) + 256;
        let Ok(layout) = Layout::from_size_align(total, 256) else { return -1; };
        let base = alloc_zeroed(layout);
        if base.is_null() {
            return -1;
        }
        *(base as *mut usize) = total;
        *out_ptr = base.add(256) as *mut c_void;
        0
    }
    pub unsafe fn dk_host_free_pinned(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let base = (ptr as *mut u8).sub(256);
        let total = *(base as *const usize);
        if let Ok(layout) = Layout::from_size_align(total, 256) {
            dealloc(base, layout);
        }
    }
    pub unsafe fn dk_host_free_pinned_sized(ptr: *mut c_void, _bytes: usize) {
        dk_host_free_pinned(ptr);
    }
    /// Bytes `dk_host_alloc_huge_unpinned(bytes)` reports as mapped: the request, with
    /// no rounding to pages.
    pub fn host_huge_mapped_bytes(bytes: usize) -> usize {
        bytes.max(64)
    }
    pub unsafe fn dk_host_alloc_huge_unpinned(bytes: usize, out_ptr: *mut *mut c_void, out_mapped: *mut usize) -> i32 {
        let rc = dk_host_alloc_pinned(bytes, out_ptr);
        if rc == 0 && !out_mapped.is_null() {
            *out_mapped = host_huge_mapped_bytes(bytes);
        }
        rc
    }
    pub unsafe fn dk_host_register_pinned(_ptr: *mut c_void, _mapped_bytes: usize) -> i32 {
        0
    }
    pub unsafe fn dk_host_free_huge(ptr: *mut c_void, _mapped_bytes: usize, _is_registered: i32) {
        dk_host_free_pinned(ptr);
    }
    pub unsafe fn dk_memcpy_h2d_staged(_ctx: *mut RawCudaCtx, _d: *mut c_void, _s: *const c_void, _b: usize, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_memcpy_d2h_staged(_ctx: *mut RawCudaCtx, _d: *mut c_void, _s: *const c_void, _b: usize, _st: *mut c_void) -> i32 { -1 }

    pub unsafe fn dk_memcpy_h2d_async(_d: *mut c_void, _s: *const c_void, _b: usize, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_memcpy_d2h_async(_d: *mut c_void, _s: *const c_void, _b: usize, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_memcpy_d2d_async(_d: *mut c_void, _s: *const c_void, _b: usize, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_memcpy_2d_d2d_async(_d: *mut c_void, _dp: usize, _s: *const c_void, _sp: usize, _w: usize, _h: usize, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_memset_async(_d: *mut c_void, _v: i32, _b: usize, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_stream_sync(_st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_event_create(_ev: *mut *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_event_destroy(_ev: *mut c_void) {}
    pub unsafe fn dk_event_record(_ev: *mut c_void, _st: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_stream_wait_event(_st: *mut c_void, _ev: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_event_sync(_ev: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_graph_begin_capture(_ctx: *mut RawCudaCtx) -> i32 { -1 }
    pub unsafe fn dk_graph_end_capture(_ctx: *mut RawCudaCtx, _ex: *mut *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_graph_launch(_ctx: *mut RawCudaCtx, _ex: *mut c_void) -> i32 { -1 }
    pub unsafe fn dk_graph_destroy(_ex: *mut c_void) {}
    pub unsafe fn dk_gemm_prewarm(_ctx: *mut RawCudaCtx, _m: i64, _n: i64, _k: i64, _dt: i32, _hb: i32) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gemm_float(_ctx: *mut RawCudaCtx, _a: *const c_void, _b: *const c_void, _bi: *const c_void, _c: *mut c_void, _m: i64, _n: i64, _k: i64, _dt: i32, _al: f32, _be: f32) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gemm_float_rows(_ctx: *mut RawCudaCtx, _a: *const c_void, _b: *const c_void, _bi: *const c_void, _c: *mut c_void, _m: i64, _n: i64, _k: i64, _dt: i32, _al: f32, _be: f32, _pm: i64) -> i32 { -2 }
    pub unsafe fn dk_gemm_s8_s32(_ctx: *mut RawCudaCtx, _a: *const i8, _b: *const i8, _c: *mut i32, _m: i64, _n: i64, _k: i64) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gemm_fp8_bf16(_ctx: *mut RawCudaCtx, _a: *const c_void, _b: *const c_void, _sa: *const f32, _sb: *const f32, _bi: *const c_void, _c: *mut c_void, _m: i64, _n: i64, _k: i64, _al: f32, _be: f32) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gemm_mxfp8_bf16(_ctx: *mut RawCudaCtx, _a: *const c_void, _b: *const c_void, _sa: *const c_void, _sb: *const c_void, _bi: *const c_void, _c: *mut c_void, _m: i64, _n: i64, _k: i64, _al: f32, _be: f32) -> i32 { -1 }
}

/// Hardware-neutral alias for the vtable-dispatched GPU device context handle.
pub type GpuContext = CudaBackend;

pub struct CudaBackend {
    raw: NonNull<RawCudaCtx>,
    ledger_key: usize,
    host_grants: Arc<AtomicBool>,
    /// See `open_managed_grant`. Shared by the lanes of one backend.
    grant_gate: Arc<GrantGate>,
    kind: BackendKind,
    hal: &'static HalDriverVtable,
    capturing_graph: AtomicBool,
    cancel_tripped: AtomicBool,
    /// Bytes held by live `VmmAllocation`s and the most that figure has been since
    /// `reset_vmm_high_water`.
    vmm_live: AtomicUsize,
    vmm_high: AtomicUsize,
    /// The owner of this device's memory, shared by every backend opened on the device.
    pool: Arc<PhysicalVmmPool>,
    /// The workspace library calls use, on a backend that takes it from the pool.
    library_workspace: Mutex<Option<PoolSpan>>,
    /// See `kernel_workspace`.
    kernel_workspace: Mutex<KernelWorkspace>,
    kernel_workspace_mapped: AtomicUsize,
    /// See `note_row_tile_scratch`.
    row_tile_scratch: std::sync::atomic::AtomicUsize,
    /// See `supports_command_graph`.
    command_graphs: std::sync::OnceLock<bool>,
}

/// Who a backend's models load for, and how many managed grants are live on it. A backend
/// is claimed once, by the first load without a grant or by its first grant, and keeps that
/// claim: models loaded without a grant and models that run under grants never share one.
#[derive(Default)]
struct GrantGate {
    claim: std::sync::atomic::AtomicU8,
    live: AtomicUsize,
}

impl GrantGate {
    const UNCLAIMED: u8 = 0;
    const UNGRANTED: u8 = 1;
    const MANAGED: u8 = 2;

    /// Claims the backend for `claim`, and says whether it is now claimed that way.
    fn claim(&self, claim: u8) -> bool {
        self.claim
            .compare_exchange(Self::UNCLAIMED, claim, Ordering::AcqRel, Ordering::Acquire)
            .map_or_else(|held| held == claim, |_| true)
    }
}

/// Managed calls open in the process now.
static MANAGED_CALLS: AtomicUsize = AtomicUsize::new(0);

/// One managed call, from its admission until it ends. Managed execution covers the
/// process and every backend it creates: while a call is open no load starts without a
/// grant, on a backend the call was given, on any other, or on one the load would open
/// for itself. A load that started before the call opened is not stopped.
pub struct ManagedCall(());

impl ManagedCall {
    pub fn open() -> Self {
        MANAGED_CALLS.fetch_add(1, Ordering::AcqRel);
        Self(())
    }
}

impl Drop for ManagedCall {
    fn drop(&mut self) {
        MANAGED_CALLS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Whether a managed call is open in the process.
pub fn managed_call_open() -> bool {
    MANAGED_CALLS.load(Ordering::Acquire) > 0
}

/// Frees about the given bytes of device memory held by the application the backend shares
/// the device with, and returns the bytes freed.
pub type HostReclaimer = Arc<dyn Fn(usize) -> usize + Send + Sync>;

/// A holder of device memory that can give some back when an allocation is refused or another
/// user of the device asks for room.
pub trait VramReclaimer: Send + Sync {
    /// Returns the bytes freed, `Ok(0)` when busy or out of room, and an error when
    /// queued work failed. A failed wait must leave its allocation mapped. `idle`
    /// says no model is running on the backend, so memory that running code may hold addresses
    /// of can go too.
    fn reclaim(&self, bytes: usize, idle: bool) -> Result<usize>;

    /// Frees everything this holder has on the device when it is not running, and returns
    /// the bytes freed. Asked only after every holder has given what it can and stay able
    /// to run, and the request is still short; the holder comes back to the device the next
    /// time it runs.
    fn give_way(&self) -> Result<usize> {
        Ok(0)
    }

    /// Frees dead idle scratch memory (such as an `IdleWorkspace` between calls) that costs
    /// zero PCIe reloads to discard. Asked before shrinking any model's resident weights.
    fn reclaim_idle_scratch(&self) -> Result<usize> {
        Ok(0)
    }

    /// Device bytes this holder could give back right now while idle (either idle scratch
    /// memory or an unleased, non-running weight arena's mapped bytes).
    fn reclaimable_idle_bytes(&self) -> usize {
        0
    }

    /// Bytes this holder keeps off the device for lack of room and would bring back if it
    /// had it.
    fn waiting_bytes(&self) -> usize {
        0
    }
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

/// Lock-free cross-thread cancellation handle for one active workflow request (`1..K` leased GPUs).
#[derive(Default)]
pub struct CancelToken {
    tripped: AtomicBool,
    backends: Mutex<Vec<Weak<CudaBackend>>>,
}

impl CancelToken {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[inline(always)]
    pub fn is_cancelled(&self) -> bool {
        self.tripped.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn flag(&self) -> &AtomicBool {
        &self.tripped
    }

    /// Trips cancellation across the token and every attached `CudaBackend` (`~0.3 ns` host-side check).
    pub fn cancel(&self) {
        self.tripped.store(true, Ordering::Release);
        if let Ok(list) = self.backends.lock() {
            for wb in list.iter() {
                if let Some(be) = wb.upgrade() {
                    be.trip_cancel();
                }
            }
        }
    }

    #[inline]
    pub fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            return Err(RequestCancelledError.into());
        }
        Ok(())
    }
}

/// RAII scope binding a `CancelToken` to `1..K` leased `CudaBackend`s and clearing it on drop.
pub struct CancelScope {
    backends: Vec<Arc<CudaBackend>>,
}

impl CancelScope {
    pub fn bind(token: &Arc<CancelToken>, backends: &[Arc<CudaBackend>]) -> Self {
        for be in backends {
            be.clear_cancel();
        }
        if let Ok(mut list) = token.backends.lock() {
            for be in backends {
                list.push(Arc::downgrade(be));
            }
        }
        if token.tripped.load(Ordering::Acquire) {
            for be in backends {
                be.trip_cancel();
            }
        }
        Self {
            backends: backends.to_vec(),
        }
    }
}

impl Drop for CancelScope {
    fn drop(&mut self) {
        for be in &self.backends {
            be.clear_cancel();
            let _ = be.sync_all();
        }
    }
}

/// Reports in-process external VRAM bytes (e.g. `torch.cuda.memory_reserved(ordinal)`) on
/// `device_ordinal` through the active HAL driver vtable.
#[inline]
pub fn report_inproc_external_vram_bytes(device_ordinal: i32, bytes: usize) {
    let hal = active_hal_vtable();
    unsafe {
        (hal.set_external_inproc_bytes)(device_ordinal, bytes);
    }
}

/// Cross-platform host physical RAM and pinned-aperture quota telemetry (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on Linux/WSL2).
pub fn query_host_ram_info() -> HostRamInfo {
    let hal = active_hal_vtable();
    let (mut tb, mut ab, mut pu, mut pq) = (0usize, 0usize, 0usize, 0usize);
    unsafe {
        (hal.host_ram_info)(&mut tb, &mut ab, &mut pu, &mut pq);
    }
    HostRamInfo {
        total_bytes: tb,
        avail_bytes: ab,
        pinned_used_bytes: pu,
        pinned_quota_bytes: pq,
    }
}

impl CudaBackend {
    /// Returns the visible hardware device count for `kind` (`0` when `kind` is not compiled
    /// in or no driver is present). The CPU backend counts as none: it is always there and
    /// is opened by name with `open_kind(BackendKind::Cpu, 0, ..)`.
    #[inline]
    pub fn device_count_for(kind: BackendKind) -> usize {
        if kind == BackendKind::Cpu {
            return 0;
        }
        let n = unsafe { (hal_vtable_for(kind).device_count)() };
        n.max(0) as usize
    }

    pub fn device_count() -> usize {
        let kind = BackendRegistry::resolve_default_kind().unwrap_or(BackendKind::Cpu);
        Self::device_count_for(kind)
    }

    /// Query visible ordinals before reserving weights or opening a CUDA context.
    pub fn can_access_peer(source: usize, target: usize) -> bool {
        hal_vtable_for(BackendKind::Cuda).can_access_peer
            .is_some_and(|read| unsafe { read(source as i32, target as i32) != 0 })
    }

    /// Driver storage left after the last budget closed, until the next open.
    pub fn idle_context_bytes(ordinal: i32) -> usize {
        hal_vtable_for(BackendKind::Cuda).idle_context_bytes.map_or(0, |read| unsafe { read(ordinal) })
    }

    /// Last CUDA accounting sample, including the final release. Never opens a context.
    pub fn last_process_vram_bytes(ordinal: i32) -> Option<usize> {
        let read = hal_vtable_for(BackendKind::Cuda).process_vram_bytes?;
        let bytes = unsafe { read(ordinal) };
        (bytes != usize::MAX).then_some(bytes)
    }

    pub fn new(vram_budget_bytes: usize) -> Result<Arc<Self>> {
        Self::new_on_device(0, vram_budget_bytes)
    }

    pub fn new_on_device(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<Self>> {
        let kind = BackendRegistry::resolve_default_kind()?;
        Self::open_kind(kind, device_ordinal, vram_budget_bytes)
    }

    /// Opens device `device_ordinal` on explicit hardware `kind` with `vram_budget_bytes`,
    /// binding the calling thread and process-default worker inheritance to `kind`.
    pub fn open_kind(
        kind: BackendKind,
        device_ordinal: usize,
        vram_budget_bytes: usize,
    ) -> Result<Arc<Self>> {
        if !has_compiled_hal_driver(kind) {
            bail!(
                "No hardware HAL driver compiled or available for backend '{}' (device={device_ordinal})",
                kind.as_str()
            );
        }
        let hal = hal_vtable_for(kind);
        let mut raw: *mut RawCudaCtx = std::ptr::null_mut();
        let rc = unsafe { (hal.init_device)(device_ordinal as i32, vram_budget_bytes, &mut raw) };
        if rc != 0 || raw.is_null() {
            bail!(
                "init_device failed on backend '{}' with code {rc} (device={device_ordinal}, budget={vram_budget_bytes} bytes)",
                kind.as_str()
            );
        }
        vtable::note_opened_backend_kind(kind);
        let be = Arc::new(Self {
            raw: unsafe { NonNull::new_unchecked(raw) },
            ledger_key: raw as usize,
            host_grants: Arc::new(AtomicBool::new(false)),
            grant_gate: Arc::default(),
            kind,
            hal,
            capturing_graph: AtomicBool::new(false),
            cancel_tripped: AtomicBool::new(false),
            vmm_live: AtomicUsize::new(0),
            vmm_high: AtomicUsize::new(0),
            pool: PhysicalVmmPool::for_device(kind, device_ordinal),
            library_workspace: Mutex::new(None),
            kernel_workspace: Mutex::new(KernelWorkspace::default()),
            kernel_workspace_mapped: AtomicUsize::new(0),
            row_tile_scratch: std::sync::atomic::AtomicUsize::new(0),
            command_graphs: std::sync::OnceLock::new(),
        });
        let (ws_ptr, ws_bytes) = be.workspace_ptr_and_cap();
        if ws_ptr.is_null() && ws_bytes > 0 {
            // A backend that reports a workspace size and no address takes one from the pool.
            let mut span = be.pool.alloc(&be, ws_bytes, PoolUse::Library)?;
            if unsafe { (hal.set_lt_workspace)(raw, span.ptr) } == 0 {
                *be.library_workspace.lock().unwrap() = Some(span);
            } else {
                be.pool.free(&be, &mut span);
            }
        }
        if be.memory_telemetry().is_integrated {
            HAS_INTEGRATED_GPU_ACTIVE.store(true, Ordering::Relaxed);
        }
        Ok(be)
    }

    #[inline]
    pub(crate) fn ledger_key(&self) -> usize {
        self.ledger_key
    }

    /// Creates an independent execution lane on the same GPU (`self.pool` and shared device
    /// budget ledger, with its own `compute_stream`, `dma_stream`, `cublasLt` handle/workspace,
    /// graph-capture state, and independent `cancel_tripped` flag).
    pub fn create_lane(&self) -> Result<Arc<Self>> {
        if self.kind == BackendKind::Cuda {
            let mut raw: *mut RawCudaCtx = std::ptr::null_mut();
            let rc = unsafe { (self.hal.clone_lane)(self.raw.as_ptr(), &mut raw) };
            if rc != 0 || raw.is_null() {
                bail!(
                    "dk_cuda_clone_lane failed with code {rc} on device {}",
                    self.device_ordinal()
                );
            }
            let be = Arc::new(Self {
                raw: unsafe { NonNull::new_unchecked(raw) },
                ledger_key: self.ledger_key,
                host_grants: self.host_grants.clone(),
                grant_gate: self.grant_gate.clone(),
                kind: self.kind,
                hal: self.hal,
                capturing_graph: AtomicBool::new(false),
                cancel_tripped: AtomicBool::new(false),
                vmm_live: AtomicUsize::new(0),
                vmm_high: AtomicUsize::new(0),
                pool: Arc::clone(&self.pool),
                library_workspace: Mutex::new(None),
                kernel_workspace: Mutex::new(KernelWorkspace::default()),
                kernel_workspace_mapped: AtomicUsize::new(0),
                row_tile_scratch: std::sync::atomic::AtomicUsize::new(0),
                command_graphs: std::sync::OnceLock::new(),
            });
            let (ws_ptr, ws_bytes) = be.workspace_ptr_and_cap();
            if ws_ptr.is_null() && ws_bytes > 0 {
                let mut span = be.pool.alloc(&be, ws_bytes, PoolUse::Library)?;
                if unsafe { (self.hal.set_lt_workspace)(raw, span.ptr) } == 0 {
                    *be.library_workspace.lock().unwrap() = Some(span);
                } else {
                    be.pool.free(&be, &mut span);
                }
            }
            return Ok(be);
        }
        Self::open_kind(self.kind, self.device_ordinal(), self.vram_budget_bytes())
    }

    #[inline]
    pub fn hal_vtable(&self) -> &'static HalDriverVtable {
        self.hal
    }

    #[inline]
    pub fn trip_cancel(&self) {
        self.cancel_tripped.store(true, Ordering::Release);
    }

    #[inline]
    pub fn clear_cancel(&self) {
        self.cancel_tripped.store(false, Ordering::Release);
    }

    /// Whether this backend computes on the host, so that weights in host memory are where
    /// its kernels read them and a device copy would be a second one.
    #[inline]
    pub fn computes_in_host_memory(&self) -> bool {
        self.kind == BackendKind::Cpu
    }

    /// Whether work on this backend can be captured into a graph and replayed. Where it
    /// cannot, each call runs as it is made and callers skip their graphs.
    #[inline]
    pub fn supports_command_graph(&self) -> bool {
        *self.command_graphs.get_or_init(|| unsafe {
            (self.hal.capabilities)(self.raw.as_ptr()).supports_command_graph
        })
    }

    #[inline(always)]
    pub fn is_capturing_graph(&self) -> bool {
        self.capturing_graph.load(Ordering::Relaxed)
    }

    /// Defer cancellation during graph capture and drain queued work before returning.
    #[inline(always)]
    pub fn check_cancelled(&self) -> Result<()> {
        if !self.capturing_graph.load(Ordering::Relaxed)
            && (self.cancel_tripped.load(Ordering::Relaxed)
                || CANCEL_PROBE.get().is_some_and(ask_cancel_probe))
        {
            let _ = self.sync_all();
            return Err(RequestCancelledError.into());
        }
        Ok(())
    }

    #[inline]
    pub fn bind_thread(&self) {
        bind_thread_backend_kind(self.kind);
        unsafe { (self.hal.bind_thread)(self.raw.as_ptr()) };
    }

    #[inline]
    pub fn device_ordinal(&self) -> usize {
        unsafe { (self.hal.device_ordinal)(self.raw.as_ptr()).max(0) as usize }
    }

    /// Ordinals are process-local and may be reordered by CUDA_VISIBLE_DEVICES.
    pub fn device_uuid(&self) -> Option<[u8; 16]> {
        let read = self.hal.device_uuid?;
        let mut uuid = [0; 16];
        let rc = unsafe { read(self.raw.as_ptr(), uuid.as_mut_ptr()) };
        (rc == 0 && uuid != [0; 16]).then_some(uuid)
    }

    /// Enables peer-to-peer (`cuCtxEnablePeerAccess` + automatic VMM `cuMemSetAccess`) across a workgroup of GPUs.
    /// Returns `Ok(true)` when full direct P2P access is active across every pair `(i, j)`.
    pub fn enable_p2p_clique(backends: &[Arc<Self>]) -> Result<bool> {
        if backends.len() <= 1 {
            return Ok(true);
        }
        let first_kind = backends[0].kind;
        if backends.iter().any(|b| b.kind != first_kind) {
            return Ok(false);
        }
        let raw_ptrs: Vec<*mut RawCudaCtx> = backends.iter().map(|b| b.raw.as_ptr()).collect();
        let mut all_p2p = 0i32;
        let rc = unsafe {
            (backends[0].hal.enable_p2p_clique)(
                raw_ptrs.as_ptr(),
                raw_ptrs.len() as i32,
                &mut all_p2p,
            )
        };
        if rc == -2 {
            bail!(
                "this workgroup puts two ranks on one GPU, and this process started CUDA loading \
                 each kernel on first use: a rank waiting in a kernel for the other rank on its \
                 GPU could then wait forever. Set CUDA_MODULE_LOADING=EAGER in the environment \
                 before the process first uses CUDA"
            );
        }
        if rc != 0 {
            bail!("enable_p2p_clique failed: {rc}");
        }
        Ok(all_p2p != 0)
    }

    #[inline]
    pub fn compute_stream(&self) -> *mut c_void {
        unsafe { (self.hal.compute_stream)(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn dma_stream(&self) -> *mut c_void {
        unsafe { (self.hal.dma_stream)(self.raw.as_ptr()) }
    }

    /// Returns `(device_ptr, capacity_bytes)` of this context's persistent VMM `lt_workspace`
    /// (`64 MiB` on `>= 4 GiB` budgets, `32 MiB` otherwise). Because `compute_stream` executes
    /// `cuBLASLt` GEMMs and attention serially, attention kernels reuse this fixed VMM buffer
    /// with zero extra VRAM allocation and stable device addresses across `CUgraph` capture & replay.
    #[inline]
    pub fn workspace_ptr_and_cap(&self) -> (*mut c_void, usize) {
        let mut bytes = 0usize;
        let ptr = unsafe { (self.hal.lt_workspace)(self.raw.as_ptr(), &mut bytes) };
        (ptr, bytes)
    }

    /// Records that a layer run on this backend would need `bytes` of kernel workspace if it
    /// had to read its weight matrix in row tiles. The workspace is mapped for it before a
    /// pass in which that happens (`row_tile_scratch`), while weights can still give way.
    #[inline]
    pub fn note_row_tile_scratch(&self, bytes: usize) {
        self.row_tile_scratch
            .fetch_max(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// The most `note_row_tile_scratch` was given.
    #[inline]
    pub fn row_tile_scratch(&self) -> usize {
        self.row_tile_scratch
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Scratch memory of at least `bytes` for kernels that need some for the length of
    /// their own run, such as a GEMM that splits its work along `K`. Kernels on the compute
    /// stream run one after another and share it. It comes from the device's pool, its
    /// address is fixed for the life of the backend, so captured graphs keep reading it, and
    /// it only grows. Refused on a device that cannot map pages into a reserved range.
    #[inline]
    pub fn kernel_workspace_mapped_bytes(&self) -> usize {
        self.kernel_workspace_mapped.load(Ordering::Relaxed)
    }

    pub fn kernel_workspace(&self, bytes: usize) -> Result<(*mut c_void, usize)> {
        let mut ws = self.kernel_workspace.lock().unwrap();
        if bytes > KERNEL_WORKSPACE_RANGE {
            bail!("a kernel asked for {} MiB of scratch memory", bytes >> 20);
        }
        if ws.mapped < bytes && self.is_capturing_graph() {
            bail!(
                "kernel_workspace cannot grow during CUDA Graph capture (mapped={} MiB, requested={} MiB)",
                ws.mapped >> 20,
                bytes >> 20
            );
        }
        if ws.base.is_null() {
            ws.base = self.pool.reserve_range(self, KERNEL_WORKSPACE_RANGE)?;
        }
        if ws.mapped < bytes {
            let page = self.pool.page_bytes(self);
            let grow = (bytes - ws.mapped).div_ceil(page) * page;
            let at = ws.mapped;
            let ptr = unsafe { (ws.base as *mut u8).add(at) } as *mut c_void;
            let handle = self.pool.map_new(self, ptr, grow, PoolUse::Library)?;
            ws.spans.push((at, grow, handle));
            ws.mapped += grow;
            self.kernel_workspace_mapped.store(ws.mapped, Ordering::Relaxed);
        }
        Ok((ws.base, ws.mapped))
    }

    /// Reports live in-process external VRAM bytes (e.g. `torch.cuda.memory_reserved`) on this
    /// backend's device so own-usage WDDM/NVML pressure accounting includes mid-stage PyTorch
    /// solver or custom-node growth synchronously.
    #[inline]
    pub fn set_external_inproc_vram_bytes(&self, bytes: usize) {
        unsafe {
            (self.hal.set_external_inproc_bytes)(self.device_ordinal() as i32, bytes);
        }
    }

    #[inline]
    pub fn vmm_granularity(&self) -> usize {
        unsafe { (self.hal.vmm_granularity)(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn free_hardware_vram_bytes(&self) -> usize {
        unsafe { (self.hal.free_hw_bytes)(self.raw.as_ptr()) }
    }

    /// Driver growth since primary context creation at the last hardware probe.
    pub fn context_growth_bytes(&self) -> usize {
        self.hal.context_bytes.map_or(0, |read| unsafe { read(self.raw.as_ptr(), 1) })
    }

    /// Primary context and module charges shared by all budgets on this device.
    pub fn shared_context_bytes(&self) -> usize {
        self.hal.context_bytes.map_or(0, |read| unsafe { read(self.raw.as_ptr(), 0) })
    }

    #[inline]
    pub fn query_wddm_pressure(&self) -> WddmMemoryPressure {
        let (mut lb, mut lu, mut nlu) = (0usize, 0usize, 0usize);
        unsafe {
            (self.hal.wddm_pressure)(self.raw.as_ptr(), &mut lb, &mut lu, &mut nlu);
        }
        WddmMemoryPressure {
            local_budget_bytes: lb,
            local_usage_bytes: lu,
            nonlocal_spill_bytes: nlu,
        }
    }

    #[inline]
    pub fn memory_telemetry(&self) -> CudaMemoryTelemetry {
        let (mut wm, mut integ, mut tcc) = (0i32, 0i32, 0i32);
        let (mut lb, mut lu, mut nlb, mut nls, mut fh, mut ph, mut pq) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        unsafe {
            (self.hal.memory_telemetry)(
                self.raw.as_ptr(),
                &mut wm,
                &mut integ,
                &mut tcc,
                &mut lb,
                &mut lu,
                &mut nlb,
                &mut nls,
                &mut fh,
                &mut ph,
                &mut pq,
            );
        }
        CudaMemoryTelemetry {
            wddm_mode: WddmDriverMode::from_code(wm),
            is_integrated: integ != 0,
            is_tcc: tcc != 0,
            local_budget_bytes: lb,
            local_usage_bytes: lu,
            nonlocal_budget_bytes: nlb,
            nonlocal_spill_bytes: nls,
            free_hardware_vram_bytes: fh,
            process_vram_bytes: if self.kind == BackendKind::Cuda {
                Self::last_process_vram_bytes(self.device_ordinal() as i32)
            } else {
                None
            },
            pinned_host_bytes: ph,
            pinned_quota_bytes: pq,
        }
    }

    /// A worker admits the host memory its work requires separately from device memory,
    /// across all its lanes. Weights are then staged from their checkpoint a block at a
    /// time, and a host copy is kept only as `HostRamPool::admit_optional` allows.
    pub fn require_host_grants(&self) {
        #[cfg(dk_has_cuda_hal)]
        if self.kind == BackendKind::Cuda {
            extern "C" {
                fn dk_cuda_require_host_grants(ctx: *mut RawCudaCtx);
            }
            unsafe { dk_cuda_require_host_grants(self.raw.as_ptr()) };
        }
        self.host_grants.store(true, std::sync::atomic::Ordering::Release);
    }

    pub fn requires_host_grants(&self) -> bool {
        self.host_grants.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Gives the backend to managed execution for the life of one grant, and says whether
    /// it could be: a backend that has loaded a model without a grant is refused. From its
    /// first grant on the backend is managed. The pool then refuses it weight and workspace
    /// memory while no grant is live, which stops a model when every grant has closed; it
    /// does not tell one grant's model from another's, so each call is checked against its
    /// own grant where it enters. Every lane of the backend shares this state.
    pub fn open_managed_grant(&self) -> bool {
        let managed = self.grant_gate.claim(GrantGate::MANAGED);
        if managed {
            self.grant_gate.live.fetch_add(1, Ordering::AcqRel);
        }
        managed
    }

    /// Claims the backend for a load that carries no grant, and says whether it could be.
    /// A backend under managed execution is refused, and so is every backend while a
    /// managed call is open in the process (`ManagedCall`).
    pub fn claim_ungranted(&self) -> bool {
        !managed_call_open() && self.grant_gate.claim(GrantGate::UNGRANTED)
    }

    /// Ends one grant opened with `open_managed_grant`.
    pub fn close_managed_grant(&self) {
        let closed = self
            .grant_gate
            .live
            .try_update(Ordering::AcqRel, Ordering::Acquire, |live| live.checked_sub(1));
        debug_assert!(closed.is_ok(), "closed a managed grant that was not open");
    }

    /// Whether a managed grant has ever been given this backend.
    pub fn is_managed(&self) -> bool {
        self.grant_gate.claim.load(Ordering::Acquire) == GrantGate::MANAGED
    }

    /// Whether a managed backend may take device memory for a model now.
    pub fn has_live_grant(&self) -> bool {
        self.grant_gate.live.load(Ordering::Acquire) > 0
    }

    /// Whether `other` is this backend or one of its lanes.
    pub fn shares_grants_with(&self, other: &CudaBackend) -> bool {
        Arc::ptr_eq(&self.grant_gate, &other.grant_gate)
    }

    #[inline]
    pub fn set_budget_bytes(&self, new_budget_bytes: usize) {
        unsafe {
            (self.hal.set_budget_bytes)(self.raw.as_ptr(), new_budget_bytes);
        }
    }

    /// Computes live VRAM pressure deficit in bytes (`0` = healthy, `> 0` = bytes that should be
    /// demoted from cached/parkable models or `BlockStreamer` resident blocks immediately to prevent
    /// WDDM Shared GPU Memory spill or unified-memory `oom-killer`).
    /// The owner of this device's memory.
    #[inline]
    pub fn pool(&self) -> &Arc<PhysicalVmmPool> {
        &self.pool
    }

    /// Device memory this backend can take without anything giving way.
    #[inline]
    pub fn free_device_bytes(&self) -> usize {
        self.pool.free_bytes(self)
    }

    /// Registers a holder of device memory with the device's pool, which asks it when a
    /// request does not fit.
    pub fn register_reclaimer(&self, reclaimer: Weak<dyn VramReclaimer>) {
        self.pool.register_reclaimer(self, reclaimer);
    }

    /// Sets what frees device memory held by the application the process shares the device
    /// with, such as models that application keeps loaded and is not running.
    pub fn set_host_reclaimer(&self, reclaimer: Option<HostReclaimer>) {
        self.pool.set_host_reclaimer(reclaimer);
    }

    /// Asks for `bytes` to be freed and returns the bytes freed. See `VramReclaimer::reclaim`
    /// for `idle`. While a model runs on the backend (`idle` false) the host application is
    /// asked first: what it keeps loaded is not in use, and giving it up costs the running
    /// model nothing. With the backend idle it is the host that asks, so only the registered
    /// holders are asked, newest first. A backend whose own budget leaves less than the
    /// device has free gains nothing from what another backend gives up, so only its own
    /// holders are asked then.
    pub fn reclaim_vram(&self, bytes: usize, idle: bool) -> usize {
        self.pool.reclaim_for(self, bytes, idle)
    }

    /// Returns only the net bytes this idle reclaim returned to the driver.
    /// Internal allocation retries can also use recycled pages via `reclaim_vram`.
    pub fn reclaim_physical_vram(&self, bytes: usize) -> usize {
        self.pool.reclaim_physical(self, bytes)
    }

    /// `reclaim_vram` for a model that is about to run and holds no addresses yet: the host
    /// application is asked too, before the registered holders.
    pub fn reclaim_vram_to_run(&self, bytes: usize) -> usize {
        self.pool.reclaim_to_run(self, bytes)
    }

    /// How far the bytes held by `VmmAllocation`s rose above what they hold now since
    /// `reset_vmm_high_water`: the room that work needed beyond what it kept.
    pub fn vmm_transient_bytes(&self) -> usize {
        self.vmm_high
            .load(Ordering::Relaxed)
            .saturating_sub(self.vmm_live.load(Ordering::Relaxed))
    }

    pub fn reset_vmm_high_water(&self) {
        self.vmm_high
            .store(self.vmm_live.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub fn vram_pressure_deficit(&self, min_free_headroom: usize) -> usize {
        let tel = self.memory_telemetry();
        let used = self.allocated_vram_bytes();
        let budget = self.vram_budget_bytes();
        let mut deficit = used.saturating_sub(budget);

        if self.kind == BackendKind::Cuda {
            let wddm_def =
                unsafe { (self.hal.wddm_deficit_bytes)(self.raw.as_ptr(), min_free_headroom) };
            deficit = deficit.max(wddm_def);
            if tel.is_integrated && tel.free_hardware_vram_bytes < min_free_headroom {
                deficit = deficit.max(min_free_headroom - tel.free_hardware_vram_bytes);
            }
            return deficit;
        }

        if tel.wddm_mode.is_wddm() {
            if tel.nonlocal_spill_bytes > 0 {
                deficit = deficit.max(tel.nonlocal_spill_bytes.saturating_add(min_free_headroom));
            }
            if tel.local_budget_bytes > 0 {
                let need = tel.local_usage_bytes.saturating_add(min_free_headroom);
                if need > tel.local_budget_bytes {
                    deficit = deficit.max(need - tel.local_budget_bytes);
                }
            }
            if tel.free_hardware_vram_bytes == 0 {
                deficit = deficit.max(min_free_headroom.max(64 << 20));
            }
        }
        if tel.is_integrated && tel.free_hardware_vram_bytes < min_free_headroom {
            deficit = deficit.max(min_free_headroom - tel.free_hardware_vram_bytes);
        }
        deficit
    }

    /// Bytes holders of device memory on a discrete Windows/WSL2 WDDM adapter give back at
    /// once, before more is mapped or run. Where the system counts the device memory it
    /// has moved to shared system memory and gives the process a budget, this is what the
    /// process holds beyond the budget or the device, whether or not any of it has been
    /// moved: memory moved while the process is within both is not owed, and
    /// `memory_telemetry` goes on reporting it. Where what has moved is an estimate, or
    /// there is no budget, what has moved is all owed, as it is for every driver but the
    /// CUDA layer built into this binary. Nothing on other devices.
    pub(crate) fn wddm_overcommit_bytes(&self) -> usize {
        if let Some(owed) =
            vtable::builtin_cuda_wddm_overcommit_bytes(self.hal, self.raw.as_ptr())
        {
            return owed;
        }
        let tel = self.memory_telemetry();
        if tel.wddm_mode.is_wddm() && !tel.is_integrated {
            tel.nonlocal_spill_bytes
        } else {
            0
        }
    }

    #[inline]
    pub fn external_phys_used_bytes(&self) -> usize {
        unsafe { (self.hal.external_phys_used_bytes)(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn set_external_inproc_bytes(&self, bytes: usize) {
        unsafe { (self.hal.set_external_inproc_bytes)(self.device_ordinal() as i32, bytes) };
    }

    #[inline]
    pub fn invalidate_pressure_poll(&self) {
        unsafe { (self.hal.invalidate_pressure_poll)(self.raw.as_ptr()) };
    }

    pub fn sync_compute(&self) -> Result<()> {
        self.bind_thread();
        let rc = unsafe { (self.hal.stream_sync)(self.compute_stream()) };
        if rc != 0 {
            bail!("compute stream sync failed: {rc}");
        }
        Ok(())
    }

    pub fn sync_dma(&self) -> Result<()> {
        self.bind_thread();
        let rc = unsafe { (self.hal.stream_sync)(self.dma_stream()) };
        if rc != 0 {
            bail!("dma stream sync failed: {rc}");
        }
        Ok(())
    }

    pub unsafe fn h2d_copy_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.bind_thread();
        let rc = (self.hal.memcpy_h2d_async)(
            dst,
            src.as_ptr() as *const c_void,
            src.len(),
            self.compute_stream(),
        );
        if rc != 0 {
            bail!("dk_memcpy_h2d_async failed ({rc})");
        }
        self.sync_compute()
    }

    pub unsafe fn d2h_copy_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.bind_thread();
        let rc = (self.hal.memcpy_d2h_async)(
            dst.as_mut_ptr() as *mut c_void,
            src,
            dst.len(),
            self.compute_stream(),
        );
        if rc != 0 {
            bail!("dk_memcpy_d2h_async failed ({rc})");
        }
        self.sync_compute()
    }

    pub fn prewarm_gemm(&self, m: usize, n: usize, k: usize, dtype_code: i32, has_bias: bool) -> Result<()> {
        let rc = unsafe {
            (self.hal.gemm_prewarm)(
                self.raw.as_ptr(),
                m as i64,
                n as i64,
                k as i64,
                dtype_code,
                i32::from(has_bias),
            )
        };
        if rc != 0 {
            bail!("dk_gemm_prewarm failed: m={m}, n={n}, k={k}, dtype={dtype_code}");
        }
        Ok(())
    }

    /// Row-major `C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C[M, N] (+ bias[N])`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_float_raw(
        &self,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.gemm_float_plan_raw(a, b, bias, c, m, n, k, dtype.gemm_code(), alpha, beta)
    }

    /// `gemm_float_raw` for `m` rows of the product of `plan_m` rows, run with that
    /// product's algorithm so that the rows hold the values it writes for them. Returns
    /// false, having written nothing, when the backend cannot run the rows that way.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_float_rows_raw(
        &self,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
        alpha: f32,
        beta: f32,
        plan_m: usize,
    ) -> Result<bool> {
        let dtype_code = dtype.gemm_code();
        let rc = (self.hal.gemm_float_rows)(
            self.raw.as_ptr(),
            a,
            b,
            bias,
            c,
            m as i64,
            n as i64,
            k as i64,
            dtype_code,
            alpha,
            beta,
            plan_m as i64,
        );
        match rc {
            0 => Ok(true),
            -2 => Ok(false),
            _ => bail!(
                "dk_gemm_float_rows failed ({rc}): m={m} of {plan_m} n={n} k={k} dtype_code={dtype_code}"
            ),
        }
    }

    /// Whether `gemm_float_rows_raw` runs `m` rows of the product of `plan_m` rows without
    /// a bias. Computes nothing.
    pub fn gemm_float_rows_planned(
        &self,
        m: usize,
        n: usize,
        k: usize,
        dtype: DType,
        plan_m: usize,
    ) -> bool {
        let rc = unsafe {
            (self.hal.gemm_float_rows)(
                self.raw.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut(),
                m as i64,
                n as i64,
                k as i64,
                dtype.gemm_code(),
                1.0,
                0.0,
                plan_m as i64,
            )
        };
        rc == 0
    }

    pub fn column_tile_gemm_code(&self, dtype: DType) -> i32 {
        if dtype == DType::BF16 && self.kind() == BackendKind::Cuda {
            9 // CUDA BF16 without split-K
        } else {
            dtype.gemm_code()
        }
    }

    /// Use the same floating-point plan code as `prewarm_gemm`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_float_plan_raw(
        &self,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        dtype_code: i32,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let rc = (self.hal.gemm_float)(
            self.raw.as_ptr(),
            a,
            b,
            bias,
            c,
            m as i64,
            n as i64,
            k as i64,
            dtype_code,
            alpha,
            beta,
        );
        if rc != 0 {
            bail!("dk_gemm_float failed ({rc}): m={m} n={n} k={k} dtype_code={dtype_code}");
        }
        Ok(())
    }

    /// Tensor-Core `C_f32[M, N] = alpha * (A_bf16[M, K] @ B_bf16[N, K]^T) + beta * C_f32[M, N]
    /// (+ bias_f32[N])`; `bias_f32` may be null.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_f32_raw(
        &self,
        a_bf16: *const c_void,
        b_bf16: *const c_void,
        bias_f32: *const f32,
        c_f32: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let rc = (self.hal.gemm_float)(
            self.raw.as_ptr(),
            a_bf16,
            b_bf16,
            bias_f32 as *const c_void,
            c_f32 as *mut c_void,
            m as i64,
            n as i64,
            k as i64,
            5,
            alpha,
            beta,
        );
        if rc != 0 {
            bail!("gemm_bf16_f32_raw failed ({rc}): m={m} n={n} k={k}");
        }
        Ok(())
    }

    /// `gemm_bf16_f32_raw` with `A` and `B` FP16, on a backend whose `multiplies_f16_into_f32`
    /// is true.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_f32_raw(
        &self,
        a_f16: *const c_void,
        b_f16: *const c_void,
        bias_f32: *const f32,
        c_f32: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let rc = (self.hal.gemm_float)(
            self.raw.as_ptr(),
            a_f16,
            b_f16,
            bias_f32 as *const c_void,
            c_f32 as *mut c_void,
            m as i64,
            n as i64,
            k as i64,
            8,
            alpha,
            beta,
        );
        if rc != 0 {
            bail!("gemm_f16_f32_raw failed ({rc}): m={m} n={n} k={k}");
        }
        Ok(())
    }

    /// Whether `gemm_f16_f32_raw` runs here.
    pub fn multiplies_f16_into_f32(&self) -> bool {
        self.kind == BackendKind::Cuda
    }

    /// `C_f32[M, N] = alpha * (A_f32[M, K] @ B_bf16[N, K]^T) + beta * C_f32[M, N] (+ bias_f32[N])`
    /// with nothing rounded, on a backend whose `multiplies_f32_by_bf16` is true. The others
    /// take `A` as two BF16 halves through `gemm_bf16_f32_raw`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f32_bf16w_raw(
        &self,
        a_f32: *const f32,
        b_bf16: *const c_void,
        bias_f32: *const f32,
        c_f32: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let rc = (self.hal.gemm_float)(
            self.raw.as_ptr(),
            a_f32 as *const c_void,
            b_bf16,
            bias_f32 as *const c_void,
            c_f32 as *mut c_void,
            m as i64,
            n as i64,
            k as i64,
            7,
            alpha,
            beta,
        );
        if rc != 0 {
            bail!("gemm_f32_bf16w_raw failed ({rc}): m={m} n={n} k={k}");
        }
        Ok(())
    }

    /// Whether `gemm_f32_bf16w_raw` runs here: a backend that widens every operand to FP32
    /// anyway reads an FP32 matrix as it is.
    pub fn multiplies_f32_by_bf16(&self) -> bool {
        self.kind == BackendKind::Cpu
    }

    /// Row-major `C_i32[M, N] = A_i8[M, K] @ B_i8[N, K]^T`.
    pub unsafe fn gemm_s8_s32_raw(
        &self,
        a: *const i8,
        b: *const i8,
        c: *mut i32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<()> {
        let rc = (self.hal.gemm_s8_s32)(self.raw.as_ptr(), a, b, c, m as i64, n as i64, k as i64);
        if rc != 0 {
            bail!(
                "dk_gemm_s8_s32 failed ({rc}): m={m} n={n} k={k}; device free {} MiB, backend holds {} MiB, capturing a graph: {}",
                self.free_hardware_vram_bytes() >> 20,
                self.allocated_vram_bytes() >> 20,
                self.is_capturing_graph()
            );
        }
        Ok(())
    }

    /// Row-major `C_bf16[M, N] = (A_fp8[M, K] * scale_a) @ (B_fp8[N, K] * scale_b)^T`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_fp8_bf16_raw(
        &self,
        a: *const c_void,
        b: *const c_void,
        d_scale_a: *const f32,
        d_scale_b: *const f32,
        bias: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let rc = (self.hal.gemm_fp8_bf16)(
            self.raw.as_ptr(),
            a,
            b,
            d_scale_a,
            d_scale_b,
            bias,
            c,
            m as i64,
            n as i64,
            k as i64,
            alpha,
            beta,
        );
        if rc != 0 {
            bail!("dk_gemm_fp8_bf16 failed ({rc}): m={m} n={n} k={k}");
        }
        Ok(())
    }

    /// Blackwell `MXFP8` (`CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0`) Tensor Core GEMM -> `BF16`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_mxfp8_bf16_raw(
        &self,
        a_fp8: *const c_void,
        b_fp8: *const c_void,
        d_scale_a_swiz: *const c_void,
        d_scale_b_swiz: *const c_void,
        bias: *const c_void,
        c_bf16: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let rc = (self.hal.gemm_mxfp8_bf16)(
            self.raw.as_ptr(),
            a_fp8,
            b_fp8,
            d_scale_a_swiz,
            d_scale_b_swiz,
            bias,
            c_bf16,
            m as i64,
            n as i64,
            k as i64,
            alpha,
            beta,
        );
        if rc != 0 {
            bail!("dk_gemm_mxfp8_bf16 unsupported or failed ({rc}): m={m} n={n} k={k}");
        }
        Ok(())
    }

    pub fn begin_graph_capture(&self) -> Result<()> {
        self.check_cancelled()?;
        self.bind_thread();
        let rc = unsafe { (self.hal.graph_begin_capture)(self.raw.as_ptr()) };
        if rc != 0 {
            bail!("dk_graph_begin_capture failed: {rc}");
        }
        self.capturing_graph.store(true, Ordering::Release);
        Ok(())
    }

    pub fn end_graph_capture(&self) -> Result<CudaGraph> {
        let mut exec: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { (self.hal.graph_end_capture)(self.raw.as_ptr(), &mut exec) };
        self.capturing_graph.store(false, Ordering::Release);
        if rc != 0 || exec.is_null() {
            bail!("dk_graph_end_capture failed: {rc}");
        }
        Ok(CudaGraph {
            hal: self.hal,
            cuda_ordinal: (self.kind == BackendKind::Cuda).then(|| self.device_ordinal() as i32),
            exec,
        })
    }

    /// First launch of a block graph while the pass still holds all captured addresses.
    /// Whole-step captures can outlive those holds and must not reclaim here.
    pub fn launch_new_block_graph(&self, graph: &CudaGraph) -> Result<()> {
        #[cfg(dk_has_cuda_hal)]
        if self.kind == BackendKind::Cuda {
            self.check_cancelled()?;
            extern "C" {
                fn dk_cuda_graph_upload(ctx: *mut RawCudaCtx, exec: *mut c_void) -> i32;
            }
            self.upload_block_graph(|| unsafe {
                dk_cuda_graph_upload(self.raw.as_ptr(), graph.exec)
            })?;
        }
        self.launch_graph(graph)
    }

    #[cfg(any(dk_has_cuda_hal, test))]
    fn upload_block_graph(&self, mut upload: impl FnMut() -> i32) -> Result<()> {
        // Upload submits no kernels. Only it can be retried without executing twice.
        // Every communication rank holds an exportable sequence buffer. Reclaim can
        // synchronize a stream waiting for another rank, so skip it in that case.
        let mut rc = upload();
        if rc == -2 && self.pool.stats().held_for(PoolUse::Exportable) == 0 {
            // CUDA does not report the allocation size. Ask for one pool page.
            let freed = self
                .pool
                .reclaim(self.pool.page_bytes(self), false, None)
                .map_err(|e| e.context("reclaim after CUDA graph upload ran out of memory"))?;
            if freed > 0 {
                rc = upload();
            }
        }
        if rc != 0 {
            bail!("dk_cuda_graph_upload failed: {rc}");
        }
        Ok(())
    }

    pub fn launch_graph(&self, graph: &CudaGraph) -> Result<()> {
        self.check_cancelled()?;
        self.bind_thread();
        let rc = unsafe { (self.hal.graph_launch)(self.raw.as_ptr(), graph.exec) };
        if rc != 0 {
            bail!("dk_graph_launch failed: {rc}");
        }
        Ok(())
    }
}

impl ComputeBackend for CudaBackend {
    fn kind(&self) -> BackendKind {
        self.kind
    }

    fn vram_budget_bytes(&self) -> usize {
        unsafe { (self.hal.budget_bytes)(self.raw.as_ptr()) }
    }

    fn allocated_vram_bytes(&self) -> usize {
        unsafe { (self.hal.allocated_bytes)(self.raw.as_ptr()) }
    }

    fn peak_vram_bytes(&self) -> usize {
        unsafe { (self.hal.peak_bytes)(self.raw.as_ptr()) }
    }

    fn hardware_used_delta_bytes(&self) -> usize {
        unsafe { (self.hal.nvml_delta_bytes)(self.raw.as_ptr()) }
    }

    fn reset_peak_stats(&self) {
        unsafe { (self.hal.reset_peak)(self.raw.as_ptr()) }
    }

    fn sync_all(&self) -> Result<()> {
        // A DMA failure does not cancel pending compute-stream transfers.
        self.sync_dma().and(self.sync_compute())
    }

    fn max_single_alloc_bytes(&self) -> usize {
        unsafe { (self.hal.max_single_alloc_bytes)(self.raw.as_ptr()) }
    }
}

/// Address space reserved for a backend's kernel workspace.
const KERNEL_WORKSPACE_RANGE: usize = 4 << 30;

/// See `CudaBackend::kernel_workspace`.
struct KernelWorkspace {
    base: *mut c_void,
    mapped: usize,
    /// Offset, length, and pool handle of each mapped span.
    spans: Vec<(usize, usize, u64)>,
}

impl Default for KernelWorkspace {
    fn default() -> Self {
        Self {
            base: std::ptr::null_mut(),
            mapped: 0,
            spans: Vec::new(),
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        self.bind_thread();
        let _ = self.sync_all();
        if let Some(mut span) = self.library_workspace.lock().unwrap().take() {
            self.pool.free(self, &mut span);
        }
        let ws = std::mem::take(&mut *self.kernel_workspace.lock().unwrap());
        for (at, bytes, handle) in ws.spans {
            let ptr = unsafe { (ws.base as *mut u8).add(at) } as *mut c_void;
            self.pool.unmap(self, ptr, bytes, handle, PoolUse::Library);
        }
        if !ws.base.is_null() {
            self.pool.free_range(self, ws.base, KERNEL_WORKSPACE_RANGE);
        }
        self.pool.release_spares(self);
        unsafe { (self.hal.destroy)(self.raw.as_ptr()) };
        // A full release must not advertise an empty pool while the OS still
        // holds queued weight pages. Keep ordinary model swaps asynchronous.
        if HostRamPool::global().held_bytes() == 0 {
            unsafe { (self.hal.host_decommit_flush)() };
        }
    }
}

#[inline]
fn bind_cuda_ordinal_if_some(hal: &HalDriverVtable, ord: Option<i32>) {
    if let Some(d) = ord {
        unsafe { (hal.bind_ordinal)(d) };
    }
}

pub struct CudaGraph {
    hal: &'static HalDriverVtable,
    cuda_ordinal: Option<i32>,
    exec: *mut c_void,
}

unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        bind_cuda_ordinal_if_some(self.hal, self.cuda_ordinal);
        unsafe { (self.hal.graph_destroy)(self.exec) };
    }
}

pub struct GpuEvent {
    hal: &'static HalDriverVtable,
    cuda_ordinal: Option<i32>,
    ev: *mut c_void,
}

unsafe impl Send for GpuEvent {}
unsafe impl Sync for GpuEvent {}

impl GpuEvent {
    pub fn new() -> Result<Self> {
        let hal = active_hal_vtable();
        let mut ev = std::ptr::null_mut();
        let rc = unsafe { (hal.event_create)(&mut ev) };
        if rc != 0 || ev.is_null() {
            bail!("dk_event_create failed");
        }
        Ok(Self {
            hal,
            cuda_ordinal: None,
            ev,
        })
    }

    pub fn new_on(backend: &CudaBackend) -> Result<Self> {
        let hal = backend.hal;
        let mut ev = std::ptr::null_mut();
        let rc = unsafe { (hal.event_create_on_ctx)(backend.raw.as_ptr(), &mut ev) };
        if rc != 0 || ev.is_null() {
            bail!("dk_event_create_on_ctx failed on device {}", backend.device_ordinal());
        }
        Ok(Self {
            hal,
            cuda_ordinal: (backend.kind == BackendKind::Cuda)
                .then(|| backend.device_ordinal() as i32),
            ev,
        })
    }

    #[inline]
    fn bind_ctx(&self) {
        bind_cuda_ordinal_if_some(self.hal, self.cuda_ordinal);
    }

    pub fn record(&self, stream: *mut c_void) -> Result<()> {
        self.bind_ctx();
        let rc = unsafe { (self.hal.event_record)(self.ev, stream) };
        if rc != 0 {
            bail!("dk_event_record failed");
        }
        Ok(())
    }

    pub fn wait_on(&self, stream: *mut c_void) -> Result<()> {
        self.bind_ctx();
        let rc = unsafe { (self.hal.stream_wait_event)(stream, self.ev) };
        if rc != 0 {
            bail!("dk_stream_wait_event failed");
        }
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        self.bind_ctx();
        let rc = unsafe { (self.hal.event_sync)(self.ev) };
        if rc != 0 {
            bail!("dk_event_sync failed");
        }
        Ok(())
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        self.bind_ctx();
        unsafe { (self.hal.event_destroy)(self.ev) };
    }
}

/// Device memory at one address, taken from the device's pool and returned to the driver
/// on drop.
pub struct VmmAllocation {
    backend: Arc<CudaBackend>,
    ptr: *mut c_void,
    req_bytes: usize,
    mapped_bytes: usize,
    span: PoolSpan,
    failed_wait: bool,
}

unsafe impl Send for VmmAllocation {}
unsafe impl Sync for VmmAllocation {}

impl VmmAllocation {
    pub fn alloc(backend: &Arc<CudaBackend>, bytes: usize) -> Result<Self> {
        Self::alloc_for(backend, bytes, PoolUse::Unclassified)
    }

    /// An allocation that holds nothing, for an owner that maps it later.
    pub(crate) fn unmapped(backend: &Arc<CudaBackend>, usage: PoolUse) -> Self {
        Self {
            backend: Arc::clone(backend),
            ptr: std::ptr::null_mut(),
            req_bytes: 0,
            mapped_bytes: 0,
            span: PoolSpan::empty(usage),
            failed_wait: false,
        }
    }

    #[inline]
    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    /// Allocates `bytes` that the pool counts under `usage`.
    pub fn alloc_for(backend: &Arc<CudaBackend>, bytes: usize, usage: PoolUse) -> Result<Self> {
        let span = backend.pool.alloc(backend, bytes, usage)?;
        Ok(Self::of_span(backend, bytes, span))
    }

    /// `alloc_for` for a caller that has another way to run when the device has no room:
    /// see `PhysicalVmmPool::alloc_if_room`.
    pub(crate) fn alloc_if_room(
        backend: &Arc<CudaBackend>,
        bytes: usize,
        usage: PoolUse,
    ) -> Result<Self> {
        let span = backend.pool.alloc_if_room(backend, bytes, usage)?;
        Ok(Self::of_span(backend, bytes, span))
    }

    fn of_span(backend: &Arc<CudaBackend>, bytes: usize, span: PoolSpan) -> Self {
        let mapped = span.mapped_bytes;
        let live = backend.vmm_live.fetch_add(mapped, Ordering::Relaxed) + mapped;
        backend.vmm_high.fetch_max(live, Ordering::Relaxed);
        Self {
            backend: Arc::clone(backend),
            ptr: span.ptr,
            req_bytes: bytes,
            mapped_bytes: mapped,
            span,
            failed_wait: false,
        }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn ptr_offset(&self, byte_offset: usize) -> *mut c_void {
        assert!(
            byte_offset <= self.mapped_bytes,
            "ptr_offset {byte_offset} exceeds mapped_bytes {}",
            self.mapped_bytes
        );
        unsafe { (self.ptr as *mut u8).add(byte_offset) as *mut c_void }
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.req_bytes
    }

    #[inline]
    pub fn mapped_bytes(&self) -> usize {
        self.mapped_bytes
    }

    pub fn zero_async(&self, stream: *mut c_void) -> Result<()> {
        self.backend.bind_thread();
        let rc = unsafe { (self.backend.hal.memset_async)(self.ptr, 0, self.req_bytes, stream) };
        if rc != 0 {
            bail!("dk_memset_async failed");
        }
        Ok(())
    }

    pub fn copy_from_host_async(&self, dst_offset: usize, src: &[u8], stream: *mut c_void) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        assert!(dst_offset + src.len() <= self.mapped_bytes);
        self.backend.bind_thread();
        let rc = unsafe {
            (self.backend.hal.memcpy_h2d_async)(
                self.ptr_offset(dst_offset),
                src.as_ptr() as *const c_void,
                src.len(),
                stream,
            )
        };
        if rc != 0 {
            bail!("dk_memcpy_h2d_async failed");
        }
        Ok(())
    }

    pub fn copy_to_host_async(&self, src_offset: usize, dst: &mut [u8], stream: *mut c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        assert!(src_offset + dst.len() <= self.mapped_bytes);
        self.backend.bind_thread();
        let rc = unsafe {
            (self.backend.hal.memcpy_d2h_async)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr_offset(src_offset),
                dst.len(),
                stream,
            )
        };
        if rc != 0 {
            bail!("dk_memcpy_d2h_async failed");
        }
        Ok(())
    }

    pub fn copy_to_host_sync(&self, src_offset: usize, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        assert!(src_offset + dst.len() <= self.mapped_bytes);
        self.backend.bind_thread();
        let stream = self.backend.compute_stream();
        let rc = unsafe {
            (self.backend.hal.memcpy_d2h_async)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr_offset(src_offset),
                dst.len(),
                stream,
            )
        };
        if rc != 0 {
            bail!("dk_memcpy_d2h_async failed");
        }
        self.backend.sync_compute()
    }

    pub fn upload_slice<T: bytemuck::Pod>(&self, dst_offset: usize, data: &[T], stream: *mut c_void) -> Result<()> {
        self.copy_from_host_async(dst_offset, bytemuck::cast_slice(data), stream)
    }

    pub fn download_vec<T: bytemuck::Pod + Clone>(&self, src_offset: usize, count: usize) -> Result<Vec<T>> {
        let mut out = vec![T::zeroed(); count];
        self.copy_to_host_sync(src_offset, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }
    #[inline]
    pub fn is_unmapped(&self) -> bool {
        self.ptr.is_null() || self.mapped_bytes == 0
    }

    /// Grants `CU_MEM_ACCESS_FLAGS_PROT_READWRITE` to all peer devices registered in `self.backend`'s P2P clique.
    pub fn grant_peer_access(&self) -> Result<()> {
        if self.is_unmapped() {
            return Ok(());
        }
        let rc = unsafe {
            (self.backend.hal.vmm_grant_peers)(
                self.backend.raw.as_ptr(),
                self.ptr,
                self.mapped_bytes,
            )
        };
        if rc != 0 {
            bail!("dk_vmm_grant_peers failed");
        }
        Ok(())
    }

    /// Returns the memory to the device now; returns the bytes freed.
    pub fn unmap(&mut self) -> usize {
        if self.ptr.is_null() || self.mapped_bytes == 0 {
            return 0;
        }
        let freed = self.mapped_bytes;
        self.backend.vmm_live.fetch_sub(freed, Ordering::Relaxed);
        self.backend.pool.free(&self.backend, &mut self.span);
        self.ptr = std::ptr::null_mut();
        self.mapped_bytes = 0;
        freed
    }
}

impl Drop for VmmAllocation {
    fn drop(&mut self) {
        if self.failed_wait && !self.is_unmapped() && self.backend.sync_all().is_err() {
            // Queued work may still use the mapping. Keep its context alive too.
            std::mem::forget(Arc::clone(&self.backend));
            return;
        }
        self.unmap();
    }
}

/// Device memory mapped twice back to back, so a run of up to `len_bytes()` that starts at any
/// position is contiguous in address space even where it wraps past the end.
///
/// Data streamed through it in order needs only as much memory as the longest run plus what
/// is written ahead, where separate buffers need the longest run for each.
pub struct VmmRing {
    backend: Arc<CudaBackend>,
    base: *mut c_void,
    page_bytes: usize,
    pages: usize,
    /// Handle of each page mapped so far.
    handles: Vec<u64>,
    /// Pages mapped a second time above the ring's end; they follow `handles` in order.
    aliased: usize,
}

unsafe impl Send for VmmRing {}
unsafe impl Sync for VmmRing {}

impl VmmRing {
    /// Allocates `bytes` rounded up to whole pages of `page_bytes`, a multiple of the device's
    /// mapping granularity. Fails when the device refuses the memory or a second mapping.
    pub fn alloc(backend: &Arc<CudaBackend>, bytes: usize, page_bytes: usize) -> Result<Self> {
        let gran = backend.vmm_granularity();
        if page_bytes == 0 || page_bytes % gran != 0 {
            bail!("page size {page_bytes} is not a multiple of the mapping granularity {gran}");
        }
        let pages = bytes.div_ceil(page_bytes).max(1);
        let len = pages * page_bytes;
        let pool = Arc::clone(&backend.pool);
        let _request = pool.request_with_page(backend, len, page_bytes);
        let base = pool.reserve_range(backend, 2 * len)?;
        let mut ring = Self {
            backend: Arc::clone(backend),
            base,
            page_bytes,
            pages,
            handles: Vec::with_capacity(pages),
            aliased: 0,
        };
        for i in 0..pages {
            let at = unsafe { (base as *mut u8).add(i * page_bytes) as *mut c_void };
            let handle = pool
                .map_new(backend, at, page_bytes, PoolUse::WeightRing)
                .map_err(|e| {
                    // The cause stays what it is: a caller tells a device with no room
                    // (`DeviceMemoryRefused`) from a call that failed.
                    e.context(format!(
                        "a {:.0} MiB ring was refused at page {i} of {pages}",
                        len as f64 / (1024.0 * 1024.0)
                    ))
                })?;
            ring.handles.push(handle);
        }
        for i in 0..pages {
            let at = unsafe { (base as *mut u8).add(len + i * page_bytes) as *mut c_void };
            pool.map_alias(backend, at, page_bytes, ring.handles[i])?;
            ring.aliased += 1;
        }
        Ok(ring)
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.pages * self.page_bytes
    }

    #[inline]
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// The address of ring position `pos`, taken modulo the ring's length; `len_bytes()` bytes
    /// from it are contiguous.
    #[inline]
    pub fn ptr_at(&self, pos: usize) -> *mut c_void {
        unsafe { (self.base as *mut u8).add(pos % self.len_bytes()) as *mut c_void }
    }

    /// Queues a copy of `src` to ring position `pos` on `stream`. `pinned` says `src` is
    /// page-locked and registered with the device; it must then stay alive until `stream` has
    /// run the copy.
    pub fn copy_from_host(
        &self,
        pos: usize,
        src: &[u8],
        stream: *mut c_void,
        pinned: bool,
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        assert!(src.len() <= self.len_bytes());
        self.backend.bind_thread();
        let rc = unsafe {
            if pinned {
                (self.backend.hal.memcpy_h2d_async)(
                    self.ptr_at(pos),
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream,
                )
            } else {
                (self.backend.hal.memcpy_h2d_staged)(
                    self.backend.raw.as_ptr(),
                    self.ptr_at(pos),
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream,
                )
            }
        };
        if rc != 0 {
            bail!("copying {} bytes to the device failed: {rc}", src.len());
        }
        Ok(())
    }
}

impl Drop for VmmRing {
    fn drop(&mut self) {
        let len = self.len_bytes();
        let pool = &self.backend.pool;
        for i in 0..self.aliased {
            let at = unsafe { (self.base as *mut u8).add(len + i * self.page_bytes) as *mut c_void };
            pool.unmap_alias(&self.backend, at, self.page_bytes);
        }
        for (i, &handle) in self.handles.iter().enumerate() {
            let at = unsafe { (self.base as *mut u8).add(i * self.page_bytes) as *mut c_void };
            pool.unmap(&self.backend, at, self.page_bytes, handle, PoolUse::WeightRing);
        }
        pool.free_range(&self.backend, self.base, 2 * len);
    }
}

/// A reserved device address range whose spans are given physical memory one at a time, so
/// data placed at an offset keeps its address whether or not it is on the device.
///
/// The caller makes sure no queued device work still reads a span before unmapping it, and
/// unmaps what it mapped; dropping the range unmaps the rest.
pub struct VmmSpanRange {
    backend: Arc<CudaBackend>,
    base: *mut c_void,
    len: usize,
    /// Offset, length, and handle of each mapped span.
    spans: Vec<(usize, usize, u64)>,
    /// Offset and length of each ring page mapped into the range by `map_ring_pages`.
    ring_pages: Vec<(usize, usize)>,
    retain_on_drop: bool,
}

unsafe impl Send for VmmSpanRange {}
unsafe impl Sync for VmmSpanRange {}

impl VmmSpanRange {
    /// Reserves `total_bytes` rounded up to the device's mapping granularity. Holds no memory.
    pub fn reserve(backend: &Arc<CudaBackend>, total_bytes: usize) -> Result<Self> {
        let gran = backend.vmm_granularity().max(1);
        let len = total_bytes.max(1).div_ceil(gran) * gran;
        let base = backend.pool.reserve_range(backend, len)?;
        Ok(Self {
            backend: Arc::clone(backend),
            base,
            len,
            spans: Vec::new(),
            ring_pages: Vec::new(),
            retain_on_drop: false,
        })
    }

    /// A final stream wait failed. Keep the address, its backing pages and any
    /// aliased ring alive for the process rather than freeing memory still in use.
    pub fn retain_after_failed_wait(&mut self, ring: Option<VmmRing>) {
        self.retain_on_drop = true;
        std::mem::forget(ring);
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.len
    }

    /// The address of `byte_offset`, valid for device work only while a span covers it.
    #[inline]
    pub fn ptr_offset(&self, byte_offset: usize) -> *mut c_void {
        assert!(byte_offset <= self.len);
        unsafe { (self.base as *mut u8).add(byte_offset) as *mut c_void }
    }

    /// Bytes of physical memory mapped into the range.
    pub fn mapped_bytes(&self) -> usize {
        self.spans.iter().map(|s| s.1).sum()
    }

    pub fn is_mapped(&self, offset: usize) -> bool {
        self.spans.iter().any(|s| s.0 == offset)
    }

    /// Gives the span at `offset` new physical memory. `offset` and `bytes` are multiples of
    /// the mapping granularity and the span overlaps no mapped span.
    pub fn map(&mut self, offset: usize, bytes: usize) -> Result<()> {
        assert!(offset + bytes <= self.len);
        assert!(self
            .spans
            .iter()
            .all(|s| offset + bytes <= s.0 || s.0 + s.1 <= offset));
        let handle = self.backend.pool.map_new(
            &self.backend,
            self.ptr_offset(offset),
            bytes,
            PoolUse::Weights,
        )?;
        self.spans.push((offset, bytes, handle));
        Ok(())
    }

    /// Returns the memory of the span mapped at `offset` to the driver; returns the bytes
    /// freed, `0` when no span starts there.
    pub fn unmap(&mut self, offset: usize) -> usize {
        let Some(at) = self.spans.iter().position(|s| s.0 == offset) else {
            return 0;
        };
        let (_, bytes, handle) = self.spans.swap_remove(at);
        self.backend.pool.unmap(
            &self.backend,
            self.ptr_offset(offset),
            bytes,
            handle,
            PoolUse::Weights,
        );
        bytes
    }

    pub fn unmap_all(&mut self) -> usize {
        let offsets: Vec<usize> = self.spans.iter().map(|s| s.0).collect();
        offsets.into_iter().map(|o| self.unmap(o)).sum()
    }

    /// Maps `count` pages of `ring`, from page `first_page` on and wrapping at its end, a
    /// further time at `offset`. They hold no memory of their own: what is copied into the
    /// ring is read here too. `unmap_ring_pages` must run before `ring` is dropped.
    pub fn map_ring_pages(
        &mut self,
        offset: usize,
        ring: &VmmRing,
        first_page: usize,
        count: usize,
    ) -> Result<()> {
        let page = ring.page_bytes;
        assert!(offset + count * page <= self.len);
        for j in 0..count {
            let at = offset + j * page;
            let handle = ring.handles[(first_page + j) % ring.pages];
            self.backend
                .pool
                .map_alias(&self.backend, self.ptr_offset(at), page, handle)?;
            self.ring_pages.push((at, page));
        }
        Ok(())
    }

    /// Removes every mapping `map_ring_pages` made. The caller makes sure no queued device
    /// work still reads through them.
    pub fn unmap_ring_pages(&mut self) {
        for (at, bytes) in std::mem::take(&mut self.ring_pages) {
            self.backend
                .pool
                .unmap_alias(&self.backend, self.ptr_offset(at), bytes);
        }
    }

    /// Panics unless spans and ring pages cover `offset..offset + len` without a gap.
    fn assert_mapped(&self, offset: usize, len: usize) {
        let end = offset + len;
        let mut pos = offset;
        while pos < end {
            let next = self
                .spans
                .iter()
                .map(|s| (s.0, s.1))
                .chain(self.ring_pages.iter().copied())
                .find(|&(o, l)| o <= pos && pos < o + l)
                .map(|(o, l)| o + l);
            pos = next.expect("copy reaches device addresses with no memory behind them");
        }
    }

    /// Queues a copy of `src` to `dst_offset` on `stream`; mapped memory must cover it.
    /// `pinned` says `src` is page-locked and registered with the device, which lets the copy
    /// run without a staging buffer; `src` must then stay alive until `stream` has run it.
    pub fn copy_from_host(
        &self,
        dst_offset: usize,
        src: &[u8],
        stream: *mut c_void,
        pinned: bool,
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        self.assert_mapped(dst_offset, src.len());
        self.backend.bind_thread();
        let rc = unsafe {
            if pinned {
                (self.backend.hal.memcpy_h2d_async)(
                    self.ptr_offset(dst_offset),
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream,
                )
            } else {
                (self.backend.hal.memcpy_h2d_staged)(
                    self.backend.raw.as_ptr(),
                    self.ptr_offset(dst_offset),
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream,
                )
            }
        };
        if rc != 0 {
            bail!("copying {} bytes to the device failed: {rc}", src.len());
        }
        Ok(())
    }

    /// Queues a copy of bytes `src_offset..src_offset + dst.len()` to `dst` on `stream`;
    /// mapped memory must cover them. With `pinned`, `dst` must stay alive and untouched until
    /// `stream` has run the copy.
    pub fn copy_to_host(
        &self,
        src_offset: usize,
        dst: &mut [u8],
        stream: *mut c_void,
        pinned: bool,
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.assert_mapped(src_offset, dst.len());
        self.backend.bind_thread();
        let rc = unsafe {
            if pinned {
                (self.backend.hal.memcpy_d2h_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr_offset(src_offset),
                    dst.len(),
                    stream,
                )
            } else {
                (self.backend.hal.memcpy_d2h_staged)(
                    self.backend.raw.as_ptr(),
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr_offset(src_offset),
                    dst.len(),
                    stream,
                )
            }
        };
        if rc != 0 {
            bail!("copying {} bytes from the device failed: {rc}", dst.len());
        }
        Ok(())
    }
}

impl Drop for VmmSpanRange {
    fn drop(&mut self) {
        if self.retain_on_drop {
            std::mem::forget(Arc::clone(&self.backend));
            return;
        }
        self.unmap_ring_pages();
        self.unmap_all();
        self.backend.pool.free_range(&self.backend, self.base, self.len);
    }
}

enum PinnedBacking {
    CudaHostAlloc,
    HugeMmap {
        mapped_bytes: usize,
        /// `PAGEABLE`, `PAGE_LOCKED`, or `PAGE_LOCK_CHANGING` while one caller has the
        /// driver lock or unlock the pages.
        page_lock: AtomicU8,
    },
}

const PAGEABLE: u8 = 0;
const PAGE_LOCK_CHANGING: u8 = 1;
const PAGE_LOCKED: u8 = 2;

/// What a driver's `host_register_pinned` answers when its quota of page-locked host memory
/// has no room for the buffer.
const HOST_PAGE_LOCK_OVER_QUOTA: i32 = -106;

/// How a request to page-lock a host buffer for the device went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostPageLock {
    /// The buffer is page-locked, by this request or before it.
    Locked,
    /// The quota of page-locked host memory has no room for the buffer. Memory that others
    /// unlock makes room.
    OverQuota,
    /// Another caller is having the buffer page-locked or unlocked now. Nothing was asked
    /// of the quota or of the driver.
    Contended,
    /// The driver did not lock the pages, for a reason that is not the quota: its answer.
    Refused(i32),
}

/// One caller's hold on a pageable buffer while it has the driver page-lock it
/// (`PinnedHostBuffer::begin_page_lock`). Until `finish` has locked the pages the buffer
/// reads as pageable, and no other caller locks or unlocks it. Dropped without `finish`,
/// or when the driver does not lock the pages, the buffer is left pageable.
pub struct PageLockClaim<'a> {
    buf: &'a PinnedHostBuffer,
    page_lock: &'a AtomicU8,
    mapped_bytes: usize,
}

impl PageLockClaim<'_> {
    /// Has the driver lock the pages. Returns without waiting for any other caller.
    pub fn finish(self) -> HostPageLock {
        let rc = unsafe {
            (self.buf.hal.host_register_pinned)(self.buf.ptr as *mut c_void, self.mapped_bytes)
        };
        match rc {
            0 => {
                self.page_lock.store(PAGE_LOCKED, Ordering::Release);
                std::mem::forget(self);
                HostPageLock::Locked
            }
            HOST_PAGE_LOCK_OVER_QUOTA => HostPageLock::OverQuota,
            rc => HostPageLock::Refused(rc),
        }
    }
}

impl Drop for PageLockClaim<'_> {
    fn drop(&mut self) {
        self.page_lock.store(PAGEABLE, Ordering::Release);
    }
}

/// Flushes any background OS host-RAM page decommit jobs (`VirtualFree` / `munmap`) queued by
/// dropped `HugeMmap` host buffers so immediate OS `MemAvailable` / `VmRSS` reads are exact.
#[inline]
pub fn flush_async_host_decommits() {
    unsafe { (active_hal_vtable().host_decommit_flush)() };
}

/// Page-locked host buffer (`cudaHostAllocPortable` or 2 MiB `MADV_HUGEPAGE` + `cudaHostRegisterPortable`) for full-speed async PCIe DMA.
pub struct PinnedHostBuffer {
    hal: &'static HalDriverVtable,
    ptr: *mut u8,
    len: usize,
    backing: PinnedBacking,
}

unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    /// Large CUDA registrations cover the entire huge-page mapping.
    pub fn allocation_bytes(bytes: usize) -> usize {
        if bytes >= Self::TOUCH_THEN_REGISTER_BYTES {
            bytes.next_multiple_of(2 << 20)
        } else {
            bytes.max(64)
        }
    }

    pub fn alloc(bytes: usize) -> Result<Self> {
        Self::alloc_on(bytes, false)
    }

    /// `alloc` for the staging a transfer passes through, which is made while the transfer
    /// waits for it and is dropped or overwritten after it. A large one is put on ordinary
    /// pages before it is first written (`use_ordinary_pages`): the system has those to
    /// hand, where every thread that first writes a huge page it lacks compacts and
    /// reclaims memory for it, anew for each such buffer. On Linux; elsewhere as `alloc`.
    pub fn alloc_staging(bytes: usize) -> Result<Self> {
        Self::alloc_on(bytes, true)
    }

    fn alloc_on(bytes: usize, ordinary_pages: bool) -> Result<Self> {
        // The driver's page-locked allocator takes about a third of a second for 650 MiB.
        // Pages touched on several cores and then registered are ready in a tenth of that.
        if bytes >= Self::TOUCH_THEN_REGISTER_BYTES {
            if let Ok(mut buf) = Self::alloc_huge_unpinned(bytes) {
                if ordinary_pages {
                    buf.use_ordinary_pages();
                }
                buf.touch_on_every_core();
                if buf.register_cuda().is_ok() {
                    return Ok(buf);
                }
            }
        }
        let hal = active_hal_vtable();
        let alloc_len = bytes.max(64);
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { (hal.host_alloc_pinned)(alloc_len, &mut ptr) };
        if rc != 0 || ptr.is_null() {
            bail!("dk_host_alloc_pinned({alloc_len}) failed");
        }
        Ok(Self {
            hal,
            ptr: ptr as *mut u8,
            len: bytes,
            backing: PinnedBacking::CudaHostAlloc,
        })
    }

    const TOUCH_THEN_REGISTER_BYTES: usize = 64 << 20;

    /// Faults the buffer's pages in from several threads; registering untouched memory
    /// faults it in on one.
    pub fn touch_on_every_core(&mut self) {
        const PIECE: usize = 32 << 20;
        let threads = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(16)
            .min(self.len.div_ceil(PIECE))
            .max(1);
        let per = self.len.div_ceil(threads);
        let base = self.ptr as usize;
        let len = self.len;
        std::thread::scope(|scope| {
            for t in 0..threads {
                scope.spawn(move || {
                    let end = ((t + 1) * per).min(len);
                    let mut at = t * per;
                    while at < end {
                        unsafe { std::ptr::write_volatile((base + at) as *mut u8, 0) };
                        at += 4096;
                    }
                });
            }
        });
    }

    /// Host bytes to count for a buffer before `alloc_huge_unpinned(bytes)` maps it: the
    /// most any driver in this process maps for it. A buffer is mapped by the driver its
    /// thread is bound to when it is made, which is not known when a load is planned, so
    /// the figure is the same on every thread and never less than the buffer comes to.
    /// Nothing is mapped, no device is asked and the calling thread is bound to nothing
    /// to find out.
    ///
    /// The CPU device and the Vulkan driver answer by the rule their allocators share
    /// with this, a Vulkan driver loaded from a library included. Every other hardware
    /// driver maps whole 2 MiB pages. The figure is exact for a process whose drivers map
    /// alike: one with the CPU device alone, and any on Linux without Vulkan.
    pub fn huge_unpinned_bytes(bytes: usize) -> usize {
        let bytes = bytes.max(4096);
        let mut most = cpu::host_huge_mapped_bytes(bytes);
        for kind in [
            BackendKind::Cuda,
            BackendKind::Rocm,
            BackendKind::Metal,
            BackendKind::Xpu,
            BackendKind::Vulkan,
        ] {
            if !has_compiled_hal_driver(kind) {
                continue;
            }
            most = most.max(match kind {
                BackendKind::Vulkan => vulkan_host_huge_mapped_bytes(bytes),
                _ => bytes.next_multiple_of(2 << 20),
            });
        }
        most
    }

    /// Reserves a 2 MiB `MADV_HUGEPAGE` anonymous host region without faulting or pinning yet,
    /// so Rayon threads can fault 2 MiB pages in parallel while writing weights before `register_cuda()`.
    pub fn alloc_huge_unpinned(bytes: usize) -> Result<Self> {
        let hal = active_hal_vtable();
        let mut ptr = std::ptr::null_mut();
        let mut mapped = 0usize;
        let rc = unsafe { (hal.host_alloc_huge_unpinned)(bytes.max(4096), &mut ptr, &mut mapped) };
        if rc != 0 || ptr.is_null() || mapped == 0 {
            bail!("dk_host_alloc_huge_unpinned({bytes}) failed");
        }
        Ok(Self {
            hal,
            ptr: ptr as *mut u8,
            len: bytes,
            backing: PinnedBacking::HugeMmap {
                mapped_bytes: mapped,
                page_lock: AtomicU8::new(PAGEABLE),
            },
        })
    }

    /// Gives the pages past the first `used` bytes back to the system, for a buffer sized
    /// for the most its content could come to. The bytes given back read as zero. A huge
    /// page counts whole once any of it is written, so without this a buffer holds up to
    /// one huge page more than its content. Linux only, and only for memory this buffer
    /// mapped itself and has not page-locked.
    pub fn give_back_unused(&mut self, used: usize) {
        #[cfg(target_os = "linux")]
        if let PinnedBacking::HugeMmap {
            mapped_bytes,
            page_lock,
        } = &self.backing
        {
            const PAGE: usize = 4096;
            let from = (self.ptr as usize + used).div_ceil(PAGE) * PAGE;
            let to = (self.ptr as usize + *mapped_bytes) / PAGE * PAGE;
            if page_lock.load(Ordering::Acquire) == PAGEABLE && from < to {
                extern "C" {
                    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
                }
                const MADV_DONTNEED: i32 = 4;
                unsafe {
                    madvise(from as *mut c_void, to - from, MADV_DONTNEED);
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = used;
    }

    /// Has an `alloc_huge_unpinned` buffer that is not yet touched backed by ordinary pages.
    /// A buffer on huge pages is page-locked faster when the system has them to hand
    /// (`0.2 s` for `4.3 GiB`) and several times slower when it does not (`1.7` to `3.3 s`,
    /// three times in seven); on ordinary pages it took `0.46` to `0.73 s` six times in six.
    /// For a buffer made while something waits for it. Linux only; elsewhere it does nothing.
    pub fn use_ordinary_pages(&mut self) {
        #[cfg(target_os = "linux")]
        if let PinnedBacking::HugeMmap {
            mapped_bytes,
            page_lock,
        } = &self.backing
        {
            if page_lock.load(Ordering::Acquire) == PAGEABLE {
                extern "C" {
                    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
                }
                const MADV_NOHUGEPAGE: i32 = 15;
                unsafe {
                    madvise(self.ptr as *mut c_void, *mapped_bytes, MADV_NOHUGEPAGE);
                }
            }
        }
    }

    /// Registers an `alloc_huge_unpinned` buffer with the owning HAL driver after parallel population.
    pub fn register_cuda(&mut self) -> Result<()> {
        self.register_shared()
    }

    /// Registers an `alloc_huge_unpinned` buffer through a shared reference. An error says
    /// the buffer is not page-locked; the claim `begin_page_lock` gives says why.
    pub fn register_shared(&self) -> Result<()> {
        let mapped_bytes = self.host_mapped_bytes();
        match self.page_lock() {
            HostPageLock::Locked => Ok(()),
            HostPageLock::OverQuota => bail!(
                "dk_host_register_pinned({mapped_bytes}) refused (rc={HOST_PAGE_LOCK_OVER_QUOTA})"
            ),
            HostPageLock::Refused(rc) => {
                bail!("dk_host_register_pinned({mapped_bytes}) refused (rc={rc})")
            }
            HostPageLock::Contended => bail!(
                "a host buffer of {mapped_bytes} bytes is being page-locked or unlocked by another caller"
            ),
        }
    }

    /// Has the driver page-lock an `alloc_huge_unpinned` buffer, and says how that went.
    /// Callers may ask for the same buffer at once: one of them asks the driver, and the
    /// others are told `Contended` without waiting.
    fn page_lock(&self) -> HostPageLock {
        match self.begin_page_lock() {
            Ok(claim) => claim.finish(),
            Err(as_it_is) => as_it_is,
        }
    }

    /// Claims a pageable buffer for one caller to have page-locked, without asking the
    /// driver yet: `finish` on the claim does. `Err(Locked)` for a buffer that is
    /// page-locked already and `Err(Contended)` for one another caller has claimed or is
    /// having unlocked. Never waits.
    pub fn begin_page_lock(&self) -> std::result::Result<PageLockClaim<'_>, HostPageLock> {
        let PinnedBacking::HugeMmap {
            mapped_bytes,
            page_lock,
        } = &self.backing
        else {
            return Err(HostPageLock::Locked);
        };
        match page_lock.compare_exchange(
            PAGEABLE,
            PAGE_LOCK_CHANGING,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(PageLockClaim {
                buf: self,
                page_lock,
                mapped_bytes: *mapped_bytes,
            }),
            Err(PAGE_LOCKED) => Err(HostPageLock::Locked),
            Err(_) => Err(HostPageLock::Contended),
        }
    }

    /// Best-effort CUDA host registration: returns `true` when direct pinned DMA is active, or `false`
    /// when Windows/WSL2 WDDM NonLocal aperture or `RLIMIT_MEMLOCK` quota was reached (in which case
    /// `copy_to_vmm` / `copy_from_vmm` stream seamlessly through the `2 x 32 MiB` pinned DMA staging ring).
    #[inline]
    pub fn try_register_cuda(&mut self) -> bool {
        self.try_register_shared()
    }

    #[inline]
    pub fn try_register_shared(&self) -> bool {
        self.register_shared().is_ok()
    }

    /// Unregisters CUDA page-locking in place while preserving the anonymous host RAM backing.
    /// Caller must ensure no asynchronous GPU DMA transfer is in flight on this buffer.
    pub fn unregister_shared(&self) -> usize {
        if let PinnedBacking::HugeMmap {
            mapped_bytes,
            page_lock,
        } = &self.backing
        {
            // Pageable to every reader while the driver unlocks it, and claimed: no caller
            // has it locked again meanwhile.
            let claimed = page_lock.compare_exchange(
                PAGE_LOCKED,
                PAGE_LOCK_CHANGING,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
            if claimed.is_ok() {
                let rc = unsafe {
                    (self.hal.host_unregister_pinned)(self.ptr as *mut c_void, *mapped_bytes)
                };
                if rc != 0 {
                    page_lock.store(PAGE_LOCKED, Ordering::Release);
                    return 0;
                }
                page_lock.store(PAGEABLE, Ordering::Release);
                return *mapped_bytes;
            }
        }
        0
    }

    #[inline]
    pub fn host_mapped_bytes(&self) -> usize {
        match &self.backing {
            PinnedBacking::CudaHostAlloc => self.len.max(64),
            PinnedBacking::HugeMmap { mapped_bytes, .. } => *mapped_bytes,
        }
    }

    #[inline]
    pub fn is_registered(&self) -> bool {
        match &self.backing {
            PinnedBacking::CudaHostAlloc => true,
            PinnedBacking::HugeMmap { page_lock, .. } => {
                page_lock.load(Ordering::Acquire) == PAGE_LOCKED
            }
        }
    }

    /// Whether a driver holds the buffer's pages in memory. A registration does that only
    /// with a driver that page-locks what is registered with it; a backend that computes
    /// in host memory registers nothing, and the system may page its buffers out.
    #[inline]
    pub fn is_page_locked(&self) -> bool {
        cfg!(dk_has_cuda_hal) && self.hal.kind == BackendKind::Cuda && self.is_registered()
    }

    /// Transfers `self[src_offset .. src_offset + len]` into `dst[dst_offset .. dst_offset + len]`
    /// using the destination backend's transfer policy.
    pub fn copy_to_vmm(
        &self,
        src_offset: usize,
        len: usize,
        dst: &VmmAllocation,
        dst_offset: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        assert!(src_offset + len <= self.len);
        assert!(dst_offset + len <= dst.mapped_bytes());
        if self.is_registered() && self.hal.kind == dst.backend.kind {
            dst.copy_from_host_async(dst_offset, &self.as_slice()[src_offset..src_offset + len], stream)
        } else {
            let rc = unsafe {
                (dst.backend.hal.memcpy_h2d_staged)(
                    dst.backend.raw.as_ptr(),
                    dst.ptr_offset(dst_offset),
                    self.ptr.add(src_offset) as *const c_void,
                    len,
                    stream,
                )
            };
            if rc != 0 {
                bail!("dk_memcpy_h2d_staged({len}) failed: {rc}");
            }
            Ok(())
        }
    }

    /// Transfers `src[src_offset .. src_offset + len]` into `self[dst_offset .. dst_offset + len]`
    /// using the source backend's transfer policy.
    pub fn copy_from_vmm(
        &mut self,
        dst_offset: usize,
        len: usize,
        src: &VmmAllocation,
        src_offset: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        assert!(dst_offset + len <= self.len);
        assert!(src_offset + len <= src.mapped_bytes());
        if self.is_registered() && self.hal.kind == src.backend.kind {
            src.copy_to_host_async(src_offset, &mut self.as_mut_slice()[dst_offset..dst_offset + len], stream)
        } else {
            let rc = unsafe {
                (src.backend.hal.memcpy_d2h_staged)(
                    src.backend.raw.as_ptr(),
                    self.ptr.add(dst_offset) as *mut c_void,
                    src.ptr_offset(src_offset) as *const c_void,
                    len,
                    stream,
                )
            };
            if rc != 0 {
                bail!("dk_memcpy_d2h_staged({len}) failed: {rc}");
            }
            Ok(())
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedHostBuffer {
    fn drop(&mut self) {
        match self.backing {
            PinnedBacking::CudaHostAlloc => {
                unsafe {
                    (self.hal.host_free_pinned_sized)(self.ptr as *mut c_void, self.len.max(64))
                };
            }
            PinnedBacking::HugeMmap {
                mapped_bytes,
                ref page_lock,
            } => {
                unsafe {
                    (self.hal.host_free_huge)(
                        self.ptr as *mut c_void,
                        mapped_bytes,
                        if page_lock.load(Ordering::Acquire) == PAGE_LOCKED {
                            1
                        } else {
                            0
                        },
                    )
                };
            }
        }
    }
}

/// Bump sub-allocator view over a `VmmAllocation` with 256-byte Tensor Core alignment.
pub struct ArenaView<'a> {
    backing: &'a VmmAllocation,
    cursor: usize,
}

impl<'a> ArenaView<'a> {
    pub fn new(backing: &'a VmmAllocation) -> Self {
        Self { backing, cursor: 0 }
    }

    #[inline]
    pub fn align_256(bytes: usize) -> usize {
        (bytes + 255) & !255
    }

    pub fn alloc_raw(&mut self, bytes: usize) -> Result<*mut c_void> {
        let aligned = Self::align_256(bytes);
        if self.cursor + aligned > self.backing.mapped_bytes() {
            bail!(
                "ArenaView overflow: cursor={} + req={} > mapped={}",
                self.cursor,
                aligned,
                self.backing.mapped_bytes()
            );
        }
        let p = self.backing.ptr_offset(self.cursor);
        self.cursor += aligned;
        Ok(p)
    }

    pub fn reset(&mut self) {
        self.cursor = 0;
    }

    pub fn used_bytes(&self) -> usize {
        self.cursor
    }
}

/// Non-CUDA backend descriptors demonstrating clean multi-backend HAL extensibility
/// for ROCm (`hipMemCreate`), Intel XPU (`zeVirtualMemReserve`), and Apple Metal (`MTLHeap` + UMA).
pub mod portable_targets {
    use super::{BackendKind, ComputeBackend};
    use anyhow::{bail, Result};

    pub struct TargetStubBackend {
        kind: BackendKind,
        budget: usize,
    }

    impl TargetStubBackend {
        pub fn new(kind: BackendKind, budget: usize) -> Self {
            Self { kind, budget }
        }
    }

    impl ComputeBackend for TargetStubBackend {
        fn kind(&self) -> BackendKind {
            self.kind
        }
        fn vram_budget_bytes(&self) -> usize {
            self.budget
        }
        fn allocated_vram_bytes(&self) -> usize {
            0
        }
        fn peak_vram_bytes(&self) -> usize {
            0
        }
        fn hardware_used_delta_bytes(&self) -> usize {
            0
        }
        fn reset_peak_stats(&self) {}
        fn sync_all(&self) -> Result<()> {
            bail!("Backend {:?} driver library not loaded on this CUDA host", self.kind)
        }
    }
}

pub use half::{bf16 as BF16, f16 as FP16};

pub unsafe fn d2d_copy_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = (active_hal_vtable().memcpy_d2d_async)(dst, src, bytes, stream);
    if rc != 0 {
        bail!("dk_memcpy_d2d_async failed");
    }
    Ok(())
}

pub unsafe fn d2d_copy_2d_async(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width_bytes: usize,
    height_rows: usize,
    stream: *mut c_void,
) -> Result<()> {
    if width_bytes == 0 || height_rows == 0 {
        return Ok(());
    }
    let rc = (active_hal_vtable().memcpy_2d_d2d_async)(
        dst,
        dpitch,
        src,
        spitch,
        width_bytes,
        height_rows,
        stream,
    );
    if rc != 0 {
        bail!("dk_memcpy_2d_d2d_async failed");
    }
    Ok(())
}

pub unsafe fn memset_async(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = (active_hal_vtable().memset_async)(dst, val, bytes, stream);
    if rc != 0 {
        bail!("dk_memset_async failed");
    }
    Ok(())
}

pub unsafe fn d2d_peer_copy_async(
    dst: *mut c_void,
    dst_backend: &CudaBackend,
    src: *const c_void,
    src_backend: &CudaBackend,
    bytes: usize,
    stream: *mut c_void,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if dst_backend.kind != src_backend.kind {
        bail!("d2d_peer_copy_async across mixed backend kinds is unsupported");
    }
    let rc = (dst_backend.hal.memcpy_peer_async)(
        dst,
        dst_backend.raw.as_ptr(),
        src,
        src_backend.raw.as_ptr(),
        bytes,
        stream,
    );
    if rc != 0 {
        bail!("dk_memcpy_peer_async failed");
    }
    Ok(())
}

/// Coherent portable zero-copy host buffer (`cudaHostAllocPortable | cudaHostAllocMapped`)
/// addressable simultaneously by the CPU AND all CUDA GPUs (including inside captured `CUgraph`s).
pub struct MappedPortableBuffer {
    hal: &'static HalDriverVtable,
    host_ptr: *mut u8,
    dev_ptr: *mut c_void,
    len: usize,
}

unsafe impl Send for MappedPortableBuffer {}
unsafe impl Sync for MappedPortableBuffer {}

impl MappedPortableBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let hal = active_hal_vtable();
        let req = bytes.max(256);
        let mut hp = std::ptr::null_mut();
        let mut dp = std::ptr::null_mut();
        let rc = unsafe { (hal.host_alloc_mapped_portable)(req, &mut hp, &mut dp) };
        if rc != 0 || hp.is_null() || dp.is_null() {
            bail!("dk_host_alloc_mapped_portable({req}) failed (rc={rc})");
        }
        Ok(Self {
            hal,
            host_ptr: hp as *mut u8,
            dev_ptr: dp,
            len: req,
        })
    }

    #[inline]
    pub fn host_ptr(&self) -> *mut u8 {
        self.host_ptr
    }

    #[inline]
    pub fn dev_ptr(&self) -> *mut c_void {
        self.dev_ptr
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn zero_host(&self) {
        unsafe { std::ptr::write_bytes(self.host_ptr, 0, self.len) };
    }
}

impl Drop for MappedPortableBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe { (self.hal.host_free_pinned_sized)(self.host_ptr as *mut c_void, self.len) };
        }
    }
}

pub mod multigpu;

/// Encodes a 64-byte `cudaIpcMemHandle_t` as a 128-character lowercase ASCII hex string.
pub fn encode_ipc_handle_hex(handle: &[u8; 64]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(128);
    for &b in handle {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 0x0f) as usize]);
    }
    String::from_utf8(out).expect("ASCII hex")
}

/// Decodes a 128-character ASCII hex string into a 64-byte `cudaIpcMemHandle_t`.
pub fn decode_ipc_handle_hex(hex: &str) -> Result<[u8; 64]> {
    let trimmed = hex.trim();
    if trimmed.len() != 128 {
        bail!(
            "Expected 128-char hex cudaIpcMemHandle_t, got {} chars",
            trimmed.len()
        );
    }
    let nibble = |c: u8| -> Result<u8> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => bail!("Invalid hex character '{}' in cudaIpcMemHandle_t", c as char),
        }
    };
    let raw = trimmed.as_bytes();
    let mut out = [0u8; 64];
    for i in 0..64 {
        out[i] = (nibble(raw[2 * i])? << 4) | nibble(raw[2 * i + 1])?;
    }
    Ok(out)
}

/// Scoped zero-copy importer for cross-process `cudaIpcMemHandle_t` allocations (e.g. PyTorch
/// `storage._share_cuda_()`).
///
/// Automatically deduplicates identical 64-byte `cudaIpcMemHandle_t` handles within the scope so
/// multiple tensors sub-allocated from the same PyTorch `CUDACachingAllocator` segment never trigger
/// `cudaErrorAlreadyMapped`, and synchronizes + closes all opened handles on `Drop`.
pub struct CudaIpcScope {
    backend: Arc<CudaBackend>,
    opened: Vec<([u8; 64], *mut c_void)>,
}

unsafe impl Send for CudaIpcScope {}

impl CudaIpcScope {
    pub fn new(backend: &Arc<CudaBackend>) -> Self {
        Self {
            backend: Arc::clone(backend),
            opened: Vec::new(),
        }
    }

    pub fn open_offset_ptr(&mut self, handle: &[u8; 64], offset_bytes: usize) -> Result<*mut c_void> {
        if let Some(&(_, base_ptr)) = self.opened.iter().find(|(h, _)| h == handle) {
            return Ok(unsafe { (base_ptr as *mut u8).add(offset_bytes) as *mut c_void });
        }
        let mut base_ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe {
            (self.backend.hal.ipc_open_handle)(
                self.backend.raw.as_ptr(),
                handle.as_ptr(),
                &mut base_ptr,
            )
        };
        if rc != 0 || base_ptr.is_null() {
            bail!(
                "cudaIpcOpenMemHandle failed (rc={rc}) on device {}",
                self.backend.device_ordinal()
            );
        }
        self.opened.push((*handle, base_ptr));
        Ok(unsafe { (base_ptr as *mut u8).add(offset_bytes) as *mut c_void })
    }

    pub fn open_hex_offset_ptr(&mut self, handle_hex: &str, offset_bytes: usize) -> Result<*mut c_void> {
        let h = decode_ipc_handle_hex(handle_hex)?;
        self.open_offset_ptr(&h, offset_bytes)
    }

    pub fn unique_open_handles(&self) -> usize {
        self.opened.len()
    }
}

impl Drop for CudaIpcScope {
    fn drop(&mut self) {
        if !self.opened.is_empty() {
            let _ = self.backend.sync_compute();
            for &(_, base_ptr) in self.opened.iter().rev() {
                let _ = unsafe {
                    (self.backend.hal.ipc_close_handle)(self.backend.raw.as_ptr(), base_ptr)
                };
            }
            self.opened.clear();
        }
    }
}

/// Budget-accounted exportable CUDA device allocation (`cudaMalloc` + `cudaIpcGetMemHandle`)
/// shareable across OS processes via its 64-byte `cudaIpcMemHandle_t`.
pub struct CudaIpcExportAllocation {
    backend: Arc<CudaBackend>,
    ptr: *mut c_void,
    req_bytes: usize,
    aligned_bytes: usize,
    handle: [u8; 64],
}

unsafe impl Send for CudaIpcExportAllocation {}
unsafe impl Sync for CudaIpcExportAllocation {}

impl CudaIpcExportAllocation {
    pub fn alloc(backend: &Arc<CudaBackend>, req_bytes: usize) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let mut aligned = 0usize;
        let mut handle = [0u8; 64];
        backend
            .pool
            .admit_external(backend, req_bytes, PoolUse::Exportable, || {
                let rc = unsafe {
                    (backend.hal.ipc_alloc_exportable)(
                        backend.raw.as_ptr(),
                        req_bytes,
                        &mut ptr,
                        &mut aligned,
                        handle.as_mut_ptr(),
                    )
                };
                if rc != 0 || ptr.is_null() {
                    bail!("dk_ipc_alloc_exportable({req_bytes}) failed (rc={rc})");
                }
                Ok(((), aligned))
            })?;
        Ok(Self {
            backend: Arc::clone(backend),
            ptr,
            req_bytes,
            aligned_bytes: aligned,
            handle,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn len_bytes(&self) -> usize {
        self.req_bytes
    }

    #[inline]
    pub fn aligned_bytes(&self) -> usize {
        self.aligned_bytes
    }

    #[inline]
    pub fn ipc_handle(&self) -> &[u8; 64] {
        &self.handle
    }

    #[inline]
    pub fn ipc_handle_hex(&self) -> String {
        encode_ipc_handle_hex(&self.handle)
    }

    pub fn copy_from_host_sync(&self, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        if src.len() > self.aligned_bytes {
            bail!(
                "copy_from_host_sync len {} exceeds aligned_bytes {}",
                src.len(),
                self.aligned_bytes
            );
        }
        let stream = self.backend.compute_stream();
        let rc = unsafe {
            (self.backend.hal.memcpy_h2d_async)(
                self.ptr,
                src.as_ptr() as *const c_void,
                src.len(),
                stream,
            )
        };
        if rc != 0 {
            bail!("dk_memcpy_h2d_async failed on CudaIpcExportAllocation");
        }
        self.backend.sync_compute()
    }

    pub fn copy_to_host_sync(&self, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        if dst.len() > self.aligned_bytes {
            bail!(
                "copy_to_host_sync len {} exceeds aligned_bytes {}",
                dst.len(),
                self.aligned_bytes
            );
        }
        let stream = self.backend.compute_stream();
        let rc = unsafe {
            (self.backend.hal.memcpy_d2h_async)(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len(),
                stream,
            )
        };
        if rc != 0 {
            bail!("dk_memcpy_d2h_async failed on CudaIpcExportAllocation");
        }
        self.backend.sync_compute()
    }
}

impl Drop for CudaIpcExportAllocation {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.aligned_bytes > 0 {
            let rc = unsafe {
                (self.backend.hal.ipc_free_exportable)(
                    self.backend.raw.as_ptr(),
                    self.ptr,
                    self.aligned_bytes,
                )
            };
            if rc == 0 {
                self.backend
                    .pool
                    .release_external(self.aligned_bytes, PoolUse::Exportable);
            }
        }
    }
}

#[allow(dead_code)]
fn _check_pod() {
    let _ = bf16::from_f32(1.0);
    let _ = f16::from_f32(1.0);
}

/// Held by a test that uses the device. A device has one pool for the whole process, so
/// tests running beside each other would see each other's memory in its totals and be asked
/// to give it up.
#[doc(hidden)]
pub fn device_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    DEVICE.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod gemm_tests {
    use super::*;

    #[test]
    fn bf16_projection_rounds_after_the_full_dot_product() -> Result<()> {
        let _device = device_test_guard();
        if CudaBackend::device_count() == 0 {
            return Ok(());
        }
        let be = CudaBackend::new(2 << 30)?;
        if be.kind() != BackendKind::Cuda {
            return Ok(());
        }
        // MiniMax's last column tile can split the dot product three ways.
        // Rounding either large partial sum to BF16 loses its unit contribution.
        let (m, n, k) = (3072, 576, 14336);
        let mut row = vec![bf16::ZERO; k];
        row[0] = bf16::from_f32(4096.0);
        row[1] = bf16::ONE;
        row[k / 2] = bf16::ONE;
        row[k - 2] = bf16::from_f32(-4096.0);
        row[k - 1] = bf16::ONE;
        let weights = m * k * 2;
        let out = weights + n * k * 2;
        let ws = ManagedWorkspace::with_bytes(&be, out + m * n * 2)?;
        ws.upload_slice(0, &row.repeat(m), be.compute_stream())?;
        ws.upload_slice(weights, &vec![bf16::ONE; n * k], be.compute_stream())?;
        unsafe {
            be.gemm_float_plan_raw(
                ws.ptr_offset(0),
                ws.ptr_offset(weights),
                std::ptr::null(),
                ws.ptr_offset(out),
                m,
                n,
                k,
                be.column_tile_gemm_code(DType::BF16),
                1.0,
                0.0,
            )?;
        }
        for value in ws.download_vec::<bf16>(out, m * n)? {
            assert_eq!(value.to_f32(), 3.0);
        }
        Ok(())
    }
}

#[cfg(test)]
mod vmm_range_tests {
    use super::*;

    /// A span keeps its data at its address while its neighbours are unmapped and mapped
    /// again; a run that wraps past the end of a ring reads back contiguously and its
    /// wrapped part is what the ring's start holds; ring pages mapped after a span read back
    /// as one run with it; and all of it returns its memory.
    #[test]
    fn spans_keep_their_address_and_a_ring_run_is_contiguous_across_its_end() {
        let _device = crate::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = Arc::new(CudaBackend::new(2 << 30).unwrap());
        // Only CUDA maps memory into a reserved range so far.
        if be.kind() != BackendKind::Cuda {
            return;
        }
        let gran = be.vmm_granularity();
        let before = be.allocated_vram_bytes();
        let pattern = |n: usize, salt: usize| -> Vec<u8> {
            (0..n).map(|i| ((i * 7 + i / 4099 + salt) % 251) as u8).collect()
        };
        {
            let mut range = VmmSpanRange::reserve(&be, 6 * gran).unwrap();
            range.map(0, gran).unwrap();
            range.map(gran, 3 * gran).unwrap();
            assert_eq!(be.allocated_vram_bytes(), before + 4 * gran);
            let data = pattern(2 * gran + 100, 1);
            range
                .copy_from_host(gran + 64, &data, be.compute_stream(), false)
                .unwrap();
            be.sync_compute().unwrap();
            assert_eq!(range.unmap(0), gran);
            range.map(4 * gran, 2 * gran).unwrap();
            let mut back = vec![0u8; data.len()];
            unsafe {
                be.d2h_copy_sync(&mut back, range.ptr_offset(gran + 64)).unwrap();
            }
            assert!(back == data);
            assert_eq!(range.mapped_bytes(), 5 * gran);

            let ring = VmmRing::alloc(&be, 4 * gran, gran).unwrap();
            assert_eq!(be.allocated_vram_bytes(), before + 9 * gran);
            let run = pattern(3 * gran, 2);
            let start = 2 * gran + 12345;
            ring.copy_from_host(start, &run, be.compute_stream(), false)
                .unwrap();
            be.sync_compute().unwrap();
            let mut back = vec![0u8; run.len()];
            unsafe {
                be.d2h_copy_sync(&mut back, ring.ptr_at(start)).unwrap();
            }
            assert!(back == run);
            let wrapped = start + run.len() - ring.len_bytes();
            let mut low = vec![0u8; wrapped];
            unsafe {
                be.d2h_copy_sync(&mut low, ring.ptr_at(0)).unwrap();
            }
            assert!(low == run[run.len() - wrapped..]);

            // Ring pages 3, 0 and 1 mapped after a span read back as the ring holds them,
            // across the span's end, and hold no memory of their own.
            range.unmap_all();
            range.map(0, gran).unwrap();
            let head = pattern(gran, 3);
            range
                .copy_from_host(0, &head, be.compute_stream(), false)
                .unwrap();
            let held = be.allocated_vram_bytes();
            range.map_ring_pages(gran, &ring, 3, 3).unwrap();
            assert_eq!(be.allocated_vram_bytes(), held);
            let tail = pattern(3 * gran, 4);
            ring.copy_from_host(3 * gran, &tail, be.compute_stream(), false)
                .unwrap();
            be.sync_compute().unwrap();
            let mut back = vec![0u8; gran + 3 * gran];
            range
                .copy_to_host(0, &mut back, be.compute_stream(), false)
                .unwrap();
            be.sync_compute().unwrap();
            assert!(back[..gran] == head[..] && back[gran..] == tail[..]);
            range.unmap_ring_pages();
        }
        assert_eq!(be.allocated_vram_bytes(), before);
    }
}

#[cfg(test)]
mod ipc_tests {
    use super::*;

    #[test]
    fn test_ipc_handle_hex_roundtrip() {
        let mut h = [0u8; 64];
        for (i, b) in h.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(17).wrapping_add(0xa5);
        }
        let hex = encode_ipc_handle_hex(&h);
        assert_eq!(hex.len(), 128);
        let dec = decode_ipc_handle_hex(&hex).unwrap();
        assert_eq!(dec, h);
    }

    #[test]
    fn test_ipc_cross_process_zero_copy() {
        let _device = crate::device_test_guard();
        if let Ok(child_hex) = std::env::var("DK_TEST_IPC_CHILD_HEX") {
            let off: usize = std::env::var("DK_TEST_IPC_CHILD_OFF")
                .unwrap()
                .parse()
                .unwrap();
            let be = CudaBackend::new(2 << 30).unwrap();
            let mut scope = CudaIpcScope::new(&be);
            // Open same handle twice at two offsets to verify deduplication (`unique_open_handles() == 1`)
            let p0 = scope.open_hex_offset_ptr(&child_hex, 0).unwrap();
            let p1 = scope.open_hex_offset_ptr(&child_hex, off).unwrap();
            assert_eq!(scope.unique_open_handles(), 1);
            let mut v0 = [0.0f32; 4];
            unsafe {
                be.d2h_copy_sync(bytemuck::cast_slice_mut(&mut v0), p0)
                    .unwrap();
            }
            let out = [v0[0] * 3.0, v0[1] * 3.0, v0[2] * 3.0, v0[3] * 3.0];
            unsafe {
                be.h2d_copy_sync(p1, bytemuck::cast_slice(&out)).unwrap();
            }
            return;
        }
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        let before = be.allocated_vram_bytes();
        if be.memory_telemetry().wddm_mode.is_wddm() || !be.capabilities().supports_cross_process_ipc {
            // Cross-process 64-byte IPC handles are unsupported under WDDM or non-IPC backends;
            // verify clean refusal with 0 leaked VMM bytes so RPC callers fall back to DKSV frames.
            assert!(CudaIpcExportAllocation::alloc(&be, 4096).is_err());
            assert_eq!(be.allocated_vram_bytes(), before);
            return;
        }
        let exp = CudaIpcExportAllocation::alloc(&be, 4096).unwrap();
        assert!(be.allocated_vram_bytes() >= before + 4096);
        let init_vals = [1.5f32, -2.25f32, 4.0f32, 8.5f32];
        exp.copy_from_host_sync(bytemuck::cast_slice(&init_vals))
            .unwrap();

        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "ipc_tests::test_ipc_cross_process_zero_copy", "--nocapture"])
            .env("DK_TEST_IPC_CHILD_HEX", exp.ipc_handle_hex())
            .env("DK_TEST_IPC_CHILD_OFF", "256")
            .status()
            .unwrap();
        assert!(status.success());

        let mut buf = vec![0u8; 272];
        exp.copy_to_host_sync(&mut buf).unwrap();
        let mut res = [0.0f32; 4];
        res.copy_from_slice(bytemuck::cast_slice(&buf[256..272]));
        assert_eq!(res, [4.5f32, -6.75f32, 12.0f32, 25.5f32]);
        drop(exp);
        assert_eq!(be.allocated_vram_bytes(), before);
    }

    #[test]
    fn test_wddm_telemetry_and_staged_unpinned_dma_roundtrip() {
        let _device = crate::device_test_guard();
        let ram = query_host_ram_info();
        assert!(ram.total_bytes > (256 << 20), "host total RAM must be detected");
        assert!(ram.avail_bytes > 0, "host avail RAM must be detected");
        assert!(ram.pinned_quota_bytes >= (128 << 20), "pinned quota must be >= 128 MiB");

        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        let tel = be.memory_telemetry();
        assert_eq!(
            tel.nonlocal_spill_bytes, 0,
            "fresh context must have 0 bytes WDDM NonLocal spill"
        );
        if cfg!(windows) && !tel.is_tcc {
            assert_eq!(tel.wddm_mode, WddmDriverMode::WindowsD3dkmt);
            assert!(tel.local_budget_bytes > 0);
        }

        // Cross multiple transfer slots, including a short final chunk.
        let byte_len = 72 << 20;
        let mut unpinned_src = PinnedHostBuffer::alloc_huge_unpinned(byte_len).unwrap();
        assert!(!unpinned_src.is_registered());
        for (i, chunk) in unpinned_src.as_mut_slice().chunks_exact_mut(4096).enumerate() {
            let tag = (i as u32).wrapping_mul(2654435761).to_le_bytes();
            chunk[0..4].copy_from_slice(&tag);
            chunk[4092..4096].copy_from_slice(&tag);
        }

        let vmm = VmmAllocation::alloc(&be, byte_len).unwrap();
        let mut unpinned_dst = PinnedHostBuffer::alloc_huge_unpinned(byte_len).unwrap();
        assert!(!unpinned_dst.is_registered());
        let pool = HostRamPool::global();
        let baseline = pool.held_bytes();
        for tag in [71, 119] {
            unpinned_src.as_mut_slice()[byte_len - 1] = tag;
            unpinned_src.copy_to_vmm(0, byte_len, &vmm, 0, be.dma_stream()).unwrap();
            unpinned_dst.copy_from_vmm(0, byte_len, &vmm, 0, be.dma_stream()).unwrap();
            be.sync_dma().unwrap();
            assert_eq!(unpinned_src.as_slice(), unpinned_dst.as_slice());
            let after = be.memory_telemetry();
            assert!(after.pinned_host_bytes <= after.pinned_quota_bytes, "{after:?}");
            if be.kind() == BackendKind::Cuda {
                let staging = after.pinned_host_bytes - tel.pinned_host_bytes;
                assert!(staging > 0);
                assert_eq!(pool.held_bytes(), baseline + staging);
                assert_eq!(pool.release(staging), staging);
                assert_eq!(pool.held_bytes(), baseline);
                assert_eq!(be.memory_telemetry().pinned_host_bytes, tel.pinned_host_bytes);
            }
        }
    }
}

#[cfg(test)]
mod host_reclaimer_tests {
    use super::*;

    /// An allocation the device would refuse is granted out of memory the host application
    /// gives up, and the host is not asked when it is the one asking the backend for memory.
    #[test]
    fn a_refused_allocation_takes_memory_the_host_gives_up() {
        let _device = crate::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        if be.kind() != BackendKind::Cuda {
            return;
        }
        let eighth = (be.vram_budget_bytes() - be.allocated_vram_bytes()) / 8;
        let held = Arc::new(Mutex::new(Some(VmmAllocation::alloc(&be, 5 * eighth).unwrap())));
        let host_holds = Arc::clone(&held);
        be.set_host_reclaimer(Some(Arc::new(move |_bytes| {
            host_holds.lock().unwrap().take().map_or(0, |a| a.mapped_bytes())
        })));

        assert_eq!(be.reclaim_vram(eighth, true), 0);
        assert!(held.lock().unwrap().is_some());

        let wanted = VmmAllocation::alloc(&be, 5 * eighth).unwrap();
        assert!(held.lock().unwrap().is_none());
        drop(wanted);
        be.set_host_reclaimer(None);
    }
}
