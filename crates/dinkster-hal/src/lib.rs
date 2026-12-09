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
use std::sync::atomic::{AtomicBool, Ordering};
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

#[inline]
pub fn is_cancelled_error(err: &anyhow::Error) -> bool {
    err.downcast_ref::<RequestCancelledError>().is_some()
        || format!("{err:#}").contains(CANCELLED_ERROR_MARKER)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cuda,
    Rocm,
    Xpu,
    Metal,
    Vulkan,
    Cpu,
}

pub mod traits;
pub use traits::*;

#[cfg(feature = "vulkan")]
pub mod vulkan;

#[cfg(all(feature = "metal", not(feature = "cuda"), target_os = "macos"))]
pub mod metal;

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
struct RawCudaCtx {
    _opaque: [u8; 0],
}

#[cfg(not(dk_no_cuda))]
extern "C" {
    fn dk_cuda_device_count() -> i32;
    fn dk_cuda_bind_thread(ctx: *mut RawCudaCtx);
    fn dk_cuda_device_ordinal(ctx: *mut RawCudaCtx) -> i32;
    fn dk_cuda_init_device(device_ordinal: i32, budget_bytes: usize, out_ctx: *mut *mut RawCudaCtx) -> i32;
    fn dk_cuda_enable_p2p_clique(ctxs: *const *mut RawCudaCtx, num_ctxs: i32, out_all_p2p: *mut i32) -> i32;
    fn dk_vmm_grant_peers(ctx: *mut RawCudaCtx, ptr: *mut c_void, mapped_bytes: usize) -> i32;
    fn dk_memcpy_peer_async(
        dst: *mut c_void,
        dst_ctx: *mut RawCudaCtx,
        src: *const c_void,
        src_ctx: *mut RawCudaCtx,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn dk_ipc_open_handle(
        ctx: *mut RawCudaCtx,
        handle_64: *const u8,
        out_base_ptr: *mut *mut c_void,
    ) -> i32;
    fn dk_ipc_close_handle(ctx: *mut RawCudaCtx, base_ptr: *mut c_void) -> i32;
    fn dk_ipc_alloc_exportable(
        ctx: *mut RawCudaCtx,
        req_bytes: usize,
        out_ptr: *mut *mut c_void,
        out_aligned_bytes: *mut usize,
        out_handle_64: *mut u8,
    ) -> i32;
    fn dk_ipc_free_exportable(ctx: *mut RawCudaCtx, ptr: *mut c_void, aligned_bytes: usize) -> i32;
    fn dk_host_alloc_mapped_portable(bytes: usize, out_host_ptr: *mut *mut c_void, out_dev_ptr: *mut *mut c_void) -> i32;
    fn dk_event_create_on_ctx(ctx: *mut RawCudaCtx, out_ev: *mut *mut c_void) -> i32;
    fn dk_cuda_destroy(ctx: *mut RawCudaCtx);
    fn dk_cuda_nvml_delta_bytes(ctx: *mut RawCudaCtx) -> usize;
    fn dk_cuda_wddm_pressure(
        ctx: *mut RawCudaCtx,
        out_local_budget: *mut usize,
        out_local_usage: *mut usize,
        out_nonlocal_usage: *mut usize,
    );
    fn dk_cuda_memory_telemetry(
        ctx: *mut RawCudaCtx,
        out_wddm_mode: *mut i32,
        out_is_integrated: *mut i32,
        out_is_tcc: *mut i32,
        out_local_budget: *mut usize,
        out_local_usage: *mut usize,
        out_nonlocal_budget: *mut usize,
        out_nonlocal_spill: *mut usize,
        out_free_hw_bytes: *mut usize,
        out_pinned_host_bytes: *mut usize,
        out_pinned_quota_bytes: *mut usize,
    );
    fn dk_host_ram_info(
        out_total_bytes: *mut usize,
        out_avail_bytes: *mut usize,
        out_pinned_used_bytes: *mut usize,
        out_pinned_quota_bytes: *mut usize,
    );
    fn dk_cuda_set_budget_bytes(ctx: *mut RawCudaCtx, new_budget_bytes: usize);
    fn dk_cuda_allocated_bytes(ctx: *mut RawCudaCtx) -> usize;
    fn dk_cuda_free_hw_bytes(ctx: *mut RawCudaCtx) -> usize;
    fn dk_cuda_peak_bytes(ctx: *mut RawCudaCtx) -> usize;
    fn dk_cuda_budget_bytes(ctx: *mut RawCudaCtx) -> usize;
    fn dk_cuda_vmm_granularity(ctx: *mut RawCudaCtx) -> usize;
    fn dk_cuda_reset_peak(ctx: *mut RawCudaCtx);
    fn dk_cuda_compute_stream(ctx: *mut RawCudaCtx) -> *mut c_void;
    fn dk_cuda_dma_stream(ctx: *mut RawCudaCtx) -> *mut c_void;
    fn dk_cuda_lt_workspace(ctx: *mut RawCudaCtx, out_bytes: *mut usize) -> *mut c_void;

    fn dk_vmm_alloc(
        ctx: *mut RawCudaCtx,
        req_bytes: usize,
        out_ptr: *mut *mut c_void,
        out_mapped: *mut usize,
        out_handle: *mut u64,
    ) -> i32;
    fn dk_vmm_free(ctx: *mut RawCudaCtx, ptr: *mut c_void, mapped_bytes: usize, handle: u64) -> i32;

    fn dk_host_alloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> i32;
    fn dk_host_free_pinned(ptr: *mut c_void);
    fn dk_host_free_pinned_sized(ptr: *mut c_void, bytes: usize);
    fn dk_host_alloc_huge_unpinned(bytes: usize, out_ptr: *mut *mut c_void, out_mapped: *mut usize) -> i32;
    fn dk_host_register_pinned(ptr: *mut c_void, mapped_bytes: usize) -> i32;
    fn dk_host_free_huge(ptr: *mut c_void, mapped_bytes: usize, is_registered: i32);

    fn dk_memcpy_h2d_staged(
        ctx: *mut RawCudaCtx,
        dst_dev: *mut c_void,
        src_unpinned: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    fn dk_memcpy_d2h_staged(
        ctx: *mut RawCudaCtx,
        dst_unpinned: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;

    fn dk_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn dk_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn dk_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32;
    fn dk_memcpy_2d_d2d_async(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width_bytes: usize,
        height_rows: usize,
        stream: *mut c_void,
    ) -> i32;
    fn dk_memset_async(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32;
    fn dk_stream_sync(stream: *mut c_void) -> i32;

    fn dk_event_create(out_ev: *mut *mut c_void) -> i32;
    fn dk_event_destroy(ev: *mut c_void);
    fn dk_event_record(ev: *mut c_void, stream: *mut c_void) -> i32;
    fn dk_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> i32;
    fn dk_event_sync(ev: *mut c_void) -> i32;

    fn dk_graph_begin_capture(ctx: *mut RawCudaCtx) -> i32;
    fn dk_graph_end_capture(ctx: *mut RawCudaCtx, out_exec: *mut *mut c_void) -> i32;
    fn dk_graph_launch(ctx: *mut RawCudaCtx, exec: *mut c_void) -> i32;
    fn dk_graph_destroy(exec: *mut c_void);

    fn dk_gemm_prewarm(ctx: *mut RawCudaCtx, m: i64, n: i64, k: i64, dtype_code: i32, has_bias: i32) -> i32;
    fn dk_gemm_float(
        ctx: *mut RawCudaCtx,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        dtype_code: i32,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn dk_gemm_s8_s32(
        ctx: *mut RawCudaCtx,
        a: *const i8,
        b: *const i8,
        c: *mut i32,
        m: i64,
        n: i64,
        k: i64,
    ) -> i32;
    fn dk_gemm_fp8_bf16(
        ctx: *mut RawCudaCtx,
        a: *const c_void,
        b: *const c_void,
        d_scale_a: *const f32,
        d_scale_b: *const f32,
        bias: *const c_void,
        c: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        alpha: f32,
        beta: f32,
    ) -> i32;
    fn dk_gemm_mxfp8_bf16(
        ctx: *mut RawCudaCtx,
        a: *const c_void,
        b: *const c_void,
        d_scale_a_swiz: *const c_void,
        d_scale_b_swiz: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        alpha: f32,
        beta: f32,
    ) -> i32;
}

#[cfg(dk_no_cuda)]
#[allow(dead_code)]
mod cpu_stubs {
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
    pub unsafe fn dk_vmm_alloc(_ctx: *mut RawCudaCtx, _req: usize, _p: *mut *mut c_void, _m: *mut usize, _h: *mut u64) -> i32 { -1 }
    pub unsafe fn dk_vmm_free(_ctx: *mut RawCudaCtx, _p: *mut c_void, _m: usize, _h: u64) -> i32 { 0 }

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
    pub unsafe fn dk_host_alloc_huge_unpinned(bytes: usize, out_ptr: *mut *mut c_void, out_mapped: *mut usize) -> i32 {
        let rc = dk_host_alloc_pinned(bytes, out_ptr);
        if rc == 0 && !out_mapped.is_null() {
            *out_mapped = bytes.max(64);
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
    pub unsafe fn dk_gemm_s8_s32(_ctx: *mut RawCudaCtx, _a: *const i8, _b: *const i8, _c: *mut i32, _m: i64, _n: i64, _k: i64) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gemm_fp8_bf16(_ctx: *mut RawCudaCtx, _a: *const c_void, _b: *const c_void, _sa: *const f32, _sb: *const f32, _bi: *const c_void, _c: *mut c_void, _m: i64, _n: i64, _k: i64, _al: f32, _be: f32) -> i32 { -1 }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dk_gemm_mxfp8_bf16(_ctx: *mut RawCudaCtx, _a: *const c_void, _b: *const c_void, _sa: *const c_void, _sb: *const c_void, _bi: *const c_void, _c: *mut c_void, _m: i64, _n: i64, _k: i64, _al: f32, _be: f32) -> i32 { -1 }
}
#[cfg(dk_no_cuda)]
use cpu_stubs::*;

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub mod rocm;
// Named imports shadow the `cpu_stubs` glob, routing these entry points to HIP. MXFP8 GEMM keeps
// the `cpu_stubs` refusal: its Blackwell scale layout has no AMD equivalent, so callers dequantize.
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use rocm::hal::{
    dk_cuda_allocated_bytes, dk_cuda_bind_thread, dk_cuda_budget_bytes, dk_cuda_compute_stream, dk_cuda_destroy,
    dk_cuda_device_count, dk_cuda_device_ordinal, dk_cuda_dma_stream, dk_cuda_enable_p2p_clique,
    dk_cuda_free_hw_bytes, dk_cuda_init_device, dk_cuda_lt_workspace, dk_cuda_memory_telemetry,
    dk_cuda_nvml_delta_bytes, dk_cuda_peak_bytes, dk_cuda_reset_peak, dk_cuda_set_budget_bytes,
    dk_cuda_vmm_granularity, dk_cuda_wddm_pressure, dk_event_create, dk_event_create_on_ctx, dk_event_destroy,
    dk_event_record, dk_event_sync, dk_gemm_float, dk_gemm_fp8_bf16, dk_gemm_prewarm, dk_gemm_s8_s32,
    dk_graph_begin_capture, dk_graph_destroy, dk_graph_end_capture,
    dk_graph_launch, dk_host_alloc_huge_unpinned, dk_host_alloc_mapped_portable, dk_host_alloc_pinned,
    dk_host_free_huge, dk_host_free_pinned, dk_host_free_pinned_sized, dk_host_ram_info, dk_host_register_pinned,
    dk_ipc_alloc_exportable, dk_ipc_close_handle, dk_ipc_free_exportable, dk_ipc_open_handle,
    dk_memcpy_2d_d2d_async, dk_memcpy_d2d_async, dk_memcpy_d2h_async, dk_memcpy_d2h_staged, dk_memcpy_h2d_async,
    dk_memcpy_h2d_staged, dk_memcpy_peer_async, dk_memset_async, dk_stream_sync, dk_stream_wait_event,
    dk_vmm_alloc, dk_vmm_free, dk_vmm_grant_peers,
};
#[cfg(all(dk_no_cuda, feature = "xpu"))]
pub mod xpu;
// Explicit imports take precedence over the `cpu_stubs` glob, routing these entry points to
// Level Zero; the remaining stubs (MXFP8 block-scaled GEMM, peer access) stay unsupported.
#[cfg(all(dk_no_cuda, feature = "xpu"))]
use xpu::device::{
    dk_cuda_allocated_bytes, dk_cuda_bind_thread, dk_cuda_budget_bytes, dk_cuda_compute_stream, dk_cuda_destroy,
    dk_cuda_device_count, dk_cuda_device_ordinal, dk_cuda_dma_stream, dk_cuda_free_hw_bytes, dk_cuda_init_device,
    dk_cuda_lt_workspace, dk_cuda_memory_telemetry, dk_cuda_nvml_delta_bytes, dk_cuda_peak_bytes, dk_cuda_reset_peak,
    dk_cuda_set_budget_bytes, dk_cuda_vmm_granularity, dk_cuda_wddm_pressure, dk_event_create, dk_event_create_on_ctx,
    dk_event_destroy, dk_event_record, dk_event_sync, dk_graph_begin_capture, dk_graph_destroy, dk_graph_end_capture,
    dk_graph_launch, dk_host_alloc_huge_unpinned, dk_host_alloc_mapped_portable, dk_host_alloc_pinned,
    dk_host_free_huge, dk_host_free_pinned, dk_host_free_pinned_sized, dk_host_ram_info, dk_host_register_pinned,
    dk_ipc_alloc_exportable, dk_ipc_close_handle, dk_ipc_free_exportable, dk_ipc_open_handle, dk_memcpy_2d_d2d_async,
    dk_memcpy_d2d_async, dk_memcpy_d2h_async, dk_memcpy_d2h_staged, dk_memcpy_h2d_async, dk_memcpy_h2d_staged,
    dk_memset_async, dk_stream_sync, dk_stream_wait_event, dk_vmm_alloc, dk_vmm_free,
};
#[cfg(all(dk_no_cuda, feature = "xpu"))]
use xpu::gemm::{dk_gemm_float, dk_gemm_fp8_bf16, dk_gemm_prewarm, dk_gemm_s8_s32};

pub struct CudaBackend {
    raw: NonNull<RawCudaCtx>,
    capturing_graph: AtomicBool,
    cancel_tripped: AtomicBool,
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

/// Cross-platform host physical RAM and pinned-aperture quota telemetry (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` on Linux/WSL2).
pub fn query_host_ram_info() -> HostRamInfo {
    let (mut tb, mut ab, mut pu, mut pq) = (0usize, 0usize, 0usize, 0usize);
    unsafe {
        dk_host_ram_info(&mut tb, &mut ab, &mut pu, &mut pq);
    }
    HostRamInfo {
        total_bytes: tb,
        avail_bytes: ab,
        pinned_used_bytes: pu,
        pinned_quota_bytes: pq,
    }
}

impl CudaBackend {
    pub fn device_count() -> usize {
        let n = unsafe { dk_cuda_device_count() };
        n.max(0) as usize
    }

    pub fn new(vram_budget_bytes: usize) -> Result<Arc<Self>> {
        Self::new_on_device(0, vram_budget_bytes)
    }

    pub fn new_on_device(device_ordinal: usize, vram_budget_bytes: usize) -> Result<Arc<Self>> {
        let mut raw: *mut RawCudaCtx = std::ptr::null_mut();
        let rc = unsafe { dk_cuda_init_device(device_ordinal as i32, vram_budget_bytes, &mut raw) };
        if rc != 0 || raw.is_null() {
            bail!(
                "dk_cuda_init_device failed with code {rc} (device={device_ordinal}, budget={vram_budget_bytes} bytes)"
            );
        }
        let be = Arc::new(Self {
            raw: unsafe { NonNull::new_unchecked(raw) },
            capturing_graph: AtomicBool::new(false),
            cancel_tripped: AtomicBool::new(false),
        });
        if be.memory_telemetry().is_integrated {
            HAS_INTEGRATED_GPU_ACTIVE.store(true, Ordering::Relaxed);
        }
        Ok(be)
    }

    #[inline]
    pub fn trip_cancel(&self) {
        self.cancel_tripped.store(true, Ordering::Release);
    }

    #[inline]
    pub fn clear_cancel(&self) {
        self.cancel_tripped.store(false, Ordering::Release);
    }

    #[inline(always)]
    pub fn is_capturing_graph(&self) -> bool {
        self.capturing_graph.load(Ordering::Relaxed)
    }

    /// Zero-GPU-overhead (`~0.3 ns` host L1 load), `CUgraph`-safe cancellation check.
    /// Never aborts while CUDA stream graph capture is active; drains async DMA & compute streams on trip.
    #[inline(always)]
    pub fn check_cancelled(&self) -> Result<()> {
        if !self.capturing_graph.load(Ordering::Relaxed)
            && self.cancel_tripped.load(Ordering::Relaxed)
        {
            let _ = self.sync_all();
            return Err(RequestCancelledError.into());
        }
        Ok(())
    }

    #[inline]
    pub fn bind_thread(&self) {
        unsafe { dk_cuda_bind_thread(self.raw.as_ptr()) };
    }

    #[inline]
    pub fn device_ordinal(&self) -> usize {
        unsafe { dk_cuda_device_ordinal(self.raw.as_ptr()).max(0) as usize }
    }

    /// Enables peer-to-peer (`cuCtxEnablePeerAccess` + automatic VMM `cuMemSetAccess`) across a workgroup of GPUs.
    /// Returns `Ok(true)` when full direct P2P access is active across every pair `(i, j)`.
    pub fn enable_p2p_clique(backends: &[Arc<Self>]) -> Result<bool> {
        if backends.len() <= 1 {
            return Ok(true);
        }
        let raw_ptrs: Vec<*mut RawCudaCtx> = backends.iter().map(|b| b.raw.as_ptr()).collect();
        let mut all_p2p = 0i32;
        let rc = unsafe {
            dk_cuda_enable_p2p_clique(raw_ptrs.as_ptr(), raw_ptrs.len() as i32, &mut all_p2p)
        };
        if rc != 0 {
            bail!("dk_cuda_enable_p2p_clique failed: {rc}");
        }
        Ok(all_p2p != 0)
    }

    #[inline]
    pub fn compute_stream(&self) -> *mut c_void {
        unsafe { dk_cuda_compute_stream(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn dma_stream(&self) -> *mut c_void {
        unsafe { dk_cuda_dma_stream(self.raw.as_ptr()) }
    }

    /// Returns `(device_ptr, capacity_bytes)` of this context's persistent VMM `lt_workspace`
    /// (`64 MiB` on `>= 4 GiB` budgets, `32 MiB` otherwise). Because `compute_stream` executes
    /// `cuBLASLt` GEMMs and attention serially, attention kernels reuse this fixed VMM buffer
    /// with zero extra VRAM allocation and stable device addresses across `CUgraph` capture & replay.
    #[inline]
    pub fn workspace_ptr_and_cap(&self) -> (*mut c_void, usize) {
        let mut bytes = 0usize;
        let ptr = unsafe { dk_cuda_lt_workspace(self.raw.as_ptr(), &mut bytes) };
        (ptr, bytes)
    }

    #[inline]
    pub fn vmm_granularity(&self) -> usize {
        unsafe { dk_cuda_vmm_granularity(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn free_hardware_vram_bytes(&self) -> usize {
        unsafe { dk_cuda_free_hw_bytes(self.raw.as_ptr()) }
    }

    #[inline]
    pub fn query_wddm_pressure(&self) -> WddmMemoryPressure {
        let (mut lb, mut lu, mut nlu) = (0usize, 0usize, 0usize);
        unsafe {
            dk_cuda_wddm_pressure(self.raw.as_ptr(), &mut lb, &mut lu, &mut nlu);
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
            dk_cuda_memory_telemetry(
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
            pinned_host_bytes: ph,
            pinned_quota_bytes: pq,
        }
    }

    #[inline]
    pub fn set_budget_bytes(&self, new_budget_bytes: usize) {
        unsafe {
            dk_cuda_set_budget_bytes(self.raw.as_ptr(), new_budget_bytes);
        }
    }

    /// Computes live VRAM pressure deficit in bytes (`0` = healthy, `> 0` = bytes that should be
    /// demoted from cached/parkable models or `BlockStreamer` resident blocks immediately to prevent
    /// WDDM Shared GPU Memory spill or unified-memory `oom-killer`).
    pub fn vram_pressure_deficit(&self, min_free_headroom: usize) -> usize {
        let used = self.allocated_vram_bytes();
        let budget = self.vram_budget_bytes();
        let mut deficit = used.saturating_sub(budget);

        let tel = self.memory_telemetry();
        if tel.wddm_mode.is_wddm() {
            if tel.nonlocal_spill_bytes > (2 << 20) {
                deficit = deficit.max(tel.nonlocal_spill_bytes.saturating_add(min_free_headroom));
            }
            if tel.local_budget_bytes > 0 {
                let need = tel.local_usage_bytes.saturating_add(min_free_headroom);
                if need > tel.local_budget_bytes {
                    deficit = deficit.max(need - tel.local_budget_bytes);
                }
            }
            // Note: `tel.free_hardware_vram_bytes` already subtracts `wddm_headroom_bytes` (384 MiB default).
            // When it hits 0, external desktop/RDP/CUDA apps have encroached into the physical safety floor.
            if tel.free_hardware_vram_bytes == 0 {
                deficit = deficit.max(min_free_headroom.max(64 << 20));
            }
        }
        if tel.is_integrated && tel.free_hardware_vram_bytes < min_free_headroom {
            deficit = deficit.max(min_free_headroom - tel.free_hardware_vram_bytes);
        }
        deficit
    }

    pub fn sync_compute(&self) -> Result<()> {
        let rc = unsafe { dk_stream_sync(self.compute_stream()) };
        if rc != 0 {
            bail!("compute stream sync failed: {rc}");
        }
        Ok(())
    }

    pub fn sync_dma(&self) -> Result<()> {
        let rc = unsafe { dk_stream_sync(self.dma_stream()) };
        if rc != 0 {
            bail!("dma stream sync failed: {rc}");
        }
        Ok(())
    }

    pub unsafe fn h2d_copy_sync(&self, dst: *mut c_void, src: &[u8]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let rc = dk_memcpy_h2d_async(dst, src.as_ptr() as *const c_void, src.len(), self.compute_stream());
        if rc != 0 {
            bail!("dk_memcpy_h2d_async failed ({rc})");
        }
        self.sync_compute()
    }

    pub unsafe fn d2h_copy_sync(&self, dst: &mut [u8], src: *const c_void) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let rc = dk_memcpy_d2h_async(dst.as_mut_ptr() as *mut c_void, src, dst.len(), self.compute_stream());
        if rc != 0 {
            bail!("dk_memcpy_d2h_async failed ({rc})");
        }
        self.sync_compute()
    }

    pub fn prewarm_gemm(&self, m: usize, n: usize, k: usize, dtype_code: i32, has_bias: bool) -> Result<()> {
        let rc = unsafe {
            dk_gemm_prewarm(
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
        let rc = dk_gemm_float(
            self.raw.as_ptr(),
            a,
            b,
            bias,
            c,
            m as i64,
            n as i64,
            k as i64,
            dtype.gemm_code(),
            alpha,
            beta,
        );
        if rc != 0 {
            bail!("dk_gemm_float failed ({rc}): m={m} n={n} k={k} dtype={dtype:?}");
        }
        Ok(())
    }

    /// Tensor-Core `C_f32[M, N] = alpha * (A_bf16[M, K] @ B_bf16[N, K]^T) + beta * C_f32[M, N]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_bf16_f32_raw(
        &self,
        a_bf16: *const c_void,
        b_bf16: *const c_void,
        c_f32: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        let rc = dk_gemm_float(
            self.raw.as_ptr(),
            a_bf16,
            b_bf16,
            std::ptr::null(),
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
        let rc = dk_gemm_s8_s32(self.raw.as_ptr(), a, b, c, m as i64, n as i64, k as i64);
        if rc != 0 {
            bail!("dk_gemm_s8_s32 failed ({rc}): m={m} n={n} k={k}");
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
        let rc = dk_gemm_fp8_bf16(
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
        let rc = dk_gemm_mxfp8_bf16(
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
        let rc = unsafe { dk_graph_begin_capture(self.raw.as_ptr()) };
        if rc != 0 {
            bail!("dk_graph_begin_capture failed: {rc}");
        }
        self.capturing_graph.store(true, Ordering::Release);
        Ok(())
    }

    pub fn end_graph_capture(&self) -> Result<CudaGraph> {
        let mut exec: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { dk_graph_end_capture(self.raw.as_ptr(), &mut exec) };
        self.capturing_graph.store(false, Ordering::Release);
        if rc != 0 || exec.is_null() {
            bail!("dk_graph_end_capture failed: {rc}");
        }
        Ok(CudaGraph {
            ctx: Arc::new(()),
            exec,
        })
    }

    pub fn launch_graph(&self, graph: &CudaGraph) -> Result<()> {
        self.check_cancelled()?;
        let rc = unsafe { dk_graph_launch(self.raw.as_ptr(), graph.exec) };
        if rc != 0 {
            bail!("dk_graph_launch failed: {rc}");
        }
        Ok(())
    }
}

impl ComputeBackend for CudaBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cuda
    }

    fn vram_budget_bytes(&self) -> usize {
        unsafe { dk_cuda_budget_bytes(self.raw.as_ptr()) }
    }

    fn allocated_vram_bytes(&self) -> usize {
        unsafe { dk_cuda_allocated_bytes(self.raw.as_ptr()) }
    }

    fn peak_vram_bytes(&self) -> usize {
        unsafe { dk_cuda_peak_bytes(self.raw.as_ptr()) }
    }

    fn hardware_used_delta_bytes(&self) -> usize {
        unsafe { dk_cuda_nvml_delta_bytes(self.raw.as_ptr()) }
    }

    fn reset_peak_stats(&self) {
        unsafe { dk_cuda_reset_peak(self.raw.as_ptr()) }
    }

    fn sync_all(&self) -> Result<()> {
        self.sync_dma()?;
        self.sync_compute()
    }

    #[cfg(all(feature = "metal", not(feature = "cuda"), target_os = "macos"))]
    fn max_single_alloc_bytes(&self) -> usize {
        metal::max_buffer_length(self.raw.as_ptr())
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        unsafe { dk_cuda_destroy(self.raw.as_ptr()) };
    }
}

pub struct CudaGraph {
    #[allow(dead_code)]
    ctx: Arc<()>,
    exec: *mut c_void,
}

unsafe impl Send for CudaGraph {}
unsafe impl Sync for CudaGraph {}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe { dk_graph_destroy(self.exec) };
    }
}

pub struct GpuEvent {
    ev: *mut c_void,
}

unsafe impl Send for GpuEvent {}
unsafe impl Sync for GpuEvent {}

impl GpuEvent {
    pub fn new() -> Result<Self> {
        let mut ev = std::ptr::null_mut();
        let rc = unsafe { dk_event_create(&mut ev) };
        if rc != 0 || ev.is_null() {
            bail!("dk_event_create failed");
        }
        Ok(Self { ev })
    }

    pub fn new_on(backend: &CudaBackend) -> Result<Self> {
        let mut ev = std::ptr::null_mut();
        let rc = unsafe { dk_event_create_on_ctx(backend.raw.as_ptr(), &mut ev) };
        if rc != 0 || ev.is_null() {
            bail!("dk_event_create_on_ctx failed on device {}", backend.device_ordinal());
        }
        Ok(Self { ev })
    }

    pub fn record(&self, stream: *mut c_void) -> Result<()> {
        let rc = unsafe { dk_event_record(self.ev, stream) };
        if rc != 0 {
            bail!("dk_event_record failed");
        }
        Ok(())
    }

    pub fn wait_on(&self, stream: *mut c_void) -> Result<()> {
        let rc = unsafe { dk_stream_wait_event(stream, self.ev) };
        if rc != 0 {
            bail!("dk_stream_wait_event failed");
        }
        Ok(())
    }

    pub fn synchronize(&self) -> Result<()> {
        let rc = unsafe { dk_event_sync(self.ev) };
        if rc != 0 {
            bail!("dk_event_sync failed");
        }
        Ok(())
    }
}

impl Drop for GpuEvent {
    fn drop(&mut self) {
        unsafe { dk_event_destroy(self.ev) };
    }
}

/// Physical VMM allocation (`cuMemAddressReserve` + `cuMemCreate` + `cuMemMap`) that
/// releases 100% of physical VRAM immediately on drop (zero caching-allocator retention).
pub struct VmmAllocation {
    backend: Arc<CudaBackend>,
    ptr: *mut c_void,
    req_bytes: usize,
    mapped_bytes: usize,
    handle: u64,
}

unsafe impl Send for VmmAllocation {}
unsafe impl Sync for VmmAllocation {}

impl VmmAllocation {
    pub fn alloc(backend: &Arc<CudaBackend>, bytes: usize) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        let mut mapped = 0usize;
        let mut handle = 0u64;
        let rc = unsafe { dk_vmm_alloc(backend.raw.as_ptr(), bytes, &mut ptr, &mut mapped, &mut handle) };
        if rc != 0 || ptr.is_null() {
            bail!(
                "VMM alloc of {:.2} MiB refused (rc={rc}, used={:.2} MiB / budget={:.2} MiB)",
                bytes as f64 / (1024.0 * 1024.0),
                backend.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
                backend.vram_budget_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
        Ok(Self {
            backend: Arc::clone(backend),
            ptr,
            req_bytes: bytes,
            mapped_bytes: mapped,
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
        let rc = unsafe { dk_memset_async(self.ptr, 0, self.req_bytes, stream) };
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
        let rc = unsafe {
            dk_memcpy_h2d_async(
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
        let rc = unsafe {
            dk_memcpy_d2h_async(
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
        let stream = self.backend.compute_stream();
        let rc = unsafe {
            dk_memcpy_d2h_async(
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
            dk_vmm_grant_peers(self.backend.raw.as_ptr(), self.ptr, self.mapped_bytes)
        };
        if rc != 0 {
            bail!("dk_vmm_grant_peers failed");
        }
        Ok(())
    }

    /// Unmaps physical VMM pages in place (`0` bytes residual VMM), returning freed mapped bytes.
    pub fn unmap(&mut self) -> usize {
        if self.ptr.is_null() || self.mapped_bytes == 0 {
            return 0;
        }
        let freed = self.mapped_bytes;
        let _ = unsafe {
            dk_vmm_free(
                self.backend.raw.as_ptr(),
                self.ptr,
                self.mapped_bytes,
                self.handle,
            )
        };
        self.ptr = std::ptr::null_mut();
        self.mapped_bytes = 0;
        self.handle = 0;
        freed
    }
}

impl Drop for VmmAllocation {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.mapped_bytes > 0 {
            let _ = unsafe {
                dk_vmm_free(
                    self.backend.raw.as_ptr(),
                    self.ptr,
                    self.mapped_bytes,
                    self.handle,
                )
            };
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PinnedBacking {
    CudaHostAlloc,
    HugeMmap { mapped_bytes: usize, registered: bool },
}

/// Page-locked host buffer (`cudaHostAllocPortable` or 2 MiB `MADV_HUGEPAGE` + `cudaHostRegisterPortable`) for full-speed async PCIe DMA.
pub struct PinnedHostBuffer {
    ptr: *mut u8,
    len: usize,
    backing: PinnedBacking,
}

unsafe impl Send for PinnedHostBuffer {}
unsafe impl Sync for PinnedHostBuffer {}

impl PinnedHostBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_len = bytes.max(64);
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { dk_host_alloc_pinned(alloc_len, &mut ptr) };
        if rc != 0 || ptr.is_null() {
            bail!("dk_host_alloc_pinned({alloc_len}) failed");
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len: bytes,
            backing: PinnedBacking::CudaHostAlloc,
        })
    }

    /// Reserves a 2 MiB `MADV_HUGEPAGE` anonymous host region without faulting or pinning yet,
    /// so Rayon threads can fault 2 MiB pages in parallel while writing weights before `register_cuda()`.
    pub fn alloc_huge_unpinned(bytes: usize) -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        let mut mapped = 0usize;
        let rc = unsafe { dk_host_alloc_huge_unpinned(bytes.max(4096), &mut ptr, &mut mapped) };
        if rc != 0 || ptr.is_null() || mapped == 0 {
            bail!("dk_host_alloc_huge_unpinned({bytes}) failed");
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len: bytes,
            backing: PinnedBacking::HugeMmap {
                mapped_bytes: mapped,
                registered: false,
            },
        })
    }

    /// Registers an `alloc_huge_unpinned` buffer with CUDA (`cudaHostRegisterPortable`) after parallel population.
    pub fn register_cuda(&mut self) -> Result<()> {
        if let PinnedBacking::HugeMmap {
            mapped_bytes,
            registered,
        } = &mut self.backing
        {
            if !*registered {
                let rc = unsafe { dk_host_register_pinned(self.ptr as *mut c_void, *mapped_bytes) };
                if rc != 0 {
                    bail!("dk_host_register_pinned({mapped_bytes}) refused (rc={rc})");
                }
                *registered = true;
            }
        }
        Ok(())
    }

    /// Best-effort CUDA host registration: returns `true` when direct pinned DMA is active, or `false`
    /// when Windows/WSL2 WDDM NonLocal aperture or `RLIMIT_MEMLOCK` quota was reached (in which case
    /// `copy_to_vmm` / `copy_from_vmm` stream seamlessly through the `2 x 32 MiB` pinned DMA staging ring).
    #[inline]
    pub fn try_register_cuda(&mut self) -> bool {
        self.register_cuda().is_ok()
    }

    #[inline]
    pub fn is_registered(&self) -> bool {
        match self.backing {
            PinnedBacking::CudaHostAlloc => true,
            PinnedBacking::HugeMmap { registered, .. } => registered,
        }
    }

    /// Transfers `self[src_offset .. src_offset + len]` into `dst[dst_offset .. dst_offset + len]`
    /// via zero-copy async DMA when registered, or via `dst.backend`'s double-buffered `2 x 32 MiB`
    /// pinned staging ring when unregistered under WDDM aperture caps.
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
        if self.is_registered() {
            dst.copy_from_host_async(dst_offset, &self.as_slice()[src_offset..src_offset + len], stream)
        } else {
            let rc = unsafe {
                dk_memcpy_h2d_staged(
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
    /// via zero-copy async DMA when registered, or via `src.backend`'s double-buffered `2 x 32 MiB`
    /// pinned staging ring when unregistered under WDDM aperture caps.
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
        if self.is_registered() {
            src.copy_to_host_async(src_offset, &mut self.as_mut_slice()[dst_offset..dst_offset + len], stream)
        } else {
            let rc = unsafe {
                dk_memcpy_d2h_staged(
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
                unsafe { dk_host_free_pinned_sized(self.ptr as *mut c_void, self.len.max(64)) };
            }
            PinnedBacking::HugeMmap {
                mapped_bytes,
                registered,
            } => {
                unsafe {
                    dk_host_free_huge(
                        self.ptr as *mut c_void,
                        mapped_bytes,
                        if registered { 1 } else { 0 },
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
    let rc = dk_memcpy_d2d_async(dst, src, bytes, stream);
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
    let rc = dk_memcpy_2d_d2d_async(dst, dpitch, src, spitch, width_bytes, height_rows, stream);
    if rc != 0 {
        bail!("dk_memcpy_2d_d2d_async failed");
    }
    Ok(())
}

pub unsafe fn memset_async(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = dk_memset_async(dst, val, bytes, stream);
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
    let rc = dk_memcpy_peer_async(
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
    host_ptr: *mut u8,
    dev_ptr: *mut c_void,
    len: usize,
}

unsafe impl Send for MappedPortableBuffer {}
unsafe impl Sync for MappedPortableBuffer {}

impl MappedPortableBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let req = bytes.max(256);
        let mut hp = std::ptr::null_mut();
        let mut dp = std::ptr::null_mut();
        let rc = unsafe { dk_host_alloc_mapped_portable(req, &mut hp, &mut dp) };
        if rc != 0 || hp.is_null() || dp.is_null() {
            bail!("dk_host_alloc_mapped_portable({req}) failed (rc={rc})");
        }
        Ok(Self {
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
            unsafe { dk_host_free_pinned(self.host_ptr as *mut c_void) };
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
        let rc = unsafe { dk_ipc_open_handle(self.backend.raw.as_ptr(), handle.as_ptr(), &mut base_ptr) };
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
                let _ = unsafe { dk_ipc_close_handle(self.backend.raw.as_ptr(), base_ptr) };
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
        let rc = unsafe {
            dk_ipc_alloc_exportable(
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
            dk_memcpy_h2d_async(self.ptr, src.as_ptr() as *const c_void, src.len(), stream)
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
            dk_memcpy_d2h_async(dst.as_mut_ptr() as *mut c_void, self.ptr, dst.len(), stream)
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
            let _ = unsafe {
                dk_ipc_free_exportable(self.backend.raw.as_ptr(), self.ptr, self.aligned_bytes)
            };
        }
    }
}

#[allow(dead_code)]
fn _check_pod() {
    let _ = bf16::from_f32(1.0);
    let _ = f16::from_f32(1.0);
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
            let rc = unsafe {
                dk_memcpy_d2h_async(
                    v0.as_mut_ptr() as *mut c_void,
                    p0,
                    16,
                    be.compute_stream(),
                )
            };
            assert_eq!(rc, 0);
            be.sync_compute().unwrap();
            let out = [v0[0] * 3.0, v0[1] * 3.0, v0[2] * 3.0, v0[3] * 3.0];
            let rc2 = unsafe {
                dk_memcpy_h2d_async(p1, out.as_ptr() as *const c_void, 16, be.compute_stream())
            };
            assert_eq!(rc2, 0);
            be.sync_compute().unwrap();
            return;
        }
        #[cfg(all(dk_no_cuda, feature = "xpu"))]
        let _vram = crate::xpu::tests::shared_vram();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        let before = be.allocated_vram_bytes();
        if be.memory_telemetry().wddm_mode.is_wddm() {
            // Legacy 64-byte cudaIpcMemHandle_t is unsupported under Windows/WSL2 WDDM; verify
            // clean refusal with 0 leaked VMM bytes so RPC callers fall back to DKSV binary frames.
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
        let ram = query_host_ram_info();
        assert!(ram.total_bytes > (256 << 20), "host total RAM must be detected");
        assert!(ram.avail_bytes > 0, "host avail RAM must be detected");
        assert!(ram.pinned_quota_bytes >= (128 << 20), "pinned quota must be >= 128 MiB");

        #[cfg(all(dk_no_cuda, feature = "xpu"))]
        let _vram = crate::xpu::tests::shared_vram();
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

        // Verify 72 MiB unregistered VirtualAlloc/mmap buffer round-trips across 3 x 32 MiB chunks
        // of the double-buffered pinned DMA staging ring with bit-exact fidelity.
        let byte_len = 72 << 20;
        let mut unpinned_src = PinnedHostBuffer::alloc_huge_unpinned(byte_len).unwrap();
        assert!(!unpinned_src.is_registered());
        for (i, chunk) in unpinned_src.as_mut_slice().chunks_exact_mut(4096).enumerate() {
            let tag = (i as u32).wrapping_mul(2654435761).to_le_bytes();
            chunk[0..4].copy_from_slice(&tag);
            chunk[4092..4096].copy_from_slice(&tag);
        }

        let vmm = VmmAllocation::alloc(&be, byte_len).unwrap();
        unpinned_src
            .copy_to_vmm(0, byte_len, &vmm, 0, be.dma_stream())
            .unwrap();

        let mut unpinned_dst = PinnedHostBuffer::alloc_huge_unpinned(byte_len).unwrap();
        assert!(!unpinned_dst.is_registered());
        unpinned_dst
            .copy_from_vmm(0, byte_len, &vmm, 0, be.dma_stream())
            .unwrap();
        be.sync_dma().unwrap();

        assert_eq!(unpinned_src.as_slice(), unpinned_dst.as_slice());
    }
}
