//! Per-backend runtime HAL driver vtable (`HalDriverVtable`) and thread-local backend binding.
//!
//! Every compiled hardware backend (`cuda`, `rocm`, `xpu`, `metal`, `vulkan`, plus `cpu_stubs`)
//! populates a static [`HalDriverVtable`] without symbol shadowing or mutually exclusive Cargo
//! features. Each [`crate::CudaBackend`] (`GpuContext`) and RAII handle (`VmmAllocation`,
//! `CudaGraph`, `GpuEvent`, `PinnedHostBuffer`, `MappedPortableBuffer`) stores a `&'static
//! HalDriverVtable` reference so multi-backend builds execute with zero symbol collisions and
//! `~0.3 ns` indirect call overhead.

use crate::{cpu_stubs, BackendCapabilities, BackendKind, BackendRegistry, RawCudaCtx};
use std::cell::Cell;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU8, Ordering};
use std::sync::Once;

const UNSET_BACKEND_KIND: u8 = 0xFF;

/// Records the most recently opened hardware `BackendKind` across the process so newly spawned
/// worker threads (for example Rayon pools) inherit the opened backend automatically before any
/// explicit per-thread `bind_thread` call.
static LAST_OPENED_BACKEND: AtomicU8 = AtomicU8::new(UNSET_BACKEND_KIND);

thread_local! {
    static TLS_BOUND_BACKEND: Cell<u8> = const { Cell::new(UNSET_BACKEND_KIND) };
}

#[inline]
fn kind_from_u8(v: u8) -> Option<BackendKind> {
    match v {
        0 => Some(BackendKind::Cuda),
        1 => Some(BackendKind::Rocm),
        2 => Some(BackendKind::Xpu),
        3 => Some(BackendKind::Metal),
        4 => Some(BackendKind::Vulkan),
        5 => Some(BackendKind::Cpu),
        _ => None,
    }
}

/// Binds the current OS thread to `kind` for context-free HAL and kernel dispatch.
#[inline]
pub fn bind_thread_backend_kind(kind: BackendKind) {
    TLS_BOUND_BACKEND.with(|c| c.set(kind as u8));
}

/// Records `kind` as the active backend on this thread and updates the process-wide default
/// inherited by fresh worker threads that have not called `bind_thread` yet.
#[inline]
pub(crate) fn note_opened_backend_kind(kind: BackendKind) {
    if kind == BackendKind::Cpu {
        // Beside a hardware backend the CPU backend runs on threads bound to it by name;
        // threads nobody bound keep going to the hardware.
        let _ = LAST_OPENED_BACKEND.compare_exchange(
            UNSET_BACKEND_KIND,
            kind as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    } else {
        LAST_OPENED_BACKEND.store(kind as u8, Ordering::Release);
    }
    bind_thread_backend_kind(kind);
}

/// What the calling thread is bound to: the kind of backend its calls go to, which may be
/// none yet, and the driver context it is in as the CUDA layer built into this binary
/// reads it, which may be none. Dropping this binds the thread as it was when this was
/// made.
///
/// The driver context is whichever the thread is in, also one that another library in
/// the process made and before any backend has been opened. When the driver cannot be
/// asked, what the thread is in is not known, and its driver context is then left alone:
/// not knowing is not taken for none.
///
/// For a caller that lends its thread to others, as the host memory pool does when it
/// asks holders for memory. They bind the thread to backends of their own to wait for
/// streams and to free what they hold, and a backend that goes on the thread binds it
/// too. The caller is in the middle of work on another backend, on another device, or on
/// none, and its next call that goes by the thread's binding must find it unchanged.
///
/// A driver loaded from a library binds threads to contexts of its own; of those only the
/// kind is kept.
pub struct ThreadBinding {
    kind: u8,
    #[cfg(dk_has_cuda_hal)]
    device: Option<[*mut c_void; 2]>,
    /// Put back on the thread it was read on.
    _of_this_thread: std::marker::PhantomData<*mut ()>,
}

impl ThreadBinding {
    /// Reads the calling thread's binding, to put it back when the result is dropped.
    pub fn keep() -> Self {
        Self {
            kind: TLS_BOUND_BACKEND.with(Cell::get),
            #[cfg(dk_has_cuda_hal)]
            device: cuda_ffi::thread_binding(),
            _of_this_thread: std::marker::PhantomData,
        }
    }
}

impl Drop for ThreadBinding {
    fn drop(&mut self) {
        TLS_BOUND_BACKEND.with(|c| c.set(self.kind));
        #[cfg(dk_has_cuda_hal)]
        if let Some(device) = self.device {
            cuda_ffi::restore_thread_binding(device);
        }
    }
}

/// Returns the `BackendKind` bound to the current OS thread in `O(1)` (`~0.3 ns` TLS read).
/// If this thread has never bound a backend, inherits the most recently opened backend in this
/// process (or `BackendRegistry::resolve_default_kind()` if none has been opened yet).
#[inline(always)]
pub fn active_thread_backend_kind() -> BackendKind {
    TLS_BOUND_BACKEND.with(|c| {
        if let Some(k) = kind_from_u8(c.get()) {
            return k;
        }
        let resolved = kind_from_u8(LAST_OPENED_BACKEND.load(Ordering::Acquire))
            .unwrap_or_else(|| BackendRegistry::resolve_default_kind().unwrap_or(BackendKind::Cpu));
        c.set(resolved as u8);
        resolved
    })
}

/// Complete low-level HAL driver dispatch table for one [`BackendKind`].
#[repr(C)]
#[allow(clippy::type_complexity)]
pub struct HalDriverVtable {
    pub kind: BackendKind,
    pub device_count: unsafe fn() -> i32,
    pub bind_thread: unsafe fn(ctx: *mut RawCudaCtx),
    pub device_ordinal: unsafe fn(ctx: *mut RawCudaCtx) -> i32,
    pub init_device:
        unsafe fn(device_ordinal: i32, budget_bytes: usize, out_ctx: *mut *mut RawCudaCtx) -> i32,
    pub destroy: unsafe fn(ctx: *mut RawCudaCtx),
    pub enable_p2p_clique:
        unsafe fn(ctxs: *const *mut RawCudaCtx, num_ctxs: i32, out_all_p2p: *mut i32) -> i32,
    pub vmm_grant_peers:
        unsafe fn(ctx: *mut RawCudaCtx, ptr: *mut c_void, mapped_bytes: usize) -> i32,
    pub memcpy_peer_async: unsafe fn(
        dst: *mut c_void,
        dst_ctx: *mut RawCudaCtx,
        src: *const c_void,
        src_ctx: *mut RawCudaCtx,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32,
    pub ipc_open_handle: unsafe fn(
        ctx: *mut RawCudaCtx,
        handle_64: *const u8,
        out_base_ptr: *mut *mut c_void,
    ) -> i32,
    pub ipc_close_handle: unsafe fn(ctx: *mut RawCudaCtx, base_ptr: *mut c_void) -> i32,
    pub ipc_alloc_exportable: unsafe fn(
        ctx: *mut RawCudaCtx,
        req_bytes: usize,
        out_ptr: *mut *mut c_void,
        out_aligned_bytes: *mut usize,
        out_handle_64: *mut u8,
    ) -> i32,
    pub ipc_free_exportable:
        unsafe fn(ctx: *mut RawCudaCtx, ptr: *mut c_void, aligned_bytes: usize) -> i32,
    pub host_alloc_mapped_portable: unsafe fn(
        bytes: usize,
        out_host_ptr: *mut *mut c_void,
        out_dev_ptr: *mut *mut c_void,
    ) -> i32,
    pub event_create_on_ctx: unsafe fn(ctx: *mut RawCudaCtx, out_ev: *mut *mut c_void) -> i32,
    pub nvml_delta_bytes: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub wddm_pressure: unsafe fn(
        ctx: *mut RawCudaCtx,
        out_local_budget: *mut usize,
        out_local_usage: *mut usize,
        out_nonlocal_usage: *mut usize,
    ),
    pub memory_telemetry: unsafe fn(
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
    ),
    pub host_ram_info: unsafe fn(
        out_total_bytes: *mut usize,
        out_avail_bytes: *mut usize,
        out_pinned_used_bytes: *mut usize,
        out_pinned_quota_bytes: *mut usize,
    ),
    pub set_budget_bytes: unsafe fn(ctx: *mut RawCudaCtx, new_budget_bytes: usize),
    pub allocated_bytes: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub free_hw_bytes: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub peak_bytes: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub budget_bytes: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub vmm_granularity: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub reset_peak: unsafe fn(ctx: *mut RawCudaCtx),
    pub compute_stream: unsafe fn(ctx: *mut RawCudaCtx) -> *mut c_void,
    pub dma_stream: unsafe fn(ctx: *mut RawCudaCtx) -> *mut c_void,
    pub lt_workspace: unsafe fn(ctx: *mut RawCudaCtx, out_bytes: *mut usize) -> *mut c_void,
    /// Hands the context the workspace its library calls use, of the length `lt_workspace`
    /// reports. Called when `lt_workspace` returns no address: the context then takes its
    /// workspace from the device's memory pool and does not allocate one.
    pub set_lt_workspace: unsafe fn(ctx: *mut RawCudaCtx, ptr: *mut c_void) -> i32,
    pub vmm_alloc: unsafe fn(
        ctx: *mut RawCudaCtx,
        req_bytes: usize,
        out_ptr: *mut *mut c_void,
        out_mapped: *mut usize,
        out_handle: *mut u64,
    ) -> i32,
    pub vmm_free:
        unsafe fn(ctx: *mut RawCudaCtx, ptr: *mut c_void, mapped_bytes: usize, handle: u64) -> i32,
    /// Reserves a device address range that pages are mapped into; holds no physical memory.
    pub vmm_range_reserve:
        unsafe fn(ctx: *mut RawCudaCtx, bytes: usize, out_ptr: *mut *mut c_void) -> i32,
    pub vmm_range_free: unsafe fn(ctx: *mut RawCudaCtx, ptr: *mut c_void, bytes: usize) -> i32,
    /// Maps one page at `ptr`. `*inout_handle == 0` creates the physical page and returns its
    /// handle; a nonzero handle is one that was unmapped without release.
    pub vmm_page_map: unsafe fn(
        ctx: *mut RawCudaCtx,
        ptr: *mut c_void,
        bytes: usize,
        inout_handle: *mut u64,
    ) -> i32,
    /// Unmaps the page at `ptr`; `release != 0` also returns its physical memory.
    pub vmm_page_unmap: unsafe fn(
        ctx: *mut RawCudaCtx,
        ptr: *mut c_void,
        bytes: usize,
        handle: u64,
        release: i32,
    ) -> i32,
    pub host_alloc_pinned: unsafe fn(bytes: usize, out_ptr: *mut *mut c_void) -> i32,
    pub host_free_pinned: unsafe fn(ptr: *mut c_void),
    pub host_free_pinned_sized: unsafe fn(ptr: *mut c_void, bytes: usize),
    pub host_alloc_huge_unpinned:
        unsafe fn(bytes: usize, out_ptr: *mut *mut c_void, out_mapped: *mut usize) -> i32,
    /// `0` once the pages are locked, and `HOST_PAGE_LOCK_OVER_QUOTA` when the driver's quota
    /// of page-locked host memory has no room for them: no other failure answers that.
    pub host_register_pinned: unsafe fn(ptr: *mut c_void, mapped_bytes: usize) -> i32,
    pub host_free_huge: unsafe fn(ptr: *mut c_void, mapped_bytes: usize, is_registered: i32),
    pub memcpy_h2d_staged: unsafe fn(
        ctx: *mut RawCudaCtx,
        dst_dev: *mut c_void,
        src_unpinned: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32,
    pub memcpy_d2h_staged: unsafe fn(
        ctx: *mut RawCudaCtx,
        dst_unpinned: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32,
    pub memcpy_h2d_async:
        unsafe fn(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32,
    pub memcpy_d2h_async:
        unsafe fn(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32,
    pub memcpy_d2d_async:
        unsafe fn(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32,
    pub memcpy_2d_d2d_async: unsafe fn(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width_bytes: usize,
        height_rows: usize,
        stream: *mut c_void,
    ) -> i32,
    pub memset_async:
        unsafe fn(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32,
    pub stream_sync: unsafe fn(stream: *mut c_void) -> i32,
    pub event_create: unsafe fn(out_ev: *mut *mut c_void) -> i32,
    pub event_destroy: unsafe fn(ev: *mut c_void),
    pub event_record: unsafe fn(ev: *mut c_void, stream: *mut c_void) -> i32,
    pub stream_wait_event: unsafe fn(stream: *mut c_void, ev: *mut c_void) -> i32,
    pub event_sync: unsafe fn(ev: *mut c_void) -> i32,
    pub graph_begin_capture: unsafe fn(ctx: *mut RawCudaCtx) -> i32,
    pub graph_end_capture: unsafe fn(ctx: *mut RawCudaCtx, out_exec: *mut *mut c_void) -> i32,
    pub graph_launch: unsafe fn(ctx: *mut RawCudaCtx, exec: *mut c_void) -> i32,
    pub graph_destroy: unsafe fn(exec: *mut c_void),
    pub gemm_prewarm: unsafe fn(
        ctx: *mut RawCudaCtx,
        m: i64,
        n: i64,
        k: i64,
        dtype_code: i32,
        has_bias: i32,
    ) -> i32,
    pub gemm_float: unsafe fn(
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
    ) -> i32,
    /// `gemm_float` for `m` rows of a product of `plan_m` rows, with that product's
    /// algorithm. `-2`, having written nothing, when the backend cannot.
    pub gemm_float_rows: unsafe fn(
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
        plan_m: i64,
    ) -> i32,
    pub gemm_s8_s32: unsafe fn(
        ctx: *mut RawCudaCtx,
        a: *const i8,
        b: *const i8,
        c: *mut i32,
        m: i64,
        n: i64,
        k: i64,
    ) -> i32,
    pub gemm_fp8_bf16: unsafe fn(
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
    ) -> i32,
    pub gemm_mxfp8_bf16: unsafe fn(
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
    ) -> i32,
    pub capabilities: unsafe fn(ctx: *mut RawCudaCtx) -> BackendCapabilities,
    pub max_single_alloc_bytes: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub clone_lane: unsafe fn(parent: *mut RawCudaCtx, out_ctx: *mut *mut RawCudaCtx) -> i32,
    pub bind_ordinal: unsafe fn(device_ordinal: i32),
    pub host_unregister_pinned: unsafe fn(ptr: *mut c_void, mapped_bytes: usize) -> i32,
    pub host_decommit_flush: unsafe fn(),
    pub wddm_deficit_bytes: unsafe fn(ctx: *mut RawCudaCtx, min_free_headroom: usize) -> usize,
    pub external_phys_used_bytes: unsafe fn(ctx: *mut RawCudaCtx) -> usize,
    pub set_external_inproc_bytes: unsafe fn(device_ordinal: i32, bytes: usize),
    pub invalidate_pressure_poll: unsafe fn(ctx: *mut RawCudaCtx),
    pub device_uuid: Option<unsafe extern "C" fn(ctx: *mut RawCudaCtx, out: *mut u8) -> i32>,
    pub context_bytes: Option<unsafe extern "C" fn(ctx: *mut RawCudaCtx, growth_only: i32) -> usize>,
    pub idle_context_bytes: Option<unsafe extern "C" fn(ordinal: i32) -> usize>,
    pub process_vram_bytes: Option<unsafe extern "C" fn(ordinal: i32) -> usize>,
    pub can_access_peer: Option<unsafe extern "C" fn(source: i32, target: i32) -> i32>,
}

unsafe fn cpu_capabilities(_ctx: *mut RawCudaCtx) -> BackendCapabilities {
    BackendCapabilities {
        kind: BackendKind::Cpu,
        device_ordinal: 0,
        is_unified_memory: true,
        is_wddm: false,
        supports_vmm: false,
        supports_command_graph: false,
        supports_cross_process_ipc: false,
        supports_bf16_matrix: false,
        supports_int8_matrix: false,
        supports_fp8_matrix: false,
        supports_fp4_matrix: false,
    }
}

unsafe fn unlimited_single_alloc(_ctx: *mut RawCudaCtx) -> usize {
    usize::MAX
}

unsafe fn stub_clone_lane(_parent: *mut RawCudaCtx, _out_ctx: *mut *mut RawCudaCtx) -> i32 {
    -1
}

unsafe fn stub_bind_ordinal(_device_ordinal: i32) {}

unsafe fn stub_host_unregister_pinned(_ptr: *mut c_void, _mapped_bytes: usize) -> i32 {
    -1
}

unsafe fn stub_host_decommit_flush() {}

unsafe fn stub_wddm_deficit_bytes(_ctx: *mut RawCudaCtx, _min_free_headroom: usize) -> usize {
    0
}

unsafe fn stub_external_phys_used_bytes(_ctx: *mut RawCudaCtx) -> usize {
    0
}

unsafe fn stub_set_external_inproc_bytes(_device_ordinal: i32, _bytes: usize) {}

unsafe fn stub_invalidate_pressure_poll(_ctx: *mut RawCudaCtx) {}

pub static CPU_STUB_HAL_VTABLE: HalDriverVtable = HalDriverVtable {
    kind: BackendKind::Cpu,
    device_count: cpu_stubs::dk_cuda_device_count,
    bind_thread: cpu_stubs::dk_cuda_bind_thread,
    device_ordinal: cpu_stubs::dk_cuda_device_ordinal,
    init_device: cpu_stubs::dk_cuda_init_device,
    destroy: cpu_stubs::dk_cuda_destroy,
    enable_p2p_clique: cpu_stubs::dk_cuda_enable_p2p_clique,
    vmm_grant_peers: cpu_stubs::dk_vmm_grant_peers,
    memcpy_peer_async: cpu_stubs::dk_memcpy_peer_async,
    ipc_open_handle: cpu_stubs::dk_ipc_open_handle,
    ipc_close_handle: cpu_stubs::dk_ipc_close_handle,
    ipc_alloc_exportable: cpu_stubs::dk_ipc_alloc_exportable,
    ipc_free_exportable: cpu_stubs::dk_ipc_free_exportable,
    host_alloc_mapped_portable: cpu_stubs::dk_host_alloc_mapped_portable,
    event_create_on_ctx: cpu_stubs::dk_event_create_on_ctx,
    nvml_delta_bytes: cpu_stubs::dk_cuda_nvml_delta_bytes,
    wddm_pressure: cpu_stubs::dk_cuda_wddm_pressure,
    memory_telemetry: cpu_stubs::dk_cuda_memory_telemetry,
    host_ram_info: cpu_stubs::dk_host_ram_info,
    set_budget_bytes: cpu_stubs::dk_cuda_set_budget_bytes,
    allocated_bytes: cpu_stubs::dk_cuda_allocated_bytes,
    free_hw_bytes: cpu_stubs::dk_cuda_free_hw_bytes,
    peak_bytes: cpu_stubs::dk_cuda_peak_bytes,
    budget_bytes: cpu_stubs::dk_cuda_budget_bytes,
    vmm_granularity: cpu_stubs::dk_cuda_vmm_granularity,
    reset_peak: cpu_stubs::dk_cuda_reset_peak,
    compute_stream: cpu_stubs::dk_cuda_compute_stream,
    dma_stream: cpu_stubs::dk_cuda_dma_stream,
    lt_workspace: cpu_stubs::dk_cuda_lt_workspace,
    set_lt_workspace: cpu_stubs::dk_cuda_set_lt_workspace,
    vmm_alloc: cpu_stubs::dk_vmm_alloc,
    vmm_free: cpu_stubs::dk_vmm_free,
    vmm_range_reserve: cpu_stubs::dk_vmm_range_reserve,
    vmm_range_free: cpu_stubs::dk_vmm_range_free,
    vmm_page_map: cpu_stubs::dk_vmm_page_map,
    vmm_page_unmap: cpu_stubs::dk_vmm_page_unmap,
    host_alloc_pinned: cpu_stubs::dk_host_alloc_pinned,
    host_free_pinned: cpu_stubs::dk_host_free_pinned,
    host_free_pinned_sized: cpu_stubs::dk_host_free_pinned_sized,
    host_alloc_huge_unpinned: cpu_stubs::dk_host_alloc_huge_unpinned,
    host_register_pinned: cpu_stubs::dk_host_register_pinned,
    host_free_huge: cpu_stubs::dk_host_free_huge,
    memcpy_h2d_staged: cpu_stubs::dk_memcpy_h2d_staged,
    memcpy_d2h_staged: cpu_stubs::dk_memcpy_d2h_staged,
    memcpy_h2d_async: cpu_stubs::dk_memcpy_h2d_async,
    memcpy_d2h_async: cpu_stubs::dk_memcpy_d2h_async,
    memcpy_d2d_async: cpu_stubs::dk_memcpy_d2d_async,
    memcpy_2d_d2d_async: cpu_stubs::dk_memcpy_2d_d2d_async,
    memset_async: cpu_stubs::dk_memset_async,
    stream_sync: cpu_stubs::dk_stream_sync,
    event_create: cpu_stubs::dk_event_create,
    event_destroy: cpu_stubs::dk_event_destroy,
    event_record: cpu_stubs::dk_event_record,
    stream_wait_event: cpu_stubs::dk_stream_wait_event,
    event_sync: cpu_stubs::dk_event_sync,
    graph_begin_capture: cpu_stubs::dk_graph_begin_capture,
    graph_end_capture: cpu_stubs::dk_graph_end_capture,
    graph_launch: cpu_stubs::dk_graph_launch,
    graph_destroy: cpu_stubs::dk_graph_destroy,
    gemm_prewarm: cpu_stubs::dk_gemm_prewarm,
    gemm_float: cpu_stubs::dk_gemm_float,
    gemm_float_rows: cpu_stubs::dk_gemm_float_rows,
    gemm_s8_s32: cpu_stubs::dk_gemm_s8_s32,
    gemm_fp8_bf16: cpu_stubs::dk_gemm_fp8_bf16,
    gemm_mxfp8_bf16: cpu_stubs::dk_gemm_mxfp8_bf16,
    capabilities: cpu_capabilities,
    max_single_alloc_bytes: unlimited_single_alloc,
    clone_lane: stub_clone_lane,
    bind_ordinal: stub_bind_ordinal,
    host_unregister_pinned: stub_host_unregister_pinned,
    host_decommit_flush: stub_host_decommit_flush,
    wddm_deficit_bytes: stub_wddm_deficit_bytes,
    external_phys_used_bytes: stub_external_phys_used_bytes,
    set_external_inproc_bytes: stub_set_external_inproc_bytes,
    invalidate_pressure_poll: stub_invalidate_pressure_poll,
    device_uuid: None,
    context_bytes: None,
    idle_context_bytes: None,
    process_vram_bytes: None,
    can_access_peer: None,
};

/// The CPU backend: host memory as device memory, and work that runs when it is called. See
/// `crate::cpu`. Entries a CPU has no counterpart for (peers, IPC, page mapping, command
/// graphs, low-bit matrix products) refuse through `cpu_stubs`.
pub static CPU_HAL_VTABLE: HalDriverVtable = HalDriverVtable {
    kind: BackendKind::Cpu,
    device_count: crate::cpu::device_count,
    bind_thread: crate::cpu::bind_thread,
    device_ordinal: crate::cpu::device_ordinal,
    init_device: crate::cpu::init_device,
    destroy: crate::cpu::destroy,
    event_create_on_ctx: crate::cpu::event_create_on_ctx,
    memory_telemetry: crate::cpu::memory_telemetry,
    set_budget_bytes: crate::cpu::set_budget_bytes,
    allocated_bytes: crate::cpu::allocated_bytes,
    free_hw_bytes: crate::cpu::free_hw_bytes,
    peak_bytes: crate::cpu::peak_bytes,
    budget_bytes: crate::cpu::budget_bytes,
    vmm_granularity: crate::cpu::vmm_granularity,
    reset_peak: crate::cpu::reset_peak,
    compute_stream: crate::cpu::compute_stream,
    dma_stream: crate::cpu::dma_stream,
    vmm_alloc: crate::cpu::vmm_alloc,
    vmm_free: crate::cpu::vmm_free,
    memcpy_h2d_staged: crate::cpu::memcpy_staged,
    memcpy_d2h_staged: crate::cpu::memcpy_staged,
    memcpy_h2d_async: crate::cpu::memcpy,
    memcpy_d2h_async: crate::cpu::memcpy,
    memcpy_d2d_async: crate::cpu::memcpy,
    memcpy_2d_d2d_async: crate::cpu::memcpy_2d,
    memset_async: crate::cpu::memset,
    stream_sync: crate::cpu::stream_sync,
    event_create: crate::cpu::event_create,
    event_destroy: crate::cpu::event_destroy,
    event_record: crate::cpu::event_record,
    stream_wait_event: crate::cpu::stream_wait_event,
    event_sync: crate::cpu::event_sync,
    gemm_prewarm: crate::cpu::gemm_prewarm,
    gemm_float: crate::cpu::gemm_float,
    gemm_float_rows: cpu_stubs::dk_gemm_float_rows,
    capabilities: crate::cpu::capabilities,
    host_alloc_huge_unpinned: crate::cpu::host_alloc_huge_unpinned,
    host_free_huge: crate::cpu::host_free_huge,
    ..CPU_STUB_HAL_VTABLE
};

// ---------------------------------------------------------------------------------------------
// CUDA HAL vtable (`libdk_hal_cuda`)
// ---------------------------------------------------------------------------------------------

#[cfg(dk_has_cuda_hal)]
mod cuda_ffi {
    use super::*;
    use crate::WddmDriverMode;

    extern "C" {
        fn dk_cuda_device_count() -> i32;
        fn dk_cuda_can_access_peer(source: i32, target: i32) -> i32;
        fn dk_cuda_bind_thread(ctx: *mut RawCudaCtx);
        fn dk_cuda_device_ordinal(ctx: *mut RawCudaCtx) -> i32;
        fn dk_cuda_device_uuid(ctx: *mut RawCudaCtx, out: *mut u8) -> i32;
        fn dk_cuda_wddm_overcommit_bytes(ctx: *mut RawCudaCtx) -> usize;
        fn dk_cuda_thread_binding(out_current: *mut *mut c_void, out_bound: *mut *mut c_void) -> i32;
        fn dk_cuda_restore_thread_binding(current: *mut c_void, bound: *mut c_void);
        fn dk_cuda_context_bytes(ctx: *mut RawCudaCtx, growth_only: i32) -> usize;
        fn dk_cuda_idle_context_bytes(ordinal: i32) -> usize;
        fn dk_cuda_process_vram_bytes(ordinal: i32) -> usize;
        fn dk_cuda_init_device(
            device_ordinal: i32,
            budget_bytes: usize,
            out_ctx: *mut *mut RawCudaCtx,
        ) -> i32;
        fn dk_cuda_enable_p2p_clique(
            ctxs: *const *mut RawCudaCtx,
            num_ctxs: i32,
            out_all_p2p: *mut i32,
        ) -> i32;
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
        fn dk_ipc_free_exportable(
            ctx: *mut RawCudaCtx,
            ptr: *mut c_void,
            aligned_bytes: usize,
        ) -> i32;
        fn dk_host_alloc_mapped_portable(
            bytes: usize,
            out_host_ptr: *mut *mut c_void,
            out_dev_ptr: *mut *mut c_void,
        ) -> i32;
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
        fn dk_cuda_set_lt_workspace(ctx: *mut RawCudaCtx, ptr: *mut c_void) -> i32;
        fn dk_vmm_alloc(
            ctx: *mut RawCudaCtx,
            req_bytes: usize,
            out_ptr: *mut *mut c_void,
            out_mapped: *mut usize,
            out_handle: *mut u64,
        ) -> i32;
        fn dk_vmm_free(
            ctx: *mut RawCudaCtx,
            ptr: *mut c_void,
            mapped_bytes: usize,
            handle: u64,
        ) -> i32;
        fn dk_vmm_range_reserve(ctx: *mut RawCudaCtx, bytes: usize, out_ptr: *mut *mut c_void) -> i32;
        fn dk_vmm_range_free(ctx: *mut RawCudaCtx, ptr: *mut c_void, bytes: usize) -> i32;
        fn dk_vmm_page_map(ctx: *mut RawCudaCtx, ptr: *mut c_void, bytes: usize, inout_handle: *mut u64) -> i32;
        fn dk_vmm_page_unmap(ctx: *mut RawCudaCtx, ptr: *mut c_void, bytes: usize, handle: u64, release: i32) -> i32;
        fn dk_host_alloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> i32;
        fn dk_host_free_pinned(ptr: *mut c_void);
        fn dk_host_free_pinned_sized(ptr: *mut c_void, bytes: usize);
        fn dk_host_alloc_huge_unpinned(
            bytes: usize,
            out_ptr: *mut *mut c_void,
            out_mapped: *mut usize,
        ) -> i32;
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
        fn dk_memcpy_h2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_memcpy_d2h_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_memcpy_d2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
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
        fn dk_gemm_prewarm(
            ctx: *mut RawCudaCtx,
            m: i64,
            n: i64,
            k: i64,
            dtype_code: i32,
            has_bias: i32,
        ) -> i32;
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
        fn dk_gemm_float_rows(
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
            plan_m: i64,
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
        fn dk_cuda_clone_lane(parent: *mut RawCudaCtx, out_ctx: *mut *mut RawCudaCtx) -> i32;
        fn dk_cuda_bind_ordinal(device_ordinal: i32);
        fn dk_cuda_host_unregister_pinned(ptr: *mut c_void, mapped_bytes: usize) -> i32;
        fn dk_host_decommit_flush();
        fn dk_cuda_wddm_deficit_bytes(ctx: *mut RawCudaCtx, min_free_headroom: usize) -> usize;
        fn dk_cuda_external_phys_used_bytes(ctx: *mut RawCudaCtx) -> usize;
        fn dk_cuda_set_external_inproc_bytes(device_ordinal: i32, bytes: usize);
        fn dk_cuda_invalidate_pressure_poll(ctx: *mut RawCudaCtx);
    }

    unsafe fn w_device_count() -> i32 { dk_cuda_device_count() }
    unsafe fn w_bind_thread(ctx: *mut RawCudaCtx) { dk_cuda_bind_thread(ctx) }
    unsafe fn w_device_ordinal(ctx: *mut RawCudaCtx) -> i32 { dk_cuda_device_ordinal(ctx) }
    unsafe fn w_init_device(ord: i32, b: usize, out: *mut *mut RawCudaCtx) -> i32 { dk_cuda_init_device(ord, b, out) }
    unsafe fn w_destroy(ctx: *mut RawCudaCtx) { dk_cuda_destroy(ctx) }
    unsafe fn w_enable_p2p(ctxs: *const *mut RawCudaCtx, n: i32, out: *mut i32) -> i32 { dk_cuda_enable_p2p_clique(ctxs, n, out) }
    unsafe fn w_vmm_grant_peers(ctx: *mut RawCudaCtx, p: *mut c_void, m: usize) -> i32 { dk_vmm_grant_peers(ctx, p, m) }
    unsafe fn w_memcpy_peer(d: *mut c_void, dc: *mut RawCudaCtx, s: *const c_void, sc: *mut RawCudaCtx, b: usize, st: *mut c_void) -> i32 { dk_memcpy_peer_async(d, dc, s, sc, b, st) }
    unsafe fn w_ipc_open(ctx: *mut RawCudaCtx, h: *const u8, out: *mut *mut c_void) -> i32 { dk_ipc_open_handle(ctx, h, out) }
    unsafe fn w_ipc_close(ctx: *mut RawCudaCtx, p: *mut c_void) -> i32 { dk_ipc_close_handle(ctx, p) }
    unsafe fn w_ipc_alloc(ctx: *mut RawCudaCtx, req: usize, p: *mut *mut c_void, ab: *mut usize, h: *mut u8) -> i32 { dk_ipc_alloc_exportable(ctx, req, p, ab, h) }
    unsafe fn w_ipc_free(ctx: *mut RawCudaCtx, p: *mut c_void, ab: usize) -> i32 { dk_ipc_free_exportable(ctx, p, ab) }
    unsafe fn w_host_mapped(b: usize, h: *mut *mut c_void, d: *mut *mut c_void) -> i32 { dk_host_alloc_mapped_portable(b, h, d) }
    unsafe fn w_event_create_ctx(ctx: *mut RawCudaCtx, ev: *mut *mut c_void) -> i32 { dk_event_create_on_ctx(ctx, ev) }
    unsafe fn w_nvml_delta(ctx: *mut RawCudaCtx) -> usize { dk_cuda_nvml_delta_bytes(ctx) }
    unsafe fn w_wddm_pressure(ctx: *mut RawCudaCtx, lb: *mut usize, lu: *mut usize, nlu: *mut usize) { dk_cuda_wddm_pressure(ctx, lb, lu, nlu) }
    #[allow(clippy::too_many_arguments)]
    unsafe fn w_mem_telemetry(ctx: *mut RawCudaCtx, wm: *mut i32, ig: *mut i32, tc: *mut i32, lb: *mut usize, lu: *mut usize, nlb: *mut usize, nls: *mut usize, fh: *mut usize, ph: *mut usize, pq: *mut usize) {
        dk_cuda_memory_telemetry(ctx, wm, ig, tc, lb, lu, nlb, nls, fh, ph, pq)
    }
    unsafe fn w_host_ram(tb: *mut usize, ab: *mut usize, pu: *mut usize, pq: *mut usize) { dk_host_ram_info(tb, ab, pu, pq) }
    unsafe fn w_set_budget(ctx: *mut RawCudaCtx, b: usize) { dk_cuda_set_budget_bytes(ctx, b) }
    unsafe fn w_allocated(ctx: *mut RawCudaCtx) -> usize { dk_cuda_allocated_bytes(ctx) }
    unsafe fn w_free_hw(ctx: *mut RawCudaCtx) -> usize { dk_cuda_free_hw_bytes(ctx) }
    unsafe fn w_peak(ctx: *mut RawCudaCtx) -> usize { dk_cuda_peak_bytes(ctx) }
    unsafe fn w_budget(ctx: *mut RawCudaCtx) -> usize { dk_cuda_budget_bytes(ctx) }
    unsafe fn w_granularity(ctx: *mut RawCudaCtx) -> usize { dk_cuda_vmm_granularity(ctx) }
    unsafe fn w_reset_peak(ctx: *mut RawCudaCtx) { dk_cuda_reset_peak(ctx) }
    unsafe fn w_compute_stream(ctx: *mut RawCudaCtx) -> *mut c_void { dk_cuda_compute_stream(ctx) }
    unsafe fn w_dma_stream(ctx: *mut RawCudaCtx) -> *mut c_void { dk_cuda_dma_stream(ctx) }
    unsafe fn w_lt_workspace(ctx: *mut RawCudaCtx, ob: *mut usize) -> *mut c_void { dk_cuda_lt_workspace(ctx, ob) }
    unsafe fn w_set_lt_workspace(ctx: *mut RawCudaCtx, p: *mut c_void) -> i32 { dk_cuda_set_lt_workspace(ctx, p) }
    unsafe fn w_vmm_alloc(ctx: *mut RawCudaCtx, req: usize, p: *mut *mut c_void, m: *mut usize, h: *mut u64) -> i32 { dk_vmm_alloc(ctx, req, p, m, h) }
    unsafe fn w_vmm_free(ctx: *mut RawCudaCtx, p: *mut c_void, m: usize, h: u64) -> i32 { dk_vmm_free(ctx, p, m, h) }
    unsafe fn w_vmm_range_reserve(ctx: *mut RawCudaCtx, b: usize, p: *mut *mut c_void) -> i32 { dk_vmm_range_reserve(ctx, b, p) }
    unsafe fn w_vmm_range_free(ctx: *mut RawCudaCtx, p: *mut c_void, b: usize) -> i32 { dk_vmm_range_free(ctx, p, b) }
    unsafe fn w_vmm_page_map(ctx: *mut RawCudaCtx, p: *mut c_void, b: usize, h: *mut u64) -> i32 { dk_vmm_page_map(ctx, p, b, h) }
    unsafe fn w_vmm_page_unmap(ctx: *mut RawCudaCtx, p: *mut c_void, b: usize, h: u64, r: i32) -> i32 { dk_vmm_page_unmap(ctx, p, b, h, r) }
    unsafe fn w_host_alloc(b: usize, p: *mut *mut c_void) -> i32 { dk_host_alloc_pinned(b, p) }
    unsafe fn w_host_free(p: *mut c_void) { dk_host_free_pinned(p) }
    unsafe fn w_host_free_sized(p: *mut c_void, b: usize) { dk_host_free_pinned_sized(p, b) }
    unsafe fn w_host_huge(b: usize, p: *mut *mut c_void, m: *mut usize) -> i32 { dk_host_alloc_huge_unpinned(b, p, m) }
    unsafe fn w_host_reg(p: *mut c_void, m: usize) -> i32 { dk_host_register_pinned(p, m) }
    unsafe fn w_host_free_huge(p: *mut c_void, m: usize, reg: i32) { dk_host_free_huge(p, m, reg) }
    unsafe fn w_h2d_staged(ctx: *mut RawCudaCtx, d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 {
        let mut timed = crate::span_trace::begin(crate::span_trace::Meter::H2d);
        timed.bytes(b);
        dk_memcpy_h2d_staged(ctx, d, s, b, st)
    }
    unsafe fn w_d2h_staged(ctx: *mut RawCudaCtx, d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 {
        let mut timed = crate::span_trace::begin(crate::span_trace::Meter::D2h);
        timed.bytes(b);
        dk_memcpy_d2h_staged(ctx, d, s, b, st)
    }
    unsafe fn w_h2d(d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 {
        let mut timed = crate::span_trace::begin(crate::span_trace::Meter::H2d);
        timed.bytes(b);
        dk_memcpy_h2d_async(d, s, b, st)
    }
    unsafe fn w_d2h(d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 {
        let mut timed = crate::span_trace::begin(crate::span_trace::Meter::D2h);
        timed.bytes(b);
        dk_memcpy_d2h_async(d, s, b, st)
    }
    unsafe fn w_d2d(d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 { dk_memcpy_d2d_async(d, s, b, st) }
    unsafe fn w_d2d_2d(d: *mut c_void, dp: usize, s: *const c_void, sp: usize, w: usize, h: usize, st: *mut c_void) -> i32 { dk_memcpy_2d_d2d_async(d, dp, s, sp, w, h, st) }
    unsafe fn w_memset(d: *mut c_void, v: i32, b: usize, st: *mut c_void) -> i32 { dk_memset_async(d, v, b, st) }
    unsafe fn w_stream_sync(st: *mut c_void) -> i32 { dk_stream_sync(st) }
    unsafe fn w_event_create(ev: *mut *mut c_void) -> i32 { dk_event_create(ev) }
    unsafe fn w_event_destroy(ev: *mut c_void) { dk_event_destroy(ev) }
    unsafe fn w_event_record(ev: *mut c_void, st: *mut c_void) -> i32 { dk_event_record(ev, st) }
    unsafe fn w_stream_wait(st: *mut c_void, ev: *mut c_void) -> i32 { dk_stream_wait_event(st, ev) }
    unsafe fn w_event_sync(ev: *mut c_void) -> i32 { dk_event_sync(ev) }
    unsafe fn w_graph_begin(ctx: *mut RawCudaCtx) -> i32 { dk_graph_begin_capture(ctx) }
    unsafe fn w_graph_end(ctx: *mut RawCudaCtx, ex: *mut *mut c_void) -> i32 { dk_graph_end_capture(ctx, ex) }
    unsafe fn w_graph_launch(ctx: *mut RawCudaCtx, ex: *mut c_void) -> i32 { dk_graph_launch(ctx, ex) }
    unsafe fn w_graph_destroy(ex: *mut c_void) { dk_graph_destroy(ex) }
    unsafe fn w_gemm_prewarm(ctx: *mut RawCudaCtx, m: i64, n: i64, k: i64, dt: i32, hb: i32) -> i32 { dk_gemm_prewarm(ctx, m, n, k, dt, hb) }
    #[allow(clippy::too_many_arguments)]
    unsafe fn w_gemm_float(ctx: *mut RawCudaCtx, a: *const c_void, b: *const c_void, bi: *const c_void, c: *mut c_void, m: i64, n: i64, k: i64, dt: i32, al: f32, be: f32) -> i32 {
        dk_gemm_float(ctx, a, b, bi, c, m, n, k, dt, al, be)
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn w_gemm_float_rows(
        ctx: *mut RawCudaCtx,
        a: *const c_void,
        b: *const c_void,
        bi: *const c_void,
        c: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        dt: i32,
        al: f32,
        be: f32,
        pm: i64,
    ) -> i32 {
        dk_gemm_float_rows(ctx, a, b, bi, c, m, n, k, dt, al, be, pm)
    }
    unsafe fn w_gemm_s8(ctx: *mut RawCudaCtx, a: *const i8, b: *const i8, c: *mut i32, m: i64, n: i64, k: i64) -> i32 { dk_gemm_s8_s32(ctx, a, b, c, m, n, k) }
    #[allow(clippy::too_many_arguments)]
    unsafe fn w_gemm_fp8(ctx: *mut RawCudaCtx, a: *const c_void, b: *const c_void, sa: *const f32, sb: *const f32, bi: *const c_void, c: *mut c_void, m: i64, n: i64, k: i64, al: f32, be: f32) -> i32 {
        dk_gemm_fp8_bf16(ctx, a, b, sa, sb, bi, c, m, n, k, al, be)
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn w_gemm_mxfp8(ctx: *mut RawCudaCtx, a: *const c_void, b: *const c_void, sa: *const c_void, sb: *const c_void, bi: *const c_void, c: *mut c_void, m: i64, n: i64, k: i64, al: f32, be: f32) -> i32 {
        dk_gemm_mxfp8_bf16(ctx, a, b, sa, sb, bi, c, m, n, k, al, be)
    }

    unsafe fn w_capabilities(ctx: *mut RawCudaCtx) -> BackendCapabilities {
        let (mut wm, mut integ, mut tcc) = (0i32, 0i32, 0i32);
        let (mut lb, mut lu, mut nlb, mut nls, mut fh, mut ph, mut pq) =
            (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        dk_cuda_memory_telemetry(
            ctx, &mut wm, &mut integ, &mut tcc, &mut lb, &mut lu, &mut nlb, &mut nls, &mut fh,
            &mut ph, &mut pq,
        );
        let wddm = WddmDriverMode::from_code(wm).is_wddm();
        BackendCapabilities {
            kind: BackendKind::Cuda,
            device_ordinal: dk_cuda_device_ordinal(ctx).max(0) as usize,
            is_unified_memory: integ != 0,
            is_wddm: wddm,
            supports_vmm: true,
            supports_command_graph: true,
            supports_cross_process_ipc: !wddm || cfg!(windows),
            supports_bf16_matrix: true,
            supports_int8_matrix: true,
            supports_fp8_matrix: true,
            supports_fp4_matrix: true,
        }
    }

    /// `dk_cuda_wddm_overcommit_bytes` for a context this vtable opened.
    pub(super) unsafe fn wddm_overcommit_bytes(ctx: *mut RawCudaCtx) -> usize {
        dk_cuda_wddm_overcommit_bytes(ctx)
    }

    /// `dk_cuda_thread_binding` for the calling thread: `None` when the driver did not say
    /// what context the thread is in.
    pub(super) fn thread_binding() -> Option<[*mut c_void; 2]> {
        let mut binding = [std::ptr::null_mut(); 2];
        let [current, bound] = &mut binding;
        (unsafe { dk_cuda_thread_binding(current, bound) } != 0).then_some(binding)
    }

    /// `dk_cuda_restore_thread_binding`, on the thread `thread_binding` was read on.
    pub(super) fn restore_thread_binding([current, bound]: [*mut c_void; 2]) {
        unsafe { dk_cuda_restore_thread_binding(current, bound) };
    }

    pub static VTABLE: HalDriverVtable = HalDriverVtable {
        kind: BackendKind::Cuda,
        device_count: w_device_count,
        bind_thread: w_bind_thread,
        device_ordinal: w_device_ordinal,
        init_device: w_init_device,
        destroy: w_destroy,
        enable_p2p_clique: w_enable_p2p,
        vmm_grant_peers: w_vmm_grant_peers,
        memcpy_peer_async: w_memcpy_peer,
        ipc_open_handle: w_ipc_open,
        ipc_close_handle: w_ipc_close,
        ipc_alloc_exportable: w_ipc_alloc,
        ipc_free_exportable: w_ipc_free,
        host_alloc_mapped_portable: w_host_mapped,
        event_create_on_ctx: w_event_create_ctx,
        nvml_delta_bytes: w_nvml_delta,
        wddm_pressure: w_wddm_pressure,
        memory_telemetry: w_mem_telemetry,
        host_ram_info: w_host_ram,
        set_budget_bytes: w_set_budget,
        allocated_bytes: w_allocated,
        free_hw_bytes: w_free_hw,
        peak_bytes: w_peak,
        budget_bytes: w_budget,
        vmm_granularity: w_granularity,
        reset_peak: w_reset_peak,
        compute_stream: w_compute_stream,
        dma_stream: w_dma_stream,
        lt_workspace: w_lt_workspace,
        set_lt_workspace: w_set_lt_workspace,
        vmm_alloc: w_vmm_alloc,
        vmm_free: w_vmm_free,
        vmm_range_reserve: w_vmm_range_reserve,
        vmm_range_free: w_vmm_range_free,
        vmm_page_map: w_vmm_page_map,
        vmm_page_unmap: w_vmm_page_unmap,
        host_alloc_pinned: w_host_alloc,
        host_free_pinned: w_host_free,
        host_free_pinned_sized: w_host_free_sized,
        host_alloc_huge_unpinned: w_host_huge,
        host_register_pinned: w_host_reg,
        host_free_huge: w_host_free_huge,
        memcpy_h2d_staged: w_h2d_staged,
        memcpy_d2h_staged: w_d2h_staged,
        memcpy_h2d_async: w_h2d,
        memcpy_d2h_async: w_d2h,
        memcpy_d2d_async: w_d2d,
        memcpy_2d_d2d_async: w_d2d_2d,
        memset_async: w_memset,
        stream_sync: w_stream_sync,
        event_create: w_event_create,
        event_destroy: w_event_destroy,
        event_record: w_event_record,
        stream_wait_event: w_stream_wait,
        event_sync: w_event_sync,
        graph_begin_capture: w_graph_begin,
        graph_end_capture: w_graph_end,
        graph_launch: w_graph_launch,
        graph_destroy: w_graph_destroy,
        gemm_prewarm: w_gemm_prewarm,
        gemm_float: w_gemm_float,
        gemm_float_rows: w_gemm_float_rows,
        gemm_s8_s32: w_gemm_s8,
        gemm_fp8_bf16: w_gemm_fp8,
        gemm_mxfp8_bf16: w_gemm_mxfp8,
        capabilities: w_capabilities,
        max_single_alloc_bytes: unlimited_single_alloc,
        clone_lane: w_clone_lane,
        bind_ordinal: w_bind_ordinal,
        host_unregister_pinned: w_host_unreg,
        host_decommit_flush: w_host_decommit_flush,
        wddm_deficit_bytes: w_wddm_deficit,
        external_phys_used_bytes: w_ext_phys_used,
        set_external_inproc_bytes: w_set_ext_inproc,
        invalidate_pressure_poll: w_invalidate_poll,
        device_uuid: Some(dk_cuda_device_uuid),
        context_bytes: Some(dk_cuda_context_bytes),
        idle_context_bytes: Some(dk_cuda_idle_context_bytes),
        process_vram_bytes: Some(dk_cuda_process_vram_bytes),
        can_access_peer: Some(dk_cuda_can_access_peer),
    };

    unsafe fn w_clone_lane(parent: *mut RawCudaCtx, out: *mut *mut RawCudaCtx) -> i32 {
        dk_cuda_clone_lane(parent, out)
    }
    unsafe fn w_bind_ordinal(ord: i32) {
        dk_cuda_bind_ordinal(ord)
    }
    unsafe fn w_host_unreg(ptr: *mut c_void, mapped: usize) -> i32 {
        dk_cuda_host_unregister_pinned(ptr, mapped)
    }
    unsafe fn w_host_decommit_flush() {
        dk_host_decommit_flush()
    }
    unsafe fn w_wddm_deficit(ctx: *mut RawCudaCtx, headroom: usize) -> usize {
        dk_cuda_wddm_deficit_bytes(ctx, headroom)
    }
    unsafe fn w_ext_phys_used(ctx: *mut RawCudaCtx) -> usize {
        dk_cuda_external_phys_used_bytes(ctx)
    }
    unsafe fn w_set_ext_inproc(device_ordinal: i32, bytes: usize) {
        dk_cuda_set_external_inproc_bytes(device_ordinal, bytes)
    }
    unsafe fn w_invalidate_poll(ctx: *mut RawCudaCtx) {
        dk_cuda_invalidate_pressure_poll(ctx)
    }
}

// ---------------------------------------------------------------------------------------------
// AMD ROCm / HIP HAL vtable
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "rocm")]
mod rocm_vtable {
    use super::*;
    use crate::rocm::{arch_matrix_support, hal};

    unsafe fn rocm_capabilities(ctx: *mut RawCudaCtx) -> BackendCapabilities {
        let Some(c) = hal::ctx_ref(ctx) else {
            return cpu_capabilities(ctx);
        };
        let (bf16, int8, _fp8, fp4) = arch_matrix_support(&c.info.gfx_arch);
        BackendCapabilities {
            kind: BackendKind::Rocm,
            device_ordinal: c.info.device_ordinal.max(0) as usize,
            is_unified_memory: c.info.is_integrated,
            is_wddm: c.wddm_mode != 0,
            supports_vmm: c.vmm_supported,
            supports_command_graph: true,
            supports_cross_process_ipc: c.wddm_mode == 0,
            supports_bf16_matrix: bf16,
            supports_int8_matrix: int8,
            supports_fp8_matrix: false,
            supports_fp4_matrix: fp4,
        }
    }

    pub static VTABLE: HalDriverVtable = HalDriverVtable {
        kind: BackendKind::Rocm,
        device_count: hal::dk_cuda_device_count,
        bind_thread: hal::dk_cuda_bind_thread,
        device_ordinal: hal::dk_cuda_device_ordinal,
        init_device: hal::dk_cuda_init_device,
        destroy: hal::dk_cuda_destroy,
        enable_p2p_clique: hal::dk_cuda_enable_p2p_clique,
        vmm_grant_peers: hal::dk_vmm_grant_peers,
        memcpy_peer_async: hal::dk_memcpy_peer_async,
        ipc_open_handle: hal::dk_ipc_open_handle,
        ipc_close_handle: hal::dk_ipc_close_handle,
        ipc_alloc_exportable: hal::dk_ipc_alloc_exportable,
        ipc_free_exportable: hal::dk_ipc_free_exportable,
        host_alloc_mapped_portable: hal::dk_host_alloc_mapped_portable,
        event_create_on_ctx: hal::dk_event_create_on_ctx,
        nvml_delta_bytes: hal::dk_cuda_nvml_delta_bytes,
        wddm_pressure: hal::dk_cuda_wddm_pressure,
        memory_telemetry: hal::dk_cuda_memory_telemetry,
        host_ram_info: hal::dk_host_ram_info,
        set_budget_bytes: hal::dk_cuda_set_budget_bytes,
        allocated_bytes: hal::dk_cuda_allocated_bytes,
        free_hw_bytes: hal::dk_cuda_free_hw_bytes,
        peak_bytes: hal::dk_cuda_peak_bytes,
        budget_bytes: hal::dk_cuda_budget_bytes,
        vmm_granularity: hal::dk_cuda_vmm_granularity,
        reset_peak: hal::dk_cuda_reset_peak,
        compute_stream: hal::dk_cuda_compute_stream,
        dma_stream: hal::dk_cuda_dma_stream,
        lt_workspace: hal::dk_cuda_lt_workspace,
        set_lt_workspace: cpu_stubs::dk_cuda_set_lt_workspace,
        vmm_alloc: hal::dk_vmm_alloc,
        vmm_free: hal::dk_vmm_free,
        vmm_range_reserve: cpu_stubs::dk_vmm_range_reserve,
        vmm_range_free: cpu_stubs::dk_vmm_range_free,
        vmm_page_map: cpu_stubs::dk_vmm_page_map,
        vmm_page_unmap: cpu_stubs::dk_vmm_page_unmap,
        host_alloc_pinned: hal::dk_host_alloc_pinned,
        host_free_pinned: hal::dk_host_free_pinned,
        host_free_pinned_sized: hal::dk_host_free_pinned_sized,
        host_alloc_huge_unpinned: hal::dk_host_alloc_huge_unpinned,
        host_register_pinned: hal::dk_host_register_pinned,
        host_free_huge: hal::dk_host_free_huge,
        memcpy_h2d_staged: hal::dk_memcpy_h2d_staged,
        memcpy_d2h_staged: hal::dk_memcpy_d2h_staged,
        memcpy_h2d_async: hal::dk_memcpy_h2d_async,
        memcpy_d2h_async: hal::dk_memcpy_d2h_async,
        memcpy_d2d_async: hal::dk_memcpy_d2d_async,
        memcpy_2d_d2d_async: hal::dk_memcpy_2d_d2d_async,
        memset_async: hal::dk_memset_async,
        stream_sync: hal::dk_stream_sync,
        event_create: hal::dk_event_create,
        event_destroy: hal::dk_event_destroy,
        event_record: hal::dk_event_record,
        stream_wait_event: hal::dk_stream_wait_event,
        event_sync: hal::dk_event_sync,
        graph_begin_capture: hal::dk_graph_begin_capture,
        graph_end_capture: hal::dk_graph_end_capture,
        graph_launch: hal::dk_graph_launch,
        graph_destroy: hal::dk_graph_destroy,
        gemm_prewarm: hal::dk_gemm_prewarm,
        gemm_float: hal::dk_gemm_float,
        gemm_float_rows: cpu_stubs::dk_gemm_float_rows,
        gemm_s8_s32: hal::dk_gemm_s8_s32,
        gemm_fp8_bf16: hal::dk_gemm_fp8_bf16,
        gemm_mxfp8_bf16: cpu_stubs::dk_gemm_mxfp8_bf16,
        capabilities: rocm_capabilities,
        max_single_alloc_bytes: unlimited_single_alloc,
        ..CPU_STUB_HAL_VTABLE
    };
}

// ---------------------------------------------------------------------------------------------
// Intel XPU (Level Zero) HAL vtable
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "xpu")]
mod xpu_vtable {
    use super::*;
    use crate::xpu::{device, gemm};

    unsafe fn xpu_capabilities(ctx: *mut RawCudaCtx) -> BackendCapabilities {
        let Some(c) = device::ctx_ref(ctx) else {
            return cpu_capabilities(ctx);
        };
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

    unsafe fn xpu_max_single_alloc(ctx: *mut RawCudaCtx) -> usize {
        let Some(c) = device::ctx_ref(ctx) else {
            return usize::MAX;
        };
        let limit = c.props.max_mem_alloc_size;
        if limit == 0 {
            usize::MAX
        } else {
            let raw = usize::try_from(limit).unwrap_or(usize::MAX);
            let gran = device::dk_cuda_vmm_granularity(ctx).max(1);
            if raw >= gran {
                (raw / gran) * gran
            } else {
                raw
            }
        }
    }

    pub static VTABLE: HalDriverVtable = HalDriverVtable {
        kind: BackendKind::Xpu,
        device_count: device::dk_cuda_device_count,
        bind_thread: device::dk_cuda_bind_thread,
        device_ordinal: device::dk_cuda_device_ordinal,
        init_device: device::dk_cuda_init_device,
        destroy: device::dk_cuda_destroy,
        enable_p2p_clique: cpu_stubs::dk_cuda_enable_p2p_clique,
        vmm_grant_peers: cpu_stubs::dk_vmm_grant_peers,
        memcpy_peer_async: cpu_stubs::dk_memcpy_peer_async,
        ipc_open_handle: device::dk_ipc_open_handle,
        ipc_close_handle: device::dk_ipc_close_handle,
        ipc_alloc_exportable: device::dk_ipc_alloc_exportable,
        ipc_free_exportable: device::dk_ipc_free_exportable,
        host_alloc_mapped_portable: device::dk_host_alloc_mapped_portable,
        event_create_on_ctx: device::dk_event_create_on_ctx,
        nvml_delta_bytes: device::dk_cuda_nvml_delta_bytes,
        wddm_pressure: device::dk_cuda_wddm_pressure,
        memory_telemetry: device::dk_cuda_memory_telemetry,
        host_ram_info: device::dk_host_ram_info,
        set_budget_bytes: device::dk_cuda_set_budget_bytes,
        allocated_bytes: device::dk_cuda_allocated_bytes,
        free_hw_bytes: device::dk_cuda_free_hw_bytes,
        peak_bytes: device::dk_cuda_peak_bytes,
        budget_bytes: device::dk_cuda_budget_bytes,
        vmm_granularity: device::dk_cuda_vmm_granularity,
        reset_peak: device::dk_cuda_reset_peak,
        compute_stream: device::dk_cuda_compute_stream,
        dma_stream: device::dk_cuda_dma_stream,
        lt_workspace: device::dk_cuda_lt_workspace,
        set_lt_workspace: cpu_stubs::dk_cuda_set_lt_workspace,
        vmm_alloc: device::dk_vmm_alloc,
        vmm_free: device::dk_vmm_free,
        vmm_range_reserve: cpu_stubs::dk_vmm_range_reserve,
        vmm_range_free: cpu_stubs::dk_vmm_range_free,
        vmm_page_map: cpu_stubs::dk_vmm_page_map,
        vmm_page_unmap: cpu_stubs::dk_vmm_page_unmap,
        host_alloc_pinned: device::dk_host_alloc_pinned,
        host_free_pinned: device::dk_host_free_pinned,
        host_free_pinned_sized: device::dk_host_free_pinned_sized,
        host_alloc_huge_unpinned: device::dk_host_alloc_huge_unpinned,
        host_register_pinned: device::dk_host_register_pinned,
        host_free_huge: device::dk_host_free_huge,
        memcpy_h2d_staged: device::dk_memcpy_h2d_staged,
        memcpy_d2h_staged: device::dk_memcpy_d2h_staged,
        memcpy_h2d_async: device::dk_memcpy_h2d_async,
        memcpy_d2h_async: device::dk_memcpy_d2h_async,
        memcpy_d2d_async: device::dk_memcpy_d2d_async,
        memcpy_2d_d2d_async: device::dk_memcpy_2d_d2d_async,
        memset_async: device::dk_memset_async,
        stream_sync: device::dk_stream_sync,
        event_create: device::dk_event_create,
        event_destroy: device::dk_event_destroy,
        event_record: device::dk_event_record,
        stream_wait_event: device::dk_stream_wait_event,
        event_sync: device::dk_event_sync,
        graph_begin_capture: device::dk_graph_begin_capture,
        graph_end_capture: device::dk_graph_end_capture,
        graph_launch: device::dk_graph_launch,
        graph_destroy: device::dk_graph_destroy,
        gemm_prewarm: gemm::dk_gemm_prewarm,
        gemm_float: gemm::dk_gemm_float,
        gemm_float_rows: cpu_stubs::dk_gemm_float_rows,
        gemm_s8_s32: gemm::dk_gemm_s8_s32,
        gemm_fp8_bf16: gemm::dk_gemm_fp8_bf16,
        gemm_mxfp8_bf16: cpu_stubs::dk_gemm_mxfp8_bf16,
        capabilities: xpu_capabilities,
        max_single_alloc_bytes: xpu_max_single_alloc,
        ..CPU_STUB_HAL_VTABLE
    };
}

// ---------------------------------------------------------------------------------------------
// Apple Metal HAL vtable (`libdk_hal_metal`, symbols prefixed as `dk_metal_hal_*`)
// ---------------------------------------------------------------------------------------------

#[cfg(dk_has_metal_hal)]
mod metal_ffi {
    use super::*;

    extern "C" {
        fn dk_metal_hal_device_count() -> i32;
        fn dk_metal_hal_bind_thread(ctx: *mut RawCudaCtx);
        fn dk_metal_hal_device_ordinal(ctx: *mut RawCudaCtx) -> i32;
        fn dk_metal_hal_init_device(
            device_ordinal: i32,
            budget_bytes: usize,
            out_ctx: *mut *mut RawCudaCtx,
        ) -> i32;
        fn dk_metal_hal_enable_p2p_clique(
            ctxs: *const *mut RawCudaCtx,
            num_ctxs: i32,
            out_all_p2p: *mut i32,
        ) -> i32;
        fn dk_metal_hal_vmm_grant_peers(
            ctx: *mut RawCudaCtx,
            ptr: *mut c_void,
            mapped_bytes: usize,
        ) -> i32;
        fn dk_metal_hal_memcpy_peer_async(
            dst: *mut c_void,
            dst_ctx: *mut RawCudaCtx,
            src: *const c_void,
            src_ctx: *mut RawCudaCtx,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_ipc_open_handle(
            ctx: *mut RawCudaCtx,
            handle_64: *const u8,
            out_base_ptr: *mut *mut c_void,
        ) -> i32;
        fn dk_metal_hal_ipc_close_handle(ctx: *mut RawCudaCtx, base_ptr: *mut c_void) -> i32;
        fn dk_metal_hal_ipc_alloc_exportable(
            ctx: *mut RawCudaCtx,
            req_bytes: usize,
            out_ptr: *mut *mut c_void,
            out_aligned_bytes: *mut usize,
            out_handle_64: *mut u8,
        ) -> i32;
        fn dk_metal_hal_ipc_free_exportable(
            ctx: *mut RawCudaCtx,
            ptr: *mut c_void,
            aligned_bytes: usize,
        ) -> i32;
        fn dk_metal_hal_host_alloc_mapped_portable(
            bytes: usize,
            out_host_ptr: *mut *mut c_void,
            out_dev_ptr: *mut *mut c_void,
        ) -> i32;
        fn dk_metal_hal_event_create_on_ctx(
            ctx: *mut RawCudaCtx,
            out_ev: *mut *mut c_void,
        ) -> i32;
        fn dk_metal_hal_destroy(ctx: *mut RawCudaCtx);
        fn dk_metal_hal_nvml_delta_bytes(ctx: *mut RawCudaCtx) -> usize;
        fn dk_metal_hal_wddm_pressure(
            ctx: *mut RawCudaCtx,
            out_local_budget: *mut usize,
            out_local_usage: *mut usize,
            out_nonlocal_usage: *mut usize,
        );
        fn dk_metal_hal_memory_telemetry(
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
        fn dk_metal_hal_host_ram_info(
            out_total_bytes: *mut usize,
            out_avail_bytes: *mut usize,
            out_pinned_used_bytes: *mut usize,
            out_pinned_quota_bytes: *mut usize,
        );
        fn dk_metal_hal_set_budget_bytes(ctx: *mut RawCudaCtx, new_budget_bytes: usize);
        fn dk_metal_hal_allocated_bytes(ctx: *mut RawCudaCtx) -> usize;
        fn dk_metal_hal_free_hw_bytes(ctx: *mut RawCudaCtx) -> usize;
        fn dk_metal_hal_peak_bytes(ctx: *mut RawCudaCtx) -> usize;
        fn dk_metal_hal_budget_bytes(ctx: *mut RawCudaCtx) -> usize;
        fn dk_metal_hal_vmm_granularity(ctx: *mut RawCudaCtx) -> usize;
        fn dk_metal_hal_reset_peak(ctx: *mut RawCudaCtx);
        fn dk_metal_hal_compute_stream(ctx: *mut RawCudaCtx) -> *mut c_void;
        fn dk_metal_hal_dma_stream(ctx: *mut RawCudaCtx) -> *mut c_void;
        fn dk_metal_hal_lt_workspace(ctx: *mut RawCudaCtx, out_bytes: *mut usize) -> *mut c_void;
        fn dk_metal_hal_vmm_alloc(
            ctx: *mut RawCudaCtx,
            req_bytes: usize,
            out_ptr: *mut *mut c_void,
            out_mapped: *mut usize,
            out_handle: *mut u64,
        ) -> i32;
        fn dk_metal_hal_vmm_free(
            ctx: *mut RawCudaCtx,
            ptr: *mut c_void,
            mapped_bytes: usize,
            handle: u64,
        ) -> i32;
        fn dk_metal_hal_host_alloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> i32;
        fn dk_metal_hal_host_free_pinned(ptr: *mut c_void);
        fn dk_metal_hal_host_free_pinned_sized(ptr: *mut c_void, bytes: usize);
        fn dk_metal_hal_host_alloc_huge_unpinned(
            bytes: usize,
            out_ptr: *mut *mut c_void,
            out_mapped: *mut usize,
        ) -> i32;
        fn dk_metal_hal_host_register_pinned(ptr: *mut c_void, mapped_bytes: usize) -> i32;
        fn dk_metal_hal_host_free_huge(ptr: *mut c_void, mapped_bytes: usize, is_registered: i32);
        fn dk_metal_hal_memcpy_h2d_staged(
            ctx: *mut RawCudaCtx,
            dst_dev: *mut c_void,
            src_unpinned: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_memcpy_d2h_staged(
            ctx: *mut RawCudaCtx,
            dst_unpinned: *mut c_void,
            src_dev: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_memcpy_h2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_memcpy_d2h_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_memcpy_d2d_async(
            dst: *mut c_void,
            src: *const c_void,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_memcpy_2d_d2d_async(
            dst: *mut c_void,
            dpitch: usize,
            src: *const c_void,
            spitch: usize,
            width_bytes: usize,
            height_rows: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_memset_async(
            dst: *mut c_void,
            val: i32,
            bytes: usize,
            stream: *mut c_void,
        ) -> i32;
        fn dk_metal_hal_stream_sync(stream: *mut c_void) -> i32;
        fn dk_metal_hal_event_create(out_ev: *mut *mut c_void) -> i32;
        fn dk_metal_hal_event_destroy(ev: *mut c_void);
        fn dk_metal_hal_event_record(ev: *mut c_void, stream: *mut c_void) -> i32;
        fn dk_metal_hal_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> i32;
        fn dk_metal_hal_event_sync(ev: *mut c_void) -> i32;
        fn dk_metal_hal_graph_begin_capture(ctx: *mut RawCudaCtx) -> i32;
        fn dk_metal_hal_graph_end_capture(
            ctx: *mut RawCudaCtx,
            out_exec: *mut *mut c_void,
        ) -> i32;
        fn dk_metal_hal_graph_launch(ctx: *mut RawCudaCtx, exec: *mut c_void) -> i32;
        fn dk_metal_hal_graph_destroy(exec: *mut c_void);
        fn dk_metal_hal_gemm_prewarm(
            ctx: *mut RawCudaCtx,
            m: i64,
            n: i64,
            k: i64,
            dtype_code: i32,
            has_bias: i32,
        ) -> i32;
        fn dk_metal_hal_gemm_float(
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
        fn dk_metal_hal_gemm_s8_s32(
            ctx: *mut RawCudaCtx,
            a: *const i8,
            b: *const i8,
            c: *mut i32,
            m: i64,
            n: i64,
            k: i64,
        ) -> i32;
        fn dk_metal_hal_gemm_fp8_bf16(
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
        fn dk_metal_hal_gemm_mxfp8_bf16(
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
        fn dk_metal_device_info(
            ctx: *mut RawCudaCtx,
            out_apple_family: *mut i32,
            out_unified_memory: *mut i32,
        ) -> i32;
        fn dk_metal_max_buffer_length(ctx: *mut RawCudaCtx) -> usize;
    }

    unsafe fn m_device_count() -> i32 { dk_metal_hal_device_count() }
    unsafe fn m_bind_thread(ctx: *mut RawCudaCtx) { dk_metal_hal_bind_thread(ctx) }
    unsafe fn m_device_ordinal(ctx: *mut RawCudaCtx) -> i32 { dk_metal_hal_device_ordinal(ctx) }
    unsafe fn m_init_device(ord: i32, b: usize, out: *mut *mut RawCudaCtx) -> i32 { dk_metal_hal_init_device(ord, b, out) }
    unsafe fn m_destroy(ctx: *mut RawCudaCtx) { dk_metal_hal_destroy(ctx) }
    unsafe fn m_enable_p2p(ctxs: *const *mut RawCudaCtx, n: i32, out: *mut i32) -> i32 { dk_metal_hal_enable_p2p_clique(ctxs, n, out) }
    unsafe fn m_vmm_grant_peers(ctx: *mut RawCudaCtx, p: *mut c_void, m: usize) -> i32 { dk_metal_hal_vmm_grant_peers(ctx, p, m) }
    unsafe fn m_memcpy_peer(d: *mut c_void, dc: *mut RawCudaCtx, s: *const c_void, sc: *mut RawCudaCtx, b: usize, st: *mut c_void) -> i32 { dk_metal_hal_memcpy_peer_async(d, dc, s, sc, b, st) }
    unsafe fn m_ipc_open(ctx: *mut RawCudaCtx, h: *const u8, out: *mut *mut c_void) -> i32 { dk_metal_hal_ipc_open_handle(ctx, h, out) }
    unsafe fn m_ipc_close(ctx: *mut RawCudaCtx, p: *mut c_void) -> i32 { dk_metal_hal_ipc_close_handle(ctx, p) }
    unsafe fn m_ipc_alloc(ctx: *mut RawCudaCtx, req: usize, p: *mut *mut c_void, ab: *mut usize, h: *mut u8) -> i32 { dk_metal_hal_ipc_alloc_exportable(ctx, req, p, ab, h) }
    unsafe fn m_ipc_free(ctx: *mut RawCudaCtx, p: *mut c_void, ab: usize) -> i32 { dk_metal_hal_ipc_free_exportable(ctx, p, ab) }
    unsafe fn m_host_mapped(b: usize, h: *mut *mut c_void, d: *mut *mut c_void) -> i32 { dk_metal_hal_host_alloc_mapped_portable(b, h, d) }
    unsafe fn m_event_create_ctx(ctx: *mut RawCudaCtx, ev: *mut *mut c_void) -> i32 { dk_metal_hal_event_create_on_ctx(ctx, ev) }
    unsafe fn m_nvml_delta(ctx: *mut RawCudaCtx) -> usize { dk_metal_hal_nvml_delta_bytes(ctx) }
    unsafe fn m_wddm_pressure(ctx: *mut RawCudaCtx, lb: *mut usize, lu: *mut usize, nlu: *mut usize) { dk_metal_hal_wddm_pressure(ctx, lb, lu, nlu) }
    #[allow(clippy::too_many_arguments)]
    unsafe fn m_mem_telemetry(ctx: *mut RawCudaCtx, wm: *mut i32, ig: *mut i32, tc: *mut i32, lb: *mut usize, lu: *mut usize, nlb: *mut usize, nls: *mut usize, fh: *mut usize, ph: *mut usize, pq: *mut usize) {
        dk_metal_hal_memory_telemetry(ctx, wm, ig, tc, lb, lu, nlb, nls, fh, ph, pq)
    }
    unsafe fn m_host_ram(tb: *mut usize, ab: *mut usize, pu: *mut usize, pq: *mut usize) { dk_metal_hal_host_ram_info(tb, ab, pu, pq) }
    unsafe fn m_set_budget(ctx: *mut RawCudaCtx, b: usize) { dk_metal_hal_set_budget_bytes(ctx, b) }
    unsafe fn m_allocated(ctx: *mut RawCudaCtx) -> usize { dk_metal_hal_allocated_bytes(ctx) }
    unsafe fn m_free_hw(ctx: *mut RawCudaCtx) -> usize { dk_metal_hal_free_hw_bytes(ctx) }
    unsafe fn m_peak(ctx: *mut RawCudaCtx) -> usize { dk_metal_hal_peak_bytes(ctx) }
    unsafe fn m_budget(ctx: *mut RawCudaCtx) -> usize { dk_metal_hal_budget_bytes(ctx) }
    unsafe fn m_granularity(ctx: *mut RawCudaCtx) -> usize { dk_metal_hal_vmm_granularity(ctx) }
    unsafe fn m_reset_peak(ctx: *mut RawCudaCtx) { dk_metal_hal_reset_peak(ctx) }
    unsafe fn m_compute_stream(ctx: *mut RawCudaCtx) -> *mut c_void { dk_metal_hal_compute_stream(ctx) }
    unsafe fn m_dma_stream(ctx: *mut RawCudaCtx) -> *mut c_void { dk_metal_hal_dma_stream(ctx) }
    unsafe fn m_lt_workspace(ctx: *mut RawCudaCtx, ob: *mut usize) -> *mut c_void { dk_metal_hal_lt_workspace(ctx, ob) }
    unsafe fn m_vmm_alloc(ctx: *mut RawCudaCtx, req: usize, p: *mut *mut c_void, m: *mut usize, h: *mut u64) -> i32 { dk_metal_hal_vmm_alloc(ctx, req, p, m, h) }
    unsafe fn m_vmm_free(ctx: *mut RawCudaCtx, p: *mut c_void, m: usize, h: u64) -> i32 { dk_metal_hal_vmm_free(ctx, p, m, h) }
    unsafe fn m_host_alloc(b: usize, p: *mut *mut c_void) -> i32 { dk_metal_hal_host_alloc_pinned(b, p) }
    unsafe fn m_host_free(p: *mut c_void) { dk_metal_hal_host_free_pinned(p) }
    unsafe fn m_host_free_sized(p: *mut c_void, b: usize) { dk_metal_hal_host_free_pinned_sized(p, b) }
    unsafe fn m_host_huge(b: usize, p: *mut *mut c_void, m: *mut usize) -> i32 { dk_metal_hal_host_alloc_huge_unpinned(b, p, m) }
    unsafe fn m_host_reg(p: *mut c_void, m: usize) -> i32 { dk_metal_hal_host_register_pinned(p, m) }
    unsafe fn m_host_free_huge(p: *mut c_void, m: usize, reg: i32) { dk_metal_hal_host_free_huge(p, m, reg) }
    unsafe fn m_h2d_staged(ctx: *mut RawCudaCtx, d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 { dk_metal_hal_memcpy_h2d_staged(ctx, d, s, b, st) }
    unsafe fn m_d2h_staged(ctx: *mut RawCudaCtx, d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 { dk_metal_hal_memcpy_d2h_staged(ctx, d, s, b, st) }
    unsafe fn m_h2d(d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 { dk_metal_hal_memcpy_h2d_async(d, s, b, st) }
    unsafe fn m_d2h(d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 { dk_metal_hal_memcpy_d2h_async(d, s, b, st) }
    unsafe fn m_d2d(d: *mut c_void, s: *const c_void, b: usize, st: *mut c_void) -> i32 { dk_metal_hal_memcpy_d2d_async(d, s, b, st) }
    unsafe fn m_d2d_2d(d: *mut c_void, dp: usize, s: *const c_void, sp: usize, w: usize, h: usize, st: *mut c_void) -> i32 { dk_metal_hal_memcpy_2d_d2d_async(d, dp, s, sp, w, h, st) }
    unsafe fn m_memset(d: *mut c_void, v: i32, b: usize, st: *mut c_void) -> i32 { dk_metal_hal_memset_async(d, v, b, st) }
    unsafe fn m_stream_sync(st: *mut c_void) -> i32 { dk_metal_hal_stream_sync(st) }
    unsafe fn m_event_create(ev: *mut *mut c_void) -> i32 { dk_metal_hal_event_create(ev) }
    unsafe fn m_event_destroy(ev: *mut c_void) { dk_metal_hal_event_destroy(ev) }
    unsafe fn m_event_record(ev: *mut c_void, st: *mut c_void) -> i32 { dk_metal_hal_event_record(ev, st) }
    unsafe fn m_stream_wait(st: *mut c_void, ev: *mut c_void) -> i32 { dk_metal_hal_stream_wait_event(st, ev) }
    unsafe fn m_event_sync(ev: *mut c_void) -> i32 { dk_metal_hal_event_sync(ev) }
    unsafe fn m_graph_begin(ctx: *mut RawCudaCtx) -> i32 { dk_metal_hal_graph_begin_capture(ctx) }
    unsafe fn m_graph_end(ctx: *mut RawCudaCtx, ex: *mut *mut c_void) -> i32 { dk_metal_hal_graph_end_capture(ctx, ex) }
    unsafe fn m_graph_launch(ctx: *mut RawCudaCtx, ex: *mut c_void) -> i32 { dk_metal_hal_graph_launch(ctx, ex) }
    unsafe fn m_graph_destroy(ex: *mut c_void) { dk_metal_hal_graph_destroy(ex) }
    unsafe fn m_gemm_prewarm(ctx: *mut RawCudaCtx, m: i64, n: i64, k: i64, dt: i32, hb: i32) -> i32 { dk_metal_hal_gemm_prewarm(ctx, m, n, k, dt, hb) }
    #[allow(clippy::too_many_arguments)]
    unsafe fn m_gemm_float(ctx: *mut RawCudaCtx, a: *const c_void, b: *const c_void, bi: *const c_void, c: *mut c_void, m: i64, n: i64, k: i64, dt: i32, al: f32, be: f32) -> i32 {
        dk_metal_hal_gemm_float(ctx, a, b, bi, c, m, n, k, dt, al, be)
    }
    unsafe fn m_gemm_s8(ctx: *mut RawCudaCtx, a: *const i8, b: *const i8, c: *mut i32, m: i64, n: i64, k: i64) -> i32 { dk_metal_hal_gemm_s8_s32(ctx, a, b, c, m, n, k) }
    #[allow(clippy::too_many_arguments)]
    unsafe fn m_gemm_fp8(ctx: *mut RawCudaCtx, a: *const c_void, b: *const c_void, sa: *const f32, sb: *const f32, bi: *const c_void, c: *mut c_void, m: i64, n: i64, k: i64, al: f32, be: f32) -> i32 {
        dk_metal_hal_gemm_fp8_bf16(ctx, a, b, sa, sb, bi, c, m, n, k, al, be)
    }
    #[allow(clippy::too_many_arguments)]
    unsafe fn m_gemm_mxfp8(ctx: *mut RawCudaCtx, a: *const c_void, b: *const c_void, sa: *const c_void, sb: *const c_void, bi: *const c_void, c: *mut c_void, m: i64, n: i64, k: i64, al: f32, be: f32) -> i32 {
        dk_metal_hal_gemm_mxfp8_bf16(ctx, a, b, sa, sb, bi, c, m, n, k, al, be)
    }

    unsafe fn m_capabilities(ctx: *mut RawCudaCtx) -> BackendCapabilities {
        let (mut family, mut unified) = (0i32, 0i32);
        let _ = dk_metal_device_info(ctx, &mut family, &mut unified);
        BackendCapabilities {
            kind: BackendKind::Metal,
            device_ordinal: dk_metal_hal_device_ordinal(ctx).max(0) as usize,
            is_unified_memory: unified != 0,
            is_wddm: false,
            supports_vmm: true,
            supports_command_graph: true,
            supports_cross_process_ipc: true,
            supports_bf16_matrix: family >= 9,
            supports_int8_matrix: false,
            supports_fp8_matrix: false,
            supports_fp4_matrix: false,
        }
    }

    pub static VTABLE: HalDriverVtable = HalDriverVtable {
        kind: BackendKind::Metal,
        device_count: m_device_count,
        bind_thread: m_bind_thread,
        device_ordinal: m_device_ordinal,
        init_device: m_init_device,
        destroy: m_destroy,
        enable_p2p_clique: m_enable_p2p,
        vmm_grant_peers: m_vmm_grant_peers,
        memcpy_peer_async: m_memcpy_peer,
        ipc_open_handle: m_ipc_open,
        ipc_close_handle: m_ipc_close,
        ipc_alloc_exportable: m_ipc_alloc,
        ipc_free_exportable: m_ipc_free,
        host_alloc_mapped_portable: m_host_mapped,
        event_create_on_ctx: m_event_create_ctx,
        nvml_delta_bytes: m_nvml_delta,
        wddm_pressure: m_wddm_pressure,
        memory_telemetry: m_mem_telemetry,
        host_ram_info: m_host_ram,
        set_budget_bytes: m_set_budget,
        allocated_bytes: m_allocated,
        free_hw_bytes: m_free_hw,
        peak_bytes: m_peak,
        budget_bytes: m_budget,
        vmm_granularity: m_granularity,
        reset_peak: m_reset_peak,
        compute_stream: m_compute_stream,
        dma_stream: m_dma_stream,
        lt_workspace: m_lt_workspace,
        set_lt_workspace: cpu_stubs::dk_cuda_set_lt_workspace,
        vmm_alloc: m_vmm_alloc,
        vmm_free: m_vmm_free,
        vmm_range_reserve: cpu_stubs::dk_vmm_range_reserve,
        vmm_range_free: cpu_stubs::dk_vmm_range_free,
        vmm_page_map: cpu_stubs::dk_vmm_page_map,
        vmm_page_unmap: cpu_stubs::dk_vmm_page_unmap,
        host_alloc_pinned: m_host_alloc,
        host_free_pinned: m_host_free,
        host_free_pinned_sized: m_host_free_sized,
        host_alloc_huge_unpinned: m_host_huge,
        host_register_pinned: m_host_reg,
        host_free_huge: m_host_free_huge,
        memcpy_h2d_staged: m_h2d_staged,
        memcpy_d2h_staged: m_d2h_staged,
        memcpy_h2d_async: m_h2d,
        memcpy_d2h_async: m_d2h,
        memcpy_d2d_async: m_d2d,
        memcpy_2d_d2d_async: m_d2d_2d,
        memset_async: m_memset,
        stream_sync: m_stream_sync,
        event_create: m_event_create,
        event_destroy: m_event_destroy,
        event_record: m_event_record,
        stream_wait_event: m_stream_wait,
        event_sync: m_event_sync,
        graph_begin_capture: m_graph_begin,
        graph_end_capture: m_graph_end,
        graph_launch: m_graph_launch,
        graph_destroy: m_graph_destroy,
        gemm_prewarm: m_gemm_prewarm,
        gemm_float: m_gemm_float,
        gemm_float_rows: cpu_stubs::dk_gemm_float_rows,
        gemm_s8_s32: m_gemm_s8,
        gemm_fp8_bf16: m_gemm_fp8,
        gemm_mxfp8_bf16: m_gemm_mxfp8,
        capabilities: m_capabilities,
        max_single_alloc_bytes: m_max_single_alloc_bytes,
        ..CPU_STUB_HAL_VTABLE
    };

    unsafe fn m_max_single_alloc_bytes(ctx: *mut RawCudaCtx) -> usize {
        dk_metal_max_buffer_length(ctx)
    }
}

// ---------------------------------------------------------------------------------------------
// Vulkan 1.2/1.3 HAL vtable (`ash` BDA + timeline-semaphore streams)
// ---------------------------------------------------------------------------------------------

#[cfg(feature = "vulkan")]
mod vulkan_vtable {
    use super::*;
    use crate::vulkan::{self, DeviceContext, Event, Graph, PinnedHost, Stream};
    use crate::WddmDriverMode;
    use std::alloc::Layout;
    use std::sync::Arc;

    #[inline]
    unsafe fn ctx_ref<'a>(p: *mut RawCudaCtx) -> Option<&'a Arc<DeviceContext>> {
        (p as *const Arc<DeviceContext>).as_ref()
    }

    unsafe fn vk_device_count() -> i32 {
        vulkan::device_count() as i32
    }

    unsafe fn vk_bind_thread(_ctx: *mut RawCudaCtx) {}

    unsafe fn vk_device_ordinal(ctx: *mut RawCudaCtx) -> i32 {
        ctx_ref(ctx).map_or(0, |c| c.ordinal() as i32)
    }

    unsafe fn vk_init_device(
        device_ordinal: i32,
        budget_bytes: usize,
        out_ctx: *mut *mut RawCudaCtx,
    ) -> i32 {
        if out_ctx.is_null() || device_ordinal < 0 {
            return -1;
        }
        match DeviceContext::open(device_ordinal as usize, budget_bytes) {
            Ok(ctx) => {
                *out_ctx = Box::into_raw(Box::new(ctx)) as *mut RawCudaCtx;
                0
            }
            Err(_) => {
                *out_ctx = std::ptr::null_mut();
                -1
            }
        }
    }

    unsafe fn vk_destroy(ctx: *mut RawCudaCtx) {
        if !ctx.is_null() {
            drop(Box::from_raw(ctx as *mut Arc<DeviceContext>));
        }
    }

    unsafe fn vk_nvml_delta(ctx: *mut RawCudaCtx) -> usize {
        ctx_ref(ctx).map_or(0, |c| c.hardware_used_delta_bytes())
    }

    unsafe fn vk_wddm_pressure(
        ctx: *mut RawCudaCtx,
        lb: *mut usize,
        lu: *mut usize,
        nlu: *mut usize,
    ) {
        let tel = ctx_ref(ctx).map(|c| c.telemetry()).unwrap_or_default();
        if !lb.is_null() {
            *lb = tel.local_budget_bytes;
        }
        if !lu.is_null() {
            *lu = tel.local_usage_bytes;
        }
        if !nlu.is_null() {
            *nlu = tel.nonlocal_spill_bytes;
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn vk_mem_telemetry(
        ctx: *mut RawCudaCtx,
        wm: *mut i32,
        ig: *mut i32,
        tc: *mut i32,
        lb: *mut usize,
        lu: *mut usize,
        nlb: *mut usize,
        nls: *mut usize,
        fh: *mut usize,
        ph: *mut usize,
        pq: *mut usize,
    ) {
        let tel = ctx_ref(ctx).map(|c| c.telemetry()).unwrap_or_default();
        let mode_code = match tel.wddm_mode {
            WddmDriverMode::None => 0,
            WddmDriverMode::WindowsD3dkmt => 1,
            WddmDriverMode::Wsl2DxgD3dkmt => 2,
        };
        if !wm.is_null() { *wm = mode_code; }
        if !ig.is_null() { *ig = i32::from(tel.is_integrated); }
        if !tc.is_null() { *tc = i32::from(tel.is_tcc); }
        if !lb.is_null() { *lb = tel.local_budget_bytes; }
        if !lu.is_null() { *lu = tel.local_usage_bytes; }
        if !nlb.is_null() { *nlb = tel.nonlocal_budget_bytes; }
        if !nls.is_null() { *nls = tel.nonlocal_spill_bytes; }
        if !fh.is_null() { *fh = tel.free_hardware_vram_bytes; }
        if !ph.is_null() { *ph = tel.pinned_host_bytes; }
        if !pq.is_null() { *pq = tel.pinned_quota_bytes; }
    }

    unsafe fn vk_host_ram(
        tb: *mut usize,
        ab: *mut usize,
        pu: *mut usize,
        pq: *mut usize,
    ) {
        cpu_stubs::dk_host_ram_info(tb, ab, pu, pq);
        if !pu.is_null() {
            *pu = vulkan::pinned_host_used_bytes();
        }
        if !pq.is_null() {
            *pq = vulkan::pinned_host_quota_bytes();
        }
    }

    unsafe fn vk_set_budget(ctx: *mut RawCudaCtx, new_budget: usize) {
        if let Some(c) = ctx_ref(ctx) {
            c.set_budget(new_budget);
        }
    }

    unsafe fn vk_allocated(ctx: *mut RawCudaCtx) -> usize {
        ctx_ref(ctx).map_or(0, |c| c.allocated_bytes())
    }

    unsafe fn vk_free_hw(ctx: *mut RawCudaCtx) -> usize {
        ctx_ref(ctx).map_or(0, |c| c.free_hardware_bytes())
    }

    unsafe fn vk_peak(ctx: *mut RawCudaCtx) -> usize {
        ctx_ref(ctx).map_or(0, |c| c.peak_bytes())
    }

    unsafe fn vk_budget(ctx: *mut RawCudaCtx) -> usize {
        ctx_ref(ctx).map_or(0, |c| c.budget_bytes())
    }

    unsafe fn vk_granularity(ctx: *mut RawCudaCtx) -> usize {
        ctx_ref(ctx).map_or(vulkan::GRANULARITY, |c| c.granularity())
    }

    unsafe fn vk_reset_peak(ctx: *mut RawCudaCtx) {
        if let Some(c) = ctx_ref(ctx) {
            c.reset_peak();
        }
    }

    unsafe fn vk_compute_stream(ctx: *mut RawCudaCtx) -> *mut c_void {
        ctx_ref(ctx).map_or(std::ptr::null_mut(), |c| c.compute.as_raw())
    }

    unsafe fn vk_dma_stream(ctx: *mut RawCudaCtx) -> *mut c_void {
        ctx_ref(ctx).map_or(std::ptr::null_mut(), |c| c.dma.as_raw())
    }

    unsafe fn vk_lt_workspace(ctx: *mut RawCudaCtx, out_bytes: *mut usize) -> *mut c_void {
        let Some(c) = ctx_ref(ctx) else {
            if !out_bytes.is_null() {
                *out_bytes = 0;
            }
            return std::ptr::null_mut();
        };
        let (addr, cap) = c.workspace();
        if !out_bytes.is_null() {
            *out_bytes = cap;
        }
        addr as *mut c_void
    }

    unsafe fn vk_vmm_alloc(
        ctx: *mut RawCudaCtx,
        req_bytes: usize,
        out_ptr: *mut *mut c_void,
        out_mapped: *mut usize,
        out_handle: *mut u64,
    ) -> i32 {
        let Some(c) = ctx_ref(ctx) else { return -1 };
        match c.alloc(req_bytes) {
            Ok((addr, mapped)) => {
                if !out_ptr.is_null() { *out_ptr = addr as *mut c_void; }
                if !out_mapped.is_null() { *out_mapped = mapped; }
                if !out_handle.is_null() { *out_handle = addr; }
                0
            }
            Err(code) => code,
        }
    }

    unsafe fn vk_vmm_free(
        ctx: *mut RawCudaCtx,
        ptr: *mut c_void,
        mapped_bytes: usize,
        _handle: u64,
    ) -> i32 {
        if let Some(c) = ctx_ref(ctx) {
            c.free(ptr as u64, mapped_bytes);
        }
        0
    }

    unsafe fn vk_host_alloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> i32 {
        if out_ptr.is_null() {
            return -1;
        }
        let align = vulkan::pinned_align();
        let data_len = bytes.max(64).div_ceil(align) * align;
        if vulkan::pinned_host_used_bytes().saturating_add(data_len)
            > vulkan::pinned_host_quota_bytes()
        {
            return -106;
        }
        let total = data_len + align;
        let Ok(layout) = Layout::from_size_align(total, align) else {
            return -1;
        };
        let base = std::alloc::alloc_zeroed(layout);
        if base.is_null() {
            return -1;
        }
        *(base as *mut usize) = data_len;
        let user_ptr = base.add(align);
        vulkan::register_host_pinned(user_ptr as usize, data_len);
        *out_ptr = user_ptr as *mut c_void;
        0
    }

    unsafe fn vk_host_free_pinned(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let align = vulkan::pinned_align();
        vulkan::unregister_host_pinned(ptr as usize);
        let base = (ptr as *mut u8).sub(align);
        let data_len = *(base as *const usize);
        if let Ok(layout) = Layout::from_size_align(data_len + align, align) {
            std::alloc::dealloc(base, layout);
        }
    }

    unsafe fn vk_host_free_pinned_sized(ptr: *mut c_void, _bytes: usize) {
        vk_host_free_pinned(ptr);
    }

    unsafe fn vk_host_alloc_huge_unpinned(
        bytes: usize,
        out_ptr: *mut *mut c_void,
        out_mapped: *mut usize,
    ) -> i32 {
        if out_ptr.is_null() || out_mapped.is_null() {
            return -1;
        }
        let align = vulkan::pinned_align();
        let mapped = crate::vulkan_host_huge_mapped_bytes(bytes);
        let Ok(layout) = Layout::from_size_align(mapped, align) else {
            return -1;
        };
        let ptr = std::alloc::alloc_zeroed(layout);
        if ptr.is_null() {
            return -1;
        }
        *out_ptr = ptr as *mut c_void;
        *out_mapped = mapped;
        0
    }

    unsafe fn vk_host_register_pinned(ptr: *mut c_void, mapped_bytes: usize) -> i32 {
        if ptr.is_null() || mapped_bytes == 0 {
            return -1;
        }
        if vulkan::try_register_host_pinned(ptr as usize, mapped_bytes) {
            0
        } else {
            -1
        }
    }

    unsafe fn vk_host_free_huge(ptr: *mut c_void, mapped_bytes: usize, is_registered: i32) {
        if ptr.is_null() || mapped_bytes == 0 {
            return;
        }
        if is_registered != 0 {
            vulkan::unregister_host_pinned(ptr as usize);
        }
        let align = vulkan::pinned_align();
        if let Ok(layout) = Layout::from_size_align(mapped_bytes, align) {
            std::alloc::dealloc(ptr as *mut u8, layout);
        }
    }

    unsafe fn vk_memcpy_h2d(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32 {
        if bytes == 0 {
            return 0;
        }
        if stream.is_null() || dst.is_null() || src.is_null() {
            return -1;
        }
        let s = Stream::from_raw(stream);
        if s.memcpy_h2d(dst as u64, src as *const u8, bytes).is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_memcpy_d2h(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32 {
        if bytes == 0 {
            return 0;
        }
        if stream.is_null() || dst.is_null() || src.is_null() {
            return -1;
        }
        let s = Stream::from_raw(stream);
        if s.memcpy_d2h(dst as *mut u8, src as u64, bytes).is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_memcpy_h2d_staged(
        _ctx: *mut RawCudaCtx,
        dst_dev: *mut c_void,
        src_unpinned: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32 {
        vk_memcpy_h2d(dst_dev, src_unpinned, bytes, stream)
    }

    unsafe fn vk_memcpy_d2h_staged(
        _ctx: *mut RawCudaCtx,
        dst_unpinned: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32 {
        vk_memcpy_d2h(dst_unpinned, src_dev, bytes, stream)
    }

    unsafe fn vk_memcpy_d2d(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32 {
        if bytes == 0 {
            return 0;
        }
        if stream.is_null() || dst.is_null() || src.is_null() {
            return -1;
        }
        let s = Stream::from_raw(stream);
        if s.memcpy_d2d(dst as u64, src as u64, bytes).is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_memcpy_2d_d2d(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width_bytes: usize,
        height_rows: usize,
        stream: *mut c_void,
    ) -> i32 {
        if width_bytes == 0 || height_rows == 0 {
            return 0;
        }
        if stream.is_null() || dst.is_null() || src.is_null() {
            return -1;
        }
        let s = Stream::from_raw(stream);
        if s.memcpy_2d(dst as u64, dpitch, src as u64, spitch, width_bytes, height_rows).is_ok() {
            0
        } else {
            -1
        }
    }

    unsafe fn vk_memset(
        dst: *mut c_void,
        val: i32,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32 {
        if bytes == 0 {
            return 0;
        }
        if stream.is_null() || dst.is_null() {
            return -1;
        }
        let s = Stream::from_raw(stream);
        if s.memset(dst as u64, val as u8, bytes).is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_stream_sync(stream: *mut c_void) -> i32 {
        if stream.is_null() {
            return -1;
        }
        let s = Stream::from_raw(stream);
        if s.synchronize().is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_event_create(out_ev: *mut *mut c_void) -> i32 {
        if out_ev.is_null() {
            return -1;
        }
        *out_ev = Box::into_raw(Box::new(Event::new())) as *mut c_void;
        0
    }

    unsafe fn vk_event_create_on_ctx(_ctx: *mut RawCudaCtx, out_ev: *mut *mut c_void) -> i32 {
        vk_event_create(out_ev)
    }

    unsafe fn vk_event_destroy(ev: *mut c_void) {
        if !ev.is_null() {
            drop(Box::from_raw(ev as *mut Event));
        }
    }

    unsafe fn vk_event_record(ev: *mut c_void, stream: *mut c_void) -> i32 {
        if ev.is_null() {
            return -1;
        }
        let Some(s) = Stream::arc_from_raw(stream) else {
            return -1;
        };
        let e = &*(ev as *const Event);
        if e.record(&s).is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> i32 {
        if stream.is_null() || ev.is_null() {
            return -1;
        }
        let s = Stream::from_raw(stream);
        let e = &*(ev as *const Event);
        if e.wait_on(s).is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_event_sync(ev: *mut c_void) -> i32 {
        if ev.is_null() {
            return -1;
        }
        let e = &*(ev as *const Event);
        if e.synchronize().is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_graph_begin(ctx: *mut RawCudaCtx) -> i32 {
        let Some(c) = ctx_ref(ctx) else { return -1 };
        if c.compute.begin_capture().is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_graph_end(ctx: *mut RawCudaCtx, out_exec: *mut *mut c_void) -> i32 {
        if out_exec.is_null() {
            return -1;
        }
        let Some(c) = ctx_ref(ctx) else { return -1 };
        match c.compute.end_capture() {
            Ok(g) => {
                *out_exec = Box::into_raw(Box::new(g)) as *mut c_void;
                0
            }
            Err(_) => {
                *out_exec = std::ptr::null_mut();
                -1
            }
        }
    }

    unsafe fn vk_graph_launch(ctx: *mut RawCudaCtx, exec: *mut c_void) -> i32 {
        if exec.is_null() {
            return -1;
        }
        let Some(c) = ctx_ref(ctx) else { return -1 };
        let g = &*(exec as *const Graph);
        if c.compute.launch(g).is_ok() { 0 } else { -1 }
    }

    unsafe fn vk_graph_destroy(exec: *mut c_void) {
        if !exec.is_null() {
            drop(Box::from_raw(exec as *mut Graph));
        }
    }

    unsafe fn vk_capabilities(ctx: *mut RawCudaCtx) -> BackendCapabilities {
        let Some(c) = ctx_ref(ctx) else {
            return cpu_capabilities(ctx);
        };
        let tel = c.telemetry();
        BackendCapabilities {
            kind: BackendKind::Vulkan,
            device_ordinal: c.ordinal(),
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

    unsafe fn vk_max_single_alloc(ctx: *mut RawCudaCtx) -> usize {
        ctx_ref(ctx).map_or(usize::MAX, |c| c.max_single_alloc_bytes())
    }

    let_unused_pinned_host_type_check!();

    pub static VTABLE: HalDriverVtable = HalDriverVtable {
        kind: BackendKind::Vulkan,
        device_count: vk_device_count,
        bind_thread: vk_bind_thread,
        device_ordinal: vk_device_ordinal,
        init_device: vk_init_device,
        destroy: vk_destroy,
        enable_p2p_clique: cpu_stubs::dk_cuda_enable_p2p_clique,
        vmm_grant_peers: cpu_stubs::dk_vmm_grant_peers,
        memcpy_peer_async: cpu_stubs::dk_memcpy_peer_async,
        ipc_open_handle: cpu_stubs::dk_ipc_open_handle,
        ipc_close_handle: cpu_stubs::dk_ipc_close_handle,
        ipc_alloc_exportable: cpu_stubs::dk_ipc_alloc_exportable,
        ipc_free_exportable: cpu_stubs::dk_ipc_free_exportable,
        host_alloc_mapped_portable: cpu_stubs::dk_host_alloc_mapped_portable,
        event_create_on_ctx: vk_event_create_on_ctx,
        nvml_delta_bytes: vk_nvml_delta,
        wddm_pressure: vk_wddm_pressure,
        memory_telemetry: vk_mem_telemetry,
        host_ram_info: vk_host_ram,
        set_budget_bytes: vk_set_budget,
        allocated_bytes: vk_allocated,
        free_hw_bytes: vk_free_hw,
        peak_bytes: vk_peak,
        budget_bytes: vk_budget,
        vmm_granularity: vk_granularity,
        reset_peak: vk_reset_peak,
        compute_stream: vk_compute_stream,
        dma_stream: vk_dma_stream,
        lt_workspace: vk_lt_workspace,
        set_lt_workspace: cpu_stubs::dk_cuda_set_lt_workspace,
        vmm_alloc: vk_vmm_alloc,
        vmm_free: vk_vmm_free,
        vmm_range_reserve: cpu_stubs::dk_vmm_range_reserve,
        vmm_range_free: cpu_stubs::dk_vmm_range_free,
        vmm_page_map: cpu_stubs::dk_vmm_page_map,
        vmm_page_unmap: cpu_stubs::dk_vmm_page_unmap,
        host_alloc_pinned: vk_host_alloc_pinned,
        host_free_pinned: vk_host_free_pinned,
        host_free_pinned_sized: vk_host_free_pinned_sized,
        host_alloc_huge_unpinned: vk_host_alloc_huge_unpinned,
        host_register_pinned: vk_host_register_pinned,
        host_free_huge: vk_host_free_huge,
        memcpy_h2d_staged: vk_memcpy_h2d_staged,
        memcpy_d2h_staged: vk_memcpy_d2h_staged,
        memcpy_h2d_async: vk_memcpy_h2d,
        memcpy_d2h_async: vk_memcpy_d2h,
        memcpy_d2d_async: vk_memcpy_d2d,
        memcpy_2d_d2d_async: vk_memcpy_2d_d2d,
        memset_async: vk_memset,
        stream_sync: vk_stream_sync,
        event_create: vk_event_create,
        event_destroy: vk_event_destroy,
        event_record: vk_event_record,
        stream_wait_event: vk_stream_wait_event,
        event_sync: vk_event_sync,
        graph_begin_capture: vk_graph_begin,
        graph_end_capture: vk_graph_end,
        graph_launch: vk_graph_launch,
        graph_destroy: vk_graph_destroy,
        gemm_prewarm: cpu_stubs::dk_gemm_prewarm,
        gemm_float: cpu_stubs::dk_gemm_float,
        gemm_float_rows: cpu_stubs::dk_gemm_float_rows,
        gemm_s8_s32: cpu_stubs::dk_gemm_s8_s32,
        gemm_fp8_bf16: cpu_stubs::dk_gemm_fp8_bf16,
        gemm_mxfp8_bf16: cpu_stubs::dk_gemm_mxfp8_bf16,
        capabilities: vk_capabilities,
        max_single_alloc_bytes: vk_max_single_alloc,
        ..CPU_STUB_HAL_VTABLE
    };

    #[allow(dead_code)]
    fn _keep_pinned_host(_p: Option<&PinnedHost>) {}
}

#[cfg(feature = "vulkan")]
macro_rules! let_unused_pinned_host_type_check {
    () => {};
}
#[cfg(feature = "vulkan")]
use let_unused_pinned_host_type_check;

/// Lookup table indexed by `BackendKind as usize` (`0..=5`), atomically swappable when a
/// dynamically loaded `dinkster_driver` shared library registers its hardware vtable.
static HAL_VTABLES: [AtomicPtr<HalDriverVtable>; 6] = [
    // 0: Cuda
    {
        #[cfg(dk_has_cuda_hal)]
        {
            AtomicPtr::new((&cuda_ffi::VTABLE as *const HalDriverVtable).cast_mut())
        }
        #[cfg(not(dk_has_cuda_hal))]
        {
            AtomicPtr::new((&CPU_STUB_HAL_VTABLE as *const HalDriverVtable).cast_mut())
        }
    },
    // 1: Rocm
    {
        #[cfg(feature = "rocm")]
        {
            AtomicPtr::new((&rocm_vtable::VTABLE as *const HalDriverVtable).cast_mut())
        }
        #[cfg(not(feature = "rocm"))]
        {
            AtomicPtr::new((&CPU_STUB_HAL_VTABLE as *const HalDriverVtable).cast_mut())
        }
    },
    // 2: Xpu
    {
        #[cfg(feature = "xpu")]
        {
            AtomicPtr::new((&xpu_vtable::VTABLE as *const HalDriverVtable).cast_mut())
        }
        #[cfg(not(feature = "xpu"))]
        {
            AtomicPtr::new((&CPU_STUB_HAL_VTABLE as *const HalDriverVtable).cast_mut())
        }
    },
    // 3: Metal
    {
        #[cfg(dk_has_metal_hal)]
        {
            AtomicPtr::new((&metal_ffi::VTABLE as *const HalDriverVtable).cast_mut())
        }
        #[cfg(not(dk_has_metal_hal))]
        {
            AtomicPtr::new((&CPU_STUB_HAL_VTABLE as *const HalDriverVtable).cast_mut())
        }
    },
    // 4: Vulkan
    {
        #[cfg(feature = "vulkan")]
        {
            AtomicPtr::new((&vulkan_vtable::VTABLE as *const HalDriverVtable).cast_mut())
        }
        #[cfg(not(feature = "vulkan"))]
        {
            AtomicPtr::new((&CPU_STUB_HAL_VTABLE as *const HalDriverVtable).cast_mut())
        }
    },
    // 5: Cpu
    AtomicPtr::new((&CPU_HAL_VTABLE as *const HalDriverVtable).cast_mut()),
];

pub const DK_DRIVER_ABI_VERSION: u32 = 0x2026_1220;

/// Versioned C-ABI bundle exported by `libdinkster_driver.so` / `dinkster_driver.dll` via
/// `dk_driver_get_abi_bundle()`, carrying all 6 backend `HalDriverVtable` and `KernelVtable`
/// static tables across the dynamic-library boundary.
#[repr(C)]
pub struct DkDriverAbiBundle {
    pub abi_version: u32,
    pub hal_vtable_size: u32,
    pub kernel_vtable_size: u32,
    pub reserved: u32,
    pub hal_vtables: [*const HalDriverVtable; 6],
    pub kernel_vtables: [*const c_void; 6],
}

unsafe impl Sync for DkDriverAbiBundle {}

static EXTERNAL_KERNEL_VTABLES: [AtomicPtr<c_void>; 6] = [
    AtomicPtr::new(std::ptr::null_mut()),
    AtomicPtr::new(std::ptr::null_mut()),
    AtomicPtr::new(std::ptr::null_mut()),
    AtomicPtr::new(std::ptr::null_mut()),
    AtomicPtr::new(std::ptr::null_mut()),
    AtomicPtr::new(std::ptr::null_mut()),
];
static EXTERNAL_KERNEL_VTABLE_SIZE: AtomicU32 = AtomicU32::new(0);
static AUTOLOAD_ONCE: Once = Once::new();

#[cfg(unix)]
fn self_module_dir() -> Option<PathBuf> {
    #[repr(C)]
    struct DlInfo {
        dli_fname: *const std::os::raw::c_char,
        dli_fbase: *mut c_void,
        dli_sname: *const std::os::raw::c_char,
        dli_saddr: *mut c_void,
    }
    extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
    }
    unsafe {
        let mut info = std::mem::zeroed::<DlInfo>();
        let rc = dladdr(self_module_dir as *const () as *const c_void, &mut info);
        if rc != 0 && !info.dli_fname.is_null() {
            let cstr = std::ffi::CStr::from_ptr(info.dli_fname);
            if let Ok(s) = cstr.to_str() {
                return Path::new(s).parent().map(Path::to_path_buf);
            }
        }
    }
    None
}

#[cfg(windows)]
fn self_module_dir() -> Option<PathBuf> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleExW(flags: u32, module_name: *const u16, phmodule: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(hmodule: *mut c_void, filename: *mut u16, size: u32) -> u32;
    }
    const FROM_ADDR_UNCHANGED: u32 = 0x0000_0004 | 0x0000_0002;
    unsafe {
        let mut hmod: *mut c_void = std::ptr::null_mut();
        if GetModuleHandleExW(
            FROM_ADDR_UNCHANGED,
            self_module_dir as *const () as *const u16,
            &mut hmod,
        ) == 0
            || hmod.is_null()
        {
            return None;
        }
        let mut buf = vec![0u16; 2048];
        let len = GetModuleFileNameW(hmod, buf.as_mut_ptr(), buf.len() as u32) as usize;
        if len == 0 || len >= buf.len() {
            return None;
        }
        use std::os::windows::ffi::OsStringExt;
        let p = PathBuf::from(std::ffi::OsString::from_wide(&buf[..len]));
        p.parent().map(Path::to_path_buf)
    }
}

#[cfg(not(any(unix, windows)))]
fn self_module_dir() -> Option<PathBuf> {
    None
}

#[cfg(unix)]
unsafe fn open_driver_bundle(path: &Path) -> Option<*const DkDriverAbiBundle> {
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn dlopen(filename: *const std::os::raw::c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const std::os::raw::c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    let mut raw = path.as_os_str().as_bytes().to_vec();
    raw.push(0);
    let handle = dlopen(raw.as_ptr() as *const std::os::raw::c_char, RTLD_NOW);
    if handle.is_null() {
        return None;
    }
    let sym = dlsym(
        handle,
        b"dk_driver_get_abi_bundle\0".as_ptr() as *const std::os::raw::c_char,
    );
    if sym.is_null() {
        return None;
    }
    let getter: unsafe extern "C" fn() -> *const DkDriverAbiBundle = std::mem::transmute(sym);
    let ptr = getter();
    (!ptr.is_null()).then_some(ptr)
}

#[cfg(windows)]
unsafe fn open_driver_bundle(path: &Path) -> Option<*const DkDriverAbiBundle> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lpfilename: *const u16) -> *mut c_void;
        fn GetProcAddress(hmodule: *mut c_void, procname: *const u8) -> *mut c_void;
    }
    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    wide.push(0);
    let hmod = LoadLibraryW(wide.as_ptr());
    if hmod.is_null() {
        return None;
    }
    let sym = GetProcAddress(hmod, b"dk_driver_get_abi_bundle\0".as_ptr());
    if sym.is_null() {
        return None;
    }
    let getter: unsafe extern "C" fn() -> *const DkDriverAbiBundle = std::mem::transmute(sym);
    let ptr = getter();
    (!ptr.is_null()).then_some(ptr)
}

#[cfg(not(any(unix, windows)))]
unsafe fn open_driver_bundle(_path: &Path) -> Option<*const DkDriverAbiBundle> {
    None
}

fn driver_lib_filename() -> &'static str {
    if cfg!(windows) {
        "dinkster_driver.dll"
    } else if cfg!(target_os = "macos") {
        "libdinkster_driver.dylib"
    } else {
        "libdinkster_driver.so"
    }
}

/// Attempts once per process to dynamically load `libdinkster_driver` when no hardware HAL
/// driver was statically compiled into this binary (`--no-default-features` fast pure-Rust builds).
pub fn ensure_external_driver_loaded() {
    let any_compiled = [
        BackendKind::Cuda,
        BackendKind::Rocm,
        BackendKind::Xpu,
        BackendKind::Metal,
        BackendKind::Vulkan,
    ]
    .into_iter()
    .any(|k| unsafe { (*HAL_VTABLES[k as usize].load(Ordering::Relaxed)).kind == k });
    if any_compiled {
        return;
    }
    AUTOLOAD_ONCE.call_once(|| {
        let fname = driver_lib_filename();
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Ok(explicit) = std::env::var("DK_DRIVER_LIB") {
            let trimmed = explicit.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        if let Some(dir) = self_module_dir() {
            candidates.push(dir.join(fname));
            if let Some(parent) = dir.parent() {
                candidates.push(parent.join(fname));
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join(fname));
                if let Some(parent) = dir.parent() {
                    candidates.push(parent.join(fname));
                }
            }
        }
        candidates.push(PathBuf::from(fname));

        for cand in candidates {
            let Some(bundle_ptr) = (unsafe { open_driver_bundle(&cand) }) else {
                continue;
            };
            let bundle = unsafe { &*bundle_ptr };
            if bundle.abi_version != DK_DRIVER_ABI_VERSION
                || bundle.hal_vtable_size as usize != std::mem::size_of::<HalDriverVtable>()
            {
                eprintln!(
                    "[dinkster-hal] skipping incompatible driver '{}' (abi={:#x} vs {:#x}, hal_size={} vs {})",
                    cand.display(),
                    bundle.abi_version,
                    DK_DRIVER_ABI_VERSION,
                    bundle.hal_vtable_size,
                    std::mem::size_of::<HalDriverVtable>(),
                );
                continue;
            }
            EXTERNAL_KERNEL_VTABLE_SIZE.store(bundle.kernel_vtable_size, Ordering::Release);
            for (idx, &k) in [
                BackendKind::Cuda,
                BackendKind::Rocm,
                BackendKind::Xpu,
                BackendKind::Metal,
                BackendKind::Vulkan,
            ]
            .iter()
            .enumerate()
            {
                let h_ptr = bundle.hal_vtables[idx];
                if !h_ptr.is_null() && unsafe { (*h_ptr).kind == k } {
                    HAL_VTABLES[idx].store(h_ptr.cast_mut(), Ordering::Release);
                }
                let k_ptr = bundle.kernel_vtables[idx];
                if !k_ptr.is_null() {
                    EXTERNAL_KERNEL_VTABLES[idx].store(k_ptr.cast_mut(), Ordering::Release);
                }
            }
            break;
        }
    });
}

/// What the CUDA layer built into this binary says holders on `ctx`'s device owe back
/// (`dk_cuda_wddm_overcommit_bytes`), or `None` when `hal` is any other driver. A driver
/// loaded from a library made the context itself, and other backends have no such reading.
pub(crate) fn builtin_cuda_wddm_overcommit_bytes(
    hal: &'static HalDriverVtable,
    ctx: *mut RawCudaCtx,
) -> Option<usize> {
    #[cfg(dk_has_cuda_hal)]
    if std::ptr::eq(hal, &cuda_ffi::VTABLE) {
        return Some(unsafe { cuda_ffi::wddm_overcommit_bytes(ctx) });
    }
    let _ = (hal, ctx);
    None
}

/// Returns the externally loaded `KernelVtable` pointer for `kind` when `expected_size` matches
/// the loaded driver bundle's `kernel_vtable_size`.
#[inline]
pub fn external_kernel_vtable_ptr(kind: BackendKind, expected_size: usize) -> *const c_void {
    ensure_external_driver_loaded();
    if EXTERNAL_KERNEL_VTABLE_SIZE.load(Ordering::Acquire) as usize != expected_size {
        return std::ptr::null();
    }
    EXTERNAL_KERNEL_VTABLES[kind as usize].load(Ordering::Acquire) as *const c_void
}

/// Registers an externally loaded [`HalDriverVtable`] (from `libdinkster_driver.so` /
/// `dinkster_driver.dll`) for `kind`, enabling pure-Rust `nvcc`-free model/FFI binaries.
pub unsafe fn install_external_hal_vtable(
    kind: BackendKind,
    vtable: &'static HalDriverVtable,
) {
    HAL_VTABLES[kind as usize].store(
        (vtable as *const HalDriverVtable).cast_mut(),
        Ordering::Release,
    );
}

/// Returns the [`HalDriverVtable`] for `kind` (`CPU_STUB_HAL_VTABLE` when `kind` was neither
/// compiled into this binary nor loaded dynamically).
#[inline(always)]
pub fn hal_vtable_for(kind: BackendKind) -> &'static HalDriverVtable {
    let ptr = HAL_VTABLES[kind as usize].load(Ordering::Relaxed);
    if kind != BackendKind::Cpu && unsafe { (*ptr).kind } == BackendKind::Cpu {
        ensure_external_driver_loaded();
        return unsafe { &*HAL_VTABLES[kind as usize].load(Ordering::Acquire) };
    }
    unsafe { &*ptr }
}

/// Returns `true` when `kind` has a live compiled or dynamically loaded hardware HAL driver.
#[inline]
pub fn has_compiled_hal_driver(kind: BackendKind) -> bool {
    match kind {
        BackendKind::Cpu => true,
        other => hal_vtable_for(other).kind == other,
    }
}

/// Returns the [`HalDriverVtable`] bound to the current OS thread.
#[inline(always)]
pub fn active_hal_vtable() -> &'static HalDriverVtable {
    hal_vtable_for(active_thread_backend_kind())
}
