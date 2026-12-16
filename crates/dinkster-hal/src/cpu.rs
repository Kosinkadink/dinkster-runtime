//! The CPU backend's HAL: host memory as device memory, and work that runs when it is called.
//!
//! A "device" address on this backend is a host address, so a copy to or from the device is
//! a `memcpy` and weights the host already holds need no second copy. Streams run in call
//! order on the calling thread and events are complete as soon as they are recorded, so
//! every sync is a no-op. There is no page mapping into reserved ranges and no command
//! graph.
//!
//! `cpu_stubs` is a different thing: the not-supported fallback other backends point their
//! missing entries at, which must keep refusing because it is called with device pointers.

use crate::{BackendCapabilities, BackendKind, RawCudaCtx};
#[cfg(not(target_os = "linux"))]
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Least alignment of every allocation, a cache line and an AVX-512 vector. Linux allocates
/// whole pages, which are aligned further.
const ALIGN: usize = 64;
/// Allocations are counted in whole pages of this size.
const GRANULARITY: usize = 4096;

struct CpuCtx {
    budget: AtomicUsize,
    allocated: AtomicUsize,
    peak: AtomicUsize,
    /// What `compute_stream` and `dma_stream` point at: streams are told apart by address
    /// and never read.
    stream_tags: [u8; 2],
}

#[inline]
unsafe fn ctx<'a>(raw: *mut RawCudaCtx) -> &'a CpuCtx {
    &*(raw as *const CpuCtx)
}

fn host_ram() -> (usize, usize) {
    let (mut total, mut avail) = (0usize, 0usize);
    unsafe {
        crate::cpu_stubs::dk_host_ram_info(
            &mut total,
            &mut avail,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
    }
    (total, avail)
}

/// Physical cores, which is how many threads dense kernels scale to: a second thread on a
/// core shares its vector units. Counted from `/proc/cpuinfo` on Linux; elsewhere the
/// logical count, which equals it on Apple silicon.
fn physical_cores() -> usize {
    let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
    #[cfg(target_os = "linux")]
    {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::BTreeSet::new();
            let (mut package, mut core) = (None, None);
            for line in text.lines().chain(std::iter::once("")) {
                if line.trim().is_empty() {
                    if let (Some(p), Some(c)) = (package.take(), core.take()) {
                        cores.insert((p, c));
                    }
                    continue;
                }
                let Some((key, value)) = line.split_once(':') else {
                    continue;
                };
                let value = value.trim().parse::<u32>().ok();
                match key.trim() {
                    "physical id" => package = value,
                    "core id" => core = value,
                    _ => {}
                }
            }
            if !cores.is_empty() {
                return cores.len().min(logical);
            }
        }
    }
    logical
}

/// The threads CPU kernels run on: one per physical core, or `DK_CPU_THREADS` of them. Its
/// threads are bound to the CPU backend.
pub fn thread_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::env::var("DK_CPU_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(physical_cores);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("dk-cpu-{i}"))
            .start_handler(|_| crate::vtable::bind_thread_backend_kind(BackendKind::Cpu))
            .build()
            .expect("starting the CPU backend's threads")
    })
}

/// How many threads `thread_pool` has.
pub fn num_threads() -> usize {
    thread_pool().current_num_threads()
}

pub(crate) unsafe fn device_count() -> i32 {
    1
}

pub(crate) unsafe fn bind_thread(_ctx: *mut RawCudaCtx) {}

pub(crate) unsafe fn device_ordinal(_ctx: *mut RawCudaCtx) -> i32 {
    0
}

/// Opens the one CPU device. A budget of `0` is all of the host's memory.
pub(crate) unsafe fn init_device(
    device_ordinal: i32,
    budget_bytes: usize,
    out_ctx: *mut *mut RawCudaCtx,
) -> i32 {
    if out_ctx.is_null() {
        return -1;
    }
    *out_ctx = std::ptr::null_mut();
    if device_ordinal != 0 {
        return -1;
    }
    let budget = if budget_bytes == 0 { host_ram().0 } else { budget_bytes };
    let ctx = Box::new(CpuCtx {
        budget: AtomicUsize::new(budget),
        allocated: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        stream_tags: [0; 2],
    });
    *out_ctx = Box::into_raw(ctx) as *mut RawCudaCtx;
    0
}

pub(crate) unsafe fn destroy(raw: *mut RawCudaCtx) {
    if !raw.is_null() {
        drop(Box::from_raw(raw as *mut CpuCtx));
    }
}

pub(crate) unsafe fn event_create_on_ctx(_ctx: *mut RawCudaCtx, out_ev: *mut *mut c_void) -> i32 {
    event_create(out_ev)
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn memory_telemetry(
    raw: *mut RawCudaCtx,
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
) {
    let set_i32 = |p: *mut i32, v: i32| {
        if !p.is_null() {
            *p = v;
        }
    };
    let set = |p: *mut usize, v: usize| {
        if !p.is_null() {
            *p = v;
        }
    };
    set_i32(out_wddm_mode, 0);
    // "Integrated" marks a GPU that shares host memory and makes weight files drop their
    // file cache for it process-wide. A CPU beside a discrete GPU must not switch that on.
    set_i32(out_is_integrated, 0);
    set_i32(out_is_tcc, 0);
    set(out_local_budget, 0);
    set(out_local_usage, 0);
    set(out_nonlocal_budget, 0);
    set(out_nonlocal_spill, 0);
    set(out_free_hw_bytes, free_hw_bytes(raw));
    set(out_pinned_host_bytes, 0);
    set(out_pinned_quota_bytes, 0);
}

pub(crate) unsafe fn set_budget_bytes(raw: *mut RawCudaCtx, new_budget_bytes: usize) {
    if new_budget_bytes != 0 {
        ctx(raw).budget.store(new_budget_bytes, Ordering::Relaxed);
    }
}

pub(crate) unsafe fn allocated_bytes(raw: *mut RawCudaCtx) -> usize {
    ctx(raw).allocated.load(Ordering::Relaxed)
}

/// Host memory the operating system could hand out now.
pub(crate) unsafe fn free_hw_bytes(_raw: *mut RawCudaCtx) -> usize {
    host_ram().1
}

pub(crate) unsafe fn peak_bytes(raw: *mut RawCudaCtx) -> usize {
    ctx(raw).peak.load(Ordering::Relaxed)
}

pub(crate) unsafe fn budget_bytes(raw: *mut RawCudaCtx) -> usize {
    ctx(raw).budget.load(Ordering::Relaxed)
}

pub(crate) unsafe fn vmm_granularity(_raw: *mut RawCudaCtx) -> usize {
    GRANULARITY
}

pub(crate) unsafe fn reset_peak(raw: *mut RawCudaCtx) {
    let c = ctx(raw);
    c.peak.store(c.allocated.load(Ordering::Relaxed), Ordering::Relaxed);
}

pub(crate) unsafe fn compute_stream(raw: *mut RawCudaCtx) -> *mut c_void {
    ctx(raw).stream_tags.as_ptr() as *mut c_void
}

pub(crate) unsafe fn dma_stream(raw: *mut RawCudaCtx) -> *mut c_void {
    ctx(raw).stream_tags.as_ptr().add(1) as *mut c_void
}

/// Anonymous pages on Linux, which the system hands over zeroed when each is first written:
/// memory that is allocated or cleared and then left unwritten holds nothing.
#[cfg(target_os = "linux")]
mod pages {
    use std::ffi::c_void;

    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64)
            -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }
    const PROT_READ_WRITE: i32 = 1 | 2;
    const MAP_PRIVATE_ANONYMOUS: i32 = 0x02 | 0x20;
    const MADV_DONTNEED: i32 = 4;
    const MADV_HUGEPAGE: i32 = 14;
    const PAGE: usize = 4096;
    /// A range shorter than this is cleared by writing it.
    const CLEAR_BY_WRITING_BELOW: usize = 1 << 20;

    /// `bytes` of zeroed memory, on huge pages when `huge`; null when the system refuses.
    pub(super) unsafe fn map(bytes: usize, huge: bool) -> *mut c_void {
        let p = mmap(std::ptr::null_mut(), bytes, PROT_READ_WRITE, MAP_PRIVATE_ANONYMOUS, -1, 0);
        if p as isize == -1 {
            return std::ptr::null_mut();
        }
        if huge {
            madvise(p, bytes, MADV_HUGEPAGE);
        }
        p
    }

    pub(super) unsafe fn unmap(ptr: *mut c_void, bytes: usize) {
        munmap(ptr, bytes);
    }

    /// Clears `bytes` at `ptr`, which lie in anonymous memory. The whole pages of a long
    /// range are given back to the system, which is what makes them read as zero.
    pub(super) unsafe fn clear(ptr: *mut u8, bytes: usize) {
        let (start, end) = (ptr as usize, ptr as usize + bytes);
        let (from, to) = (start.div_ceil(PAGE) * PAGE, end / PAGE * PAGE);
        if bytes < CLEAR_BY_WRITING_BELOW
            || from >= to
            || madvise(from as *mut c_void, to - from, MADV_DONTNEED) != 0
        {
            std::ptr::write_bytes(ptr, 0, bytes);
            return;
        }
        std::ptr::write_bytes(ptr, 0, from - start);
        std::ptr::write_bytes(to as *mut u8, 0, end - to);
    }
}

/// Zeroed memory of `req_bytes` rounded up to whole pages, refused past the budget.
pub(crate) unsafe fn vmm_alloc(
    raw: *mut RawCudaCtx,
    req_bytes: usize,
    out_ptr: *mut *mut c_void,
    out_mapped: *mut usize,
    out_handle: *mut u64,
) -> i32 {
    if out_ptr.is_null() || out_mapped.is_null() {
        return -1;
    }
    *out_ptr = std::ptr::null_mut();
    let c = ctx(raw);
    let bytes = req_bytes.max(1).div_ceil(GRANULARITY) * GRANULARITY;
    let taken = c.allocated.fetch_add(bytes, Ordering::Relaxed) + bytes;
    if taken > c.budget.load(Ordering::Relaxed) {
        c.allocated.fetch_sub(bytes, Ordering::Relaxed);
        return -1;
    }
    #[cfg(target_os = "linux")]
    let ptr = pages::map(bytes, false) as *mut u8;
    #[cfg(not(target_os = "linux"))]
    let ptr = match Layout::from_size_align(bytes, ALIGN) {
        Ok(layout) => alloc_zeroed(layout),
        Err(_) => std::ptr::null_mut(),
    };
    if ptr.is_null() {
        c.allocated.fetch_sub(bytes, Ordering::Relaxed);
        return -1;
    }
    debug_assert_eq!(ptr as usize % ALIGN, 0);
    c.peak.fetch_max(taken, Ordering::Relaxed);
    *out_ptr = ptr as *mut c_void;
    *out_mapped = bytes;
    if !out_handle.is_null() {
        *out_handle = 0;
    }
    0
}

pub(crate) unsafe fn vmm_free(
    raw: *mut RawCudaCtx,
    ptr: *mut c_void,
    mapped_bytes: usize,
    _handle: u64,
) -> i32 {
    if ptr.is_null() || mapped_bytes == 0 {
        return 0;
    }
    #[cfg(target_os = "linux")]
    pages::unmap(ptr, mapped_bytes);
    #[cfg(not(target_os = "linux"))]
    {
        let Ok(layout) = Layout::from_size_align(mapped_bytes, ALIGN) else {
            return -1;
        };
        dealloc(ptr as *mut u8, layout);
    }
    ctx(raw).allocated.fetch_sub(mapped_bytes, Ordering::Relaxed);
    0
}

pub(crate) unsafe fn memcpy_staged(
    _ctx: *mut RawCudaCtx,
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    memcpy(dst, src, bytes, stream)
}

/// Copies now; the ranges may overlap.
pub(crate) unsafe fn memcpy(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    _stream: *mut c_void,
) -> i32 {
    if bytes != 0 {
        std::ptr::copy(src as *const u8, dst as *mut u8, bytes);
    }
    0
}

pub(crate) unsafe fn memcpy_2d(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width_bytes: usize,
    height_rows: usize,
    _stream: *mut c_void,
) -> i32 {
    for row in 0..height_rows {
        std::ptr::copy(
            (src as *const u8).add(row * spitch),
            (dst as *mut u8).add(row * dpitch),
            width_bytes,
        );
    }
    0
}

pub(crate) unsafe fn memset(dst: *mut c_void, val: i32, bytes: usize, _stream: *mut c_void) -> i32 {
    if bytes == 0 {
        return 0;
    }
    // Every address this backend is handed is in anonymous memory: its own allocations and
    // host buffers.
    #[cfg(target_os = "linux")]
    if val as u8 == 0 {
        pages::clear(dst as *mut u8, bytes);
        return 0;
    }
    std::ptr::write_bytes(dst as *mut u8, val as u8, bytes);
    0
}

pub(crate) unsafe fn stream_sync(_stream: *mut c_void) -> i32 {
    0
}

/// An event is a distinct address; the work it marks is done by the time it is recorded.
pub(crate) unsafe fn event_create(out_ev: *mut *mut c_void) -> i32 {
    if out_ev.is_null() {
        return -1;
    }
    *out_ev = Box::into_raw(Box::new(0u8)) as *mut c_void;
    0
}

pub(crate) unsafe fn event_destroy(ev: *mut c_void) {
    if !ev.is_null() {
        drop(Box::from_raw(ev as *mut u8));
    }
}

pub(crate) unsafe fn event_record(_ev: *mut c_void, _stream: *mut c_void) -> i32 {
    0
}

pub(crate) unsafe fn stream_wait_event(_stream: *mut c_void, _ev: *mut c_void) -> i32 {
    0
}

pub(crate) unsafe fn event_sync(_ev: *mut c_void) -> i32 {
    0
}

pub(crate) unsafe fn gemm_prewarm(
    _ctx: *mut RawCudaCtx,
    _m: i64,
    _n: i64,
    _k: i64,
    _dtype_code: i32,
    _has_bias: i32,
) -> i32 {
    0
}

pub(crate) unsafe fn capabilities(_ctx: *mut RawCudaCtx) -> BackendCapabilities {
    BackendCapabilities {
        kind: BackendKind::Cpu,
        device_ordinal: 0,
        is_unified_memory: true,
        is_wddm: false,
        supports_vmm: false,
        supports_command_graph: false,
        supports_cross_process_ipc: false,
        supports_bf16_matrix: true,
        supports_int8_matrix: false,
        supports_fp8_matrix: false,
        supports_fp4_matrix: false,
    }
}

/// A host buffer of at least `bytes`, in pages the system hands over as they are first
/// written: a buffer sized for the most a block can pack to costs what the block packs to.
/// Linux asks for huge pages, which is what a pass over a model's weights wants of its TLB.
/// Elsewhere the portable heap buffer stands in, which is zeroed and so resident whole.
pub(crate) unsafe fn host_alloc_huge_unpinned(
    bytes: usize,
    out_ptr: *mut *mut c_void,
    out_mapped: *mut usize,
) -> i32 {
    #[cfg(target_os = "linux")]
    {
        const HUGE_PAGE: usize = 2 << 20;
        let mapped = bytes.max(1).div_ceil(HUGE_PAGE) * HUGE_PAGE;
        let p = pages::map(mapped, true);
        if p.is_null() {
            return -1;
        }
        *out_ptr = p;
        if !out_mapped.is_null() {
            *out_mapped = mapped;
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        crate::cpu_stubs::dk_host_alloc_huge_unpinned(bytes, out_ptr, out_mapped)
    }
}

/// Frees a buffer of `host_alloc_huge_unpinned`, whose `out_mapped` was `mapped_bytes`.
pub(crate) unsafe fn host_free_huge(ptr: *mut c_void, mapped_bytes: usize, is_registered: i32) {
    #[cfg(target_os = "linux")]
    {
        let _ = is_registered;
        if !ptr.is_null() {
            pages::unmap(ptr, mapped_bytes);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        crate::cpu_stubs::dk_host_free_huge(ptr, mapped_bytes, is_registered)
    }
}

/// Element types of `gemm_float`, by `dtype_code`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Elem {
    F32,
    F16,
    Bf16,
}

impl Elem {
    fn bytes(self) -> usize {
        match self {
            Elem::F32 => 4,
            Elem::F16 | Elem::Bf16 => 2,
        }
    }

    /// Widens `n` elements at `src` into `dst`.
    unsafe fn widen(self, src: *const u8, dst: &mut [f32]) {
        match self {
            Elem::F32 => {
                std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr() as *mut u8, dst.len() * 4)
            }
            Elem::Bf16 => {
                let src = std::slice::from_raw_parts(src as *const u16, dst.len());
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = f32::from_bits((s as u32) << 16);
                }
            }
            Elem::F16 => {
                let src = std::slice::from_raw_parts(src as *const half::f16, dst.len());
                use half::slice::HalfFloatSliceExt;
                src.convert_to_f32_slice(dst);
            }
        }
    }

    /// Narrows `src` into `src.len()` elements at `dst`, rounding to nearest even.
    unsafe fn narrow(self, src: &[f32], dst: *mut u8) {
        match self {
            Elem::F32 => {
                std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, dst, src.len() * 4)
            }
            Elem::Bf16 => {
                let dst = std::slice::from_raw_parts_mut(dst as *mut u16, src.len());
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = f32_to_bf16_bits(s);
                }
            }
            Elem::F16 => {
                let dst = std::slice::from_raw_parts_mut(dst as *mut half::f16, src.len());
                use half::slice::HalfFloatSliceExt;
                dst.convert_from_f32_slice(src);
            }
        }
    }
}

/// `x` as BF16 bits, rounded to nearest even; a NaN stays a NaN.
#[inline(always)]
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

/// Rows of the weight matrix one task multiplies: about `256 KiB` of it widened to FP32, so
/// a task's working set stays in a core's own cache.
fn weight_rows_per_task(k: usize) -> usize {
    ((256usize << 10) / (4 * k.max(1))).clamp(4, 1024)
}

/// Row-major `C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C[M, N] (+ bias[N])`.
///
/// `dtype_code` is `0` FP32, `1` FP16, `2` BF16, `5` for BF16 operands with an FP32 `C` and
/// bias, or `7` for an FP32 `A` and a BF16 `B` with an FP32 `C` and bias. The half-precision types are widened to FP32 a tile of `B`'s rows at a time and
/// the sum is rounded once, after the bias. `C` may be `A`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn gemm_float(
    _ctx: *mut RawCudaCtx,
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
) -> i32 {
    let (a_elem, b_elem, out_elem) = match dtype_code {
        0 => (Elem::F32, Elem::F32, Elem::F32),
        1 => (Elem::F16, Elem::F16, Elem::F16),
        2 => (Elem::Bf16, Elem::Bf16, Elem::Bf16),
        5 => (Elem::Bf16, Elem::Bf16, Elem::F32),
        7 => (Elem::F32, Elem::Bf16, Elem::F32),
        _ => return -1,
    };
    if m <= 0 || n <= 0 || k <= 0 {
        return 0;
    }
    let (m, n, k) = (m as usize, n as usize, k as usize);

    // `A` is read whole before any of `C` is written, which is what lets `C` be `A`.
    let mut a_f32 = vec![0f32; m * k];
    a_elem.widen(a as *const u8, &mut a_f32);

    let (b_addr, bias_addr, c_addr) = (b as usize, bias as usize, c as usize);
    let rows_per_task = weight_rows_per_task(k);
    let tasks = n.div_ceil(rows_per_task);
    let a_f32 = &a_f32;
    let run_task = move |task: usize| {
        let n0 = task * rows_per_task;
        let nt = rows_per_task.min(n - n0);
        let mut b_f32 = vec![0f32; nt * k];
        b_elem.widen((b_addr + n0 * k * b_elem.bytes()) as *const u8, &mut b_f32);
        // The tile of `C`, column `j` of it being column `n0 + j` of `C`.
        let mut c_f32 = vec![0f32; m * nt];
        if beta != 0.0 {
            let mut row = vec![0f32; nt];
            for i in 0..m {
                let src = (c_addr + (i * n + n0) * out_elem.bytes()) as *const u8;
                out_elem.widen(src, &mut row);
                c_f32[i * nt..(i + 1) * nt].copy_from_slice(&row);
            }
        }
        gemm::gemm(
            m,
            nt,
            k,
            c_f32.as_mut_ptr(),
            1,
            nt as isize,
            beta != 0.0,
            a_f32.as_ptr(),
            1,
            k as isize,
            b_f32.as_ptr(),
            k as isize,
            1,
            beta,
            alpha,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
        if bias_addr != 0 {
            let mut bias_f32 = vec![0f32; nt];
            out_elem.widen((bias_addr + n0 * out_elem.bytes()) as *const u8, &mut bias_f32);
            for row in c_f32.chunks_exact_mut(nt) {
                for (x, &bv) in row.iter_mut().zip(&bias_f32) {
                    *x += bv;
                }
            }
        }
        for i in 0..m {
            let dst = (c_addr + (i * n + n0) * out_elem.bytes()) as *mut u8;
            out_elem.narrow(&c_f32[i * nt..(i + 1) * nt], dst);
        }
    };
    if tasks == 1 {
        run_task(0);
    } else {
        use rayon::prelude::*;
        thread_pool().install(|| (0..tasks).into_par_iter().for_each(run_task));
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ComputeBackend, CudaBackend, DType, GpuEvent, VmmAllocation};

    fn reference(
        a: &[f32],
        b: &[f32],
        bias: Option<&[f32]>,
        c0: &[f32],
        (m, n, k): (usize, usize, usize),
        alpha: f32,
        beta: f32,
    ) -> Vec<f32> {
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0f64;
                for p in 0..k {
                    acc += a[i * k + p] as f64 * b[j * k + p] as f64;
                }
                let mut v = alpha as f64 * acc + beta as f64 * c0[i * n + j] as f64;
                if let Some(bias) = bias {
                    v += bias[j] as f64;
                }
                out[i * n + j] = v as f32;
            }
        }
        out
    }

    fn pattern(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).max(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// The CPU backend opens with no GPU driver present, holds what it allocates within its
    /// budget, and copies and syncs as a device would.
    #[test]
    fn the_cpu_device_allocates_within_its_budget_and_copies_through_its_streams() {
        let be = CudaBackend::open_kind(BackendKind::Cpu, 0, 64 << 20).unwrap();
        assert_eq!(be.kind(), BackendKind::Cpu);
        let caps = crate::DeviceBackend::capabilities(&*be);
        assert!(caps.is_unified_memory && !caps.supports_vmm && !caps.supports_command_graph);

        let mem = VmmAllocation::alloc(&be, 1 << 20).unwrap();
        assert_eq!(mem.as_ptr() as usize % ALIGN, 0);
        assert!(be.allocated_vram_bytes() >= 1 << 20);
        let src: Vec<u8> = (0..(1usize << 20)).map(|i| (i * 7 + 3) as u8).collect();
        mem.copy_from_host_async(0, &src, be.compute_stream()).unwrap();
        let ev = GpuEvent::new_on(&be).unwrap();
        ev.record(be.compute_stream()).unwrap();
        ev.synchronize().unwrap();
        be.sync_all().unwrap();
        let mut back = vec![0u8; src.len()];
        unsafe { be.d2h_copy_sync(&mut back, mem.as_ptr()).unwrap() };
        assert_eq!(back, src);

        assert!(
            VmmAllocation::alloc(&be, 128 << 20).is_err(),
            "an allocation past the budget was granted"
        );
        drop(mem);
        assert_eq!(be.allocated_vram_bytes(), 0);
    }

    /// `gemm_float` gives the same product as a plain triple loop for each element type,
    /// with and without a bias and an accumulated `C`, across the tile boundary of `B`.
    #[test]
    fn gemm_float_matches_a_triple_loop_for_every_element_type() {
        let be = CudaBackend::open_kind(BackendKind::Cpu, 0, 1 << 30).unwrap();
        // `n` spans several tasks of `weight_rows_per_task(k)` rows and a short last one.
        for &(m, n, k) in &[(1usize, 7usize, 5usize), (3, 2100, 67), (17, 33, 129)] {
            for &(alpha, beta, with_bias) in &[(1.0f32, 0.0f32, false), (0.5, 1.0, true)] {
                let a = pattern(m * k, 1);
                let b = pattern(n * k, 2);
                let bias = pattern(n, 3);
                let c0 = pattern(m * n, 4);
                for dtype in [DType::F32, DType::F16, DType::BF16] {
                    let elem = match dtype {
                        DType::F32 => Elem::F32,
                        DType::F16 => Elem::F16,
                        _ => Elem::Bf16,
                    };
                    // Operands as the element type holds them, so the reference sees the
                    // same rounded inputs.
                    let round = |v: &[f32]| -> (Vec<u8>, Vec<f32>) {
                        let mut raw = vec![0u8; v.len() * elem.bytes()];
                        let mut back = vec![0f32; v.len()];
                        unsafe {
                            elem.narrow(v, raw.as_mut_ptr());
                            elem.widen(raw.as_ptr(), &mut back);
                        }
                        (raw, back)
                    };
                    let (a_raw, a_r) = round(&a);
                    let (b_raw, b_r) = round(&b);
                    let (bias_raw, bias_r) = round(&bias);
                    let (mut c_raw, c_r) = round(&c0);
                    let want = reference(
                        &a_r,
                        &b_r,
                        with_bias.then_some(&bias_r[..]),
                        &c_r,
                        (m, n, k),
                        alpha,
                        beta,
                    );
                    unsafe {
                        be.gemm_float_raw(
                            a_raw.as_ptr() as *const c_void,
                            b_raw.as_ptr() as *const c_void,
                            if with_bias {
                                bias_raw.as_ptr() as *const c_void
                            } else {
                                std::ptr::null()
                            },
                            c_raw.as_mut_ptr() as *mut c_void,
                            m,
                            n,
                            k,
                            dtype,
                            alpha,
                            beta,
                        )
                        .unwrap();
                    }
                    let mut got = vec![0f32; m * n];
                    unsafe { elem.widen(c_raw.as_ptr(), &mut got) };
                    // Half-precision results are within one rounding step of the exact sum.
                    let tol = if dtype == DType::F32 { 1e-4 } else { 2e-2 };
                    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= tol * (1.0 + w.abs()),
                            "{dtype:?} m={m} n={n} k={k} alpha={alpha} beta={beta} at {i}: {g} vs {w}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn bf16_rounding_is_to_nearest_even() {
        for &x in &[0.0f32, -0.0, 1.0, -1.0, 1.0e-3, 3.1415927, 65504.0, f32::MIN_POSITIVE] {
            assert_eq!(f32_to_bf16_bits(x), half::bf16::from_f32(x).to_bits(), "{x}");
        }
        // Halfway between two BF16 values: the even one is taken.
        let halfway = f32::from_bits(0x3F80_8000);
        assert_eq!(f32_to_bf16_bits(halfway), 0x3F80);
        let halfway_odd = f32::from_bits(0x3F81_8000);
        assert_eq!(f32_to_bf16_bits(halfway_odd), 0x3F82);
        assert!(half::bf16::from_bits(f32_to_bf16_bits(f32::NAN)).is_nan());
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
    }
}
