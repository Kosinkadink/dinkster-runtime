//! Level Zero device runtime behind the `dk_*` HAL entry points in an xpu build.
//!
//! Each function here has the exact name and signature of its CUDA counterpart in
//! `cuda/hal.cu`, so `CudaBackend`, `VmmAllocation`, `PinnedHostBuffer`, `GpuEvent` and
//! `CudaGraph` run unchanged on Intel GPUs. Handles cross the seam as raw pointers:
//! a context is a boxed `XpuCtx`, a stream is an `XpuStream`, an event is a boxed `XpuEvent`
//! and a captured graph is a boxed `XpuGraph`.

use super::wddm;
use super::ze::*;
use crate::RawCudaCtx;
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;
const SYNC_FOREVER: u64 = u64::MAX;

/// Physical VRAM kept free on Linux discrete GPUs so the kernel driver never evicts
/// device buffers to system RAM (the Linux form of a WDDM NonLocal spill).
const DISCRETE_SAFETY_BYTES: usize = 128 * MIB;
const STAGE_CHUNK_BYTES: usize = 32 * MIB;

// ---------------------------------------------------------------------------------------------
// Process-wide driver state
// ---------------------------------------------------------------------------------------------

struct DriverEntry {
    driver: Handle,
    context: Handle,
    import_ptr: Option<FnImportExternalPointer>,
    release_ptr: Option<FnReleaseImportedPointer>,
}

struct DeviceEntry {
    driver_idx: usize,
    device: Handle,
}

struct SysmanMemory {
    pci: PciAddress,
    module: Handle,
}

pub(super) struct Global {
    pub api: ZeApi,
    drivers: Vec<DriverEntry>,
    devices: Vec<DeviceEntry>,
    sysman: Vec<SysmanMemory>,
}

unsafe impl Send for Global {}
unsafe impl Sync for Global {}

pub(super) fn global() -> Option<&'static Global> {
    static GLOBAL: OnceLock<Option<Global>> = OnceLock::new();
    GLOBAL.get_or_init(init_global).as_ref()
}

fn init_global() -> Option<Global> {
    let api = ZeApi::load(Library::open(LOADER_NAMES)?)?;
    unsafe {
        if (api.zeInit)(ZE_INIT_FLAG_GPU_ONLY) != ZE_RESULT_SUCCESS {
            return None;
        }
        let mut n = 0u32;
        if (api.zeDriverGet)(&mut n, std::ptr::null_mut()) != ZE_RESULT_SUCCESS || n == 0 {
            return None;
        }
        let mut drivers_raw = vec![std::ptr::null_mut(); n as usize];
        if (api.zeDriverGet)(&mut n, drivers_raw.as_mut_ptr()) != ZE_RESULT_SUCCESS {
            return None;
        }
        let mut drivers = Vec::new();
        let mut devices = Vec::new();
        for &driver in drivers_raw.iter().take(n as usize) {
            let mut nd = 0u32;
            if (api.zeDeviceGet)(driver, &mut nd, std::ptr::null_mut()) != ZE_RESULT_SUCCESS
                || nd == 0
            {
                continue;
            }
            let mut devs = vec![std::ptr::null_mut(); nd as usize];
            if (api.zeDeviceGet)(driver, &mut nd, devs.as_mut_ptr()) != ZE_RESULT_SUCCESS {
                continue;
            }
            let gpus: Vec<Handle> = devs
                .into_iter()
                .take(nd as usize)
                .filter(|&d| {
                    device_properties(&api, d)
                        .map(|p| p.device_type == ZE_DEVICE_TYPE_GPU)
                        .unwrap_or(false)
                })
                .collect();
            if gpus.is_empty() {
                continue;
            }
            let desc = ContextDesc {
                stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC,
                p_next: std::ptr::null(),
                flags: 0,
            };
            let mut context = std::ptr::null_mut();
            if (api.zeContextCreate)(driver, &desc, &mut context) != ZE_RESULT_SUCCESS {
                continue;
            }
            let ext = |name: &str| {
                let mut p: *mut c_void = std::ptr::null_mut();
                let ok =
                    (api.zeDriverGetExtensionFunctionAddress)(driver, name.as_ptr().cast(), &mut p);
                (ok == ZE_RESULT_SUCCESS && !p.is_null()).then_some(p)
            };
            let import_ptr = ext("zexDriverImportExternalPointer\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnImportExternalPointer>(p));
            let release_ptr = ext("zexDriverReleaseImportedPointer\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnReleaseImportedPointer>(p));
            let driver_idx = drivers.len();
            drivers.push(DriverEntry {
                driver,
                context,
                import_ptr: import_ptr.filter(|_| release_ptr.is_some()),
                release_ptr,
            });
            devices.extend(
                gpus.into_iter()
                    .map(|device| DeviceEntry { driver_idx, device }),
            );
        }
        if devices.is_empty() {
            return None;
        }
        let sysman = enumerate_sysman(&api);
        Some(Global {
            api,
            drivers,
            devices,
            sysman,
        })
    }
}

unsafe fn device_properties(api: &ZeApi, device: Handle) -> Option<DeviceProperties> {
    let mut p: DeviceProperties = std::mem::zeroed();
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ((api.zeDeviceGetProperties)(device, &mut p) == ZE_RESULT_SUCCESS).then_some(p)
}

/// Device-local memory modules reported by Sysman, keyed by PCI address. Sysman needs no
/// elevated privileges on the Linux `xe` driver and reports physically free VRAM across
/// every process, which `zeDeviceGetMemoryProperties` does not.
unsafe fn enumerate_sysman(api: &ZeApi) -> Vec<SysmanMemory> {
    let mut out = Vec::new();
    let (
        Some(init),
        Some(drv_get),
        Some(dev_get),
        Some(pci_get),
        Some(enum_mem),
        Some(mem_props),
        Some(_),
    ) = (
        api.zesInit,
        api.zesDriverGet,
        api.zesDeviceGet,
        api.zesDevicePciGetProperties,
        api.zesDeviceEnumMemoryModules,
        api.zesMemoryGetProperties,
        api.zesMemoryGetState,
    )
    else {
        return out;
    };
    if init(0) != ZE_RESULT_SUCCESS {
        return out;
    }
    let mut nd = 0u32;
    if drv_get(&mut nd, std::ptr::null_mut()) != ZE_RESULT_SUCCESS || nd == 0 {
        return out;
    }
    let mut drivers = vec![std::ptr::null_mut(); nd as usize];
    if drv_get(&mut nd, drivers.as_mut_ptr()) != ZE_RESULT_SUCCESS {
        return out;
    }
    for &drv in drivers.iter().take(nd as usize) {
        let mut ndev = 0u32;
        if dev_get(drv, &mut ndev, std::ptr::null_mut()) != ZE_RESULT_SUCCESS || ndev == 0 {
            continue;
        }
        let mut devs = vec![std::ptr::null_mut(); ndev as usize];
        if dev_get(drv, &mut ndev, devs.as_mut_ptr()) != ZE_RESULT_SUCCESS {
            continue;
        }
        for &dev in devs.iter().take(ndev as usize) {
            let mut pci: ZesPciProperties = std::mem::zeroed();
            pci.stype = ZES_STRUCTURE_TYPE_PCI_PROPERTIES;
            if pci_get(dev, &mut pci) != ZE_RESULT_SUCCESS {
                continue;
            }
            let mut nm = 0u32;
            if enum_mem(dev, &mut nm, std::ptr::null_mut()) != ZE_RESULT_SUCCESS || nm == 0 {
                continue;
            }
            let mut mods = vec![std::ptr::null_mut(); nm as usize];
            if enum_mem(dev, &mut nm, mods.as_mut_ptr()) != ZE_RESULT_SUCCESS {
                continue;
            }
            for &m in mods.iter().take(nm as usize) {
                let mut mp: ZesMemProperties = std::mem::zeroed();
                mp.stype = ZES_STRUCTURE_TYPE_MEM_PROPERTIES;
                if mem_props(m, &mut mp) == ZE_RESULT_SUCCESS && mp.location == ZES_MEM_LOC_DEVICE {
                    out.push(SysmanMemory {
                        pci: pci.address,
                        module: m,
                    });
                    break;
                }
            }
        }
    }
    out
}

/// Pinned (USM host or imported) bytes held by this process, for the WDDM aperture quota.
static PINNED_HOST_BYTES: AtomicUsize = AtomicUsize::new(0);

/// For each context's WDDM adapter handle, how much this process's NonLocal usage changed
/// across its own host-memory operations since the context took its baseline. Host USM
/// allocations, imports and frees move NonLocal usage by amounts no counter predicts: the
/// driver caches freed host USM and reuses it only for some later sizes. So each operation is
/// measured, and the WDDM spill check counts only growth these measurements do not explain.
fn host_nonlocal() -> std::sync::MutexGuard<'static, Vec<(u32, i64)>> {
    static M: Mutex<Vec<(u32, i64)>> = Mutex::new(Vec::new());
    M.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs a host-memory operation and adds the NonLocal change it caused, as seen through every
/// registered adapter handle, to that handle's explained total. The lock serializes these
/// operations so each change is attributed once; a VRAM demotion that happens during one is
/// attributed to it too, which can only delay its detection.
fn with_measured_host_nonlocal<R>(op: impl FnOnce() -> R) -> R {
    let mut handles = host_nonlocal();
    let read = |h: u32| wddm::query_segments(h).map(|s| s.nonlocal_usage as i64);
    let before: Vec<Option<i64>> = handles.iter().map(|&(h, _)| read(h)).collect();
    let out = op();
    for (entry, b) in handles.iter_mut().zip(before) {
        if let (Some(b), Some(a)) = (b, read(entry.0)) {
            entry.1 += a - b;
        }
    }
    out
}

/// Registers a context's adapter handle and returns its NonLocal baseline, read under the same
/// lock so no host operation straddles it.
fn register_host_nonlocal(h_adapter: u32) -> Option<wddm::Segments> {
    let mut handles = host_nonlocal();
    let seg = wddm::query_segments(h_adapter)?;
    handles.push((h_adapter, 0));
    Some(seg)
}

fn unregister_host_nonlocal(h_adapter: u32) {
    host_nonlocal().retain(|&(h, _)| h != h_adapter);
}

fn explained_host_nonlocal(h_adapter: u32) -> i64 {
    host_nonlocal()
        .iter()
        .find(|&&(h, _)| h == h_adapter)
        .map_or(0, |&(_, e)| e)
}

/// Most recently initialized or bound Level Zero driver slot, plus thread-local override.
static LAST_DRIVER_IDX: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static BOUND_DRIVER_IDX: Cell<Option<usize>> = const { Cell::new(None) };
}

fn bind_driver_idx(idx: usize) {
    LAST_DRIVER_IDX.store(idx, Ordering::Relaxed);
    BOUND_DRIVER_IDX.with(|c| c.set(Some(idx)));
}

fn active_driver_idx(g: &Global) -> usize {
    let idx = BOUND_DRIVER_IDX
        .with(|c| c.get())
        .unwrap_or_else(|| LAST_DRIVER_IDX.load(Ordering::Relaxed));
    idx.min(g.drivers.len().saturating_sub(1))
}

/// Sizes and owning driver index of host USM allocations counted in `PINNED_HOST_BYTES`, by
/// address, so a free without a context or size releases on the exact driver context and
/// subtracts exactly what the allocation added.
fn pinned_sizes() -> &'static Mutex<std::collections::HashMap<usize, (usize, usize)>> {
    static M: OnceLock<Mutex<std::collections::HashMap<usize, (usize, usize)>>> = OnceLock::new();
    M.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

/// Allocates `bytes` of host USM counted as pinned host memory.
unsafe fn alloc_counted_host(g: &Global, bytes: usize, align: usize) -> *mut c_void {
    let drv_idx = active_driver_idx(g);
    let ctx = g.drivers[drv_idx].context;
    let hd = HostMemAllocDesc {
        stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
        p_next: std::ptr::null(),
        flags: 0,
    };
    let mut p = std::ptr::null_mut();
    let rc = with_measured_host_nonlocal(|| (g.api.zeMemAllocHost)(ctx, &hd, bytes, align, &mut p));
    if rc != ZE_RESULT_SUCCESS || p.is_null() {
        return std::ptr::null_mut();
    }
    PINNED_HOST_BYTES.fetch_add(bytes, Ordering::Relaxed);
    if let Ok(mut m) = pinned_sizes().lock() {
        m.insert(p as usize, (bytes, drv_idx));
    }
    p
}
static WDDM_NONLOCAL_BUDGET_HINT: AtomicUsize = AtomicUsize::new(0);

/// Host ranges `(start, len, driver_idx)` registered with `zexDriverImportExternalPointer`.
fn imported_ranges() -> &'static Mutex<Vec<(usize, usize, usize)>> {
    static R: OnceLock<Mutex<Vec<(usize, usize, usize)>>> = OnceLock::new();
    R.get_or_init(|| Mutex::new(Vec::new()))
}

fn sub_saturating(counter: &AtomicUsize, bytes: usize) {
    let mut cur = counter.load(Ordering::Relaxed);
    while let Err(seen) = counter.compare_exchange_weak(
        cur,
        cur.saturating_sub(bytes),
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        cur = seen;
    }
}

// ---------------------------------------------------------------------------------------------
// Host RAM telemetry (same policy as the CUDA HAL)
// ---------------------------------------------------------------------------------------------

fn query_os_host_ram() -> (usize, usize) {
    let mut total = 0usize;
    let mut avail = 0usize;
    unsafe {
        crate::cpu_stubs::dk_host_ram_info(
            &mut total,
            &mut avail,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
    }
    if let Some(cap) = std::env::var("DK_INTEGRATED_RAM_CAP_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m > 0)
    {
        let cap_b = cap << 20;
        avail = avail.min(cap_b);
        total = total.min(cap_b);
    }
    (total, avail)
}

fn pinned_host_quota_bytes() -> usize {
    if let Some(mib) = std::env::var("DK_MAX_PINNED_HOST_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m > 0)
    {
        return mib << 20;
    }
    let (total, _) = query_os_host_ram();
    if total == 0 {
        return 16 * GIB;
    }
    if wddm::mode() != 0 {
        let mut quota = (total / 100) * 35;
        let hint = WDDM_NONLOCAL_BUDGET_HINT.load(Ordering::Relaxed);
        if hint > 0 {
            quota = quota.min((hint / 100) * 45);
        }
        return quota.max(128 * MIB);
    }
    (total / 4) * 3
}

/// Available RAM an integrated GPU may still use: `MemAvailable - 4 GiB` on Linux, and on
/// Windows the `GlobalMemoryStatusEx` available bytes less `clamp(total / 16, 2 GiB, 8 GiB)`.
fn integrated_ram_safe_avail_bytes() -> usize {
    let (total, avail) = query_os_host_ram();
    if avail == 0 {
        return 0;
    }
    let headroom = if cfg!(windows) {
        (total / 16).clamp(2 * GIB, 8 * GIB)
    } else {
        4 * GIB
    };
    avail.saturating_sub(headroom)
}

fn configured_wddm_headroom_bytes() -> usize {
    std::env::var("DK_WDDM_HEADROOM_MIB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&m| m >= 32)
        .map(|m| m << 20)
        .unwrap_or(384 * MIB)
}

/// VRAM that WDDM demoted to Shared GPU Memory: the NonLocal usage left after subtracting the
/// context's baseline, the measured effect of this process's host memory operations, and
/// 32 MiB for command buffers.
fn wddm_spill_bytes(c: &XpuCtx, raw_nonlocal_usage: u64) -> usize {
    let expected =
        c.nonlocal_baseline as i64 + explained_host_nonlocal(c.wddm_adapter) + (32 * MIB) as i64;
    (raw_nonlocal_usage as i64 - expected).max(0) as usize
}

// ---------------------------------------------------------------------------------------------
// Streams, events and graphs
// ---------------------------------------------------------------------------------------------

use super::runtime::stream_ref;
pub use super::runtime::{XpuStream, STREAM_MAGIC};

/// Owns an `XpuStream` and its immediate command list. Graph executables keep it alive.
pub(super) struct StreamBox {
    stream: XpuStream,
}

impl StreamBox {
    fn new(
        g: &'static Global,
        context: Handle,
        device: Handle,
        ordinal: u32,
        index: u32,
    ) -> Option<Arc<Self>> {
        let desc = CommandQueueDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            p_next: std::ptr::null(),
            ordinal,
            index,
            flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
            mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            priority: 0,
        };
        let mut imm = std::ptr::null_mut();
        if unsafe { (g.api.zeCommandListCreateImmediate)(context, device, &desc, &mut imm) }
            != ZE_RESULT_SUCCESS
        {
            return None;
        }
        Some(Arc::new(Self {
            stream: XpuStream {
                magic: STREAM_MAGIC,
                lock: AtomicU32::new(0),
                queue_ordinal: ordinal,
                context,
                device,
                list: AtomicPtr::new(imm),
                immediate: imm,
            },
        }))
    }

    #[inline]
    fn raw(&self) -> *mut c_void {
        (&self.stream as *const XpuStream).cast_mut().cast()
    }
}

impl Drop for StreamBox {
    fn drop(&mut self) {
        if let Some(g) = global() {
            unsafe {
                (g.api.zeCommandListHostSynchronize)(self.stream.immediate, SYNC_FOREVER);
                (g.api.zeCommandListDestroy)(self.stream.immediate);
            }
        }
    }
}

struct XpuEvent {
    pool: Handle,
    event: Handle,
    recorded: AtomicBool,
    /// The last record went into a graph being captured, so its signal fires only on replay.
    captured: AtomicBool,
}

struct XpuGraph {
    list: Handle,
    stream: Arc<StreamBox>,
    /// `XpuEvent`s ordering replay `n` against the compute stream: `start[n % 2]` releases the
    /// appended list and the list signals `done[n % 2]`.
    start: [*mut c_void; 2],
    done: [*mut c_void; 2],
    launches: AtomicU64,
}

// ---------------------------------------------------------------------------------------------
// Per-device context
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct Accounting {
    budget: usize,
    allocated: usize,
    peak: usize,
}

struct StageRing {
    bufs: [*mut c_void; 2],
    events: [*mut XpuEvent; 2],
    in_flight: [bool; 2],
    next_slot: usize,
}

pub(crate) struct XpuCtx {
    g: &'static Global,
    pub driver_idx: usize,
    pub device_ordinal: i32,
    pub context: Handle,
    pub device: Handle,
    pub props: DeviceProperties,
    pub ip_version: u32,
    pub total_device_bytes: usize,
    compute: Arc<StreamBox>,
    dma: Arc<StreamBox>,
    capture_list: Mutex<Handle>,
    replay_queue: Mutex<Handle>,
    vmm_granularity: usize,
    use_virtual_memory: bool,
    acct: Mutex<Accounting>,
    sysman_module: Option<Handle>,
    sysman_baseline_used: usize,
    pub wddm_mode: i32,
    wddm_adapter: u32,
    nonlocal_baseline: usize,
    wddm_headroom: usize,
    pub is_integrated: bool,
    workspace: *mut c_void,
    workspace_bytes: usize,
    workspace_mapped: usize,
    workspace_handle: u64,
    stage: Mutex<StageRing>,
}

unsafe impl Send for XpuCtx {}
unsafe impl Sync for XpuCtx {}

#[inline]
pub(crate) unsafe fn ctx_ref<'a>(ctx: *mut RawCudaCtx) -> Option<&'a XpuCtx> {
    (ctx as *const XpuCtx).as_ref()
}

impl XpuCtx {
    /// `(free, size)` of device-local memory across all processes, from Sysman.
    pub(super) fn sysman_state(&self) -> Option<(usize, usize)> {
        let m = self.sysman_module?;
        let get = self.g.api.zesMemoryGetState?;
        let mut st: ZesMemState = unsafe { std::mem::zeroed() };
        st.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
        (unsafe { get(m, &mut st) } == ZE_RESULT_SUCCESS && st.size > 0)
            .then_some((st.free as usize, st.size as usize))
    }

    fn sysman_used(&self) -> Option<usize> {
        self.sysman_state()
            .map(|(free, size)| size.saturating_sub(free))
    }

    fn is_discrete_linux_governed(&self) -> bool {
        !self.is_integrated && self.wddm_adapter == 0 && self.sysman_module.is_some()
    }

    fn allocated(&self) -> usize {
        self.acct.lock().map(|a| a.allocated).unwrap_or(0)
    }

    /// Configured budget, lowered on Linux discrete GPUs to what is physically free so
    /// external VRAM pressure surfaces as a positive `vram_pressure_deficit`.
    fn effective_budget(&self) -> usize {
        let (budget, allocated) = self
            .acct
            .lock()
            .map(|a| (a.budget, a.allocated))
            .unwrap_or((0, 0));
        if self.is_discrete_linux_governed() {
            if let Some((free, _)) = self.sysman_state() {
                return budget.min((allocated + free).saturating_sub(DISCRETE_SAFETY_BYTES));
            }
        }
        budget
    }

    fn free_hw_bytes(&self) -> usize {
        let safety = if self.wddm_mode != 0 {
            self.wddm_headroom
        } else {
            DISCRETE_SAFETY_BYTES
        };
        let mut best = usize::MAX;
        if let Some((free, _)) = self.sysman_state() {
            best = free.saturating_sub(safety);
        }
        if self.wddm_adapter != 0 {
            if let Some(seg) = wddm::query_segments(self.wddm_adapter) {
                if !self.is_integrated {
                    if wddm_spill_bytes(self, seg.nonlocal_usage) > 0 {
                        best = 0;
                    } else {
                        let used = seg.local_usage as usize + self.wddm_headroom;
                        best = best.min((seg.local_budget as usize).saturating_sub(used));
                    }
                } else {
                    let uma_budget = seg.local_budget + seg.nonlocal_budget;
                    let uma_used = seg.local_usage + seg.nonlocal_usage;
                    if uma_budget > 0 {
                        best = best.min(
                            (uma_budget as usize)
                                .saturating_sub(uma_used as usize + self.wddm_headroom),
                        );
                    }
                }
            }
        }
        if self.is_integrated {
            best = best.min(integrated_ram_safe_avail_bytes());
        }
        if best == usize::MAX {
            self.effective_budget()
        } else {
            best
        }
    }

    fn stream_for(&self, stream: *mut c_void) -> &XpuStream {
        unsafe { stream_ref(stream) }.unwrap_or(&self.dma.stream)
    }
}

/// Maps the device's IP version to whether it has XMX systolic arrays
/// (Xe-HPG / Xe-HPC / Arrow Lake Xe-LPG+ and every Xe2 or newer part).
#[allow(dead_code)]
pub(crate) fn ip_has_xmx(ip_version: u32) -> bool {
    let arch = ip_version >> 22;
    let release = (ip_version >> 14) & 0xff;
    match arch {
        0..=11 => false,
        12 => matches!(release, 55..=60 | 74),
        _ => true,
    }
}

/// Whether the device supports 16-wide XMX DPAS (`intel_reqd_sub_group_size(16)`) and 256-GRF
/// mode (Xe-HPC PVC `arch=12, release=60` and Xe2 Battlemage / Lunar Lake or newer). Xe-HPG
/// Alchemist (`arch=12, release=55..=57`) has 8-wide XMX EUs (`simd_width == 8`).
pub(crate) fn ip_has_xmx16(ip_version: u32, simd_width: u32) -> bool {
    if simd_width < 16 {
        return false;
    }
    let arch = ip_version >> 22;
    let release = (ip_version >> 14) & 0xff;
    arch > 12 || (arch == 12 && release == 60)
}

// ---------------------------------------------------------------------------------------------
// dk_* entry points: devices and contexts
// ---------------------------------------------------------------------------------------------

pub unsafe fn dk_cuda_device_count() -> i32 {
    global().map(|g| g.devices.len() as i32).unwrap_or(0)
}

pub unsafe fn dk_cuda_bind_thread(ctx: *mut RawCudaCtx) {
    if let Some(c) = ctx_ref(ctx) {
        bind_driver_idx(c.driver_idx);
    }
}

pub unsafe fn dk_cuda_device_ordinal(ctx: *mut RawCudaCtx) -> i32 {
    ctx_ref(ctx).map(|c| c.device_ordinal).unwrap_or(0)
}

pub unsafe fn dk_cuda_init_device(
    device_ordinal: i32,
    budget_bytes: usize,
    out_ctx: *mut *mut RawCudaCtx,
) -> i32 {
    if out_ctx.is_null() || device_ordinal < 0 {
        return -1;
    }
    *out_ctx = std::ptr::null_mut();
    let Some(g) = global() else {
        return -2;
    };
    let Some(entry) = g.devices.get(device_ordinal as usize) else {
        return -3;
    };
    let api = &g.api;
    let context = g.drivers[entry.driver_idx].context;
    let device = entry.device;

    let mut ipv = DeviceIpVersionExt {
        stype: ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT,
        p_next: std::ptr::null(),
        ip_version: 0,
    };
    let mut props: DeviceProperties = std::mem::zeroed();
    props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    props.p_next = (&mut ipv as *mut DeviceIpVersionExt).cast();
    if (api.zeDeviceGetProperties)(device, &mut props) != ZE_RESULT_SUCCESS {
        ipv.ip_version = 0;
        props = match device_properties(api, device) {
            Some(p) => p,
            None => return -4,
        };
    }
    props.p_next = std::ptr::null_mut();
    let is_integrated = props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED != 0;

    let mut total_device_bytes = 0usize;
    let mut nm = 0u32;
    if (api.zeDeviceGetMemoryProperties)(device, &mut nm, std::ptr::null_mut()) == ZE_RESULT_SUCCESS
        && nm > 0
    {
        let mut mems: Vec<DeviceMemoryProperties> = (0..nm)
            .map(|_| {
                let mut m: DeviceMemoryProperties = std::mem::zeroed();
                m.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
                m
            })
            .collect();
        if (api.zeDeviceGetMemoryProperties)(device, &mut nm, mems.as_mut_ptr())
            == ZE_RESULT_SUCCESS
        {
            total_device_bytes = mems
                .iter()
                .take(nm as usize)
                .map(|m| m.total_size as usize)
                .sum();
        }
    }

    // Queue groups: compute (in-order immediate list) plus a copy-only engine for DMA.
    let mut ng = 0u32;
    if (api.zeDeviceGetCommandQueueGroupProperties)(device, &mut ng, std::ptr::null_mut())
        != ZE_RESULT_SUCCESS
        || ng == 0
    {
        return -5;
    }
    let mut groups: Vec<CommandQueueGroupProperties> = (0..ng)
        .map(|_| {
            let mut q: CommandQueueGroupProperties = std::mem::zeroed();
            q.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
            q
        })
        .collect();
    if (api.zeDeviceGetCommandQueueGroupProperties)(device, &mut ng, groups.as_mut_ptr())
        != ZE_RESULT_SUCCESS
    {
        return -5;
    }
    let groups = &groups[..ng as usize];
    let Some(compute_ordinal) = groups
        .iter()
        .position(|q| q.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE != 0)
    else {
        return -5;
    };
    let (dma_ordinal, dma_index) = match groups.iter().position(|q| {
        q.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY != 0
            && q.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE == 0
    }) {
        Some(o) => (o, 0),
        None => (
            compute_ordinal,
            u32::from(groups[compute_ordinal].num_queues > 1),
        ),
    };

    let mut pci = PciAddress::default();
    if let Some(f) = api.zeDevicePciGetPropertiesExt {
        let mut pp: PciExtProperties = std::mem::zeroed();
        pp.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        if f(device, &mut pp) == ZE_RESULT_SUCCESS {
            pci = pp.address;
        }
    }
    let sysman_module = g
        .sysman
        .iter()
        .find(|s| {
            s.pci.domain == pci.domain
                && s.pci.bus == pci.bus
                && s.pci.device == pci.device
                && s.pci.function == pci.function
        })
        .map(|s| s.module)
        .filter(|_| !is_integrated);

    let mut luid = None;
    if cfg!(windows) {
        let mut lp = DeviceLuidExtProperties {
            stype: ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES,
            p_next: std::ptr::null_mut(),
            luid: [0; 8],
            node_mask: 0,
        };
        let mut p2: DeviceProperties = std::mem::zeroed();
        p2.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        p2.p_next = (&mut lp as *mut DeviceLuidExtProperties).cast();
        if (api.zeDeviceGetProperties)(device, &mut p2) == ZE_RESULT_SUCCESS {
            luid = Some(lp.luid);
        }
    }
    let pci_key = (pci.bus != 0 || pci.device != 0).then_some((pci.bus, pci.device));
    let (wddm_adapter, wddm_mode) = wddm::open_adapter(luid, pci_key);

    let mut budget = budget_bytes;
    let wddm_headroom = configured_wddm_headroom_bytes();
    let mut nonlocal_baseline = 0usize;
    if wddm_adapter != 0 {
        if let Some(seg) = register_host_nonlocal(wddm_adapter) {
            nonlocal_baseline = seg.nonlocal_usage as usize;
            if seg.nonlocal_budget > 0 {
                WDDM_NONLOCAL_BUDGET_HINT.store(seg.nonlocal_budget as usize, Ordering::Relaxed);
            }
            let wddm_budget = if is_integrated {
                seg.local_budget + seg.nonlocal_budget
            } else {
                seg.local_budget
            } as usize;
            if wddm_budget > 0 {
                let safe = if wddm_budget > wddm_headroom {
                    wddm_budget - wddm_headroom
                } else {
                    wddm_budget
                };
                if safe > 0 && safe < budget {
                    budget = safe;
                }
            }
        }
    }
    if is_integrated {
        let ram_safe = integrated_ram_safe_avail_bytes();
        if ram_safe > 0 && ram_safe < budget {
            budget = ram_safe;
        }
        // On Linux the driver's shared-memory size plays the role of `gtt_total`.
        if cfg!(not(windows)) && total_device_bytes > 0 {
            budget = budget.min(total_device_bytes);
        }
    }

    let used_before = sysman_module.and_then(|m| {
        let get = api.zesMemoryGetState?;
        let mut st: ZesMemState = std::mem::zeroed();
        st.stype = ZES_STRUCTURE_TYPE_MEM_STATE;
        (get(m, &mut st) == ZE_RESULT_SUCCESS).then(|| (st.size - st.free) as usize)
    });

    let Some(compute) = StreamBox::new(g, context, device, compute_ordinal as u32, 0) else {
        return -6;
    };
    let Some(dma) = StreamBox::new(g, context, device, dma_ordinal as u32, dma_index) else {
        return -7;
    };

    let mut gran = 0usize;
    let use_virtual_memory = !is_integrated
        && std::env::var("DK_XPU_DISABLE_VMM").as_deref() != Ok("1")
        && (api.zeVirtualMemQueryPageSize)(context, device, 2 * MIB, &mut gran)
            == ZE_RESULT_SUCCESS
        && gran > 0;
    let vmm_granularity = if use_virtual_memory {
        gran.max(64 << 10)
    } else {
        2 * MIB
    };

    let mut ctx = Box::new(XpuCtx {
        g,
        driver_idx: entry.driver_idx,
        device_ordinal,
        context,
        device,
        props,
        ip_version: ipv.ip_version,
        total_device_bytes,
        compute,
        dma,
        capture_list: Mutex::new(std::ptr::null_mut()),
        replay_queue: Mutex::new(std::ptr::null_mut()),
        vmm_granularity,
        use_virtual_memory,
        acct: Mutex::new(Accounting::default()),
        sysman_module,
        sysman_baseline_used: used_before.unwrap_or(0),
        wddm_mode,
        wddm_adapter,
        nonlocal_baseline,
        wddm_headroom,
        is_integrated,
        workspace: std::ptr::null_mut(),
        workspace_bytes: if budget_bytes >= 4 * GIB {
            64 * MIB
        } else {
            32 * MIB
        },
        workspace_mapped: 0,
        workspace_handle: 0,
        stage: Mutex::new(StageRing {
            bufs: [std::ptr::null_mut(); 2],
            events: [std::ptr::null_mut(); 2],
            in_flight: [false; 2],
            next_slot: 0,
        }),
    });
    bind_driver_idx(entry.driver_idx);

    // Charge the measured driver/context footprint plus a cushion for module and page-table
    // growth, so the hardware-used delta never creeps above the budget.
    let measured = match (used_before, ctx.sysman_used()) {
        (Some(before), Some(after)) => after.saturating_sub(before),
        _ => 0,
    };
    let overhead = measured + 64 * MIB;
    if overhead > budget {
        wddm::close_adapter(wddm_adapter);
        return -10;
    }
    if let Ok(mut a) = ctx.acct.lock() {
        a.budget = budget;
        a.allocated = overhead;
        a.peak = overhead;
    }

    let raw = Box::into_raw(ctx);
    let ws_bytes = (*raw).workspace_bytes;
    let (mut ws, mut ws_mapped, mut ws_handle) = (std::ptr::null_mut(), 0usize, 0u64);
    if dk_vmm_alloc(
        raw.cast(),
        ws_bytes,
        &mut ws,
        &mut ws_mapped,
        &mut ws_handle,
    ) != 0
    {
        drop(Box::from_raw(raw));
        wddm::close_adapter(wddm_adapter);
        return -9;
    }
    ctx = Box::from_raw(raw);
    ctx.workspace = ws;
    ctx.workspace_mapped = ws_mapped;
    ctx.workspace_handle = ws_handle;
    *out_ctx = Box::into_raw(ctx).cast();
    0
}

pub unsafe fn dk_cuda_destroy(ctx: *mut RawCudaCtx) {
    if ctx.is_null() {
        return;
    }
    let c = &*(ctx as *const XpuCtx);
    let _ = dk_stream_sync(c.compute.raw());
    let _ = dk_stream_sync(c.dma.raw());
    if let Ok(mut st) = c.stage.lock() {
        for s in 0..2 {
            if !st.events[s].is_null() {
                dk_event_destroy(st.events[s].cast());
                st.events[s] = std::ptr::null_mut();
            }
            if !st.bufs[s].is_null() {
                dk_host_free_pinned_sized(st.bufs[s], STAGE_CHUNK_BYTES);
                st.bufs[s] = std::ptr::null_mut();
            }
        }
    }
    if !c.workspace.is_null() {
        dk_vmm_free(ctx, c.workspace, c.workspace_mapped, c.workspace_handle);
    }
    if let Ok(mut q) = c.replay_queue.lock() {
        if !q.is_null() {
            (c.g.api.zeCommandQueueDestroy)(*q);
            *q = std::ptr::null_mut();
        }
    }
    if let Ok(mut l) = c.capture_list.lock() {
        if !l.is_null() {
            (c.g.api.zeCommandListDestroy)(*l);
            *l = std::ptr::null_mut();
        }
    }
    unregister_host_nonlocal(c.wddm_adapter);
    wddm::close_adapter(c.wddm_adapter);
    drop(Box::from_raw(ctx as *mut XpuCtx));
}

pub unsafe fn dk_cuda_nvml_delta_bytes(ctx: *mut RawCudaCtx) -> usize {
    let Some(c) = ctx_ref(ctx) else {
        return 0;
    };
    match c.sysman_used() {
        Some(used) => used.saturating_sub(c.sysman_baseline_used),
        None => c.allocated(),
    }
}

pub unsafe fn dk_cuda_free_hw_bytes(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map(|c| c.free_hw_bytes()).unwrap_or(0)
}

pub unsafe fn dk_cuda_wddm_pressure(
    ctx: *mut RawCudaCtx,
    lb: *mut usize,
    lu: *mut usize,
    nlu: *mut usize,
) {
    let (b, u, n) = wddm_pressure(ctx_ref(ctx));
    for (p, v) in [(lb, b), (lu, u), (nlu, n)] {
        if !p.is_null() {
            *p = v;
        }
    }
}

fn wddm_pressure(c: Option<&XpuCtx>) -> (usize, usize, usize) {
    let Some(c) = c else {
        return (0, 0, 0);
    };
    if c.wddm_adapter != 0 && !c.is_integrated {
        if let Some(seg) = wddm::query_segments(c.wddm_adapter) {
            return (
                seg.local_budget as usize,
                seg.local_usage as usize,
                wddm_spill_bytes(c, seg.nonlocal_usage),
            );
        }
    }
    if c.is_integrated {
        let used = c.allocated();
        return (used + integrated_ram_safe_avail_bytes(), used, 0);
    }
    (
        c.effective_budget(),
        unsafe { dk_cuda_nvml_delta_bytes((c as *const XpuCtx).cast_mut().cast()) },
        0,
    )
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_cuda_memory_telemetry(
    ctx: *mut RawCudaCtx,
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
    let c = ctx_ref(ctx);
    let set_i = |p: *mut i32, v: i32| {
        if !p.is_null() {
            *p = v;
        }
    };
    let set_u = |p: *mut usize, v: usize| {
        if !p.is_null() {
            *p = v;
        }
    };
    set_i(wm, c.map(|c| c.wddm_mode).unwrap_or_else(wddm::mode));
    set_i(
        integ,
        i32::from(c.map(|c| c.is_integrated).unwrap_or(false)),
    );
    set_i(tcc, 0);
    set_u(ph, PINNED_HOST_BYTES.load(Ordering::Relaxed));
    set_u(pq, pinned_host_quota_bytes());
    let Some(c) = c else {
        for p in [lb, lu, nlb, nls, fh] {
            set_u(p, 0);
        }
        return;
    };
    set_u(fh, c.free_hw_bytes());
    if c.wddm_adapter != 0 && !c.is_integrated {
        if let Some(seg) = wddm::query_segments(c.wddm_adapter) {
            set_u(lb, seg.local_budget as usize);
            set_u(lu, seg.local_usage as usize);
            set_u(nlb, seg.nonlocal_budget as usize);
            set_u(nls, wddm_spill_bytes(c, seg.nonlocal_usage));
            return;
        }
    }
    let (b, u, n) = wddm_pressure(Some(c));
    set_u(lb, b);
    set_u(lu, u);
    set_u(nlb, 0);
    set_u(nls, n);
}

pub unsafe fn dk_host_ram_info(tb: *mut usize, ab: *mut usize, pu: *mut usize, pq: *mut usize) {
    let (total, avail) = query_os_host_ram();
    for (p, v) in [
        (tb, total),
        (ab, avail),
        (pu, PINNED_HOST_BYTES.load(Ordering::Relaxed)),
        (pq, pinned_host_quota_bytes()),
    ] {
        if !p.is_null() {
            *p = v;
        }
    }
}

pub unsafe fn dk_cuda_set_budget_bytes(ctx: *mut RawCudaCtx, new_budget_bytes: usize) {
    let Some(c) = ctx_ref(ctx) else {
        return;
    };
    if new_budget_bytes == 0 {
        return;
    }
    let mut budget = new_budget_bytes;
    if c.wddm_adapter != 0 {
        if let Some(seg) = wddm::query_segments(c.wddm_adapter) {
            let wddm_budget = if c.is_integrated {
                seg.local_budget + seg.nonlocal_budget
            } else {
                seg.local_budget
            } as usize;
            if wddm_budget > 0 {
                let safe = if wddm_budget > c.wddm_headroom {
                    wddm_budget - c.wddm_headroom
                } else {
                    wddm_budget
                };
                budget = budget.min(safe);
            }
        }
    }
    if c.is_integrated {
        let ram_safe = integrated_ram_safe_avail_bytes();
        if ram_safe > 0 {
            budget = budget.min(ram_safe);
        }
    }
    if let Ok(mut a) = c.acct.lock() {
        a.budget = budget;
    }
}

pub unsafe fn dk_cuda_allocated_bytes(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map(|c| c.allocated()).unwrap_or(0)
}

pub unsafe fn dk_cuda_peak_bytes(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx)
        .and_then(|c| c.acct.lock().ok().map(|a| a.peak))
        .unwrap_or(0)
}

pub unsafe fn dk_cuda_budget_bytes(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map(|c| c.effective_budget()).unwrap_or(0)
}

pub unsafe fn dk_cuda_vmm_granularity(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map(|c| c.vmm_granularity).unwrap_or(2 * MIB)
}

pub unsafe fn dk_cuda_reset_peak(ctx: *mut RawCudaCtx) {
    if let Some(c) = ctx_ref(ctx) {
        if let Ok(mut a) = c.acct.lock() {
            a.peak = a.allocated;
        }
    }
}

pub unsafe fn dk_cuda_compute_stream(ctx: *mut RawCudaCtx) -> *mut c_void {
    ctx_ref(ctx)
        .map(|c| c.compute.raw())
        .unwrap_or(std::ptr::null_mut())
}

pub unsafe fn dk_cuda_dma_stream(ctx: *mut RawCudaCtx) -> *mut c_void {
    ctx_ref(ctx)
        .map(|c| c.dma.raw())
        .unwrap_or(std::ptr::null_mut())
}

pub unsafe fn dk_cuda_lt_workspace(ctx: *mut RawCudaCtx, out_bytes: *mut usize) -> *mut c_void {
    let c = ctx_ref(ctx);
    if !out_bytes.is_null() {
        *out_bytes = c.map(|c| c.workspace_bytes).unwrap_or(0);
    }
    c.map(|c| c.workspace).unwrap_or(std::ptr::null_mut())
}

// ---------------------------------------------------------------------------------------------
// Device memory
// ---------------------------------------------------------------------------------------------

/// Refuses with `-105` an allocation of `aligned` bytes that physical memory cannot hold
/// without spilling: WDDM NonLocal growth or a full Local budget, too little Sysman free VRAM
/// on a discrete device, or the RAM floor on an integrated one. On success returns the NonLocal
/// usage read under WDDM (or the baseline), for the post-allocation spill check.
unsafe fn admit_physical(c: &XpuCtx, aligned: usize) -> Result<usize, i32> {
    let mut pre_nonlocal = c.nonlocal_baseline;
    // An integrated GPU's memory lives in NonLocal (shared) segments, so only discrete devices
    // read NonLocal growth as spill; integrated ones are bounded by the RAM floor below.
    if c.wddm_adapter != 0 && !c.is_integrated {
        if let Some(seg) = wddm::query_segments(c.wddm_adapter) {
            pre_nonlocal = seg.nonlocal_usage as usize;
            let guard = (c.wddm_headroom / 2).max(64 * MIB);
            if wddm_spill_bytes(c, seg.nonlocal_usage) > 0
                || (seg.local_budget > 0
                    && seg.local_usage as usize + aligned + guard > seg.local_budget as usize)
            {
                return Err(-105);
            }
        }
    }
    if !c.is_integrated {
        if let Some((free, _)) = c.sysman_state() {
            let guard = if c.wddm_mode != 0 {
                (c.wddm_headroom / 2).max(96 * MIB)
            } else {
                DISCRETE_SAFETY_BYTES
            };
            if aligned + guard > free {
                return Err(-105);
            }
        }
    } else if aligned > integrated_ram_safe_avail_bytes() {
        return Err(-105);
    }
    Ok(pre_nonlocal)
}

/// Allocates `req_bytes` (rounded up to the page granularity) of device memory under the
/// context budget. Discrete GPUs map physical pages into a reserved virtual range so a free
/// returns VRAM immediately; integrated GPUs allocate one host USM copy that CPU and GPU share.
///
/// Returns `-100` when the budget is exhausted and `-105` when the allocation would spill
/// (WDDM NonLocal growth, Linux VRAM eviction, or the unified-memory RAM floor).
pub unsafe fn dk_vmm_alloc(
    ctx: *mut RawCudaCtx,
    req_bytes: usize,
    out_ptr: *mut *mut c_void,
    out_mapped: *mut usize,
    out_handle: *mut u64,
) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return -1;
    };
    if out_ptr.is_null() || out_mapped.is_null() || out_handle.is_null() {
        return -1;
    }
    let api = &c.g.api;
    let req = req_bytes.max(256);
    let gran = c.vmm_granularity;
    let aligned = req.div_ceil(gran) * gran;

    let pre_nonlocal = match admit_physical(c, aligned) {
        Ok(n) => n,
        Err(rc) => return rc,
    };

    {
        let Ok(mut a) = c.acct.lock() else {
            return -1;
        };
        if a.allocated + aligned > a.budget {
            return -100;
        }
        a.allocated += aligned;
        a.peak = a.peak.max(a.allocated);
    }
    let release_budget = || {
        if let Ok(mut a) = c.acct.lock() {
            a.allocated = a.allocated.saturating_sub(aligned);
        }
    };

    let mut ptr: *mut c_void = std::ptr::null_mut();
    let mut handle: Handle = std::ptr::null_mut();
    if c.use_virtual_memory {
        if (api.zeVirtualMemReserve)(c.context, std::ptr::null(), aligned, &mut ptr)
            != ZE_RESULT_SUCCESS
            || ptr.is_null()
        {
            release_budget();
            return -101;
        }
        let mut pd = PhysicalMemDesc {
            stype: ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC,
            p_next: std::ptr::null(),
            flags: ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE,
            size: aligned,
        };
        if (api.zePhysicalMemCreate)(c.context, c.device, &mut pd, &mut handle) != ZE_RESULT_SUCCESS
            || handle.is_null()
        {
            (api.zeVirtualMemFree)(c.context, ptr, aligned);
            release_budget();
            return -102;
        }
        if (api.zeVirtualMemMap)(
            c.context,
            ptr,
            aligned,
            handle,
            0,
            ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE,
        ) != ZE_RESULT_SUCCESS
        {
            (api.zePhysicalMemDestroy)(c.context, handle);
            (api.zeVirtualMemFree)(c.context, ptr, aligned);
            release_budget();
            return -103;
        }
    } else if c.is_integrated {
        let hd = HostMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
        };
        if (api.zeMemAllocHost)(c.context, &hd, aligned, gran, &mut ptr) != ZE_RESULT_SUCCESS
            || ptr.is_null()
        {
            release_budget();
            return -102;
        }
    } else {
        let dd = DeviceMemAllocDesc {
            stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            ordinal: 0,
        };
        if (api.zeMemAllocDevice)(c.context, &dd, aligned, gran, c.device, &mut ptr)
            != ZE_RESULT_SUCCESS
            || ptr.is_null()
        {
            release_budget();
            return -102;
        }
    }

    // Under WDDM a NonLocal jump above 4 MiB during the map that pinned buffers do not explain
    // means a concurrent process pushed this allocation into Shared GPU Memory; roll it back
    // instead of running spilled.
    if c.wddm_adapter != 0 && !c.is_integrated {
        if let Some(seg) = wddm::query_segments(c.wddm_adapter) {
            if seg.nonlocal_usage as usize > pre_nonlocal + 4 * MIB
                && wddm_spill_bytes(c, seg.nonlocal_usage) > 0
            {
                free_device_pages(c, ptr, aligned, handle as u64);
                release_budget();
                return -105;
            }
        }
    }

    *out_ptr = ptr;
    *out_mapped = aligned;
    *out_handle = handle as u64;
    0
}

unsafe fn free_device_pages(c: &XpuCtx, ptr: *mut c_void, mapped_bytes: usize, handle: u64) {
    let api = &c.g.api;
    if handle != 0 {
        (api.zeVirtualMemUnmap)(c.context, ptr, mapped_bytes);
        (api.zePhysicalMemDestroy)(c.context, handle as Handle);
        (api.zeVirtualMemFree)(c.context, ptr, mapped_bytes);
    } else {
        (api.zeMemFree)(c.context, ptr);
    }
}

pub unsafe fn dk_vmm_free(
    ctx: *mut RawCudaCtx,
    ptr: *mut c_void,
    mapped_bytes: usize,
    handle: u64,
) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return 0;
    };
    if ptr.is_null() || mapped_bytes == 0 {
        return 0;
    }
    // Pages may still be referenced by queued copies or kernels on either queue.
    let _ = dk_stream_sync(c.compute.raw());
    let _ = dk_stream_sync(c.dma.raw());
    free_device_pages(c, ptr, mapped_bytes, handle);
    if let Ok(mut a) = c.acct.lock() {
        a.allocated = a.allocated.saturating_sub(mapped_bytes);
    }
    0
}

// ---------------------------------------------------------------------------------------------
// Cross-process sharing
// ---------------------------------------------------------------------------------------------

/// Allocates budget-charged device USM and exports its 64-byte Level Zero IPC handle.
/// WDDM adapters return `-102` without allocating, as the CUDA HAL does, so callers fall back
/// to serialized frames.
pub unsafe fn dk_ipc_alloc_exportable(
    ctx: *mut RawCudaCtx,
    req_bytes: usize,
    out_ptr: *mut *mut c_void,
    out_aligned_bytes: *mut usize,
    out_handle_64: *mut u8,
) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return -1;
    };
    if out_ptr.is_null() || out_aligned_bytes.is_null() || out_handle_64.is_null() {
        return -1;
    }
    if c.wddm_mode != 0 {
        return -102;
    }
    let aligned = req_bytes.max(256).div_ceil(4096) * 4096;
    if let Err(rc) = admit_physical(c, aligned) {
        return rc;
    }
    {
        let Ok(mut a) = c.acct.lock() else {
            return -1;
        };
        if a.allocated + aligned > a.budget {
            return -100;
        }
        a.allocated += aligned;
        a.peak = a.peak.max(a.allocated);
    }
    let release_budget = || {
        if let Ok(mut a) = c.acct.lock() {
            a.allocated = a.allocated.saturating_sub(aligned);
        }
    };
    let api = &c.g.api;
    let dd = DeviceMemAllocDesc {
        stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
        p_next: std::ptr::null(),
        flags: 0,
        ordinal: 0,
    };
    let mut p = std::ptr::null_mut();
    if (api.zeMemAllocDevice)(c.context, &dd, aligned, 4096, c.device, &mut p) != ZE_RESULT_SUCCESS
        || p.is_null()
    {
        release_budget();
        return -101;
    }
    let mut h = IpcMemHandle { data: [0; 64] };
    if (api.zeMemGetIpcHandle)(c.context, p, &mut h) != ZE_RESULT_SUCCESS {
        (api.zeMemFree)(c.context, p);
        release_budget();
        return -102;
    }
    std::ptr::copy_nonoverlapping(h.data.as_ptr(), out_handle_64, 64);
    *out_ptr = p;
    *out_aligned_bytes = aligned;
    0
}

pub unsafe fn dk_ipc_free_exportable(
    ctx: *mut RawCudaCtx,
    ptr: *mut c_void,
    aligned_bytes: usize,
) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return 0;
    };
    if ptr.is_null() || aligned_bytes == 0 {
        return 0;
    }
    let _ = dk_stream_sync(c.compute.raw());
    let _ = dk_stream_sync(c.dma.raw());
    (c.g.api.zeMemFree)(c.context, ptr);
    if let Ok(mut a) = c.acct.lock() {
        a.allocated = a.allocated.saturating_sub(aligned_bytes);
    }
    0
}

pub unsafe fn dk_ipc_open_handle(
    ctx: *mut RawCudaCtx,
    handle_64: *const u8,
    out_base_ptr: *mut *mut c_void,
) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return -1;
    };
    if handle_64.is_null() || out_base_ptr.is_null() {
        return -1;
    }
    let mut h = IpcMemHandle { data: [0; 64] };
    std::ptr::copy_nonoverlapping(handle_64, h.data.as_mut_ptr(), 64);
    let mut base = std::ptr::null_mut();
    if (c.g.api.zeMemOpenIpcHandle)(c.context, c.device, h, 0, &mut base) != ZE_RESULT_SUCCESS
        || base.is_null()
    {
        return -2;
    }
    *out_base_ptr = base;
    0
}

pub unsafe fn dk_ipc_close_handle(ctx: *mut RawCudaCtx, base_ptr: *mut c_void) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return 0;
    };
    if base_ptr.is_null() {
        return 0;
    }
    let _ = dk_stream_sync(c.compute.raw());
    let _ = dk_stream_sync(c.dma.raw());
    if (c.g.api.zeMemCloseIpcHandle)(c.context, base_ptr) == ZE_RESULT_SUCCESS {
        0
    } else {
        -1
    }
}

// ---------------------------------------------------------------------------------------------
// Host memory
// ---------------------------------------------------------------------------------------------

fn host_context(g: &Global) -> Handle {
    g.drivers[active_driver_idx(g)].context
}

pub unsafe fn dk_host_alloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> i32 {
    let Some(g) = global() else {
        return crate::cpu_stubs::dk_host_alloc_pinned(bytes, out_ptr);
    };
    let p = alloc_counted_host(g, bytes.max(64), 64);
    if p.is_null() {
        return -1;
    }
    *out_ptr = p;
    0
}

/// Frees pinned or mapped host memory and removes the size its allocation counted.
pub unsafe fn dk_host_free_pinned(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    match global() {
        Some(g) => {
            // Taken out before the free, so an allocation that reuses the address cannot have
            // its own entry removed here.
            let counted = pinned_sizes()
                .lock()
                .ok()
                .and_then(|mut m| m.remove(&(ptr as usize)));
            let ctx = counted
                .and_then(|(_, drv_idx)| g.drivers.get(drv_idx).map(|d| d.context))
                .unwrap_or_else(|| host_context(g));
            with_measured_host_nonlocal(|| (g.api.zeMemFree)(ctx, ptr));
            if let Some((bytes, _)) = counted {
                sub_saturating(&PINNED_HOST_BYTES, bytes);
            }
        }
        None => crate::cpu_stubs::dk_host_free_pinned(ptr),
    }
}

/// The size recorded at allocation is what the free subtracts, so `_bytes` is not needed.
pub unsafe fn dk_host_free_pinned_sized(ptr: *mut c_void, _bytes: usize) {
    dk_host_free_pinned(ptr);
}

/// Host USM is directly addressable by every device in the context at the same address.
pub unsafe fn dk_host_alloc_mapped_portable(
    bytes: usize,
    out_h: *mut *mut c_void,
    out_d: *mut *mut c_void,
) -> i32 {
    if out_h.is_null() || out_d.is_null() {
        return -1;
    }
    let req = bytes.max(4096);
    let Some(g) = global() else {
        return crate::cpu_stubs::dk_host_alloc_mapped_portable(req, out_h, out_d);
    };
    let p = alloc_counted_host(g, req, 4096);
    if p.is_null() {
        return -1;
    }
    std::ptr::write_bytes(p as *mut u8, 0, req);
    *out_h = p;
    *out_d = p;
    0
}

#[cfg(target_os = "linux")]
mod os_mem {
    use std::ffi::c_void;
    extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
    }
    pub unsafe fn reserve(bytes: usize) -> *mut c_void {
        const PROT_READ_WRITE: i32 = 0x1 | 0x2;
        const MAP_PRIVATE_ANONYMOUS: i32 = 0x02 | 0x20;
        const MADV_HUGEPAGE: i32 = 14;
        let p = mmap(
            std::ptr::null_mut(),
            bytes,
            PROT_READ_WRITE,
            MAP_PRIVATE_ANONYMOUS,
            -1,
            0,
        );
        if p as isize == -1 {
            return std::ptr::null_mut();
        }
        madvise(p, bytes, MADV_HUGEPAGE);
        p
    }
    pub unsafe fn release(p: *mut c_void, bytes: usize) {
        munmap(p, bytes);
    }
}

#[cfg(windows)]
mod os_mem {
    use std::ffi::c_void;
    extern "system" {
        fn VirtualAlloc(
            addr: *mut c_void,
            size: usize,
            alloc_type: u32,
            protect: u32,
        ) -> *mut c_void;
        fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    }
    pub unsafe fn reserve(bytes: usize) -> *mut c_void {
        const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
        const PAGE_READWRITE: u32 = 0x04;
        VirtualAlloc(
            std::ptr::null_mut(),
            bytes,
            MEM_COMMIT_RESERVE,
            PAGE_READWRITE,
        )
    }
    pub unsafe fn release(p: *mut c_void, _bytes: usize) {
        const MEM_RELEASE: u32 = 0x8000;
        VirtualFree(p, 0, MEM_RELEASE);
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
mod os_mem {
    use std::ffi::c_void;
    pub unsafe fn reserve(bytes: usize) -> *mut c_void {
        let mut p = std::ptr::null_mut();
        if crate::cpu_stubs::dk_host_alloc_pinned(bytes, &mut p) != 0 {
            return std::ptr::null_mut();
        }
        p
    }
    pub unsafe fn release(p: *mut c_void, _bytes: usize) {
        crate::cpu_stubs::dk_host_free_pinned(p);
    }
}

pub unsafe fn dk_host_alloc_huge_unpinned(
    bytes: usize,
    out_ptr: *mut *mut c_void,
    out_mapped: *mut usize,
) -> i32 {
    if out_ptr.is_null() || out_mapped.is_null() {
        return -1;
    }
    let mapped = bytes.max(4096).div_ceil(2 * MIB) * (2 * MIB);
    let p = os_mem::reserve(mapped);
    if p.is_null() {
        return -1;
    }
    *out_ptr = p;
    *out_mapped = mapped;
    0
}

/// Imports ordinary host pages for direct copy-engine DMA. Returns `-106` past the pinned
/// quota, after which `PinnedHostBuffer` streams through the staging ring instead.
pub unsafe fn dk_host_register_pinned(ptr: *mut c_void, mapped_bytes: usize) -> i32 {
    if ptr.is_null() || mapped_bytes == 0 {
        return -1;
    }
    let Some(g) = global() else {
        return -1;
    };
    let drv_idx = active_driver_idx(g);
    let drv = &g.drivers[drv_idx];
    let Some(import) = drv.import_ptr else {
        return -1;
    };
    // The quota check and the count happen together, so two imports cannot both pass it.
    let prior = PINNED_HOST_BYTES.fetch_add(mapped_bytes, Ordering::Relaxed);
    if prior + mapped_bytes > pinned_host_quota_bytes() {
        sub_saturating(&PINNED_HOST_BYTES, mapped_bytes);
        return -106;
    }
    let rc = with_measured_host_nonlocal(|| import(drv.driver, ptr, mapped_bytes));
    if rc != ZE_RESULT_SUCCESS {
        sub_saturating(&PINNED_HOST_BYTES, mapped_bytes);
        return -1;
    }
    if let Ok(mut r) = imported_ranges().lock() {
        r.push((ptr as usize, mapped_bytes, drv_idx));
    }
    0
}

pub unsafe fn dk_host_free_huge(ptr: *mut c_void, mapped_bytes: usize, is_registered: i32) {
    if ptr.is_null() || mapped_bytes == 0 {
        return;
    }
    if is_registered != 0 {
        let mut drv_idx_opt = None;
        if let Ok(mut r) = imported_ranges().lock() {
            if let Some(pos) = r.iter().position(|&(start, _, _)| start == ptr as usize) {
                drv_idx_opt = Some(r.swap_remove(pos).2);
            }
        }
        if let Some(g) = global() {
            let drv_idx = drv_idx_opt.unwrap_or_else(|| active_driver_idx(g));
            if let Some(drv) = g.drivers.get(drv_idx) {
                if let Some(release) = drv.release_ptr {
                    with_measured_host_nonlocal(|| release(drv.driver, ptr));
                }
            }
        }
        sub_saturating(&PINNED_HOST_BYTES, mapped_bytes);
    }
    os_mem::release(ptr, mapped_bytes);
}

/// `true` when the copy engines can read `ptr..ptr + bytes` asynchronously: USM memory or an
/// imported range. Other host pages are copied synchronously, as CUDA does for pageable memory.
unsafe fn host_is_dma_safe(context: Handle, ptr: *const c_void, bytes: usize) -> bool {
    let Some(g) = global() else {
        return false;
    };
    let mut ap: MemoryAllocationProperties = std::mem::zeroed();
    ap.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES;
    let mut dev = std::ptr::null_mut();
    if (g.api.zeMemGetAllocProperties)(context, ptr, &mut ap, &mut dev) == ZE_RESULT_SUCCESS
        && ap.mem_type != ZE_MEMORY_TYPE_UNKNOWN
    {
        return true;
    }
    let start = ptr as usize;
    let driver_match = g
        .drivers
        .iter()
        .position(|d| d.context == context);
    imported_ranges()
        .lock()
        .map(|r| {
            r.iter().any(|&(s, len, drv_idx)| {
                start >= s
                    && bytes <= len.saturating_sub(start - s)
                    && driver_match.map_or(true, |di| di == drv_idx)
            })
        })
        .unwrap_or(false)
}

// ---------------------------------------------------------------------------------------------
// Copies, fills and stream synchronization
// ---------------------------------------------------------------------------------------------

unsafe fn append_copy(
    s: &XpuStream,
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    sync_after: bool,
) -> i32 {
    let Some(g) = global() else {
        return -1;
    };
    let _guard = s.lock();
    let list = s.current();
    let rc = (g.api.zeCommandListAppendMemoryCopy)(
        list,
        dst,
        src,
        bytes,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    if rc != ZE_RESULT_SUCCESS {
        return -1;
    }
    if sync_after
        && list == s.immediate
        && (g.api.zeCommandListHostSynchronize)(list, SYNC_FOREVER) != ZE_RESULT_SUCCESS
    {
        return -2;
    }
    0
}

pub unsafe fn dk_memcpy_h2d_async(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    if bytes == 0 {
        return 0;
    }
    let Some(s) = stream_ref(stream) else {
        return -1;
    };
    let pageable = !host_is_dma_safe(s.context, src, bytes);
    append_copy(s, dst, src, bytes, pageable)
}

pub unsafe fn dk_memcpy_d2h_async(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    if bytes == 0 {
        return 0;
    }
    let Some(s) = stream_ref(stream) else {
        return -1;
    };
    let pageable = !host_is_dma_safe(s.context, dst, bytes);
    append_copy(s, dst, src, bytes, pageable)
}

pub unsafe fn dk_memcpy_d2d_async(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    if bytes == 0 || std::ptr::eq(dst, src) {
        return 0;
    }
    let Some(s) = stream_ref(stream) else {
        return -1;
    };
    append_copy(s, dst, src, bytes, false)
}

pub unsafe fn dk_memcpy_2d_d2d_async(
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
    let Some(s) = stream_ref(stream) else {
        return -1;
    };
    let Some(g) = global() else {
        return -1;
    };
    let fits = |v: usize| u32::try_from(v).is_ok();
    if !(fits(dpitch) && fits(spitch) && fits(width_bytes) && fits(height_rows)) {
        for row in 0..height_rows {
            let rc = append_copy(
                s,
                (dst as *mut u8).add(row * dpitch).cast(),
                (src as *const u8).add(row * spitch).cast(),
                width_bytes,
                false,
            );
            if rc != 0 {
                return rc;
            }
        }
        return 0;
    }
    let region = CopyRegion {
        origin_x: 0,
        origin_y: 0,
        origin_z: 0,
        width: width_bytes as u32,
        height: height_rows as u32,
        depth: 1,
    };
    let _guard = s.lock();
    let rc = (g.api.zeCommandListAppendMemoryCopyRegion)(
        s.current(),
        dst,
        &region,
        dpitch as u32,
        0,
        src,
        &region,
        spitch as u32,
        0,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    if rc == ZE_RESULT_SUCCESS {
        0
    } else {
        -1
    }
}

pub unsafe fn dk_memset_async(
    dst: *mut c_void,
    val: i32,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    if bytes == 0 {
        return 0;
    }
    let (Some(s), Some(g)) = (stream_ref(stream), global()) else {
        return -1;
    };
    let pattern = val as u8;
    let _guard = s.lock();
    let rc = (g.api.zeCommandListAppendMemoryFill)(
        s.current(),
        dst,
        (&pattern as *const u8).cast(),
        1,
        bytes,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    if rc == ZE_RESULT_SUCCESS {
        0
    } else {
        -1
    }
}

/// Blocks until all work submitted to `stream` completes. Fails while the stream captures.
pub unsafe fn dk_stream_sync(stream: *mut c_void) -> i32 {
    let (Some(s), Some(g)) = (stream_ref(stream), global()) else {
        return -1;
    };
    let _guard = s.lock();
    if s.is_capturing() {
        return -2;
    }
    if (g.api.zeCommandListHostSynchronize)(s.immediate, SYNC_FOREVER) == ZE_RESULT_SUCCESS {
        0
    } else {
        -1
    }
}

// ---------------------------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------------------------

unsafe fn create_event(context: Handle, out_ev: *mut *mut c_void) -> i32 {
    let Some(g) = global() else {
        return -1;
    };
    if out_ev.is_null() {
        return -1;
    }
    let pd = EventPoolDesc {
        stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
        p_next: std::ptr::null(),
        flags: ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
        count: 1,
    };
    let mut pool = std::ptr::null_mut();
    if (g.api.zeEventPoolCreate)(context, &pd, 0, std::ptr::null_mut(), &mut pool)
        != ZE_RESULT_SUCCESS
    {
        return -1;
    }
    let ed = EventDesc {
        stype: ZE_STRUCTURE_TYPE_EVENT_DESC,
        p_next: std::ptr::null(),
        index: 0,
        signal: ZE_EVENT_SCOPE_FLAG_HOST,
        wait: ZE_EVENT_SCOPE_FLAG_HOST,
    };
    let mut event = std::ptr::null_mut();
    if (g.api.zeEventCreate)(pool, &ed, &mut event) != ZE_RESULT_SUCCESS {
        (g.api.zeEventPoolDestroy)(pool);
        return -1;
    }
    *out_ev = Box::into_raw(Box::new(XpuEvent {
        pool,
        event,
        recorded: AtomicBool::new(false),
        captured: AtomicBool::new(false),
    }))
    .cast();
    0
}

pub unsafe fn dk_event_create(out_ev: *mut *mut c_void) -> i32 {
    match global() {
        Some(g) => create_event(host_context(g), out_ev),
        None => -1,
    }
}

pub unsafe fn dk_event_create_on_ctx(ctx: *mut RawCudaCtx, out_ev: *mut *mut c_void) -> i32 {
    match ctx_ref(ctx) {
        Some(c) => create_event(c.context, out_ev),
        None => dk_event_create(out_ev),
    }
}

pub unsafe fn dk_event_destroy(ev: *mut c_void) {
    if ev.is_null() {
        return;
    }
    let e = Box::from_raw(ev as *mut XpuEvent);
    if let Some(g) = global() {
        if e.recorded.load(Ordering::Acquire) {
            (g.api.zeEventHostSynchronize)(e.event, SYNC_FOREVER);
        }
        (g.api.zeEventDestroy)(e.event);
        (g.api.zeEventPoolDestroy)(e.pool);
    }
}

/// Re-arms the event and signals it once all earlier work on `stream` completes.
///
/// The event is reset on the host before the new signal is appended, so a host wait issued
/// right after this call can never observe the previous record's signal. Resetting a signal
/// that is still pending would let it fire late, so the previous record is waited for first;
/// events are re-recorded long after their last use in practice, so this rarely blocks. A
/// record inside a graph capture keeps the reset in the command list instead, because the
/// captured signal fires only when the graph is replayed.
pub unsafe fn dk_event_record(ev: *mut c_void, stream: *mut c_void) -> i32 {
    let (Some(e), Some(s), Some(g)) = (
        (ev as *const XpuEvent).as_ref(),
        stream_ref(stream),
        global(),
    ) else {
        return -1;
    };
    let _guard = s.lock();
    let list = s.current();
    if s.is_capturing() {
        if (g.api.zeCommandListAppendEventReset)(list, e.event) != ZE_RESULT_SUCCESS
            || (g.api.zeCommandListAppendSignalEvent)(list, e.event) != ZE_RESULT_SUCCESS
        {
            return -1;
        }
        e.captured.store(true, Ordering::Release);
    } else {
        if e.recorded.load(Ordering::Acquire)
            && !e.captured.load(Ordering::Acquire)
            && (g.api.zeEventHostSynchronize)(e.event, SYNC_FOREVER) != ZE_RESULT_SUCCESS
        {
            return -1;
        }
        if (g.api.zeEventHostReset)(e.event) != ZE_RESULT_SUCCESS
            || (g.api.zeCommandListAppendSignalEvent)(list, e.event) != ZE_RESULT_SUCCESS
        {
            return -1;
        }
        e.captured.store(false, Ordering::Release);
    }
    e.recorded.store(true, Ordering::Release);
    0
}

/// Makes later work on `stream` wait for the event. A never-recorded event is already complete.
pub unsafe fn dk_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> i32 {
    let (Some(e), Some(s), Some(g)) = (
        (ev as *const XpuEvent).as_ref(),
        stream_ref(stream),
        global(),
    ) else {
        return -1;
    };
    if !e.recorded.load(Ordering::Acquire) {
        return 0;
    }
    let _guard = s.lock();
    let mut h = e.event;
    if (g.api.zeCommandListAppendWaitOnEvents)(s.current(), 1, &mut h) == ZE_RESULT_SUCCESS {
        0
    } else {
        -1
    }
}

pub unsafe fn dk_event_sync(ev: *mut c_void) -> i32 {
    let (Some(e), Some(g)) = ((ev as *const XpuEvent).as_ref(), global()) else {
        return -1;
    };
    if !e.recorded.load(Ordering::Acquire) {
        return 0;
    }
    if (g.api.zeEventHostSynchronize)(e.event, SYNC_FOREVER) == ZE_RESULT_SUCCESS {
        0
    } else {
        -1
    }
}

// ---------------------------------------------------------------------------------------------
// Staged copies through the 2 x 32 MiB pinned ring
// ---------------------------------------------------------------------------------------------

unsafe fn ensure_stage_ring(c: &XpuCtx, st: &mut StageRing) -> bool {
    for s in 0..2 {
        if st.bufs[s].is_null() && dk_host_alloc_pinned(STAGE_CHUNK_BYTES, &mut st.bufs[s]) != 0 {
            st.bufs[s] = std::ptr::null_mut();
            return false;
        }
        if st.events[s].is_null() {
            let mut ev = std::ptr::null_mut();
            if create_event(c.context, &mut ev) != 0 {
                return false;
            }
            st.events[s] = ev.cast();
        }
    }
    true
}

pub unsafe fn dk_memcpy_h2d_staged(
    ctx: *mut RawCudaCtx,
    dst_dev: *mut c_void,
    src_unpinned: *const c_void,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    if bytes == 0 {
        return 0;
    }
    let Some(c) = ctx_ref(ctx) else {
        return -1;
    };
    if dst_dev.is_null() || src_unpinned.is_null() {
        return -1;
    }
    let s = c.stream_for(stream);
    let sp = (s as *const XpuStream).cast_mut().cast();
    if s.is_capturing() {
        return dk_memcpy_h2d_async(dst_dev, src_unpinned, bytes, sp);
    }
    let Ok(mut st) = c.stage.lock() else {
        return -1;
    };
    if !ensure_stage_ring(c, &mut st) {
        return dk_memcpy_h2d_async(dst_dev, src_unpinned, bytes, sp);
    }
    let mut off = 0usize;
    while off < bytes {
        let n = (bytes - off).min(STAGE_CHUNK_BYTES);
        let slot = st.next_slot;
        if st.in_flight[slot] {
            if dk_event_sync(st.events[slot].cast()) != 0 {
                return -2;
            }
            st.in_flight[slot] = false;
        }
        std::ptr::copy_nonoverlapping(
            (src_unpinned as *const u8).add(off),
            st.bufs[slot] as *mut u8,
            n,
        );
        if append_copy(
            s,
            (dst_dev as *mut u8).add(off).cast(),
            st.bufs[slot],
            n,
            false,
        ) != 0
        {
            return -3;
        }
        if dk_event_record(st.events[slot].cast(), sp) != 0 {
            return -4;
        }
        st.in_flight[slot] = true;
        st.next_slot = slot ^ 1;
        off += n;
    }
    0
}

pub unsafe fn dk_memcpy_d2h_staged(
    ctx: *mut RawCudaCtx,
    dst_unpinned: *mut c_void,
    src_dev: *const c_void,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    if bytes == 0 {
        return 0;
    }
    let Some(c) = ctx_ref(ctx) else {
        return -1;
    };
    if dst_unpinned.is_null() || src_dev.is_null() {
        return -1;
    }
    let s = c.stream_for(stream);
    let sp = (s as *const XpuStream).cast_mut().cast();
    if s.is_capturing() {
        return dk_memcpy_d2h_async(dst_unpinned, src_dev, bytes, sp);
    }
    let Ok(mut st) = c.stage.lock() else {
        return -1;
    };
    if !ensure_stage_ring(c, &mut st) {
        return dk_memcpy_d2h_async(dst_unpinned, src_dev, bytes, sp);
    }
    let mut prev: Option<(usize, usize, usize)> = None;
    let mut off = 0usize;
    let drain = |st: &mut StageRing, (pslot, poff, pn): (usize, usize, usize)| -> bool {
        if dk_event_sync(st.events[pslot].cast()) != 0 {
            return false;
        }
        st.in_flight[pslot] = false;
        std::ptr::copy_nonoverlapping(
            st.bufs[pslot] as *const u8,
            (dst_unpinned as *mut u8).add(poff),
            pn,
        );
        true
    };
    while off < bytes {
        let n = (bytes - off).min(STAGE_CHUNK_BYTES);
        let slot = st.next_slot;
        if st.in_flight[slot] {
            if dk_event_sync(st.events[slot].cast()) != 0 {
                return -2;
            }
            st.in_flight[slot] = false;
        }
        if append_copy(
            s,
            st.bufs[slot],
            (src_dev as *const u8).add(off).cast(),
            n,
            false,
        ) != 0
        {
            return -2;
        }
        if dk_event_record(st.events[slot].cast(), sp) != 0 {
            return -3;
        }
        st.in_flight[slot] = true;
        st.next_slot = slot ^ 1;
        if let Some(p) = prev {
            if !drain(&mut st, p) {
                return -4;
            }
        }
        prev = Some((slot, off, n));
        off += n;
    }
    if let Some(p) = prev {
        if !drain(&mut st, p) {
            return -5;
        }
    }
    0
}

// ---------------------------------------------------------------------------------------------
// Command-list capture and replay
// ---------------------------------------------------------------------------------------------

/// Redirects the compute stream into a fresh regular command list until `dk_graph_end_capture`.
pub unsafe fn dk_graph_begin_capture(ctx: *mut RawCudaCtx) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return -1;
    };
    let Ok(mut cap) = c.capture_list.lock() else {
        return -1;
    };
    if !cap.is_null() {
        return -2;
    }
    let desc = CommandListDesc {
        stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
        p_next: std::ptr::null(),
        command_queue_group_ordinal: c.compute.stream.queue_ordinal,
        flags: ZE_COMMAND_LIST_FLAG_IN_ORDER,
    };
    let mut list = std::ptr::null_mut();
    if (c.g.api.zeCommandListCreate)(c.context, c.device, &desc, &mut list) != ZE_RESULT_SUCCESS {
        return -1;
    }
    let s = &c.compute.stream;
    let _guard = s.lock();
    s.list.store(list, Ordering::Release);
    *cap = list;
    0
}

/// Closes the recorded list into an immutable executable replayed by `dk_graph_launch`.
pub unsafe fn dk_graph_end_capture(ctx: *mut RawCudaCtx, out_exec: *mut *mut c_void) -> i32 {
    let Some(c) = ctx_ref(ctx) else {
        return -1;
    };
    let Ok(mut cap) = c.capture_list.lock() else {
        return -1;
    };
    let list = std::mem::replace(&mut *cap, std::ptr::null_mut());
    if list.is_null() {
        return -1;
    }
    {
        let s = &c.compute.stream;
        let _guard = s.lock();
        s.list.store(s.immediate, Ordering::Release);
    }
    let mut graph = XpuGraph {
        list,
        stream: Arc::clone(&c.compute),
        start: [std::ptr::null_mut(); 2],
        done: [std::ptr::null_mut(); 2],
        launches: AtomicU64::new(0),
    };
    let events_ok = graph
        .start
        .iter_mut()
        .chain(graph.done.iter_mut())
        .all(|ev| create_event(c.context, ev) == 0);
    if !events_ok || (c.g.api.zeCommandListClose)(list) != ZE_RESULT_SUCCESS || out_exec.is_null() {
        dk_graph_destroy(Box::into_raw(Box::new(graph)).cast());
        return -2;
    }
    *out_exec = Box::into_raw(Box::new(graph)).cast();
    0
}

/// Appends the recorded list to the in-order compute stream. Without the immediate-append
/// extension the replay runs on a dedicated queue between two stream synchronizations.
///
/// The Windows driver does not order an appended list after earlier work on the in-order
/// immediate list (two back-to-back replays overlap there), so the list waits on a start event
/// the stream signals just before it, and the stream then waits on the done event the list
/// signals. Appending a list whose previous replay is still running drops one of the two
/// replays on the Linux driver, so a replay first waits for the previous replay of the same
/// graph. That replay finishing also means the stream has passed every wait on the event pair
/// two replays back, so that pair can be reset on the host and reused.
pub unsafe fn dk_graph_launch(ctx: *mut RawCudaCtx, exec: *mut c_void) -> i32 {
    let (Some(c), Some(graph)) = (ctx_ref(ctx), (exec as *const XpuGraph).as_ref()) else {
        return -1;
    };
    let api = &c.g.api;
    let s = &c.compute.stream;
    let _guard = s.lock();
    if s.is_capturing() {
        return -2;
    }
    let mut list = graph.list;
    if let Some(append) = api.zeCommandListImmediateAppendCommandListsExp {
        let n = graph.launches.load(Ordering::Acquire) as usize;
        let ev = |p: *mut c_void| (*(p as *const XpuEvent)).event;
        let (mut start, mut done) = (ev(graph.start[n % 2]), ev(graph.done[n % 2]));
        if n > 0
            && (api.zeEventHostSynchronize)(ev(graph.done[(n - 1) % 2]), SYNC_FOREVER)
                != ZE_RESULT_SUCCESS
        {
            return -3;
        }
        let ok = (api.zeEventHostReset)(start) == ZE_RESULT_SUCCESS
            && (api.zeEventHostReset)(done) == ZE_RESULT_SUCCESS
            && (api.zeCommandListAppendSignalEvent)(s.immediate, start) == ZE_RESULT_SUCCESS
            && append(s.immediate, 1, &mut list, done, 1, &mut start) == ZE_RESULT_SUCCESS
            && (api.zeCommandListAppendWaitOnEvents)(s.immediate, 1, &mut done)
                == ZE_RESULT_SUCCESS;
        if !ok {
            return -3;
        }
        graph.launches.store(n as u64 + 1, Ordering::Release);
        return 0;
    }
    let Ok(mut q) = c.replay_queue.lock() else {
        return -1;
    };
    if q.is_null() {
        let desc = CommandQueueDesc {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
            p_next: std::ptr::null(),
            ordinal: s.queue_ordinal,
            index: 0,
            flags: ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
            mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
            priority: 0,
        };
        if (api.zeCommandQueueCreate)(c.context, c.device, &desc, &mut *q) != ZE_RESULT_SUCCESS {
            return -4;
        }
    }
    if (api.zeCommandListHostSynchronize)(s.immediate, SYNC_FOREVER) != ZE_RESULT_SUCCESS
        || (api.zeCommandQueueExecuteCommandLists)(*q, 1, &mut list, std::ptr::null_mut())
            != ZE_RESULT_SUCCESS
        || (api.zeCommandQueueSynchronize)(*q, SYNC_FOREVER) != ZE_RESULT_SUCCESS
    {
        return -5;
    }
    0
}

pub unsafe fn dk_graph_destroy(exec: *mut c_void) {
    if exec.is_null() {
        return;
    }
    let graph = Box::from_raw(exec as *mut XpuGraph);
    if let Some(g) = global() {
        {
            let s = &graph.stream.stream;
            let _guard = s.lock();
            (g.api.zeCommandListHostSynchronize)(s.immediate, SYNC_FOREVER);
        }
        if !graph.list.is_null() {
            (g.api.zeCommandListDestroy)(graph.list);
        }
    }
    for ev in graph.start.into_iter().chain(graph.done) {
        dk_event_destroy(ev);
    }
}
