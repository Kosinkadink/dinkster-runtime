//! HIP implementations of the `dk_*` HAL entry points behind `CudaBackend`, `VmmAllocation`,
//! `PinnedHostBuffer`, `GpuEvent`, `CudaGraph` and the IPC helpers.
//!
//! Memory governance:
//! - Every allocation is charged against the context budget (`-100` when exceeded).
//! - Linux discrete GPUs: allocations are admitted only while live free VRAM (the lower of
//!   `hipMemGetInfo` and amdgpu sysfs, which sees every process) stays above the headroom
//!   (`DK_VRAM_HEADROOM_MIB`, 256 MiB default), and the reported budget shrinks to what the context
//!   holds plus what is physically free. External VRAM pressure therefore raises
//!   `vram_pressure_deficit` and demotes resident blocks before the kernel evicts anything, and the
//!   budget grows back once the pressure clears.
//! - Windows / WSL2: `D3DKMTQueryVideoMemoryInfo` Local budget admission and NonLocal spill
//!   detection, matching the CUDA backend (`DK_WDDM_HEADROOM_MIB`, 384 MiB default).
//! - Unified-memory APUs (`hipDeviceAttributeIntegrated`): allocations stay below the OS RAM
//!   reserve and, on Linux, the free GTT aperture.

use super::hip::{self, HipApi, HipEvent, HipStream, HIP_SUCCESS};
use super::{blaslt, host, wddm, RocmDeviceInfo};
use crate::RawCudaCtx;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;

struct CtxState {
    budget: usize,
    allocated: usize,
    peak: usize,
    peers: Vec<c_int>,
}

struct StageRing {
    bufs: [*mut c_void; 2],
    events: [HipEvent; 2],
}

pub(crate) struct HipCtx {
    pub(crate) info: RocmDeviceInfo,
    compute_stream: HipStream,
    dma_stream: HipStream,
    workspace: *mut c_void,
    workspace_bytes: usize,
    workspace_mapped: usize,
    workspace_handle: u64,
    granularity: usize,
    pub(crate) vmm_supported: bool,
    sysfs: Option<host::AmdgpuSysfs>,
    sysfs_baseline_used: usize,
    pub(crate) wddm_mode: i32,
    wddm_adapter: u32,
    nonlocal_baseline: usize,
    headroom: usize,
    state: Mutex<CtxState>,
    stage: Mutex<StageRing>,
    gemm: Mutex<Option<blaslt::Gemm>>,
}

const STAGE_CHUNK_BYTES: usize = 32 << 20;

/// Per-device lock and pending-flush flag while device `d` has unmapped VMM memory since its
/// last GPU TLB flush.
///
/// Linux amdgpu before 566ed98e48be ("drm/amdgpu: fix TLB invalidation fence handling v4",
/// Linux 7.4) skips the TLB flush after an unmap when VRAM is CPU-visible (Resizable BAR), so
/// kernels reach a later mapping at a reused virtual address through the old pages
/// (ROCm/TheRock#8744). Freeing a `hipMalloc` buffer makes KFD flush, so the first map after an
/// unmap does that first. Each device slot has its own lock so multi-GPU threads never serialize
/// VMM operations across distinct GPUs.
static TLB_FLUSH_PENDING: [Mutex<bool>; 64] = [const { Mutex::new(false) }; 64];

fn tlb_slot(dev: c_int) -> &'static Mutex<bool> {
    &TLB_FLUSH_PENDING[(dev.max(0) as usize) % TLB_FLUSH_PENDING.len()]
}

fn api() -> Option<&'static HipApi> {
    hip::api().ok()
}

/// # Safety
/// `p` must be null or a context returned by `dk_cuda_init_device` that has not been destroyed.
pub(crate) unsafe fn ctx_ref<'a>(p: *mut RawCudaCtx) -> Option<&'a HipCtx> {
    (p as *const HipCtx).as_ref()
}

fn bind(a: &HipApi, c: &HipCtx) {
    let mut cur: c_int = -1;
    let ok = unsafe { (a.get_device)(&mut cur) } == HIP_SUCCESS;
    if !ok {
        clear_error(a);
    }
    if !ok || cur != c.info.device_ordinal {
        unsafe { (a.set_device)(c.info.device_ordinal) };
    }
}

fn clear_error(a: &HipApi) {
    unsafe { (a.get_last_error)() };
}

fn env_headroom(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&mib| mib >= 32)
        .map_or(default, |mib| mib << 20)
}

impl HipCtx {
    fn lock(&self) -> std::sync::MutexGuard<'_, CtxState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn is_linux_discrete(&self) -> bool {
        self.wddm_mode == 0 && !self.info.is_integrated
    }

    /// Physically free device memory across all processes (no headroom subtracted).
    fn free_raw_bytes(&self, a: &HipApi) -> Option<usize> {
        bind(a, self);
        let mut best: Option<usize> = None;
        let (mut free_b, mut total_b) = (0usize, 0usize);
        if unsafe { (a.mem_get_info)(&mut free_b, &mut total_b) } == HIP_SUCCESS {
            best = Some(free_b);
        } else {
            clear_error(a);
        }
        if let Some((total, used)) = self.sysfs.as_ref().and_then(|s| s.vram()) {
            let sys_free = total.saturating_sub(used);
            best = Some(best.map_or(sys_free, |b| b.min(sys_free)));
        }
        best
    }

    fn unified_safe_avail(&self) -> usize {
        host::unified_safe_avail_bytes(self.sysfs.as_ref().and_then(|s| s.gtt()))
    }

    fn free_hw_bytes(&self, a: &HipApi) -> usize {
        let mut best = usize::MAX;
        if let Some(free) = self.free_raw_bytes(a) {
            best = free.saturating_sub(self.headroom);
        }
        if self.wddm_mode != 0 && self.wddm_adapter != 0 {
            if let Some((loc, nonloc)) = wddm::query_segments(self.wddm_adapter) {
                if !self.info.is_integrated {
                    if wddm::spill_bytes(self.nonlocal_baseline, nonloc.current_usage, host::pinned_bytes()) > 0 {
                        best = 0;
                    } else {
                        let used_plus_guard = loc.current_usage as usize + self.headroom;
                        best = best.min((loc.budget as usize).saturating_sub(used_plus_guard));
                    }
                } else {
                    let uma_budget = (loc.budget + nonloc.budget) as usize;
                    let uma_used = (loc.current_usage + nonloc.current_usage) as usize;
                    if uma_budget > 0 {
                        best = best.min(uma_budget.saturating_sub(uma_used + self.headroom));
                    }
                }
            }
        }
        if self.info.is_integrated {
            best = best.min(self.unified_safe_avail());
        }
        if best == usize::MAX {
            self.lock().budget
        } else {
            best
        }
    }

    fn hardware_used_delta(&self) -> usize {
        match self.sysfs.as_ref().and_then(|s| s.vram()) {
            Some((_, used)) => used.saturating_sub(self.sysfs_baseline_used),
            None => self.lock().allocated,
        }
    }

    /// Admission against physical memory before charging the budget (`-105` refuses).
    fn admit_physical(&self, a: &HipApi, aligned: usize, pre_nonlocal: &mut usize) -> i32 {
        if self.wddm_mode != 0 && self.wddm_adapter != 0 {
            if let Some((loc, nonloc)) = wddm::query_segments(self.wddm_adapter) {
                *pre_nonlocal = nonloc.current_usage as usize;
                let guard = (self.headroom / 2).max(64 << 20);
                if wddm::spill_bytes(self.nonlocal_baseline, nonloc.current_usage, host::pinned_bytes()) > 0
                    || (loc.budget > 0 && loc.current_usage as usize + aligned + guard > loc.budget as usize)
                {
                    return -105;
                }
            }
            if let Some(free) = self.free_raw_bytes(a) {
                if aligned + (self.headroom / 2).max(96 << 20) > free {
                    return -105;
                }
            }
        } else if self.is_linux_discrete() {
            if let Some(free) = self.free_raw_bytes(a) {
                if aligned + self.headroom > free {
                    return -105;
                }
            }
        }
        if self.info.is_integrated && aligned > self.unified_safe_avail() {
            return -105;
        }
        0
    }

    fn charge(&self, aligned: usize) -> bool {
        let mut st = self.lock();
        if st.allocated + aligned > st.budget {
            return false;
        }
        st.allocated += aligned;
        st.peak = st.peak.max(st.allocated);
        true
    }

    fn uncharge(&self, bytes: usize) {
        let mut st = self.lock();
        st.allocated = st.allocated.saturating_sub(bytes);
    }

    fn access_list(&self) -> Vec<hip::HipMemAccessDesc> {
        let st = self.lock();
        std::iter::once(self.info.device_ordinal)
            .chain(st.peers.iter().copied())
            .map(|id| hip::HipMemAccessDesc {
                location: hip::HipMemLocation {
                    kind: hip::MEM_LOCATION_TYPE_DEVICE,
                    id,
                },
                flags: hip::MEM_ACCESS_FLAGS_PROT_READWRITE,
            })
            .collect()
    }

    /// Maps `aligned` bytes of physical device memory; returns `(ptr, handle)` (`handle == 0` for
    /// `hipMalloc` memory when the device lacks virtual memory management).
    unsafe fn map_physical(&self, a: &HipApi, aligned: usize) -> Result<(*mut c_void, u64), i32> {
        if !self.vmm_supported {
            let mut p = std::ptr::null_mut();
            if (a.malloc)(&mut p, aligned) != HIP_SUCCESS || p.is_null() {
                clear_error(a);
                return Err(-101);
            }
            return Ok((p, 0));
        }
        let mut pending = tlb_slot(self.info.device_ordinal)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if *pending {
            let mut p = std::ptr::null_mut();
            if (a.malloc)(&mut p, 4 << 20) != HIP_SUCCESS || p.is_null() {
                clear_error(a);
                return Err(-101);
            }
            (a.free)(p);
            *pending = false;
        }
        let mut va = std::ptr::null_mut();
        if (a.mem_address_reserve)(&mut va, aligned, self.granularity, std::ptr::null_mut(), 0) != HIP_SUCCESS {
            clear_error(a);
            return Err(-101);
        }
        let prop = self.alloc_prop();
        let mut handle = std::ptr::null_mut();
        if (a.mem_create)(&mut handle, aligned, &prop, 0) != HIP_SUCCESS || handle.is_null() {
            clear_error(a);
            (a.mem_address_free)(va, aligned);
            return Err(-102);
        }
        if (a.mem_map)(va, aligned, 0, handle, 0) != HIP_SUCCESS {
            clear_error(a);
            (a.mem_release)(handle);
            (a.mem_address_free)(va, aligned);
            return Err(-103);
        }
        let access = self.access_list();
        if (a.mem_set_access)(va, aligned, access.as_ptr(), access.len()) != HIP_SUCCESS {
            clear_error(a);
            if (a.mem_set_access)(va, aligned, access.as_ptr(), 1) != HIP_SUCCESS {
                clear_error(a);
                (a.mem_unmap)(va, aligned);
                (a.mem_release)(handle);
                (a.mem_address_free)(va, aligned);
                if cfg!(target_os = "linux") {
                    *pending = true;
                }
                return Err(-104);
            }
        }
        Ok((va, handle as u64))
    }

    unsafe fn unmap_physical(&self, a: &HipApi, ptr: *mut c_void, mapped: usize, handle: u64) {
        if handle == 0 {
            (a.free)(ptr);
        } else {
            let mut pending = tlb_slot(self.info.device_ordinal)
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            (a.mem_unmap)(ptr, mapped);
            (a.mem_release)(handle as *mut c_void);
            (a.mem_address_free)(ptr, mapped);
            if cfg!(target_os = "linux") {
                *pending = true;
            }
        }
        clear_error(a);
    }

    fn alloc_prop(&self) -> hip::HipMemAllocationProp {
        hip::HipMemAllocationProp {
            alloc_type: hip::MEM_ALLOCATION_TYPE_PINNED,
            requested_handle_type: 0,
            location: hip::HipMemLocation {
                kind: hip::MEM_LOCATION_TYPE_DEVICE,
                id: self.info.device_ordinal,
            },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: 0,
        }
    }
}

fn read_device_info(a: &HipApi, dev: c_int) -> RocmDeviceInfo {
    let mut buf = vec![0u64; hip::DEVICE_PROP_BYTES / 8 + 64];
    let raw = buf.as_mut_ptr() as *mut c_void;
    let props_ok = unsafe { (a.get_device_properties)(raw, dev) } == HIP_SUCCESS;
    if !props_ok {
        clear_error(a);
    }
    let bytes: &[u8] = bytemuck::cast_slice(&buf);
    let cstr_at = |off: usize| -> String {
        if !props_ok {
            return String::new();
        }
        let field = &bytes[off..off + hip::PROP_STR_BYTES];
        let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
        String::from_utf8_lossy(&field[..end]).trim().to_string()
    };
    let attr = |id: c_int, default: c_int| -> c_int {
        let mut v = default;
        if unsafe { (a.device_get_attribute)(&mut v, id, dev) } != HIP_SUCCESS {
            clear_error(a);
            return default;
        }
        v
    };
    let mut luid = [0u8; 8];
    if props_ok {
        luid.copy_from_slice(&bytes[hip::PROP_OFF_LUID..hip::PROP_OFF_LUID + 8]);
    }
    let total_vram = if props_ok {
        let mut t = [0u8; 8];
        t.copy_from_slice(&bytes[hip::PROP_OFF_TOTAL_GLOBAL_MEM..hip::PROP_OFF_TOTAL_GLOBAL_MEM + 8]);
        u64::from_le_bytes(t) as usize
    } else {
        0
    };
    let mut bus_buf = [0 as std::ffi::c_char; 64];
    let pci_bus_id = if unsafe { (a.device_get_pci_bus_id)(bus_buf.as_mut_ptr(), 64, dev) } == HIP_SUCCESS {
        unsafe { std::ffi::CStr::from_ptr(bus_buf.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    } else {
        clear_error(a);
        String::new()
    };
    RocmDeviceInfo {
        device_ordinal: dev,
        name: cstr_at(hip::PROP_OFF_NAME),
        gfx_arch: cstr_at(hip::PROP_OFF_GCN_ARCH_NAME),
        wave_size: attr(hip::ATTR_WARP_SIZE, 0).max(0) as u32,
        is_integrated: attr(hip::ATTR_INTEGRATED, 0) != 0,
        total_vram_bytes: total_vram,
        pci_bus_id,
        pci_bus: attr(hip::ATTR_PCI_BUS_ID, -1),
        pci_device: attr(hip::ATTR_PCI_DEVICE_ID, -1),
        luid,
    }
}

pub unsafe fn dk_cuda_device_count() -> i32 {
    let Some(a) = api() else { return 0 };
    let mut n: c_int = 0;
    if (a.get_device_count)(&mut n) != HIP_SUCCESS {
        clear_error(a);
        return 0;
    }
    n.max(0)
}

pub unsafe fn dk_cuda_bind_thread(ctx: *mut RawCudaCtx) {
    if let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) {
        bind(a, c);
    }
}

pub unsafe fn dk_cuda_device_ordinal(ctx: *mut RawCudaCtx) -> i32 {
    ctx_ref(ctx).map_or(0, |c| c.info.device_ordinal)
}

pub unsafe fn dk_cuda_init_device(device_ordinal: i32, budget_bytes: usize, out_ctx: *mut *mut RawCudaCtx) -> i32 {
    if out_ctx.is_null() || device_ordinal < 0 {
        return -1;
    }
    let Some(a) = api() else { return -2 };
    if device_ordinal >= dk_cuda_device_count() {
        return -3;
    }
    let info = read_device_info(a, device_ordinal);
    let sysfs = host::AmdgpuSysfs::for_pci_bus_id(&info.pci_bus_id);
    let used_before = sysfs.as_ref().and_then(|s| s.vram()).map(|(_, u)| u);

    if (a.set_device)(device_ordinal) != HIP_SUCCESS {
        clear_error(a);
        return -5;
    }

    let mut budget = budget_bytes;
    let (mut wddm_mode, mut wddm_adapter, mut nonlocal_baseline) = (0, 0u32, 0usize);
    let wddm_headroom = env_headroom("DK_WDDM_HEADROOM_MIB", 384 << 20);
    if let Some((h, mode)) = wddm::open_adapter(Some(info.luid), info.pci_bus, info.pci_device) {
        wddm_mode = mode;
        wddm_adapter = h;
        if let Some((loc, nonloc)) = wddm::query_segments(h) {
            nonlocal_baseline = nonloc.current_usage as usize;
            if nonloc.budget > 0 {
                host::WDDM_NONLOCAL_BUDGET_HINT.store(nonloc.budget as usize, std::sync::atomic::Ordering::Relaxed);
            }
            let seg_budget = if info.is_integrated {
                loc.budget + nonloc.budget
            } else {
                loc.budget
            } as usize;
            if seg_budget > 0 {
                let safe = seg_budget.checked_sub(wddm_headroom).unwrap_or(seg_budget);
                if safe > 0 && safe < budget {
                    budget = safe;
                }
            }
        }
    }
    if info.is_integrated {
        let (total, avail) = host::os_host_ram();
        let mut cap = avail.saturating_sub(host::unified_reserve_bytes(total));
        if let Some((gtt_total, _)) = sysfs.as_ref().and_then(|s| s.gtt()) {
            if gtt_total > 0 {
                cap = cap.min(gtt_total);
            }
        }
        if cap > 0 && cap < budget {
            budget = cap;
        }
    }

    let mut compute_stream: HipStream = std::ptr::null_mut();
    let mut dma_stream: HipStream = std::ptr::null_mut();
    if (a.stream_create_with_flags)(&mut compute_stream, hip::STREAM_NON_BLOCKING) != HIP_SUCCESS {
        clear_error(a);
        wddm::close_adapter(wddm_adapter);
        return -6;
    }
    if (a.stream_create_with_flags)(&mut dma_stream, hip::STREAM_NON_BLOCKING) != HIP_SUCCESS {
        clear_error(a);
        (a.stream_destroy)(compute_stream);
        wddm::close_adapter(wddm_adapter);
        return -7;
    }

    let vmm_supported = std::env::var("DK_ROCM_DISABLE_VMM").as_deref() != Ok("1") && {
        let mut v: c_int = 0;
        let ok = (a.device_get_attribute)(&mut v, hip::ATTR_VMM_SUPPORTED, device_ordinal) == HIP_SUCCESS;
        if !ok {
            clear_error(a);
        }
        ok && v != 0
    };

    let mut c = Box::new(HipCtx {
        info,
        compute_stream,
        dma_stream,
        workspace: std::ptr::null_mut(),
        workspace_bytes: if budget_bytes >= (4 << 30) { 64 << 20 } else { 32 << 20 },
        workspace_mapped: 0,
        workspace_handle: 0,
        granularity: 2 << 20,
        vmm_supported,
        sysfs,
        sysfs_baseline_used: used_before.unwrap_or(0),
        wddm_mode,
        wddm_adapter,
        nonlocal_baseline,
        headroom: if wddm_mode != 0 {
            wddm_headroom
        } else {
            env_headroom("DK_VRAM_HEADROOM_MIB", 256 << 20)
        },
        state: Mutex::new(CtxState {
            budget,
            allocated: 0,
            peak: 0,
            peers: Vec::new(),
        }),
        stage: Mutex::new(StageRing {
            bufs: [std::ptr::null_mut(); 2],
            events: [std::ptr::null_mut(); 2],
        }),
        gemm: Mutex::new(None),
    });
    if c.vmm_supported {
        let prop = c.alloc_prop();
        let mut gran = 0usize;
        if (a.mem_get_allocation_granularity)(&mut gran, &prop, hip::MEM_ALLOC_GRANULARITY_MINIMUM) == HIP_SUCCESS
            && gran > 0
        {
            c.granularity = gran;
        } else {
            clear_error(a);
            c.vmm_supported = false;
        }
    }

    // The context's own VRAM is the device-wide growth across initialization. Allocations by other
    // contexts or processes in that window also land in it, so the charge is capped at 512 MiB
    // (a HIP context takes about 300 MiB) rather than failing the open on someone else's memory.
    let measured = match (used_before, c.sysfs.as_ref().and_then(|s| s.vram())) {
        (Some(before), Some((_, after))) => after.saturating_sub(before).min(512 << 20),
        _ => (64 << 20).min(budget / 8),
    };
    let cushion = (64 << 20).min(budget / 8);
    {
        let mut st = c.lock();
        st.allocated = measured + cushion;
        st.peak = st.allocated;
        if st.allocated > st.budget {
            drop(st);
            dk_cuda_destroy(Box::into_raw(c) as *mut RawCudaCtx);
            return -10;
        }
    }

    let raw = Box::into_raw(c);
    let c = &mut *raw;
    let (mut ws, mut ws_mapped, mut ws_handle) = (std::ptr::null_mut(), 0usize, 0u64);
    if dk_vmm_alloc(
        raw as *mut RawCudaCtx,
        c.workspace_bytes,
        &mut ws,
        &mut ws_mapped,
        &mut ws_handle,
    ) != 0
    {
        dk_cuda_destroy(raw as *mut RawCudaCtx);
        return -9;
    }
    c.workspace = ws;
    c.workspace_mapped = ws_mapped;
    c.workspace_handle = ws_handle;
    *out_ctx = raw as *mut RawCudaCtx;
    0
}

pub unsafe fn dk_cuda_destroy(ctx: *mut RawCudaCtx) {
    let Some(a) = api() else { return };
    if ctx.is_null() {
        return;
    }
    let c = Box::from_raw(ctx as *mut HipCtx);
    bind(a, &c);
    (a.stream_synchronize)(c.compute_stream);
    (a.stream_synchronize)(c.dma_stream);
    {
        let ring = c.stage.lock().unwrap_or_else(|e| e.into_inner());
        for s in 0..2 {
            if !ring.events[s].is_null() {
                (a.event_destroy)(ring.events[s]);
            }
            if !ring.bufs[s].is_null() {
                (a.host_free)(ring.bufs[s]);
                host::pinned_sub(STAGE_CHUNK_BYTES);
            }
        }
    }
    if !c.workspace.is_null() {
        c.unmap_physical(a, c.workspace, c.workspace_mapped, c.workspace_handle);
    }
    (a.stream_destroy)(c.compute_stream);
    (a.stream_destroy)(c.dma_stream);
    wddm::close_adapter(c.wddm_adapter);
    clear_error(a);
}

pub unsafe fn dk_cuda_enable_p2p_clique(ctxs: *const *mut RawCudaCtx, num_ctxs: i32, out_all_p2p: *mut i32) -> i32 {
    if !out_all_p2p.is_null() {
        *out_all_p2p = i32::from(num_ctxs <= 1);
    }
    if ctxs.is_null() || num_ctxs <= 0 {
        return -1;
    }
    if num_ctxs == 1 {
        return 0;
    }
    let Some(a) = api() else { return -1 };
    let list: Vec<&HipCtx> = match (0..num_ctxs as usize).map(|i| ctx_ref(*ctxs.add(i))).collect() {
        Some(v) => v,
        None => return -1,
    };
    let mut all_ok = true;
    for (i, ci) in list.iter().enumerate() {
        bind(a, ci);
        let mut peers = Vec::new();
        for (j, cj) in list.iter().enumerate() {
            let (di, dj) = (ci.info.device_ordinal, cj.info.device_ordinal);
            if i == j || di == dj {
                continue;
            }
            let mut can: c_int = 0;
            if (a.device_can_access_peer)(&mut can, di, dj) == HIP_SUCCESS && can != 0 {
                let rc = (a.device_enable_peer_access)(dj, 0);
                if rc == HIP_SUCCESS || rc == hip::HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                    peers.push(dj);
                } else {
                    all_ok = false;
                }
            } else {
                all_ok = false;
            }
            clear_error(a);
        }
        ci.lock().peers = peers;
    }
    if !out_all_p2p.is_null() {
        *out_all_p2p = i32::from(all_ok);
    }
    0
}

pub unsafe fn dk_vmm_grant_peers(ctx: *mut RawCudaCtx, ptr: *mut c_void, mapped_bytes: usize) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return 0;
    };
    if ptr.is_null() || mapped_bytes == 0 || !c.vmm_supported || c.lock().peers.is_empty() {
        return 0;
    }
    bind(a, c);
    let access = c.access_list();
    if (a.mem_set_access)(ptr, mapped_bytes, access.as_ptr(), access.len()) == HIP_SUCCESS {
        0
    } else {
        clear_error(a);
        -1
    }
}

pub unsafe fn dk_memcpy_peer_async(
    dst: *mut c_void,
    dst_ctx: *mut RawCudaCtx,
    src: *const c_void,
    src_ctx: *mut RawCudaCtx,
    bytes: usize,
    stream: *mut c_void,
) -> i32 {
    let (Some(a), Some(dc), Some(sc)) = (api(), ctx_ref(dst_ctx), ctx_ref(src_ctx)) else {
        return -1;
    };
    if bytes == 0 {
        return 0;
    }
    let rc = (a.memcpy_peer_async)(dst, dc.info.device_ordinal, src, sc.info.device_ordinal, bytes, stream);
    if rc == HIP_SUCCESS {
        0
    } else {
        clear_error(a);
        -1
    }
}

pub unsafe fn dk_ipc_open_handle(ctx: *mut RawCudaCtx, handle_64: *const u8, out_base_ptr: *mut *mut c_void) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    if handle_64.is_null() || out_base_ptr.is_null() {
        return -1;
    }
    bind(a, c);
    let mut h = hip::HipIpcMemHandle { reserved: [0; 64] };
    std::ptr::copy_nonoverlapping(handle_64, h.reserved.as_mut_ptr(), 64);
    let mut base = std::ptr::null_mut();
    let rc = (a.ipc_open_mem_handle)(&mut base, h, hip::IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
    if rc != HIP_SUCCESS || base.is_null() {
        clear_error(a);
        eprintln!(
            "[dinkster-hal] hipIpcOpenMemHandle failed on dev {}: {}",
            c.info.device_ordinal,
            a.error_string(rc)
        );
        return -2;
    }
    *out_base_ptr = base;
    0
}

pub unsafe fn dk_ipc_close_handle(ctx: *mut RawCudaCtx, base_ptr: *mut c_void) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return 0;
    };
    if base_ptr.is_null() {
        return 0;
    }
    bind(a, c);
    if (a.ipc_close_mem_handle)(base_ptr) == HIP_SUCCESS {
        0
    } else {
        clear_error(a);
        -1
    }
}

pub unsafe fn dk_ipc_alloc_exportable(
    ctx: *mut RawCudaCtx,
    req_bytes: usize,
    out_ptr: *mut *mut c_void,
    out_aligned_bytes: *mut usize,
    out_handle_64: *mut u8,
) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    if out_ptr.is_null() || out_aligned_bytes.is_null() || out_handle_64.is_null() {
        return -1;
    }
    // Legacy 64-byte IPC handles are not available under WDDM; callers fall back to binary framing.
    if c.wddm_mode != 0 {
        return -102;
    }
    bind(a, c);
    let aligned = (req_bytes.max(256) + 4095) & !4095usize;
    let mut pre_nonlocal = c.nonlocal_baseline;
    let admit = c.admit_physical(a, aligned, &mut pre_nonlocal);
    if admit != 0 {
        return admit;
    }
    if !c.charge(aligned) {
        return -100;
    }
    let mut p = std::ptr::null_mut();
    if (a.malloc)(&mut p, aligned) != HIP_SUCCESS || p.is_null() {
        clear_error(a);
        c.uncharge(aligned);
        return -101;
    }
    let mut h = hip::HipIpcMemHandle { reserved: [0; 64] };
    if (a.ipc_get_mem_handle)(&mut h, p) != HIP_SUCCESS {
        clear_error(a);
        (a.free)(p);
        c.uncharge(aligned);
        return -102;
    }
    std::ptr::copy_nonoverlapping(h.reserved.as_ptr(), out_handle_64, 64);
    *out_ptr = p;
    *out_aligned_bytes = aligned;
    0
}

pub unsafe fn dk_ipc_free_exportable(ctx: *mut RawCudaCtx, ptr: *mut c_void, aligned_bytes: usize) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return 0;
    };
    if ptr.is_null() || aligned_bytes == 0 {
        return 0;
    }
    bind(a, c);
    (a.free)(ptr);
    clear_error(a);
    c.uncharge(aligned_bytes);
    0
}

pub unsafe fn dk_host_alloc_mapped_portable(
    bytes: usize,
    out_host_ptr: *mut *mut c_void,
    out_dev_ptr: *mut *mut c_void,
) -> i32 {
    let Some(a) = api() else {
        return crate::cpu_stubs::dk_host_alloc_mapped_portable(bytes, out_host_ptr, out_dev_ptr);
    };
    if out_host_ptr.is_null() || out_dev_ptr.is_null() {
        return -1;
    }
    let req = if bytes > 0 { bytes } else { 4096 };
    if host::pinned_bytes().saturating_add(req) > host::pinned_quota_bytes(wddm::mode()) {
        return -106;
    }
    let mut hp = std::ptr::null_mut();
    if (a.host_malloc)(&mut hp, req, hip::HOST_MALLOC_PORTABLE | hip::HOST_MALLOC_MAPPED) != HIP_SUCCESS || hp.is_null()
    {
        clear_error(a);
        return -1;
    }
    std::ptr::write_bytes(hp as *mut u8, 0, req);
    let mut dp = std::ptr::null_mut();
    if (a.host_get_device_pointer)(&mut dp, hp, 0) != HIP_SUCCESS || dp.is_null() {
        clear_error(a);
        (a.host_free)(hp);
        return -2;
    }
    host::mapped_portable_add(hp, req);
    *out_host_ptr = hp;
    *out_dev_ptr = dp;
    0
}

pub unsafe fn dk_event_create_on_ctx(ctx: *mut RawCudaCtx, out_ev: *mut *mut c_void) -> i32 {
    let Some(a) = api() else { return -1 };
    if let Some(c) = ctx_ref(ctx) {
        bind(a, c);
    }
    dk_event_create(out_ev)
}

pub unsafe fn dk_cuda_nvml_delta_bytes(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map_or(0, |c| c.hardware_used_delta())
}

pub unsafe fn dk_cuda_free_hw_bytes(ctx: *mut RawCudaCtx) -> usize {
    match (api(), ctx_ref(ctx)) {
        (Some(a), Some(c)) => c.free_hw_bytes(a),
        _ => 0,
    }
}

pub unsafe fn dk_cuda_wddm_pressure(
    ctx: *mut RawCudaCtx,
    out_local_budget: *mut usize,
    out_local_usage: *mut usize,
    out_nonlocal_usage: *mut usize,
) {
    let (lb, lu, nlu) = match ctx_ref(ctx) {
        None => (0, 0, 0),
        Some(c) => {
            let seg = (c.wddm_mode != 0 && !c.info.is_integrated && c.wddm_adapter != 0)
                .then(|| wddm::query_segments(c.wddm_adapter))
                .flatten();
            if let Some((loc, nonloc)) = seg {
                (
                    loc.budget as usize,
                    loc.current_usage as usize,
                    wddm::spill_bytes(c.nonlocal_baseline, nonloc.current_usage, host::pinned_bytes()),
                )
            } else if c.info.is_integrated {
                let used = c.lock().allocated;
                (used + c.unified_safe_avail(), used, 0)
            } else {
                // Read the budget first: hardware_used_delta() takes the same lock without sysfs.
                let budget = c.lock().budget;
                (budget, c.hardware_used_delta(), 0)
            }
        }
    };
    if !out_local_budget.is_null() {
        *out_local_budget = lb;
    }
    if !out_local_usage.is_null() {
        *out_local_usage = lu;
    }
    if !out_nonlocal_usage.is_null() {
        *out_nonlocal_usage = nlu;
    }
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_cuda_memory_telemetry(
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
) {
    let c = ctx_ref(ctx);
    let mode = c.map_or_else(wddm::mode, |c| c.wddm_mode);
    let set = |p: *mut usize, v: usize| {
        if !p.is_null() {
            *p = v;
        }
    };
    if !out_wddm_mode.is_null() {
        *out_wddm_mode = mode;
    }
    if !out_is_integrated.is_null() {
        *out_is_integrated = i32::from(c.is_some_and(|c| c.info.is_integrated));
    }
    if !out_is_tcc.is_null() {
        *out_is_tcc = 0;
    }
    set(out_pinned_host_bytes, host::pinned_bytes());
    set(out_pinned_quota_bytes, host::pinned_quota_bytes(mode));
    let Some(c) = c else {
        for p in [
            out_local_budget,
            out_local_usage,
            out_nonlocal_budget,
            out_nonlocal_spill,
            out_free_hw_bytes,
        ] {
            set(p, 0);
        }
        return;
    };
    set(out_free_hw_bytes, dk_cuda_free_hw_bytes(ctx));
    if c.wddm_mode != 0 && !c.info.is_integrated && c.wddm_adapter != 0 {
        if let Some((loc, nonloc)) = wddm::query_segments(c.wddm_adapter) {
            set(out_local_budget, loc.budget as usize);
            set(out_local_usage, loc.current_usage as usize);
            set(out_nonlocal_budget, nonloc.budget as usize);
            set(
                out_nonlocal_spill,
                wddm::spill_bytes(c.nonlocal_baseline, nonloc.current_usage, host::pinned_bytes()),
            );
            return;
        }
    }
    let (mut lb, mut lu, mut nlu) = (0usize, 0usize, 0usize);
    dk_cuda_wddm_pressure(ctx, &mut lb, &mut lu, &mut nlu);
    set(out_local_budget, lb);
    set(out_local_usage, lu);
    set(out_nonlocal_budget, 0);
    set(out_nonlocal_spill, nlu);
}

pub unsafe fn dk_host_ram_info(
    out_total_bytes: *mut usize,
    out_avail_bytes: *mut usize,
    out_pinned_used_bytes: *mut usize,
    out_pinned_quota_bytes: *mut usize,
) {
    let (total, avail) = host::os_host_ram();
    for (p, v) in [
        (out_total_bytes, total),
        (out_avail_bytes, avail),
        (out_pinned_used_bytes, host::pinned_bytes()),
        (out_pinned_quota_bytes, host::pinned_quota_bytes(wddm::mode())),
    ] {
        if !p.is_null() {
            *p = v;
        }
    }
}

pub unsafe fn dk_cuda_set_budget_bytes(ctx: *mut RawCudaCtx, new_budget_bytes: usize) {
    let Some(c) = ctx_ref(ctx) else { return };
    if new_budget_bytes == 0 {
        return;
    }
    let mut budget = new_budget_bytes;
    if c.wddm_mode != 0 {
        if let Some((loc, _)) = wddm::query_segments(c.wddm_adapter) {
            if loc.budget > 0 {
                let seg = loc.budget as usize;
                let safe = seg.checked_sub(c.headroom).unwrap_or(seg);
                if safe > 0 && safe < budget {
                    budget = safe;
                }
            }
        }
    }
    c.lock().budget = budget;
}

pub unsafe fn dk_cuda_allocated_bytes(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map_or(0, |c| c.lock().allocated)
}

pub unsafe fn dk_cuda_peak_bytes(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map_or(0, |c| c.lock().peak)
}

/// The configured budget, limited on Linux discrete GPUs to what this context holds plus the
/// physically free VRAM above the headroom, so external pressure surfaces as a budget deficit.
pub unsafe fn dk_cuda_budget_bytes(ctx: *mut RawCudaCtx) -> usize {
    let Some(c) = ctx_ref(ctx) else { return 0 };
    let (budget, allocated) = {
        let st = c.lock();
        (st.budget, st.allocated)
    };
    if c.is_linux_discrete() {
        if let Some(free) = api().and_then(|a| c.free_raw_bytes(a)) {
            return budget.min((allocated + free).saturating_sub(c.headroom));
        }
    }
    budget
}

pub unsafe fn dk_cuda_vmm_granularity(ctx: *mut RawCudaCtx) -> usize {
    ctx_ref(ctx).map_or(2 << 20, |c| c.granularity)
}

pub unsafe fn dk_cuda_reset_peak(ctx: *mut RawCudaCtx) {
    if let Some(c) = ctx_ref(ctx) {
        let mut st = c.lock();
        st.peak = st.allocated;
    }
}

pub unsafe fn dk_cuda_compute_stream(ctx: *mut RawCudaCtx) -> *mut c_void {
    ctx_ref(ctx).map_or(std::ptr::null_mut(), |c| c.compute_stream)
}

pub unsafe fn dk_cuda_dma_stream(ctx: *mut RawCudaCtx) -> *mut c_void {
    ctx_ref(ctx).map_or(std::ptr::null_mut(), |c| c.dma_stream)
}

pub unsafe fn dk_cuda_lt_workspace(ctx: *mut RawCudaCtx, out_bytes: *mut usize) -> *mut c_void {
    let c = ctx_ref(ctx);
    if !out_bytes.is_null() {
        *out_bytes = c.map_or(0, |c| c.workspace_bytes);
    }
    c.map_or(std::ptr::null_mut(), |c| c.workspace)
}

pub unsafe fn dk_vmm_alloc(
    ctx: *mut RawCudaCtx,
    req_bytes: usize,
    out_ptr: *mut *mut c_void,
    out_mapped: *mut usize,
    out_handle: *mut u64,
) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    if out_ptr.is_null() || out_mapped.is_null() || out_handle.is_null() {
        return -1;
    }
    bind(a, c);
    let gran = c.granularity;
    let aligned = req_bytes.max(256).div_ceil(gran) * gran;
    let mut pre_nonlocal = c.nonlocal_baseline;
    let admit = c.admit_physical(a, aligned, &mut pre_nonlocal);
    if admit != 0 {
        return admit;
    }
    if !c.charge(aligned) {
        return -100;
    }
    let (ptr, handle) = match c.map_physical(a, aligned) {
        Ok(v) => v,
        Err(rc) => {
            c.uncharge(aligned);
            return rc;
        }
    };
    if c.wddm_mode != 0 && c.wddm_adapter != 0 {
        if let Some((_, nonloc_after)) = wddm::query_segments(c.wddm_adapter) {
            if nonloc_after.current_usage as usize > pre_nonlocal + (4 << 20) {
                c.unmap_physical(a, ptr, aligned, handle);
                c.uncharge(aligned);
                return -105;
            }
        }
    }
    *out_ptr = ptr;
    *out_mapped = aligned;
    *out_handle = handle;
    0
}

pub unsafe fn dk_vmm_free(ctx: *mut RawCudaCtx, ptr: *mut c_void, mapped_bytes: usize, handle: u64) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return 0;
    };
    if ptr.is_null() || mapped_bytes == 0 {
        return 0;
    }
    bind(a, c);
    c.unmap_physical(a, ptr, mapped_bytes, handle);
    c.uncharge(mapped_bytes);
    0
}

pub unsafe fn dk_host_alloc_pinned(bytes: usize, out_ptr: *mut *mut c_void) -> i32 {
    let Some(a) = api() else {
        return crate::cpu_stubs::dk_host_alloc_pinned(bytes, out_ptr);
    };
    if out_ptr.is_null() {
        return -1;
    }
    let req = bytes.max(64);
    if host::pinned_bytes().saturating_add(req) > host::pinned_quota_bytes(wddm::mode()) {
        return -106;
    }
    if (a.host_malloc)(out_ptr, req, hip::HOST_MALLOC_PORTABLE) != HIP_SUCCESS || (*out_ptr).is_null() {
        clear_error(a);
        return -1;
    }
    host::pinned_add(req);
    0
}

pub unsafe fn dk_host_free_pinned(ptr: *mut c_void) {
    let Some(a) = api() else {
        return crate::cpu_stubs::dk_host_free_pinned(ptr);
    };
    if !ptr.is_null() {
        // Forget the address before freeing it, so a reuse by another thread keeps its entry.
        host::mapped_portable_remove(ptr);
        (a.host_free)(ptr);
    }
}

pub unsafe fn dk_host_free_pinned_sized(ptr: *mut c_void, bytes: usize) {
    let Some(a) = api() else {
        return crate::cpu_stubs::dk_host_free_pinned_sized(ptr, bytes);
    };
    if !ptr.is_null() {
        (a.host_free)(ptr);
        host::pinned_sub(bytes.max(64));
    }
}

pub unsafe fn dk_host_alloc_huge_unpinned(bytes: usize, out_ptr: *mut *mut c_void, out_mapped: *mut usize) -> i32 {
    if out_ptr.is_null() || out_mapped.is_null() {
        return -1;
    }
    match host::alloc_huge(bytes) {
        Some((p, mapped)) => {
            *out_ptr = p;
            *out_mapped = mapped;
            0
        }
        None => -1,
    }
}

pub unsafe fn dk_host_register_pinned(ptr: *mut c_void, mapped_bytes: usize) -> i32 {
    let Some(a) = api() else { return -1 };
    if ptr.is_null() || mapped_bytes == 0 {
        return -1;
    }
    if host::pinned_bytes() + mapped_bytes > host::pinned_quota_bytes(wddm::mode()) {
        return -106;
    }
    if (a.host_register)(ptr, mapped_bytes, hip::HOST_REGISTER_PORTABLE) != HIP_SUCCESS {
        clear_error(a);
        return -1;
    }
    host::pinned_add(mapped_bytes);
    0
}

pub unsafe fn dk_host_free_huge(ptr: *mut c_void, mapped_bytes: usize, is_registered: i32) {
    if ptr.is_null() || mapped_bytes == 0 {
        return;
    }
    if is_registered != 0 {
        if let Some(a) = api() {
            (a.host_unregister)(ptr);
            clear_error(a);
        }
        host::pinned_sub(mapped_bytes);
    }
    host::free_huge(ptr, mapped_bytes);
}

unsafe fn ensure_stage_ring(a: &HipApi, c: &HipCtx, ring: &mut StageRing) -> bool {
    bind(a, c);
    for s in 0..2 {
        if ring.bufs[s].is_null() {
            if (a.host_malloc)(&mut ring.bufs[s], STAGE_CHUNK_BYTES, hip::HOST_MALLOC_PORTABLE) != HIP_SUCCESS {
                clear_error(a);
                ring.bufs[s] = std::ptr::null_mut();
                return false;
            }
            host::pinned_add(STAGE_CHUNK_BYTES);
        }
        if ring.events[s].is_null()
            && (a.event_create_with_flags)(&mut ring.events[s], hip::EVENT_DISABLE_TIMING) != HIP_SUCCESS
        {
            clear_error(a);
            ring.events[s] = std::ptr::null_mut();
            return false;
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
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    if dst_dev.is_null() || src_unpinned.is_null() {
        return -1;
    }
    let mut ring = c.stage.lock().unwrap_or_else(|e| e.into_inner());
    if !ensure_stage_ring(a, c, &mut ring) {
        return dk_memcpy_h2d_async(dst_dev, src_unpinned, bytes, stream);
    }
    let st = if stream.is_null() { c.dma_stream } else { stream };
    let (mut off, mut slot) = (0usize, 0usize);
    let mut used = [false; 2];
    while off < bytes {
        let n = (bytes - off).min(STAGE_CHUNK_BYTES);
        if used[slot] && (a.event_synchronize)(ring.events[slot]) != HIP_SUCCESS {
            clear_error(a);
            return -2;
        }
        std::ptr::copy_nonoverlapping((src_unpinned as *const u8).add(off), ring.bufs[slot] as *mut u8, n);
        if (a.memcpy_async)(
            (dst_dev as *mut u8).add(off).cast(),
            ring.bufs[slot],
            n,
            hip::MEMCPY_H2D,
            st,
        ) != HIP_SUCCESS
        {
            clear_error(a);
            return -3;
        }
        if (a.event_record)(ring.events[slot], st) != HIP_SUCCESS {
            clear_error(a);
            return -4;
        }
        used[slot] = true;
        off += n;
        slot ^= 1;
    }
    if (a.stream_synchronize)(st) == HIP_SUCCESS {
        0
    } else {
        clear_error(a);
        -5
    }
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
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    if dst_unpinned.is_null() || src_dev.is_null() {
        return -1;
    }
    let mut ring = c.stage.lock().unwrap_or_else(|e| e.into_inner());
    if !ensure_stage_ring(a, c, &mut ring) {
        return dk_memcpy_d2h_async(dst_unpinned, src_dev, bytes, stream);
    }
    let st = if stream.is_null() { c.dma_stream } else { stream };
    let mut prev: Option<(usize, usize, usize)> = None;
    let (mut off, mut slot) = (0usize, 0usize);
    let drain = |ring: &StageRing, (s, o, n): (usize, usize, usize)| -> bool {
        if (a.event_synchronize)(ring.events[s]) != HIP_SUCCESS {
            clear_error(a);
            return false;
        }
        std::ptr::copy_nonoverlapping(ring.bufs[s] as *const u8, (dst_unpinned as *mut u8).add(o), n);
        true
    };
    while off < bytes {
        let n = (bytes - off).min(STAGE_CHUNK_BYTES);
        if (a.memcpy_async)(
            ring.bufs[slot],
            (src_dev as *const u8).add(off).cast(),
            n,
            hip::MEMCPY_D2H,
            st,
        ) != HIP_SUCCESS
        {
            clear_error(a);
            return -2;
        }
        if (a.event_record)(ring.events[slot], st) != HIP_SUCCESS {
            clear_error(a);
            return -3;
        }
        if let Some(p) = prev {
            if !drain(&ring, p) {
                return -4;
            }
        }
        prev = Some((slot, off, n));
        off += n;
        slot ^= 1;
    }
    if let Some(p) = prev {
        if !drain(&ring, p) {
            return -5;
        }
    }
    0
}

unsafe fn memcpy_kind(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    kind: c_int,
    stream: *mut c_void,
    what: &str,
) -> i32 {
    if bytes == 0 {
        return 0;
    }
    let Some(a) = api() else { return -1 };
    let rc = (a.memcpy_async)(dst, src, bytes, kind, stream);
    if rc != HIP_SUCCESS {
        clear_error(a);
        eprintln!("[dinkster-hal] {what}({bytes} B) failed: {}", a.error_string(rc));
        return -1;
    }
    0
}

pub unsafe fn dk_memcpy_h2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32 {
    memcpy_kind(dst, src, bytes, hip::MEMCPY_H2D, stream, "dk_memcpy_h2d_async")
}

pub unsafe fn dk_memcpy_d2h_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32 {
    memcpy_kind(dst, src, bytes, hip::MEMCPY_D2H, stream, "dk_memcpy_d2h_async")
}

pub unsafe fn dk_memcpy_d2d_async(dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void) -> i32 {
    if std::ptr::eq(dst as *const c_void, src) {
        return 0;
    }
    memcpy_kind(dst, src, bytes, hip::MEMCPY_D2D, stream, "dk_memcpy_d2d_async")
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
    let Some(a) = api() else { return -1 };
    let rc = (a.memcpy_2d_async)(
        dst,
        dpitch,
        src,
        spitch,
        width_bytes,
        height_rows,
        hip::MEMCPY_D2D,
        stream,
    );
    if rc == HIP_SUCCESS {
        0
    } else {
        clear_error(a);
        -1
    }
}

fn status(a: &HipApi, rc: hip::HipError) -> i32 {
    if rc == HIP_SUCCESS {
        0
    } else {
        clear_error(a);
        -1
    }
}

pub unsafe fn dk_memset_async(dst: *mut c_void, val: i32, bytes: usize, stream: *mut c_void) -> i32 {
    api().map_or(-1, |a| status(a, (a.memset_async)(dst, val, bytes, stream)))
}

pub unsafe fn dk_stream_sync(stream: *mut c_void) -> i32 {
    api().map_or(-1, |a| status(a, (a.stream_synchronize)(stream)))
}

pub unsafe fn dk_event_create(out_ev: *mut *mut c_void) -> i32 {
    let Some(a) = api() else { return -1 };
    if out_ev.is_null() {
        return -1;
    }
    let mut cur: c_int = -1;
    if (a.get_device)(&mut cur) != HIP_SUCCESS || cur < 0 {
        clear_error(a);
        let _ = (a.set_device)(0);
    }
    status(a, (a.event_create_with_flags)(out_ev, hip::EVENT_DISABLE_TIMING))
}

pub unsafe fn dk_event_destroy(ev: *mut c_void) {
    if let (Some(a), false) = (api(), ev.is_null()) {
        (a.event_destroy)(ev);
    }
}

pub unsafe fn dk_event_record(ev: *mut c_void, stream: *mut c_void) -> i32 {
    api().map_or(-1, |a| status(a, (a.event_record)(ev, stream)))
}

pub unsafe fn dk_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> i32 {
    api().map_or(-1, |a| status(a, (a.stream_wait_event)(stream, ev, 0)))
}

pub unsafe fn dk_event_sync(ev: *mut c_void) -> i32 {
    api().map_or(-1, |a| status(a, (a.event_synchronize)(ev)))
}

pub unsafe fn dk_graph_begin_capture(ctx: *mut RawCudaCtx) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    bind(a, c);
    status(
        a,
        (a.stream_begin_capture)(c.compute_stream, hip::STREAM_CAPTURE_MODE_THREAD_LOCAL),
    )
}

pub unsafe fn dk_graph_end_capture(ctx: *mut RawCudaCtx, out_exec: *mut *mut c_void) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    if out_exec.is_null() {
        return -1;
    }
    bind(a, c);
    let mut graph = std::ptr::null_mut();
    if (a.stream_end_capture)(c.compute_stream, &mut graph) != HIP_SUCCESS || graph.is_null() {
        clear_error(a);
        return -1;
    }
    let mut exec = std::ptr::null_mut();
    let rc = (a.graph_instantiate)(&mut exec, graph, std::ptr::null_mut(), std::ptr::null_mut(), 0);
    (a.graph_destroy)(graph);
    if rc != HIP_SUCCESS || exec.is_null() {
        clear_error(a);
        return -2;
    }
    *out_exec = exec;
    0
}

pub unsafe fn dk_graph_launch(ctx: *mut RawCudaCtx, exec: *mut c_void) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    bind(a, c);
    status(a, (a.graph_launch)(exec, c.compute_stream))
}

pub unsafe fn dk_graph_destroy(exec: *mut c_void) {
    if let (Some(a), false) = (api(), exec.is_null()) {
        (a.graph_exec_destroy)(exec);
    }
}

/// Runs `f` with this context's hipBLASLt state, creating it on first use; `-1` when hipBLASLt is
/// unavailable.
unsafe fn with_gemm(ctx: *mut RawCudaCtx, f: impl FnOnce(&HipCtx, &mut blaslt::Gemm) -> i32) -> i32 {
    let (Some(a), Some(c)) = (api(), ctx_ref(ctx)) else {
        return -1;
    };
    bind(a, c);
    let mut guard = c.gemm.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = blaslt::Gemm::new();
    }
    match guard.as_mut() {
        Some(g) => f(c, g),
        None => -1,
    }
}

pub unsafe fn dk_gemm_prewarm(ctx: *mut RawCudaCtx, m: i64, n: i64, k: i64, dtype_code: i32, has_bias: i32) -> i32 {
    if dtype_code == 4 {
        return -1;
    }
    with_gemm(ctx, |c, g| {
        if !g.prewarm(m, n, k, dtype_code, has_bias != 0, c.workspace_bytes) {
            -1
        } else {
            0
        }
    })
}

/// `C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C (+ bias[N])` for FP32 (0), FP16 (1),
/// BF16 (2) and BF16 inputs with FP32 output (5).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_gemm_float(
    ctx: *mut RawCudaCtx,
    a: *const c_void,
    b: *const c_void,
    bias: *const c_void,
    c_out: *mut c_void,
    m: i64,
    n: i64,
    k: i64,
    dtype_code: i32,
    alpha: f32,
    beta: f32,
) -> i32 {
    if !matches!(dtype_code, 0 | 1 | 2 | 5) {
        return -1;
    }
    with_gemm(ctx, |c, g| {
        g.matmul(
            a,
            b,
            bias,
            None,
            c_out,
            m,
            n,
            k,
            dtype_code,
            &alpha as *const f32 as *const c_void,
            &beta as *const f32 as *const c_void,
            c.workspace,
            c.workspace_bytes,
            c.compute_stream,
        )
    })
}

/// `C_i32[M, N] = A_i8[M, K] @ B_i8[N, K]^T`.
pub unsafe fn dk_gemm_s8_s32(ctx: *mut RawCudaCtx, a: *const i8, b: *const i8, c_out: *mut i32, m: i64, n: i64, k: i64) -> i32 {
    let (alpha, beta) = (1i32, 0i32);
    with_gemm(ctx, |c, g| {
        g.matmul(
            a as *const c_void,
            b as *const c_void,
            std::ptr::null(),
            None,
            c_out as *mut c_void,
            m,
            n,
            k,
            3,
            &alpha as *const i32 as *const c_void,
            &beta as *const i32 as *const c_void,
            c.workspace,
            c.workspace_bytes,
            c.compute_stream,
        )
    })
}

/// Declines direct hipBLASLt FP8 GEMM (`-1`) so callers use exact `dk_fp8_dequant_tile` +
/// `hipBLASLt` BF16 WMMA/MFMA. hipBLASLt (ROCm 10.2, gfx1201) reads the FP8 A / B scale
/// pointers as `[N]` / `[M]` vectors even with `HIPBLASLT_MATMUL_DESC_{A,B}_SCALE_MODE` set to
/// `SCALAR_32F`, so it would read this contract's single device scales past their end; and
/// its FP8 kernels there run no faster than BF16, so dequantizing loses little.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_gemm_fp8_bf16(
    _ctx: *mut RawCudaCtx,
    _a: *const c_void,
    _b: *const c_void,
    _scale_a: *const f32,
    _scale_b: *const f32,
    _bias: *const c_void,
    _c_out: *mut c_void,
    _m: i64,
    _n: i64,
    _k: i64,
    _alpha: f32,
    _beta: f32,
) -> i32 {
    -1
}
