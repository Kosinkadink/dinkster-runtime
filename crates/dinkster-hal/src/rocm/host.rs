//! Host RAM telemetry, the process-wide pinned-memory quota, unified-memory headroom, and
//! anonymous huge-page host buffers used by the HIP backend.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Bytes of page-locked host memory currently held through HIP (`hipHostMalloc` + `hipHostRegister`).
pub static PINNED_HOST_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Largest WDDM NonLocal budget seen, used to cap the pinned quota under WDDM.
pub static WDDM_NONLOCAL_BUDGET_HINT: AtomicUsize = AtomicUsize::new(0);

pub fn pinned_add(bytes: usize) {
    PINNED_HOST_BYTES.fetch_add(bytes, Ordering::Relaxed);
}

pub fn pinned_sub(bytes: usize) {
    let mut prev = PINNED_HOST_BYTES.load(Ordering::Relaxed);
    while let Err(cur) =
        PINNED_HOST_BYTES.compare_exchange_weak(prev, prev.saturating_sub(bytes), Ordering::Relaxed, Ordering::Relaxed)
    {
        prev = cur;
    }
}

/// Sizes of mapped portable buffers by host address. Their owners free them through the unsized
/// `dk_host_free_pinned`, so the size needed to release their pinned accounting is kept here.
static MAPPED_PORTABLE: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

pub fn mapped_portable_add(ptr: *mut c_void, bytes: usize) {
    MAPPED_PORTABLE.lock().unwrap_or_else(|e| e.into_inner()).insert(ptr as usize, bytes);
    pinned_add(bytes);
}

/// Releases the pinned accounting of a mapped portable buffer; other pointers are ignored.
pub fn mapped_portable_remove(ptr: *mut c_void) {
    let removed = MAPPED_PORTABLE.lock().unwrap_or_else(|e| e.into_inner()).remove(&(ptr as usize));
    if let Some(bytes) = removed {
        pinned_sub(bytes);
    }
}

pub fn pinned_bytes() -> usize {
    PINNED_HOST_BYTES.load(Ordering::Relaxed)
}

fn env_mib(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map(|v| v << 20)
}

/// `(total_bytes, available_bytes)` of physical host RAM, honoring `DK_INTEGRATED_RAM_CAP_MIB`.
pub fn os_host_ram() -> (usize, usize) {
    let (mut total, mut avail) = raw_os_host_ram();
    if let Some(cap) = env_mib("DK_INTEGRATED_RAM_CAP_MIB") {
        if avail == 0 || cap < avail {
            avail = cap;
        }
        if total == 0 || cap < total {
            total = cap;
        }
    }
    (total, avail)
}

#[cfg(target_os = "linux")]
fn raw_os_host_ram() -> (usize, usize) {
    let (mut total, mut avail) = (0usize, 0usize);
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            let parse = |rest: &str| {
                rest.split_whitespace()
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|kb| kb.saturating_mul(1024))
            };
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                total = parse(rest).unwrap_or(0);
            } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                avail = parse(rest).unwrap_or(0);
            }
        }
    }
    (total, avail)
}

#[cfg(windows)]
fn raw_os_host_ram() -> (usize, usize) {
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
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    unsafe {
        let mut ms = std::mem::zeroed::<MemoryStatusEx>();
        ms.dw_length = std::mem::size_of::<MemoryStatusEx>() as u32;
        if GlobalMemoryStatusEx(&mut ms) != 0 {
            return (ms.ull_total_phys as usize, ms.ull_avail_phys as usize);
        }
    }
    (0, 0)
}

#[cfg(not(any(target_os = "linux", windows)))]
fn raw_os_host_ram() -> (usize, usize) {
    (0, 0)
}

/// Bulk pinned-memory ceiling: `DK_MAX_PINNED_HOST_MIB`, else 35% of RAM (and 45% of the WDDM
/// NonLocal budget) under WDDM, else 75% of RAM on bare-metal Linux.
pub fn pinned_quota_bytes(wddm_mode: i32) -> usize {
    if let Some(b) = env_mib("DK_MAX_PINNED_HOST_MIB") {
        return b;
    }
    let (total, _) = os_host_ram();
    if total == 0 {
        return 16 << 30;
    }
    if wddm_mode != 0 {
        let mut quota = (total / 100) * 35;
        let hint = WDDM_NONLOCAL_BUDGET_HINT.load(Ordering::Relaxed);
        if hint > 0 {
            let nl_cap = (hint / 100) * 45;
            if nl_cap > 0 && nl_cap < quota {
                quota = nl_cap;
            }
        }
        return quota.max(128 << 20);
    }
    (total / 4) * 3
}

/// OS RAM reserve for unified-memory devices: 4 GiB on Linux, `clamp(total / 16, 2 GiB, 8 GiB)`
/// elsewhere (`max(total / 16, 512 MiB)` below 16 GiB of RAM).
pub fn unified_reserve_bytes(total: usize) -> usize {
    if cfg!(target_os = "linux") {
        return 4 << 30;
    }
    let sixteenth = total / 16;
    if total >= (16 << 30) {
        sixteenth.clamp(2 << 30, 8 << 30)
    } else {
        sixteenth.max(512 << 20)
    }
}

/// Bytes a unified-memory GPU may still take without pressuring the OS: `MemAvailable` minus the
/// reserve, further limited on Linux by the free GPU translation table (`mem_info_gtt_*`).
pub fn unified_safe_avail_bytes(gtt: Option<(usize, usize)>) -> usize {
    let (total, avail) = os_host_ram();
    if avail == 0 {
        return 0;
    }
    let mut safe = avail.saturating_sub(unified_reserve_bytes(total));
    if let Some((gtt_total, gtt_used)) = gtt {
        if gtt_total > 0 {
            safe = safe.min(gtt_total.saturating_sub(gtt_used));
        }
    }
    safe
}

/// amdgpu sysfs memory counters for one PCI device (`/sys/bus/pci/devices/<bdf>/mem_info_*`).
#[derive(Debug, Clone)]
pub struct AmdgpuSysfs {
    dir: PathBuf,
}

impl AmdgpuSysfs {
    /// Locates the counters for a PCI bus id such as `0000:43:00.0`.
    pub fn for_pci_bus_id(bus_id: &str) -> Option<Self> {
        let dir = PathBuf::from("/sys/bus/pci/devices").join(bus_id.trim().to_ascii_lowercase());
        dir.join("mem_info_vram_total").exists().then_some(Self { dir })
    }

    fn read(&self, name: &str) -> Option<usize> {
        std::fs::read_to_string(self.dir.join(name)).ok()?.trim().parse().ok()
    }

    /// `(total, used)` VRAM bytes across every process on the device.
    pub fn vram(&self) -> Option<(usize, usize)> {
        Some((self.read("mem_info_vram_total")?, self.read("mem_info_vram_used")?))
    }

    /// `(total, used)` GTT (system memory mapped for the GPU) bytes.
    pub fn gtt(&self) -> Option<(usize, usize)> {
        Some((self.read("mem_info_gtt_total")?, self.read("mem_info_gtt_used")?))
    }
}

#[cfg(unix)]
mod vm {
    use std::ffi::{c_int, c_void};
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, off: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
        #[cfg(target_os = "linux")]
        pub fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
    }
    pub const PROT_READ_WRITE: c_int = 0x1 | 0x2;
    #[cfg(target_os = "linux")]
    pub const MAP_PRIVATE_ANONYMOUS: c_int = 0x02 | 0x20;
    #[cfg(not(target_os = "linux"))]
    pub const MAP_PRIVATE_ANONYMOUS: c_int = 0x0002 | 0x1000;
    #[cfg(target_os = "linux")]
    pub const MADV_HUGEPAGE: c_int = 14;
}

#[cfg(windows)]
mod vm {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        pub fn VirtualAlloc(addr: *mut c_void, size: usize, alloc_type: u32, protect: u32) -> *mut c_void;
        pub fn VirtualFree(addr: *mut c_void, size: usize, free_type: u32) -> i32;
    }
    pub const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
}

/// Reserves a 2 MiB-aligned anonymous host region (`MADV_HUGEPAGE` on Linux) without pinning it.
/// Returns `(ptr, mapped_bytes)`.
pub fn alloc_huge(bytes: usize) -> Option<(*mut c_void, usize)> {
    let mapped = (bytes.max(4096) + (2 << 20) - 1) & !((2usize << 20) - 1);
    #[cfg(unix)]
    unsafe {
        let p = vm::mmap(
            std::ptr::null_mut(),
            mapped,
            vm::PROT_READ_WRITE,
            vm::MAP_PRIVATE_ANONYMOUS,
            -1,
            0,
        );
        if p.is_null() || p as isize == -1 {
            return None;
        }
        #[cfg(target_os = "linux")]
        vm::madvise(p, mapped, vm::MADV_HUGEPAGE);
        Some((p, mapped))
    }
    #[cfg(windows)]
    unsafe {
        let p = vm::VirtualAlloc(std::ptr::null_mut(), mapped, vm::MEM_COMMIT_RESERVE, vm::PAGE_READWRITE);
        (!p.is_null()).then_some((p, mapped))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = mapped;
        None
    }
}

/// Releases a region from `alloc_huge`.
///
/// # Safety
/// `ptr` / `mapped` must come from `alloc_huge` and not be used afterwards.
pub unsafe fn free_huge(ptr: *mut c_void, mapped: usize) {
    #[cfg(unix)]
    {
        vm::munmap(ptr, mapped);
    }
    #[cfg(windows)]
    {
        let _ = mapped;
        vm::VirtualFree(ptr, 0, vm::MEM_RELEASE);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (ptr, mapped);
    }
}
