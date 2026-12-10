//! Memory ledger shared by every process that uses the same GPUs and host RAM.
//!
//! Each attached process owns one slot and stores only its own absolute byte counts there, so no
//! two processes ever write the same counter. A reader sums the live slots. A slot whose owner
//! died without releasing it (SIGKILL, OOM killer) is found by comparing the recorded process
//! start time with the operating system's, and is zeroed by whichever process scans next.
//!
//! The ledger lives in process-local memory until `attach_shm` (or `DK_MEMORY_LEDGER_SHM` at
//! first use) points it at a named shared mapping.

use anyhow::{bail, Result};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, Once, OnceLock};
use std::time::Instant;

pub const DK_LEDGER_MAGIC: u64 = 0x444b_4d45_4d4c_4447; // "DKMEMLDG"
pub const DK_LEDGER_VERSION: u32 = 4;
pub const DK_MAX_LEDGER_DEVICES: usize = 16;
pub const DK_MAX_LEDGER_PROCS: usize = 32;
pub const DK_LEDGER_BYTES: usize = 16384;
pub const DK_LEDGER_SHM_ENV: &str = "DK_MEMORY_LEDGER_SHM";

/// `pci_bdf` of a device that has no PCI address; such a device is keyed by `hw_uuid`.
pub const DK_PCI_BDF_NONE: u32 = 0xFFFF_FFFF;

/// A slot whose counters are being zeroed after its owner died. Never a real process ID here:
/// Linux and macOS cap PIDs far below it and Windows PIDs are multiples of four.
const PID_REAPING: u32 = u32::MAX;
/// How old the last dead-owner scan may be before a sum runs another one. A scan costs about
/// 15 microseconds per live peer on Linux, so even 31 peers read back to back cost under 1% of
/// one core, and a killed process is noticed well inside a quarter of a second.
const LIVENESS_MAX_AGE_MS: u64 = 50;

const DEV_FREE: u32 = 0;
const DEV_WRITING: u32 = 1;
const DEV_READY: u32 = 2;

#[repr(C, align(64))]
pub struct DkLedgerHeader {
    pub magic: AtomicU64,
    pub version: AtomicU32,
    pub num_registered_devices: AtomicU32,
    pub reclaim_epoch: AtomicU64,
    pub reclaim_ack_count: AtomicU64,
    /// Bits 0..15 select devices, bit 30 asks for pinned host memory, bit 31 for host RAM.
    pub reclaim_dev_mask: AtomicU32,
    pub _pad0: u32,
    /// Bytes of the current request that no process has yet taken on. A process takes a share by
    /// swapping these to zero and adds back what it could not free.
    pub reclaim_need_ram_bytes: AtomicU64,
    pub reclaim_need_vram_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],
    /// Counts requests. A request may wake its peers several times; each peer frees memory for
    /// it at most once.
    pub reclaim_request_id: AtomicU64,
    /// The process that made the current request; its own listener leaves the request to others.
    pub reclaim_requester_pid: AtomicU32,
    pub _pad1: u32,
    /// Counts the times any process went from idle to busy.
    pub busy_starts: AtomicU64,
    pub _reserved: [u8; 312],
}

#[repr(C, align(64))]
pub struct DkPhysicalDeviceIdentity {
    pub claimed: AtomicU32,
    pub pci_bdf: AtomicU32,
    pub hw_uuid: [AtomicU64; 2],
    pub _reserved: [u8; 40],
}

#[repr(C, align(64))]
pub struct DkProcessMemorySlot {
    pub pid: AtomicU32,
    /// 1 between steps or requests, 0 during a load or forward.
    pub worker_idle: AtomicU32,
    /// Linux `/proc/<pid>/stat` field 22, Windows creation `FILETIME`, macOS start time in microseconds.
    pub proc_start_id: AtomicU64,
    pub ack_epoch: AtomicU64,
    pub rust_pinned_bytes: AtomicU64,
    pub ext_pinned_bytes: AtomicU64,
    pub rust_parked_bytes: AtomicU64,
    pub ext_host_model_bytes: AtomicU64,
    pub _pad0: u64,
    pub rust_vram_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],
    pub ext_vram_alloc_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],
    pub ext_vram_reserved_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],
}

#[repr(C, align(64))]
pub struct DkUnifiedMemoryLedger {
    pub header: DkLedgerHeader,
    pub devices: [DkPhysicalDeviceIdentity; DK_MAX_LEDGER_DEVICES],
    pub slots: [DkProcessMemorySlot; DK_MAX_LEDGER_PROCS],
    pub _tail_pad: [u8; 512],
}

const _: () = assert!(std::mem::size_of::<DkLedgerHeader>() == 512);
const _: () = assert!(std::mem::size_of::<DkPhysicalDeviceIdentity>() == 64);
const _: () = assert!(std::mem::size_of::<DkProcessMemorySlot>() == 448);
const _: () = assert!(std::mem::size_of::<DkUnifiedMemoryLedger>() == DK_LEDGER_BYTES);

/// Sum over every live slot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LedgerTotals {
    pub attached_procs: u32,
    /// Page-locked host bytes: Rust pinned buffers plus what external runtimes reported.
    pub pinned_bytes: u64,
    pub parked_bytes: u64,
    pub ext_host_model_bytes: u64,
    /// Device bytes per ledger device index: Rust allocations plus external reserved bytes.
    pub vram_bytes: [u64; DK_MAX_LEDGER_DEVICES],
}

// SAFETY: an all-zero ledger is a valid, empty one (atomics, integers and byte arrays only).
static LOCAL_LEDGER: DkUnifiedMemoryLedger = unsafe { std::mem::zeroed() };
static ACTIVE: AtomicPtr<DkUnifiedMemoryLedger> =
    AtomicPtr::new(&LOCAL_LEDGER as *const _ as *mut _);
static MY_SLOT: AtomicUsize = AtomicUsize::new(usize::MAX);
static ATTACH_LOCK: Mutex<()> = Mutex::new(());
static LAST_SCAN_MS: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    // +1 so that 0 means "never scanned".
    BASE.get_or_init(Instant::now).elapsed().as_millis() as u64 + 1
}

fn ledger() -> &'static DkUnifiedMemoryLedger {
    static ENV_ATTACH: Once = Once::new();
    ENV_ATTACH.call_once(|| {
        if let Ok(name) = std::env::var(DK_LEDGER_SHM_ENV) {
            if !name.is_empty() {
                if let Err(e) = attach_shm(&name) {
                    eprintln!("dinkster-hal: {DK_LEDGER_SHM_ENV}={name} not attached, memory accounting stays process-local: {e:#}");
                }
            }
        }
    });
    // SAFETY: ACTIVE always points at LOCAL_LEDGER or at a mapping that is never unmapped.
    unsafe { &*ACTIVE.load(Ordering::Acquire) }
}

fn claim_slot(l: &DkUnifiedMemoryLedger) -> Option<usize> {
    let pid = std::process::id();
    let start = os::proc_start_id(pid).unwrap_or(0);
    for (i, s) in l.slots.iter().enumerate() {
        if s.pid
            .compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            s.proc_start_id.store(start, Ordering::Release);
            return Some(i);
        }
    }
    None
}

fn my_slot() -> Option<&'static DkProcessMemorySlot> {
    ledger();
    let mut i = MY_SLOT.load(Ordering::Acquire);
    if i == usize::MAX {
        let _g = ATTACH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        i = MY_SLOT.load(Ordering::Acquire);
        if i == usize::MAX {
            // SAFETY: as in `ledger`; the lock keeps `attach_shm` from swapping it meanwhile.
            i = claim_slot(unsafe { &*ACTIVE.load(Ordering::Acquire) })?;
            MY_SLOT.store(i, Ordering::Release);
        }
    }
    // SAFETY: as in `ledger`; a concurrent `attach_shm` copies this process's counters across.
    Some(unsafe { &(*ACTIVE.load(Ordering::Acquire)).slots[i] })
}

fn zero_slot_counters(s: &DkProcessMemorySlot) {
    s.worker_idle.store(0, Ordering::Relaxed);
    s.ack_epoch.store(0, Ordering::Relaxed);
    s.rust_pinned_bytes.store(0, Ordering::Relaxed);
    s.ext_pinned_bytes.store(0, Ordering::Relaxed);
    s.rust_parked_bytes.store(0, Ordering::Relaxed);
    s.ext_host_model_bytes.store(0, Ordering::Relaxed);
    for g in 0..DK_MAX_LEDGER_DEVICES {
        s.rust_vram_bytes[g].store(0, Ordering::Relaxed);
        s.ext_vram_alloc_bytes[g].store(0, Ordering::Relaxed);
        s.ext_vram_reserved_bytes[g].store(0, Ordering::Relaxed);
    }
}

fn copy_slot_counters(from: &DkProcessMemorySlot, to: &DkProcessMemorySlot) {
    let cp = |a: &AtomicU64, b: &AtomicU64| b.store(a.load(Ordering::Relaxed), Ordering::Relaxed);
    to.worker_idle
        .store(from.worker_idle.load(Ordering::Relaxed), Ordering::Relaxed);
    cp(&from.rust_pinned_bytes, &to.rust_pinned_bytes);
    cp(&from.ext_pinned_bytes, &to.ext_pinned_bytes);
    cp(&from.rust_parked_bytes, &to.rust_parked_bytes);
    cp(&from.ext_host_model_bytes, &to.ext_host_model_bytes);
    for g in 0..DK_MAX_LEDGER_DEVICES {
        cp(&from.rust_vram_bytes[g], &to.rust_vram_bytes[g]);
        cp(&from.ext_vram_alloc_bytes[g], &to.ext_vram_alloc_bytes[g]);
        cp(
            &from.ext_vram_reserved_bytes[g],
            &to.ext_vram_reserved_bytes[g],
        );
    }
}

fn release_slot(s: &DkProcessMemorySlot) {
    let pid = std::process::id();
    if s.pid
        .compare_exchange(pid, PID_REAPING, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        zero_slot_counters(s);
        s.proc_start_id.store(0, Ordering::Release);
        s.pid.store(0, Ordering::Release);
    }
}

extern "C" fn release_at_exit() {
    let i = MY_SLOT.swap(usize::MAX, Ordering::AcqRel);
    if i != usize::MAX {
        // SAFETY: as in `ledger`.
        release_slot(unsafe { &(*ACTIVE.load(Ordering::Acquire)).slots[i] });
    }
}

/// Points this process at the shared ledger `name` (`/dk_mem_<id>`; on Windows the leading `/`
/// becomes `Local\`), creating it when absent, and moves this process's counters into a slot
/// there. Fails, leaving accounting process-local, when the mapping cannot be opened, belongs to
/// another layout version, or already holds `DK_MAX_LEDGER_PROCS` live processes.
pub fn attach_shm(name: &str) -> Result<()> {
    let _g = ATTACH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let shared = os::map_shared(name)?;
    // SAFETY: `map_shared` returned a live, zero-initialised or already valid 16 KiB mapping.
    let l: &'static DkUnifiedMemoryLedger = unsafe { &*shared };
    let h = &l.header;
    if h.magic.load(Ordering::Acquire) == 0 {
        // Every creator stores the same version before publishing the magic.
        h.version.store(DK_LEDGER_VERSION, Ordering::Release);
        let _ = h
            .magic
            .compare_exchange(0, DK_LEDGER_MAGIC, Ordering::AcqRel, Ordering::Acquire);
    }
    let (magic, version) = (
        h.magic.load(Ordering::Acquire),
        h.version.load(Ordering::Acquire),
    );
    if magic != DK_LEDGER_MAGIC || version != DK_LEDGER_VERSION {
        bail!("shared ledger '{name}' has magic {magic:#x} version {version}, expected version {DK_LEDGER_VERSION}");
    }
    let old = ACTIVE.load(Ordering::Acquire);
    if std::ptr::eq(old, shared) {
        return Ok(());
    }
    let mut slot = claim_slot(l);
    if slot.is_none() {
        reap_dead_slots_in(l);
        slot = claim_slot(l);
    }
    let Some(slot) = slot else {
        bail!("shared ledger '{name}' already holds {DK_MAX_LEDGER_PROCS} live processes");
    };
    let old_slot = MY_SLOT.load(Ordering::Acquire);
    if old_slot != usize::MAX {
        // SAFETY: as in `ledger`.
        let from = unsafe { &(*old).slots[old_slot] };
        copy_slot_counters(from, &l.slots[slot]);
        MY_SLOT.store(slot, Ordering::Release);
        ACTIVE.store(shared, Ordering::Release);
        release_slot(from);
    } else {
        MY_SLOT.store(slot, Ordering::Release);
        ACTIVE.store(shared, Ordering::Release);
    }
    *ACTIVE_SHM_NAME.lock().unwrap_or_else(|p| p.into_inner()) = Some(name.to_string());
    spawn_reclaim_listener(l, slot, name.to_string());
    static AT_EXIT: Once = Once::new();
    AT_EXIT.call_once(|| unsafe {
        os::atexit(release_at_exit);
    });
    Ok(())
}

/// Removes the name of a shared ledger so the next `attach_shm` creates a fresh one. Processes
/// already attached keep their mapping. A no-op on Windows, where the mapping disappears with
/// its last handle.
pub fn unlink_shm(name: &str) {
    os::unlink_shared(name);
}

/// Releases this process's slot now instead of at exit.
pub fn detach() {
    release_at_exit();
}

/// Zeroes every slot whose owner no longer exists and returns how many it released.
pub fn reap_dead_slots() -> usize {
    reap_dead_slots_in(ledger())
}

fn reap_dead_slots_in(l: &DkUnifiedMemoryLedger) -> usize {
    LAST_SCAN_MS.store(now_ms(), Ordering::Relaxed);
    let me = std::process::id();
    let mut reaped = 0;
    for s in l.slots.iter() {
        let pid = s.pid.load(Ordering::Acquire);
        if pid == 0 || pid == me || pid == PID_REAPING {
            continue;
        }
        let recorded = s.proc_start_id.load(Ordering::Acquire);
        let dead = match os::proc_start_id(pid) {
            None => true,
            // A recorded 0 is an owner between claiming the slot and writing its start time.
            Some(actual) => recorded != 0 && actual != recorded,
        };
        if dead
            && s.pid
                .compare_exchange(pid, PID_REAPING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            zero_slot_counters(s);
            s.proc_start_id.store(0, Ordering::Release);
            s.pid.store(0, Ordering::Release);
            reaped += 1;
        }
    }
    reaped
}

fn reap_if_stale(l: &DkUnifiedMemoryLedger) {
    let last = LAST_SCAN_MS.load(Ordering::Relaxed);
    if last == 0 || now_ms().saturating_sub(last) > LIVENESS_MAX_AGE_MS {
        reap_dead_slots_in(l);
    }
}

fn sum(l: &DkUnifiedMemoryLedger, skip_pid: u32) -> LedgerTotals {
    let mut t = LedgerTotals::default();
    for s in l.slots.iter() {
        let pid = s.pid.load(Ordering::Acquire);
        if pid == 0 || pid == PID_REAPING || pid == skip_pid {
            continue;
        }
        t.attached_procs += 1;
        t.pinned_bytes += s.rust_pinned_bytes.load(Ordering::Relaxed)
            + s.ext_pinned_bytes.load(Ordering::Relaxed);
        t.parked_bytes += s.rust_parked_bytes.load(Ordering::Relaxed);
        t.ext_host_model_bytes += s.ext_host_model_bytes.load(Ordering::Relaxed);
        for g in 0..DK_MAX_LEDGER_DEVICES {
            t.vram_bytes[g] += s.rust_vram_bytes[g].load(Ordering::Relaxed)
                + s.ext_vram_reserved_bytes[g].load(Ordering::Relaxed);
        }
    }
    t
}

/// Totals over every live process, after a dead-owner scan when the last one is over 50 ms old.
pub fn totals() -> LedgerTotals {
    let l = ledger();
    reap_if_stale(l);
    sum(l, 0)
}

/// Totals over every live process except this one.
pub fn peer_totals() -> LedgerTotals {
    let l = ledger();
    reap_if_stale(l);
    sum(l, std::process::id())
}

/// Page-locked host bytes held by every live process.
pub fn total_pinned_bytes() -> u64 {
    totals().pinned_bytes
}

/// Page-locked host bytes held by other live processes, after an unconditional dead-owner scan.
/// A caller about to refuse an allocation uses this, so bytes of a crashed process never cause
/// the refusal.
pub fn peer_pinned_bytes_fresh() -> u64 {
    let l = ledger();
    reap_dead_slots_in(l);
    sum(l, std::process::id()).pinned_bytes
}

pub fn set_rust_pinned_bytes(bytes: u64) {
    if let Some(s) = my_slot() {
        s.rust_pinned_bytes.store(bytes, Ordering::Relaxed);
    }
}

pub fn set_rust_parked_bytes(bytes: u64) {
    if let Some(s) = my_slot() {
        s.rust_parked_bytes.store(bytes, Ordering::Relaxed);
    }
}

pub fn set_rust_vram_bytes(dev_idx: usize, bytes: u64) {
    if let (Some(s), true) = (my_slot(), dev_idx < DK_MAX_LEDGER_DEVICES) {
        s.rust_vram_bytes[dev_idx].store(bytes, Ordering::Relaxed);
    }
}

pub fn set_worker_idle(idle: bool) {
    if let Some(s) = my_slot() {
        let was_idle = s.worker_idle.swap(idle as u32, Ordering::AcqRel) != 0;
        if was_idle && !idle {
            ledger().header.busy_starts.fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// How many times a process on the ledger has gone from idle to busy. Unchanged between two
/// readings means no process started a load, step or request in between.
pub fn busy_starts() -> u64 {
    ledger().header.busy_starts.load(Ordering::Acquire)
}

/// Stores what a runtime outside the Rust engines (PyTorch) holds in this process. `dev_idx` of
/// `None` reports host memory only.
pub fn report_external(
    dev_idx: Option<usize>,
    vram_alloc: u64,
    vram_reserved: u64,
    host_pinned: u64,
    host_models: u64,
) {
    let Some(s) = my_slot() else { return };
    if let Some(g) = dev_idx.filter(|g| *g < DK_MAX_LEDGER_DEVICES) {
        s.ext_vram_alloc_bytes[g].store(vram_alloc, Ordering::Relaxed);
        s.ext_vram_reserved_bytes[g].store(vram_reserved, Ordering::Relaxed);
    }
    s.ext_pinned_bytes.store(host_pinned, Ordering::Relaxed);
    s.ext_host_model_bytes.store(host_models, Ordering::Relaxed);
}

/// Ledger index, plus one, of the card each backend enumerates under each local ordinal in this
/// process; 0 while unknown.
static LOCAL_DEVICE_INDEX: [[AtomicU32; DK_MAX_LEDGER_DEVICES]; 6] =
    [const { [const { AtomicU32::new(0) }; DK_MAX_LEDGER_DEVICES] }; 6];

/// Records that `kind` enumerates the card with ledger index `dev_idx` as `local_ordinal` here.
pub fn note_local_device(kind: crate::BackendKind, local_ordinal: usize, dev_idx: usize) {
    if let Some(e) = LOCAL_DEVICE_INDEX[kind as usize].get(local_ordinal) {
        e.store(dev_idx as u32 + 1, Ordering::Release);
    }
}

/// Ledger index of the card that `kind` enumerates as `local_ordinal` in this process. A CUDA
/// ordinal is resolved through the driver on first use, with no context created; other backends
/// are known once a backend object exists on that ordinal.
pub fn device_index_for(kind: crate::BackendKind, local_ordinal: usize) -> Option<usize> {
    let cached = LOCAL_DEVICE_INDEX[kind as usize]
        .get(local_ordinal)?
        .load(Ordering::Acquire);
    if cached != 0 {
        return Some(cached as usize - 1);
    }
    #[cfg(dk_has_cuda_hal)]
    if kind == crate::BackendKind::Cuda {
        extern "C" {
            fn dk_cuda_ordinal_pci_bus_id(
                ordinal: i32,
                out: *mut std::ffi::c_char,
                len: i32,
            ) -> i32;
        }
        let mut pci = [0 as std::ffi::c_char; 32];
        if unsafe { dk_cuda_ordinal_pci_bus_id(local_ordinal as i32, pci.as_mut_ptr(), 32) } == 0 {
            let bdf = unsafe { std::ffi::CStr::from_ptr(pci.as_ptr()) }
                .to_str()
                .ok()
                .and_then(parse_pci_bus_id)?;
            let idx = register_device(bdf, [0; 16])?;
            note_local_device(kind, local_ordinal, idx);
            return Some(idx);
        }
    }
    None
}

/// Connects the CUDA HAL's page-locked byte count to the ledger: every change is stored in this
/// process's slot, and the pinned quota check adds what other live processes hold.
#[cfg(dk_has_cuda_hal)]
pub(crate) fn ensure_cuda_pinned_hooks() {
    extern "C" {
        fn dk_cuda_set_pinned_ledger_hooks(
            peer: Option<extern "C" fn() -> u64>,
            publish: Option<extern "C" fn(u64)>,
        );
    }
    extern "C" fn publish(bytes: u64) {
        set_rust_pinned_bytes(bytes);
    }
    static HOOKS: Once = Once::new();
    HOOKS.call_once(|| unsafe {
        dk_cuda_set_pinned_ledger_hooks(Some(peer_pinned_bytes_fresh_c), Some(publish));
    });
}

/// Starts counting the device bytes of a freshly initialised CUDA context in this process's
/// slot, under the ledger index of the physical card it runs on. The context withdraws its
/// bytes when it is destroyed. Several contexts on one card add up.
#[cfg(dk_has_cuda_hal)]
pub(crate) fn bind_cuda_context(raw: *mut crate::RawCudaCtx, local_ordinal: usize) {
    use std::sync::atomic::AtomicI64;
    extern "C" {
        fn dk_cuda_set_vram_ledger_hook(publish: Option<extern "C" fn(i32, i64)>);
        fn dk_cuda_device_identity(
            ctx: *mut crate::RawCudaCtx,
            out_pci: *mut std::ffi::c_char,
            pci_len: i32,
            out_uuid: *mut u8,
        ) -> i32;
        fn dk_cuda_set_ledger_device(ctx: *mut crate::RawCudaCtx, dev_idx: i32);
    }
    static DEV_BYTES: [AtomicI64; DK_MAX_LEDGER_DEVICES] =
        [const { AtomicI64::new(0) }; DK_MAX_LEDGER_DEVICES];
    static PUBLISH_LOCK: Mutex<()> = Mutex::new(());
    extern "C" fn publish(dev_idx: i32, delta: i64) {
        let Some(total) = DEV_BYTES.get(dev_idx as usize) else {
            return;
        };
        // Add and store under one lock so the last store always carries the latest total.
        let _g = PUBLISH_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let now = total.fetch_add(delta, Ordering::Relaxed) + delta;
        set_rust_vram_bytes(dev_idx as usize, now.max(0) as u64);
    }
    static HOOK: Once = Once::new();
    HOOK.call_once(|| unsafe { dk_cuda_set_vram_ledger_hook(Some(publish)) });
    let mut pci = [0 as std::ffi::c_char; 32];
    let mut uuid = [0u8; 16];
    let rc = unsafe {
        dk_cuda_device_identity(raw, pci.as_mut_ptr(), pci.len() as i32, uuid.as_mut_ptr())
    };
    let bdf = (rc == 0)
        .then(|| {
            unsafe { std::ffi::CStr::from_ptr(pci.as_ptr()) }
                .to_str()
                .ok()
        })
        .flatten()
        .and_then(parse_pci_bus_id);
    let idx = match (rc, bdf) {
        (0, Some(bdf)) => register_device(bdf, uuid),
        (1, _) => register_device(DK_PCI_BDF_NONE, uuid),
        _ => None,
    };
    if let Some(idx) = idx {
        note_local_device(crate::BackendKind::Cuda, local_ordinal, idx);
        unsafe { dk_cuda_set_ledger_device(raw, idx as i32) };
    }
}

#[cfg(dk_has_cuda_hal)]
extern "C" fn peer_pinned_bytes_fresh_c() -> u64 {
    peer_pinned_bytes_fresh()
}

/// What a process short of memory asks every process on the ledger to give back.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReclaimRequest {
    /// Device bytes wanted, per ledger device index.
    pub need_vram_bytes: [u64; DK_MAX_LEDGER_DEVICES],
    pub need_ram_bytes: u64,
    /// Also release cached page-locked host memory.
    pub trim_pinned: bool,
}

/// How a cross-process reclaim request ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PeerReclaimOutcome {
    /// Idle peers that had answered when the wait ended.
    pub acked_idle_peers: u32,
    /// Idle peers that had not.
    pub pending_idle_peers: u32,
    pub timed_out: bool,
}

/// Frees what it can of a request and returns the bytes it believes it freed.
pub type Reclaimer = std::sync::Arc<dyn Fn(&ReclaimRequest) -> u64 + Send + Sync>;

struct RegisteredReclaimer {
    id: u64,
    external: bool,
    run: Reclaimer,
}

static RECLAIMERS: Mutex<Vec<RegisteredReclaimer>> = Mutex::new(Vec::new());
static NEXT_RECLAIMER_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static IN_RECLAIM: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Registers a reclaimer for this process and returns its handle for `unregister_reclaimer`.
/// `external` marks the reclaimer of a runtime outside the Rust engines; it is skipped when
/// that runtime itself is the one asking.
pub fn register_reclaimer(external: bool, run: Reclaimer) -> u64 {
    let id = NEXT_RECLAIMER_ID.fetch_add(1, Ordering::Relaxed);
    RECLAIMERS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push(RegisteredReclaimer { id, external, run });
    id
}

pub fn unregister_reclaimer(id: u64) {
    RECLAIMERS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .retain(|r| r.id != id);
}

/// Runs this process's reclaimers and returns the bytes they report freed. The registry lock is
/// not held while they run, and a reclaimer that asks for memory on the same thread gets 0
/// instead of recursing.
pub fn run_local_reclaimers(req: &ReclaimRequest, include_external: bool) -> u64 {
    if IN_RECLAIM.with(|c| c.replace(true)) {
        return 0;
    }
    let todo: Vec<Reclaimer> = RECLAIMERS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .filter(|r| include_external || !r.external)
        .map(|r| r.run.clone())
        .collect();
    let freed = todo.iter().map(|run| run(req)).sum();
    IN_RECLAIM.with(|c| c.set(false));
    freed
}

/// Backends and local ordinals under which this process enumerates ledger device `dev_idx`.
pub fn local_ordinals_of(dev_idx: usize) -> Vec<(crate::BackendKind, usize)> {
    use crate::BackendKind::*;
    let mut out = Vec::new();
    for kind in [Cuda, Rocm, Xpu, Metal, Vulkan, Cpu] {
        for (ord, e) in LOCAL_DEVICE_INDEX[kind as usize].iter().enumerate() {
            if e.load(Ordering::Acquire) == dev_idx as u32 + 1 {
                out.push((kind, ord));
            }
        }
    }
    out
}

/// Longest a process that is out of memory waits for the idle processes it asked. The wait ends
/// as soon as enough memory is free or every idle peer has answered; the bound covers an idle
/// engine's first park, which copies its weights to host memory (1.9 to 4.8 s measured for a
/// 23 GiB Flux engine on an RTX PRO 6000).
pub const PEER_RECLAIM_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

const RECLAIM_MASK_PINNED: u32 = 1 << 30;
const RECLAIM_MASK_HOST_RAM: u32 = 1 << 31;

impl ReclaimRequest {
    fn total_bytes(&self) -> u64 {
        self.need_vram_bytes
            .iter()
            .fold(self.need_ram_bytes, |a, b| a.saturating_add(*b))
    }
}

/// Takes on every byte of the current request that no other process has, so that two processes
/// woken together never both free the same shortfall.
fn claim_request(h: &DkLedgerHeader) -> ReclaimRequest {
    let mask = h.reclaim_dev_mask.load(Ordering::Acquire);
    let mut req = ReclaimRequest::default();
    if mask & RECLAIM_MASK_HOST_RAM != 0 {
        req.need_ram_bytes = h.reclaim_need_ram_bytes.swap(0, Ordering::AcqRel);
    }
    for g in 0..DK_MAX_LEDGER_DEVICES {
        if mask & (1 << g) != 0 {
            req.need_vram_bytes[g] = h.reclaim_need_vram_bytes[g].swap(0, Ordering::AcqRel);
        }
    }
    req
}

/// Puts back the part of a claim that this process did not free, device memory first. Reclaimers
/// report one total, so a request for both device memory and host RAM is split in that order.
fn return_unfreed(h: &DkLedgerHeader, claimed: &ReclaimRequest, freed: u64) {
    let mut unfreed = claimed.total_bytes().saturating_sub(freed);
    for g in 0..DK_MAX_LEDGER_DEVICES {
        let back = unfreed.min(claimed.need_vram_bytes[g]);
        if back != 0 {
            h.reclaim_need_vram_bytes[g].fetch_add(back, Ordering::AcqRel);
            unfreed -= back;
        }
    }
    let back = unfreed.min(claimed.need_ram_bytes);
    if back != 0 {
        h.reclaim_need_ram_bytes.fetch_add(back, Ordering::AcqRel);
    }
}

fn unclaimed_bytes(h: &DkLedgerHeader) -> u64 {
    h.reclaim_need_vram_bytes
        .iter()
        .fold(h.reclaim_need_ram_bytes.load(Ordering::Acquire), |a, b| {
            a.saturating_add(b.load(Ordering::Acquire))
        })
}

/// Asks the other processes on the ledger to free memory, and waits until `enough` returns
/// true, the request is covered or every peer has had its turn, or `timeout` has passed.
///
/// One peer at a time takes on what is still missing and gives back what it could not free, so
/// the peers together free no more than was asked. Peers that are mid-load or mid-forward are
/// woken too but not waited for. Returns at once when no peer is attached.
pub fn request_peer_reclaim(
    req: &ReclaimRequest,
    timeout: std::time::Duration,
    enough: impl Fn() -> bool,
) -> PeerReclaimOutcome {
    let l = ledger();
    reap_dead_slots_in(l);
    let me = std::process::id();
    let pending = |epoch: u64| {
        let (mut acked, mut waiting) = (0, 0);
        for s in l.slots.iter() {
            let pid = s.pid.load(Ordering::Acquire);
            if pid == 0 || pid == PID_REAPING || pid == me {
                continue;
            }
            if s.ack_epoch.load(Ordering::Acquire) >= epoch {
                acked += s.worker_idle.load(Ordering::Acquire);
            } else {
                waiting += s.worker_idle.load(Ordering::Acquire);
            }
        }
        (acked, waiting)
    };
    let mut turns_left = sum(l, me).attached_procs;
    if turns_left == 0 {
        return PeerReclaimOutcome::default();
    }
    let h = &l.header;
    h.reclaim_requester_pid.store(me, Ordering::Release);
    h.reclaim_request_id.fetch_add(1, Ordering::AcqRel);
    let mut mask = 0u32;
    for g in 0..DK_MAX_LEDGER_DEVICES {
        h.reclaim_need_vram_bytes[g].store(req.need_vram_bytes[g], Ordering::Release);
        mask |= ((req.need_vram_bytes[g] != 0) as u32) << g;
    }
    h.reclaim_need_ram_bytes
        .store(req.need_ram_bytes, Ordering::Release);
    mask |= if req.need_ram_bytes != 0 {
        RECLAIM_MASK_HOST_RAM
    } else {
        0
    };
    mask |= if req.trim_pinned {
        RECLAIM_MASK_PINNED
    } else {
        0
    };
    h.reclaim_dev_mask.store(mask, Ordering::Release);
    let wake = || {
        let epoch = h.reclaim_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        os::wake_listeners(l, active_shm_name().as_deref().unwrap_or(""));
        epoch
    };
    let mut epoch = wake();
    let t0 = Instant::now();
    loop {
        let (acked, waiting) = pending(epoch);
        let timed_out = t0.elapsed() >= timeout;
        let done = timed_out || enough();
        // Every idle peer has answered this wake. What one of them gave back goes to the next.
        if !done && waiting == 0 && turns_left > 1 && unclaimed_bytes(h) != 0 {
            turns_left -= 1;
            epoch = wake();
            continue;
        }
        if waiting == 0 || done {
            // Nothing is asked any more; a peer that wakes late frees nothing.
            h.reclaim_dev_mask.store(0, Ordering::Release);
            return PeerReclaimOutcome {
                acked_idle_peers: acked,
                pending_idle_peers: waiting,
                timed_out: timed_out && waiting != 0,
            };
        }
        if t0.elapsed().as_millis() as u64 > LIVENESS_MAX_AGE_MS {
            reap_if_stale(l);
        }
        std::thread::sleep(std::time::Duration::from_micros(100));
    }
}

static ACTIVE_SHM_NAME: Mutex<Option<String>> = Mutex::new(None);

fn active_shm_name() -> Option<String> {
    ACTIVE_SHM_NAME
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
}

/// Sleeps until another process bumps the reclaim epoch, then runs this process's reclaimers
/// and acknowledges. One runs per attached shared ledger for the life of the process.
fn spawn_reclaim_listener(l: &'static DkUnifiedMemoryLedger, slot: usize, name: String) {
    // Requests made before this process attached are not for it. The epoch is read here, not
    // on the listener thread: a request made after attach but before that thread first runs
    // must still be served, not acknowledged unseen.
    let attach_epoch = l.header.reclaim_epoch.load(Ordering::Acquire);
    l.slots[slot].ack_epoch.store(attach_epoch, Ordering::Release);
    let spawned = std::thread::Builder::new()
        .name("dk-ledger-reclaim".into())
        .spawn(move || {
            let waiter = os::ListenerWait::new(&name, slot);
            let (h, s) = (&l.header, &l.slots[slot]);
            let mut seen = attach_epoch;
            let (mut freed_for, mut trimmed_for) = (0u64, 0u64);
            loop {
                let epoch = h.reclaim_epoch.load(Ordering::Acquire);
                if epoch == seen {
                    waiter.wait(&h.reclaim_epoch, seen);
                    continue;
                }
                if s.pid.load(Ordering::Acquire) != std::process::id() {
                    return;
                }
                let request = h.reclaim_request_id.load(Ordering::Acquire);
                let own = h.reclaim_requester_pid.load(Ordering::Acquire) == std::process::id();
                let mut req = if request != freed_for && !own {
                    claim_request(h)
                } else {
                    ReclaimRequest::default()
                };
                req.trim_pinned = request != trimmed_for
                    && !own
                    && h.reclaim_dev_mask.load(Ordering::Acquire) & RECLAIM_MASK_PINNED != 0;
                if req.total_bytes() != 0 || req.trim_pinned {
                    let freed = run_local_reclaimers(&req, true);
                    return_unfreed(h, &req, freed);
                    if req.total_bytes() != 0 {
                        freed_for = request;
                    }
                    trimmed_for = request;
                }
                seen = epoch;
                s.ack_epoch.store(epoch, Ordering::Release);
                h.reclaim_ack_count.fetch_add(1, Ordering::AcqRel);
            }
        });
    if let Err(e) = spawned {
        eprintln!("dinkster-hal: reclaim listener not started, peers cannot ask this process for memory: {e}");
    }
}

/// Canonical PCI key: `(domain << 16) | (bus << 8) | (dev << 3) | func`.
pub fn pci_bdf(domain: u32, bus: u32, dev: u32, func: u32) -> u32 {
    (domain << 16) | ((bus & 0xff) << 8) | ((dev & 0x1f) << 3) | (func & 0x7)
}

/// Parses `dddd:bb:dd.f` (or `bb:dd.f`) as printed by `cuDeviceGetPCIBusId` and its equivalents.
pub fn parse_pci_bus_id(s: &str) -> Option<u32> {
    let s = s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    let (rest, func) = s.rsplit_once('.')?;
    let mut parts = rest.split(':').rev();
    let dev = u32::from_str_radix(parts.next()?, 16).ok()?;
    let bus = u32::from_str_radix(parts.next()?, 16).ok()?;
    let domain = match parts.next() {
        Some(d) => u32::from_str_radix(d, 16).ok()?,
        None => 0,
    };
    Some(pci_bdf(
        domain,
        bus,
        dev,
        u32::from_str_radix(func, 16).ok()?,
    ))
}

/// Returns the ledger index of a physical device, registering it on first sight. Every process
/// gets the same index for the same card whatever its local ordinal. `hw_uuid` is compared only
/// when `pci_bdf` is `DK_PCI_BDF_NONE`. `None` when all `DK_MAX_LEDGER_DEVICES` entries are taken.
pub fn register_device(pci_bdf: u32, hw_uuid: [u8; 16]) -> Option<usize> {
    let l = ledger();
    let uuid = [
        u64::from_le_bytes(hw_uuid[..8].try_into().unwrap()),
        u64::from_le_bytes(hw_uuid[8..].try_into().unwrap()),
    ];
    for (i, d) in l.devices.iter().enumerate() {
        loop {
            match d.claimed.compare_exchange(
                DEV_FREE,
                DEV_WRITING,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    d.pci_bdf.store(pci_bdf, Ordering::Relaxed);
                    d.hw_uuid[0].store(uuid[0], Ordering::Relaxed);
                    d.hw_uuid[1].store(uuid[1], Ordering::Relaxed);
                    d.claimed.store(DEV_READY, Ordering::Release);
                    l.header
                        .num_registered_devices
                        .fetch_add(1, Ordering::AcqRel);
                    return Some(i);
                }
                Err(DEV_WRITING) => std::thread::yield_now(),
                Err(_) => break,
            }
        }
        let same = d.pci_bdf.load(Ordering::Relaxed) == pci_bdf
            && (pci_bdf != DK_PCI_BDF_NONE
                || (d.hw_uuid[0].load(Ordering::Relaxed) == uuid[0]
                    && d.hw_uuid[1].load(Ordering::Relaxed) == uuid[1]));
        if same {
            return Some(i);
        }
    }
    None
}

#[cfg(target_os = "linux")]
mod os {
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CString};

    extern "C" {
        fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
        fn shm_unlink(name: *const c_char) -> c_int;
        fn ftruncate(fd: c_int, len: i64) -> c_int;
        fn mmap(
            a: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn close(fd: c_int) -> c_int;
        pub fn atexit(cb: extern "C" fn()) -> c_int;
    }

    const FUTEX_WAIT: i32 = 0;
    const FUTEX_WAKE: i32 = 1;
    #[cfg(target_arch = "x86_64")]
    const SYS_FUTEX: Option<std::ffi::c_long> = Some(202);
    #[cfg(target_arch = "aarch64")]
    const SYS_FUTEX: Option<std::ffi::c_long> = Some(98);
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    const SYS_FUTEX: Option<std::ffi::c_long> = None;

    extern "C" {
        fn syscall(num: std::ffi::c_long, ...) -> std::ffi::c_long;
    }

    /// The futex word is the low half of the 64-bit epoch.
    fn epoch_word(epoch: &AtomicU64) -> *const u32 {
        let p = epoch as *const AtomicU64 as *const u32;
        if cfg!(target_endian = "big") {
            unsafe { p.add(1) }
        } else {
            p
        }
    }

    pub struct ListenerWait;

    impl ListenerWait {
        pub fn new(_name: &str, _slot: usize) -> Self {
            Self
        }

        /// Returns when the epoch no longer equals `seen`, or spuriously.
        pub fn wait(&self, epoch: &AtomicU64, seen: u64) {
            match SYS_FUTEX {
                // No FUTEX_PRIVATE_FLAG: the word lives in a mapping shared between processes.
                Some(nr) => unsafe {
                    syscall(
                        nr,
                        epoch_word(epoch),
                        FUTEX_WAIT,
                        seen as u32,
                        std::ptr::null::<c_void>(),
                    );
                },
                None => std::thread::sleep(std::time::Duration::from_millis(5)),
            }
        }
    }

    pub fn wake_listeners(l: &DkUnifiedMemoryLedger, _name: &str) {
        if let Some(nr) = SYS_FUTEX {
            unsafe {
                syscall(
                    nr,
                    epoch_word(&l.header.reclaim_epoch),
                    FUTEX_WAKE,
                    i32::MAX,
                );
            }
        }
    }

    /// `Some(start time)` while `pid` exists and is not a zombie.
    pub fn proc_start_id(pid: u32) -> Option<u64> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // The command name (field 2) may itself contain spaces and parentheses.
        let mut f = stat[stat.rfind(')')? + 1..].split_ascii_whitespace();
        if matches!(f.next()?, "Z" | "X" | "x") {
            return None;
        }
        f.nth(18)?.parse().ok()
    }

    pub fn map_shared(name: &str) -> Result<*mut DkUnifiedMemoryLedger> {
        let c = CString::new(name)?;
        const O_RDWR_CREAT: c_int = 0o2 | 0o100;
        unsafe {
            let fd = shm_open(c.as_ptr(), O_RDWR_CREAT, 0o600 as std::ffi::c_uint);
            if fd < 0 {
                bail!(
                    "shm_open('{name}') failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            if ftruncate(fd, DK_LEDGER_BYTES as i64) != 0 {
                let e = std::io::Error::last_os_error();
                close(fd);
                bail!("ftruncate('{name}') failed: {e}");
            }
            let p = mmap(
                std::ptr::null_mut(),
                DK_LEDGER_BYTES,
                0x1 | 0x2,
                0x01,
                fd,
                0,
            );
            let e = std::io::Error::last_os_error();
            close(fd);
            if p as isize == -1 || p.is_null() {
                bail!("mmap('{name}') failed: {e}");
            }
            Ok(p as *mut DkUnifiedMemoryLedger)
        }
    }

    pub fn unlink_shared(name: &str) {
        if let Ok(c) = CString::new(name) {
            unsafe {
                shm_unlink(c.as_ptr());
            }
        }
    }
}

#[cfg(target_os = "macos")]
mod os {
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CString};

    extern "C" {
        fn shm_open(name: *const c_char, oflag: c_int, ...) -> c_int;
        fn shm_unlink(name: *const c_char) -> c_int;
        fn ftruncate(fd: c_int, len: i64) -> c_int;
        fn mmap(
            a: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn close(fd: c_int) -> c_int;
        fn kill(pid: c_int, sig: c_int) -> c_int;
        fn proc_pidinfo(
            pid: c_int,
            flavor: c_int,
            arg: u64,
            buf: *mut c_void,
            size: c_int,
        ) -> c_int;
        pub fn atexit(cb: extern "C" fn()) -> c_int;
    }

    extern "C" {
        fn sem_open(name: *const c_char, oflag: c_int, ...) -> *mut c_void;
        fn sem_wait(sem: *mut c_void) -> c_int;
        fn sem_post(sem: *mut c_void) -> c_int;
        fn sem_close(sem: *mut c_void) -> c_int;
        fn sem_unlink(name: *const c_char) -> c_int;
    }
    const O_CREAT: c_int = 0x200;

    /// One named semaphore per slot; names are limited to 31 bytes here, so the ledger name is
    /// hashed.
    fn sem_name(name: &str, slot: usize) -> CString {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for b in name.bytes() {
            hash = (hash ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
        CString::new(format!("/dkev{hash:016x}_{slot}")).unwrap()
    }

    fn sem_failed(sem: *mut c_void) -> bool {
        sem.is_null() || sem as isize == -1
    }

    pub struct ListenerWait(*mut c_void);

    impl ListenerWait {
        pub fn new(name: &str, slot: usize) -> Self {
            let c = sem_name(name, slot);
            Self(unsafe { sem_open(c.as_ptr(), O_CREAT, 0o600 as std::ffi::c_uint, 0u32) })
        }

        /// Returns when a requester posts this slot's semaphore, or spuriously.
        pub fn wait(&self, _epoch: &AtomicU64, _seen: u64) {
            if sem_failed(self.0) || unsafe { sem_wait(self.0) } != 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    pub fn wake_listeners(l: &DkUnifiedMemoryLedger, name: &str) {
        for (i, s) in l.slots.iter().enumerate() {
            let pid = s.pid.load(Ordering::Acquire);
            if pid == 0 || pid == std::process::id() {
                continue;
            }
            let c = sem_name(name, i);
            unsafe {
                let sem = sem_open(c.as_ptr(), 0);
                if !sem_failed(sem) {
                    sem_post(sem);
                    sem_close(sem);
                }
            }
        }
    }

    fn unlink_wake_objects(name: &str) {
        for i in 0..DK_MAX_LEDGER_PROCS {
            unsafe {
                sem_unlink(sem_name(name, i).as_ptr());
            }
        }
    }

    /// `Some(start time)` while `pid` exists and is not a zombie. A process whose details this
    /// user may not read reports `Some(0)`, which never matches a recorded start time of a
    /// same-user worker and is never mistaken for a dead process by `kill`.
    pub fn proc_start_id(pid: u32) -> Option<u64> {
        const PROC_PIDTBSDINFO: c_int = 3;
        const BSDINFO_BYTES: usize = 136;
        const SZOMB: u32 = 5;
        let mut info = [0u8; BSDINFO_BYTES];
        let n = unsafe {
            proc_pidinfo(
                pid as c_int,
                PROC_PIDTBSDINFO,
                0,
                info.as_mut_ptr() as *mut c_void,
                BSDINFO_BYTES as c_int,
            )
        };
        if n as usize == BSDINFO_BYTES {
            let u32_at = |o: usize| u32::from_ne_bytes(info[o..o + 4].try_into().unwrap());
            let u64_at = |o: usize| u64::from_ne_bytes(info[o..o + 8].try_into().unwrap());
            if u32_at(4) == SZOMB {
                return None;
            }
            // pbi_start_tvsec and pbi_start_tvusec.
            return Some(u64_at(120) * 1_000_000 + u64_at(128));
        }
        const ESRCH: i32 = 3;
        if unsafe { kill(pid as c_int, 0) } != 0
            && std::io::Error::last_os_error().raw_os_error() == Some(ESRCH)
        {
            return None;
        }
        Some(0)
    }

    pub fn map_shared(name: &str) -> Result<*mut DkUnifiedMemoryLedger> {
        let c = CString::new(name)?;
        const O_RDWR_CREAT: c_int = 0x2 | 0x200;
        unsafe {
            let fd = shm_open(c.as_ptr(), O_RDWR_CREAT, 0o600 as std::ffi::c_uint);
            if fd < 0 {
                bail!(
                    "shm_open('{name}') failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            // Sizing an object that another process already sized fails with EINVAL here.
            let _ = ftruncate(fd, DK_LEDGER_BYTES as i64);
            let p = mmap(
                std::ptr::null_mut(),
                DK_LEDGER_BYTES,
                0x1 | 0x2,
                0x01,
                fd,
                0,
            );
            let e = std::io::Error::last_os_error();
            close(fd);
            if p as isize == -1 || p.is_null() {
                bail!("mmap('{name}') failed: {e}");
            }
            Ok(p as *mut DkUnifiedMemoryLedger)
        }
    }

    pub fn unlink_shared(name: &str) {
        unlink_wake_objects(name);
        if let Ok(c) = CString::new(name) {
            unsafe {
                shm_unlink(c.as_ptr());
            }
        }
    }
}

#[cfg(windows)]
mod os {
    use super::*;
    use std::ffi::{c_int, c_void};

    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetExitCodeProcess(h: *mut c_void, code: *mut u32) -> i32;
        fn GetProcessTimes(
            h: *mut c_void,
            creation: *mut u64,
            exit: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn GetLastError() -> u32;
        fn CreateFileMappingW(
            file: *mut c_void,
            attrs: *mut c_void,
            protect: u32,
            size_hi: u32,
            size_lo: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h: *mut c_void,
            access: u32,
            off_hi: u32,
            off_lo: u32,
            bytes: usize,
        ) -> *mut c_void;
    }
    extern "C" {
        pub fn atexit(cb: extern "C" fn()) -> c_int;
    }

    extern "system" {
        fn CreateEventW(
            attrs: *mut c_void,
            manual: i32,
            initial: i32,
            name: *const u16,
        ) -> *mut c_void;
        fn OpenEventW(access: u32, inherit: i32, name: *const u16) -> *mut c_void;
        fn SetEvent(h: *mut c_void) -> i32;
        fn WaitForSingleObject(h: *mut c_void, ms: u32) -> u32;
    }

    fn mapping_name(name: &str) -> String {
        match name.strip_prefix('/') {
            Some(rest) => format!("Local\\{rest}"),
            None => name.to_string(),
        }
    }

    /// One auto-reset event per slot, so a single request wakes every listener exactly once.
    fn event_name(name: &str, slot: usize) -> Vec<u16> {
        format!("{}_ev_{slot}", mapping_name(name))
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect()
    }

    pub struct ListenerWait(*mut c_void);

    impl ListenerWait {
        pub fn new(name: &str, slot: usize) -> Self {
            let wide = event_name(name, slot);
            Self(unsafe { CreateEventW(std::ptr::null_mut(), 0, 0, wide.as_ptr()) })
        }

        /// Returns when a requester sets this slot's event, or spuriously.
        pub fn wait(&self, _epoch: &AtomicU64, _seen: u64) {
            const INFINITE: u32 = u32::MAX;
            if self.0.is_null() || unsafe { WaitForSingleObject(self.0, INFINITE) } != 0 {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    pub fn wake_listeners(l: &DkUnifiedMemoryLedger, name: &str) {
        const EVENT_MODIFY_STATE: u32 = 0x0002;
        for (i, s) in l.slots.iter().enumerate() {
            let pid = s.pid.load(Ordering::Acquire);
            if pid == 0 || pid == std::process::id() {
                continue;
            }
            let wide = event_name(name, i);
            unsafe {
                let h = OpenEventW(EVENT_MODIFY_STATE, 0, wide.as_ptr());
                if !h.is_null() {
                    SetEvent(h);
                    CloseHandle(h);
                }
            }
        }
    }

    /// `Some(creation time)` while `pid` is running. A process this user may not open reports
    /// `Some(0)`, which never matches a recorded creation time.
    pub fn proc_start_id(pid: u32) -> Option<u64> {
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const ERROR_INVALID_PARAMETER: u32 = 87;
        const STILL_ACTIVE: u32 = 259;
        unsafe {
            let own = pid == std::process::id();
            let h = if own {
                GetCurrentProcess()
            } else {
                OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid)
            };
            if h.is_null() {
                return (GetLastError() != ERROR_INVALID_PARAMETER).then_some(0);
            }
            let mut code = 0u32;
            let (mut c, mut e, mut k, mut u) = (0u64, 0u64, 0u64, 0u64);
            let running = GetExitCodeProcess(h, &mut code) != 0 && code == STILL_ACTIVE;
            let timed = GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) != 0;
            if !own {
                CloseHandle(h);
            }
            (running && timed).then_some(c)
        }
    }

    pub fn map_shared(name: &str) -> Result<*mut DkUnifiedMemoryLedger> {
        const PAGE_READWRITE: u32 = 0x04;
        const FILE_MAP_ALL_ACCESS: u32 = 0x000F_001F;
        let win_name = mapping_name(name);
        let wide: Vec<u16> = win_name.encode_utf16().chain(std::iter::once(0)).collect();
        unsafe {
            // INVALID_HANDLE_VALUE backs the mapping with the page file, zero-filled. The handle
            // stays open for the life of the process so the mapping outlives other holders.
            let h = CreateFileMappingW(
                usize::MAX as *mut c_void,
                std::ptr::null_mut(),
                PAGE_READWRITE,
                0,
                DK_LEDGER_BYTES as u32,
                wide.as_ptr(),
            );
            if h.is_null() {
                bail!(
                    "CreateFileMappingW('{win_name}') failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            let p = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, DK_LEDGER_BYTES);
            if p.is_null() {
                let e = std::io::Error::last_os_error();
                CloseHandle(h);
                bail!("MapViewOfFile('{win_name}') failed: {e}");
            }
            Ok(p as *mut DkUnifiedMemoryLedger)
        }
    }

    pub fn unlink_shared(_name: &str) {}
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod os {
    use super::*;

    pub struct ListenerWait;

    impl ListenerWait {
        pub fn new(_name: &str, _slot: usize) -> Self {
            Self
        }

        pub fn wait(&self, _epoch: &AtomicU64, _seen: u64) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    pub fn wake_listeners(_l: &DkUnifiedMemoryLedger, _name: &str) {}

    pub unsafe fn atexit(_cb: extern "C" fn()) -> i32 {
        0
    }

    pub fn proc_start_id(_pid: u32) -> Option<u64> {
        Some(0)
    }

    pub fn map_shared(name: &str) -> Result<*mut DkUnifiedMemoryLedger> {
        bail!("shared ledger '{name}' is not supported on this operating system")
    }

    pub fn unlink_shared(_name: &str) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};

    const CHILD_ENV: &str = "DK_LEDGER_TEST_CHILD_SHM";
    const SCENARIO_ENV: &str = "DK_LEDGER_TEST_SCENARIO";
    const CHILD_PINNED_ENV: &str = "DK_LEDGER_TEST_CHILD_PINNED";
    const CHILD_PINNED: u64 = 3 << 30;
    const CHILD_VRAM: u64 = 5 << 30;

    /// Body of the worker process that `idle_worker_releases_on_request_and_killed_worker_stops_counting` spawns; does
    /// nothing in an ordinary test run.
    #[test]
    fn ledger_test_worker_process() {
        let Ok(name) = std::env::var(CHILD_ENV) else {
            return;
        };
        attach_shm(&name).unwrap();
        let dev = register_device(parse_pci_bus_id("0000:41:00.0").unwrap(), [0; 16]).unwrap();
        let pinned = std::env::var(CHILD_PINNED_ENV)
            .ok()
            .and_then(|v| v.parse().ok());
        set_rust_pinned_bytes(pinned.unwrap_or(CHILD_PINNED));
        set_rust_vram_bytes(dev, CHILD_VRAM);
        // Stands in for an engine that parks its idle weights when asked.
        register_reclaimer(
            false,
            std::sync::Arc::new(move |req: &ReclaimRequest| {
                let give = req.need_vram_bytes[dev].min(CHILD_VRAM);
                set_rust_vram_bytes(dev, CHILD_VRAM - give);
                give
            }),
        );
        set_worker_idle(true);
        println!("worker-ready {dev}");
        std::thread::sleep(std::time::Duration::from_secs(600));
    }

    /// An idle worker asked for device memory by another process releases it and acknowledges.
    /// A worker that is killed outright never releases its slot. Its bytes must stop counting
    /// against every other process's pinned quota and VRAM plan as soon as another process
    /// looks, including while the dead worker is still an unreaped zombie. With the CUDA HAL
    /// compiled in, the worker reports the whole pinned quota: this process is then refused
    /// new page-locked memory while the worker lives and no longer refused once it is dead.
    ///
    /// The scenario runs in a process of its own so that no other test in this binary is ever
    /// attached to a ledger in which a worker holds the whole quota.
    #[test]
    fn idle_worker_releases_on_request_and_killed_worker_stops_counting() {
        if std::env::var_os(SCENARIO_ENV).is_none() {
            let status = Command::new(std::env::current_exe().unwrap())
                .args([
                    "ledger::tests::idle_worker_releases_on_request_and_killed_worker_stops_counting",
                    "--exact",
                    "--nocapture",
                ])
                .env(SCENARIO_ENV, "1")
                .env("CUDA_VISIBLE_DEVICES", "")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let name = format!("/dk_mem_test_{}", std::process::id());
        attach_shm(&name).unwrap();
        // The quota decision is made before the driver is asked to page-lock anything, so it is
        // checked with every GPU hidden: -106 is the refusal, any other code got past the quota.
        #[cfg(dk_has_cuda_hal)]
        let cuda_hal = Some(crate::hal_vtable_for(crate::BackendKind::Cuda));
        #[cfg(not(dk_has_cuda_hal))]
        let cuda_hal: Option<&'static crate::HalDriverVtable> = None;
        let child_pinned = match cuda_hal {
            Some(hal) => {
                let (mut total, mut avail, mut used, mut quota) = (0, 0, 0, 0);
                unsafe { (hal.host_ram_info)(&mut total, &mut avail, &mut used, &mut quota) };
                quota as u64
            }
            None => CHILD_PINNED,
        };
        let mut page = vec![0u8; 2 << 20];
        let mut try_pin = || {
            cuda_hal.map(|hal| unsafe {
                (hal.host_register_pinned)(page.as_mut_ptr() as *mut std::ffi::c_void, page.len())
            })
        };
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args([
                "ledger::tests::ledger_test_worker_process",
                "--exact",
                "--nocapture",
            ])
            .env(CHILD_ENV, &name)
            .env(CHILD_PINNED_ENV, child_pinned.to_string())
            .env_remove(SCENARIO_ENV)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        let dev: usize = loop {
            line.clear();
            assert!(out.read_line(&mut line).unwrap() > 0, "worker exited early");
            if let Some(d) = line.trim().strip_prefix("worker-ready ") {
                break d.parse().unwrap();
            }
        };
        // Same card, same index, from a different process.
        assert_eq!(register_device(pci_bdf(0, 0x41, 0, 0), [0; 16]), Some(dev));
        let live = peer_totals();
        assert_eq!(live.pinned_bytes, child_pinned);
        assert_eq!(live.vram_bytes[dev], CHILD_VRAM);
        assert_eq!(live.attached_procs, 1);
        if let Some(rc) = try_pin() {
            assert_eq!(rc, -106, "pinned past the quota shared with a live worker");
        }

        // An idle worker gives back what another process asks for and says so.
        let mut req = ReclaimRequest::default();
        req.need_vram_bytes[dev] = 2 << 30;
        let t_req = Instant::now();
        let outcome = request_peer_reclaim(&req, std::time::Duration::from_secs(30), || false);
        let reclaim_ms = t_req.elapsed().as_secs_f64() * 1e3;
        assert_eq!(
            outcome,
            PeerReclaimOutcome {
                acked_idle_peers: 1,
                pending_idle_peers: 0,
                timed_out: false
            }
        );
        assert_eq!(peer_totals().vram_bytes[dev], CHILD_VRAM - (2 << 30));
        println!("ledger: idle worker released 2 GiB and acknowledged {reclaim_ms:.3} ms after the request");

        let scans = 1000;
        let t_live = Instant::now();
        for _ in 0..scans {
            assert_eq!(reap_dead_slots(), 0, "a live worker was taken for dead");
        }
        let live_scan_us = t_live.elapsed().as_secs_f64() * 1e6 / scans as f64;

        child.kill().unwrap();
        let t0 = Instant::now();
        while peer_pinned_bytes_fresh() != 0 {
            assert!(
                t0.elapsed().as_secs() < 30,
                "dead worker's bytes never left the ledger"
            );
            std::thread::yield_now();
        }
        let took = t0.elapsed();
        if let Some(rc) = try_pin() {
            assert_ne!(rc, -106, "refused although the only other holder is dead");
        }
        let after = peer_totals();
        assert_eq!(after.vram_bytes[dev], 0);
        assert_eq!(after.attached_procs, 0);
        println!(
            "ledger: killed worker left the ledger {:.3} ms after kill(); pinned quota refusal checked: {}; one dead-owner scan with one live peer costs {live_scan_us:.1} us",
            took.as_secs_f64() * 1e3,
            cuda_hal.is_some(),
        );
        let _ = child.wait();
        unlink_shm(&name);
    }
}
