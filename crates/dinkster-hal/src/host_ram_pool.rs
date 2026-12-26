//! Process-wide Two-Tier Host-RAM Pool (`dinkster-hal::host_ram_pool`).
//!
//! Coordinates packed weight host buffers across all GPUs and concurrent workflows:
//! - **Tier 1 (Pinned Quota Full -> Unregister to Ordinary RAM, 0 Disk I/O)**:
//!   When `cudaHostRegisterPortable` quota reaches `compute_pinned_host_quota_bytes()`,
//!   unregisters LRU idle buffers (`2 GiB` hysteresis, matching ComfyUI's
//!   `REGISTERABLE_PIN_HYSTERESIS`) back to ordinary RAM pages (`0` disk reload; still
//!   DMA-streamable through the staging ring).
//! - **Tier 2 (OS RAM Exhaustion / Explicit Cap -> Evict to Disk)**:
//!   Evicts LRU idle disk-backed host weight blocks to `EvictedToDisk` when either an
//!   explicit host-RAM cap is exceeded or available RAM falls below the OS headroom.
//!   Windows commit charge is not a measure of how many pages have been swapped out.
//!   A host application raises the floor with `set_headroom_bytes` (or
//!   `DK_HOST_RAM_HEADROOM_MIB`) and asks for memory back with `release`.
//!
//! The same budget decides which host copies may stay. A copy that only saves a later read
//! is optional: it is kept when it fits in the room there is (`admit_optional`), whichever
//! model or device it belongs to, and nothing gives way for it. It is given up when memory
//! runs short. What running work must allocate is required: its admission
//! (`admit_required`) makes idle copies give way and keeps optional copies from taking
//! that room before the work has allocated it.
//!
//! Available memory is an honest measure of room only while the copies the pool holds are
//! in memory. A system short of memory pages idle copies out, and the memory it gets back
//! that way reads as available. A copy the system has paged out also takes longer to read
//! back than the checkpoint read it was kept to save. So the pool gives such copies up
//! (`give_up_paged_out`) when required work is admitted or memory is asked back, before it
//! evicts anything, and for a caller that asks it to.
//!
//! Memory in use is not the only thing a host copy takes. A system with a commit limit
//! charges every private page against it when the page is allocated, and Windows charges
//! device memory against the same limit when the device memory is created, long before
//! anything is written to either. Available memory says nothing about it: a machine with
//! half its memory free can have no commit left. So room for a copy is room in both, and
//! idle copies give way before device memory is created that the commit left would not take
//! (`make_commit_room_for_device`). Reading a checkpoint through the file cache takes no
//! commit, and `file_cache_room_bytes` goes by available memory alone.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

pub const REGISTERABLE_PIN_HYSTERESIS_BYTES: usize = 2 << 30;
pub const HOST_RAM_EVICTION_HYSTERESIS_BYTES: usize = 256 << 20;
/// Host memory the pool leaves available on every system unless the host application asks
/// for more: the floor of ComfyUI's `ensure_pin_budget`, `max(cache headroom / 2, 2 GiB)`,
/// of which the host application passes the first term (`set_headroom_bytes`).
pub const MIN_AVAIL_HOST_RAM_BYTES: usize = 2 << 30;
pub const LINUX_MIN_AVAIL_HOST_RAM_BYTES: usize = MIN_AVAIL_HOST_RAM_BYTES;
#[deprecated(note = "The pool leaves MIN_AVAIL_HOST_RAM_BYTES available on every system")]
pub const WINDOWS_EMERGENCY_AVAIL_HOST_RAM_BYTES: usize = 1 << 30;
/// One page in every this many bytes of a host copy is asked about when the pool looks for
/// copies the system has paged out.
pub const PAGED_OUT_SAMPLE_STRIDE_BYTES: usize = 2 << 20;
/// Admissions of required work that follow one another look for paged-out copies this
/// often. The system pages idle copies out over minutes, far slower than this.
const PAGED_OUT_PROBE_INTERVAL_MS: u64 = 1000;
#[deprecated(note = "Host admission uses available memory rather than estimated swap growth")]
pub const WINDOWS_SWAP_GROWTH_THRESHOLD_BP: usize = 500;

// Registered weights already belong to their host owners. Only the separate
// CUDA transfer buffers add storage to the pool.
#[cfg(dk_has_cuda_hal)]
#[no_mangle]
extern "C" fn dk_stage_reserve(bytes: usize) -> bool {
    let pool = HostRamPool::global();
    let cap = pool.explicit_cap_bytes().unwrap_or(usize::MAX);
    let Ok(old) = pool.held_bytes.try_update(Ordering::Relaxed, Ordering::Relaxed, |held| {
        held.checked_add(bytes).filter(|&total| total <= cap)
    }) else {
        return false;
    };
    pool.peak_held_bytes.fetch_max(old + bytes, Ordering::Relaxed);
    true
}

#[cfg(dk_has_cuda_hal)]
#[no_mangle]
extern "C" fn dk_stage_return(bytes: usize) {
    HostRamPool::global().note_free(bytes);
}

#[cfg(dk_has_cuda_hal)]
extern "C" {
    fn dk_cuda_trim_staging(bytes: usize) -> usize;
}

/// Implemented by `SharedHostWeights` so `HostRamPool` can reclaim CUDA pinned-page
/// registrations (Tier 1) or evict disk-repackable blocks to `.safetensors` (Tier 2).
///
/// The pool calls a holder on the thread of whoever asked it for memory, which is in the
/// middle of work on a backend of its own or on none. A holder may bind that thread to
/// its backends as it frees what it holds; the pool binds the thread as it was before the
/// call returns to its caller (`ThreadBinding`).
pub trait HostRamReclaimer: Send + Sync {
    fn host_holder_id(&self) -> usize;
    fn last_used_tick(&self) -> u64;
    /// True while any `WeightArena` pass or DMA transfer is reading from these buffers.
    fn is_active_in_dma(&self) -> bool;
    /// True when blocks can be deterministically repacked from disk after eviction.
    fn can_evict_to_disk(&self) -> bool;
    fn held_host_bytes(&self) -> usize;
    fn registered_pinned_bytes(&self) -> usize;
    /// Tier 1: unregisters up to `target_bytes` of pinned host buffers in place (0 disk I/O).
    fn unregister_pinned_bytes(&self, target_bytes: usize) -> usize;
    /// Discard idle computed results without counting them as checkpoint evictions.
    fn discard_cached_results(&self, _target_bytes: usize) -> usize {
        0
    }
    /// Tier 2a (0 disk I/O): drops up to `target_bytes` of host buffers whose byte ranges are
    /// currently resident in GPU VRAM (`0..gpu_resident_bytes`), leaving `evicted_to_disk = false`
    /// so future shrinks/parks simply DtoH-copy from GPU VRAM over PCIe DMA.
    fn trim_gpu_redundant_host_bytes(&self, _target_bytes: usize) -> usize {
        0
    }
    /// Tier 2b: drops up to `target_bytes` of idle disk-repackable host blocks.
    fn evict_host_to_disk(&self, target_bytes: usize) -> usize;
    /// Drops the idle disk-repackable host blocks the system has paged out
    /// (`any_page_out_of_memory`), whatever their age, and returns their bytes.
    fn drop_paged_out_host_bytes(&self) -> usize {
        0
    }
}

/// Owners must check this counter under the same locks used to count and
/// discard their storage. An eviction already in progress then either finishes
/// before the snapshot or observes the hold before dropping any credited bytes.
pub trait HostWeightOwner: HostRamReclaimer + std::any::Any {
    fn admission_holds(&self) -> &AtomicUsize;
}

#[derive(Default)]
pub struct HostWeightHold(Vec<Arc<dyn HostWeightOwner>>);

impl HostWeightHold {
    pub fn protect(&mut self, owner: &Arc<dyn HostWeightOwner>) -> usize {
        if self.0.iter().any(|held| Arc::ptr_eq(held, owner)) {
            return 0;
        }
        owner.admission_holds().fetch_add(1, Ordering::AcqRel);
        self.0.push(owner.clone());
        owner.held_host_bytes()
    }
}

impl Drop for HostWeightHold {
    fn drop(&mut self) {
        for owner in &self.0 {
            owner.admission_holds().fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostRamPoolStats {
    pub held_host_bytes: usize,
    pub peak_held_host_bytes: usize,
    pub explicit_cap_bytes: usize,
    pub headroom_bytes: usize,
    pub required_host_bytes: usize,
    pub high_ram: bool,
    pub os_total_ram_bytes: usize,
    pub os_avail_ram_bytes: usize,
    /// Bytes the process can still commit, `usize::MAX` where the system sets no limit.
    pub os_commit_avail_bytes: usize,
    pub tier1_unregistered_bytes: usize,
    pub tier2_evicted_bytes: usize,
    pub tier2_reloaded_bytes: usize,
    pub tier2_eviction_events: usize,
    pub tier2_reload_events: usize,
    /// Bytes of host copies given up because the system had paged them out. These are not
    /// counted in `tier2_evicted_bytes`.
    pub paged_out_host_bytes: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OsHostMemorySnapshot {
    pub total_bytes: usize,
    pub avail_bytes: usize,
    /// Pagefile / swap usage in basis points (`0..=10000`, where `500` = `5.00%`).
    pub swap_used_bp: usize,
    /// Bytes the process can still commit before the system's commit limit. `None` where
    /// the system sets no limit on what is committed.
    pub commit_avail_bytes: Option<usize>,
}

pub struct HostRamPool {
    held_bytes: AtomicUsize,
    peak_held_bytes: AtomicUsize,
    explicit_cap_bytes: AtomicUsize,
    headroom_bytes: AtomicUsize,
    announced_load_bytes: AtomicUsize,
    loading_bytes: AtomicUsize,
    required_bytes: AtomicUsize,
    high_ram: AtomicBool,
    clock: AtomicU64,
    tier1_unregistered_bytes: AtomicUsize,
    tier2_evicted_bytes: AtomicUsize,
    tier2_reloaded_bytes: AtomicUsize,
    tier2_eviction_events: AtomicUsize,
    tier2_reload_events: AtomicUsize,
    paged_out_bytes: AtomicUsize,
    /// When the pool last looked for paged-out copies, in milliseconds since it was made,
    /// plus one; `0` before the first look.
    paged_out_probe_ms: AtomicU64,
    made: std::time::Instant,
    holders: Mutex<Vec<Weak<dyn HostRamReclaimer>>>,
}

/// A model load in progress, counted in `HostRamPool::expected_load_bytes` until dropped.
pub struct LoadInProgress {
    bytes: usize,
}

impl Drop for LoadInProgress {
    fn drop(&mut self) {
        HostRamPool::global()
            .loading_bytes
            .fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Host bytes running work was admitted to allocate and has not allocated yet, counted in
/// `HostRamPool::required_bytes` until dropped. The pool counts what the work holds, so
/// the work says what it has allocated (`note_allocated`) or optional copies leave room
/// for those bytes twice.
pub struct RequiredHostBytes {
    bytes: AtomicUsize,
}

impl RequiredHostBytes {
    /// Bytes the admission still counts.
    pub fn bytes(&self) -> usize {
        self.bytes.load(Ordering::Acquire)
    }

    /// Stops counting up to `bytes` that the work now holds. Returns the bytes that
    /// were counted until now.
    pub fn note_allocated(&self, bytes: usize) -> usize {
        let funded = self
            .bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                Some(left - left.min(bytes))
            })
            .map_or(0, |left| left.min(bytes));
        HostRamPool::global()
            .required_bytes
            .fetch_sub(funded, Ordering::AcqRel);
        funded
    }

    /// Counts `bytes` again that `note_allocated` stopped counting: the work gave back
    /// what it held of them and will allocate them anew.
    pub fn note_returned(&self, bytes: usize) {
        self.bytes.fetch_add(bytes, Ordering::AcqRel);
        HostRamPool::global()
            .required_bytes
            .fetch_add(bytes, Ordering::AcqRel);
    }
}

impl Drop for RequiredHostBytes {
    fn drop(&mut self) {
        HostRamPool::global()
            .required_bytes
            .fetch_sub(*self.bytes.get_mut(), Ordering::AcqRel);
    }
}

impl HostRamPool {
    pub fn global() -> &'static Self {
        static POOL: OnceLock<HostRamPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let cap_from_env = std::env::var("DK_HOST_RAM_CAP_MIB")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&mib| mib > 0)
                .map_or(0, |mib| mib << 20);
            let headroom_from_env = std::env::var("DK_HOST_RAM_HEADROOM_MIB")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map_or(0, |mib| mib << 20);
            let high_ram = std::env::var("DK_HIGH_RAM").as_deref() == Ok("1");
            HostRamPool {
                held_bytes: AtomicUsize::new(0),
                peak_held_bytes: AtomicUsize::new(0),
                explicit_cap_bytes: AtomicUsize::new(cap_from_env),
                headroom_bytes: AtomicUsize::new(headroom_from_env),
                announced_load_bytes: AtomicUsize::new(0),
                loading_bytes: AtomicUsize::new(0),
                required_bytes: AtomicUsize::new(0),
                high_ram: AtomicBool::new(high_ram),
                clock: AtomicU64::new(1),
                tier1_unregistered_bytes: AtomicUsize::new(0),
                tier2_evicted_bytes: AtomicUsize::new(0),
                tier2_reloaded_bytes: AtomicUsize::new(0),
                tier2_eviction_events: AtomicUsize::new(0),
                tier2_reload_events: AtomicUsize::new(0),
                paged_out_bytes: AtomicUsize::new(0),
                paged_out_probe_ms: AtomicU64::new(0),
                made: std::time::Instant::now(),
                holders: Mutex::new(Vec::new()),
            }
        })
    }

    #[inline]
    pub fn next_tick(&self) -> u64 {
        self.clock.fetch_add(1, Ordering::Relaxed)
    }

    pub fn register_holder(&self, holder: Weak<dyn HostRamReclaimer>) {
        let mut h = self.holders.lock().unwrap();
        h.retain(|w| w.strong_count() > 0);
        h.push(holder);
    }

    /// Caps the host bytes the pool counts; `None` or `0` is no cap. Under a cap no optional
    /// copy is made past it and idle copies give way to required work. It is not a limit on
    /// required work: on a backend that does not require host grants
    /// (`CudaBackend::require_host_grants`) a model holds the blocks it streams on the host
    /// while it runs, whatever the cap. A backend that requires them stages those blocks
    /// from the checkpoint a block at a time and keeps copies only as the cap allows.
    pub fn set_explicit_cap_bytes(&self, cap: Option<usize>) {
        self.explicit_cap_bytes
            .store(cap.unwrap_or(0), Ordering::Release);
    }

    pub fn explicit_cap_bytes(&self) -> Option<usize> {
        let v = self.explicit_cap_bytes.load(Ordering::Acquire);
        (v > 0).then_some(v)
    }

    /// Sets how much host memory the pool leaves available to the rest of the system, for a
    /// host application that needs more than the pool's own floor
    /// (`MIN_AVAIL_HOST_RAM_BYTES`): one that keeps a headroom for its caches passes half
    /// of it, as ComfyUI does when it admits a pin. `None` returns to the pool's floor.
    pub fn set_headroom_bytes(&self, headroom: Option<usize>) {
        self.headroom_bytes
            .store(headroom.unwrap_or(0), Ordering::Release);
    }

    /// Host memory the pool leaves available: `MIN_AVAIL_HOST_RAM_BYTES`, or what the host
    /// application asked for when that is more.
    pub fn headroom_bytes(&self) -> usize {
        self.headroom_bytes
            .load(Ordering::Acquire)
            .max(MIN_AVAIL_HOST_RAM_BYTES)
    }

    /// Says that a model of about `bytes` is about to load, for a host application that makes
    /// room for a model before the model's load starts. Weights parked until that load starts
    /// are kept on the host only while they fit beside it. The next load takes the
    /// announcement over; `0` withdraws it.
    pub fn announce_load_bytes(&self, bytes: usize) {
        self.announced_load_bytes.store(bytes, Ordering::Release);
    }

    /// Counts a load of `bytes` as expected until the returned value is dropped, in place of
    /// what the host application announced.
    pub fn begin_load(&self, bytes: usize) -> LoadInProgress {
        self.announced_load_bytes.store(0, Ordering::Release);
        self.loading_bytes.fetch_add(bytes, Ordering::AcqRel);
        LoadInProgress { bytes }
    }

    /// Bytes of the models that are loading or announced. A load reads its checkpoint
    /// through the file cache and keeps on the host what the device does not hold, so
    /// memory given to another model's idle copy in the meantime is taken back during the
    /// load, after the time spent copying it.
    pub fn expected_load_bytes(&self) -> usize {
        self.announced_load_bytes
            .load(Ordering::Acquire)
            .saturating_add(self.loading_bytes.load(Ordering::Acquire))
    }

    /// Admits `bytes` that running work must allocate on the host. Idle copies give way
    /// now, and until the admission drops, optional copies are kept only beside it. The
    /// work itself is never refused here: what it allocates is counted as it is held.
    pub fn admit_required(&self, bytes: usize) -> RequiredHostBytes {
        let admitted = self.required_bytes.fetch_add(bytes, Ordering::AcqRel) + bytes;
        if bytes > 0 {
            self.give_up_paged_out_if_due(usize::MAX);
            self.ensure_host_ram_budget(admitted, usize::MAX);
        }
        RequiredHostBytes {
            bytes: AtomicUsize::new(bytes),
        }
    }

    /// Bytes of the admissions that are live.
    pub fn required_bytes(&self) -> usize {
        self.required_bytes.load(Ordering::Acquire)
    }

    /// Whether a model may keep a host copy of `bytes` that it does not need to run: the
    /// copy fits in the room there is now, beside what running work was admitted to
    /// allocate. Nothing gives way for it, and nothing is kept when no room is established.
    /// Every model and device asks the same question of the same memory, so the holder
    /// that asks makes no difference; nothing is set aside for one of them. A copy kept
    /// this way is given up again through `release` and the pool's own eviction.
    pub fn admit_optional(&self, bytes: usize, _holder_id: usize) -> bool {
        self.shortfall_of(bytes.saturating_add(self.required_bytes())) == Some(0)
    }

    /// How many bytes of optional copies fit now, for sizing work that can use more host
    /// memory when there is some: `admit_optional` answers for one copy when it is made.
    pub fn optional_room_bytes(&self) -> usize {
        self.host_balance().map_or(0, |room| {
            (room - self.required_bytes() as i128).max(0) as usize
        })
    }

    /// Room the budget leaves for more host bytes. Negative means idle weights must give
    /// way even before another allocation. The OS already accounts for resident buffers,
    /// and the pool gives up the copies that have stopped being resident
    /// (`give_up_paged_out`). Only an explicit process cap needs the pool's own count,
    /// which includes mappings that may not be resident.
    ///
    /// `None` when nothing establishes any room: the system does not say what it has, and
    /// the caller set neither a cap nor `high_ram`. No optional copy is made then, and no
    /// copy that is held gives way.
    fn host_balance(&self) -> Option<i128> {
        let cap_room = self
            .explicit_cap_bytes()
            .map(|cap| cap as i128 - self.held_bytes() as i128);
        if self.high_ram.load(Ordering::Acquire) {
            return Some(cap_room.unwrap_or(usize::MAX as i128));
        }
        let snap = self.os_memory();
        if snap.total_bytes == 0 {
            return cap_room;
        }
        let headroom = self.headroom_bytes() as i128;
        let commit_room = snap
            .commit_avail_bytes
            .map_or(usize::MAX as i128, |commit| commit as i128 - headroom);
        Some(
            cap_room
                .unwrap_or(usize::MAX as i128)
                .min(snap.avail_bytes as i128 - headroom)
                .min(commit_room),
        )
    }

    /// What the system says it has. Tests of the budget say it in its place.
    fn os_memory(&self) -> OsHostMemorySnapshot {
        #[cfg(test)]
        if let Some(snap) = *tests::OS_MEMORY.lock().unwrap() {
            return snap;
        }
        query_os_host_memory_snapshot()
    }

    /// How many bytes of file cache the system can take on before available memory falls
    /// under the pool's floor. File cache already held counts as available, so this is also
    /// how much a loader may read ahead of itself without pushing out pages it has not used.
    pub fn file_cache_room_bytes(&self) -> usize {
        if self.high_ram.load(Ordering::Acquire) {
            return usize::MAX;
        }
        let snap = self.os_memory();
        if snap.total_bytes == 0 {
            return usize::MAX;
        }
        snap.avail_bytes.saturating_sub(self.headroom_bytes())
    }

    pub fn set_high_ram(&self, enabled: bool) {
        self.high_ram.store(enabled, Ordering::Release);
    }

    pub fn high_ram(&self) -> bool {
        self.high_ram.load(Ordering::Acquire)
    }

    pub fn note_alloc(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let cur = self.held_bytes.fetch_add(bytes, Ordering::Relaxed) + bytes;
        self.peak_held_bytes.fetch_max(cur, Ordering::Relaxed);
    }

    pub fn note_free(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut prev = self.held_bytes.load(Ordering::Relaxed);
        while prev > 0 {
            let next = prev.saturating_sub(bytes);
            match self.held_bytes.compare_exchange_weak(
                prev,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
    }

    pub fn note_reload(&self, bytes: usize) {
        if bytes > 0 {
            self.tier2_reloaded_bytes
                .fetch_add(bytes, Ordering::Relaxed);
            self.tier2_reload_events.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn reset_stats(&self) {
        let cur = self.held_bytes.load(Ordering::Relaxed);
        self.peak_held_bytes.store(cur, Ordering::Relaxed);
        self.tier1_unregistered_bytes.store(0, Ordering::Relaxed);
        self.tier2_evicted_bytes.store(0, Ordering::Relaxed);
        self.tier2_reloaded_bytes.store(0, Ordering::Relaxed);
        self.tier2_eviction_events.store(0, Ordering::Relaxed);
        self.tier2_reload_events.store(0, Ordering::Relaxed);
        self.paged_out_bytes.store(0, Ordering::Relaxed);
    }

    pub fn held_bytes(&self) -> usize {
        self.held_bytes.load(Ordering::Relaxed)
    }

    pub fn stats(&self) -> HostRamPoolStats {
        let snap = self.os_memory();
        HostRamPoolStats {
            held_host_bytes: self.held_bytes(),
            peak_held_host_bytes: self.peak_held_bytes.load(Ordering::Relaxed),
            explicit_cap_bytes: self.explicit_cap_bytes.load(Ordering::Relaxed),
            headroom_bytes: self.headroom_bytes(),
            required_host_bytes: self.required_bytes(),
            high_ram: self.high_ram.load(Ordering::Relaxed),
            os_total_ram_bytes: snap.total_bytes,
            os_avail_ram_bytes: snap.avail_bytes,
            os_commit_avail_bytes: snap.commit_avail_bytes.unwrap_or(usize::MAX),
            tier1_unregistered_bytes: self.tier1_unregistered_bytes.load(Ordering::Relaxed),
            tier2_evicted_bytes: self.tier2_evicted_bytes.load(Ordering::Relaxed),
            tier2_reloaded_bytes: self.tier2_reloaded_bytes.load(Ordering::Relaxed),
            tier2_eviction_events: self.tier2_eviction_events.load(Ordering::Relaxed),
            tier2_reload_events: self.tier2_reload_events.load(Ordering::Relaxed),
            paged_out_host_bytes: self.paged_out_bytes.load(Ordering::Relaxed),
        }
    }

    /// Gives up the idle host copies the system has paged out, and returns their bytes.
    /// Reading such a copy back from the page file is slower than packing it again from
    /// its checkpoint, and the memory the system took back for it reads as available, so
    /// another copy admitted there is paged out in turn. Every holder is asked: this is
    /// for a caller that is none of them, as when a call is admitted before it runs.
    pub fn give_up_paged_out(&self) -> usize {
        self.give_up_paged_out_beside(usize::MAX)
    }

    /// `give_up_paged_out` for every holder but `exclude_id`, which is not asked and so
    /// not locked: it may be the caller, in the middle of its own work.
    fn give_up_paged_out_beside(&self, exclude_id: usize) -> usize {
        let now_ms = self.made.elapsed().as_millis() as u64 + 1;
        self.paged_out_probe_ms.store(now_ms, Ordering::Release);
        let _as_it_came = crate::ThreadBinding::keep();
        let freed: usize = self
            .snapshot_holders_lru()
            .iter()
            .filter(|holder| holder.host_holder_id() != exclude_id)
            .map(|holder| holder.drop_paged_out_host_bytes())
            .sum();
        if freed > 0 {
            self.paged_out_bytes.fetch_add(freed, Ordering::Relaxed);
            // The memory given back must show in the next reading of what is available.
            crate::flush_async_host_decommits();
        }
        freed
    }

    /// `give_up_paged_out_beside`, unless the pool looked within
    /// `PAGED_OUT_PROBE_INTERVAL_MS`.
    fn give_up_paged_out_if_due(&self, exclude_id: usize) -> usize {
        let now_ms = self.made.elapsed().as_millis() as u64 + 1;
        let last = self.paged_out_probe_ms.load(Ordering::Acquire);
        if last != 0 && now_ms < last.saturating_add(PAGED_OUT_PROBE_INTERVAL_MS) {
            return 0;
        }
        self.give_up_paged_out_beside(exclude_id)
    }

    fn snapshot_holders_lru(&self) -> Vec<Arc<dyn HostRamReclaimer>> {
        let mut guard = self.holders.lock().unwrap();
        let mut live = Vec::with_capacity(guard.len());
        guard.retain(|w| match w.upgrade() {
            Some(arc) => {
                live.push(arc);
                true
            }
            None => false,
        });
        drop(guard);
        live.sort_by_key(|h| h.last_used_tick());
        live
    }

    /// Tier 1: reclaims CUDA page-locked host registrations from idle LRU holders (`0` disk I/O).
    pub fn reclaim_pinned_quota(&self, need_bytes: usize, exclude_id: usize) -> usize {
        if need_bytes == 0 {
            return 0;
        }
        let target = need_bytes.saturating_add(REGISTERABLE_PIN_HYSTERESIS_BYTES);
        let mut freed = 0usize;
        let _as_it_came = crate::ThreadBinding::keep();
        for holder in self.snapshot_holders_lru() {
            if freed >= target {
                break;
            }
            if holder.host_holder_id() == exclude_id || holder.is_active_in_dma() {
                continue;
            }
            if holder.registered_pinned_bytes() == 0 {
                continue;
            }
            freed += holder.unregister_pinned_bytes(target - freed);
        }
        if freed > 0 {
            self.tier1_unregistered_bytes
                .fetch_add(freed, Ordering::Relaxed);
        }
        freed
    }

    /// How far the budget is short of `need_bytes` more: `0` when they fit. All of them when
    /// no room is established, so a caller that keeps something only when it fits does not.
    pub fn compute_tier2_shortfall(&self, need_bytes: usize) -> usize {
        if need_bytes == 0 {
            return 0;
        }
        self.shortfall_of(need_bytes).unwrap_or(need_bytes)
    }

    /// How far what is held on the host, with `need_bytes` more, is past the budget: what
    /// idle copies give way for. Nothing when no room is established.
    fn shortfall_beside(&self, need_bytes: usize) -> usize {
        self.shortfall_of(need_bytes).unwrap_or(0)
    }

    /// How far `need_bytes` more are past the budget, `None` when no room is established.
    fn shortfall_of(&self, need_bytes: usize) -> Option<usize> {
        let short = |room: i128| (need_bytes as i128 - room).clamp(0, usize::MAX as i128) as usize;
        match short(self.host_balance()?) {
            0 => Some(0),
            _ => {
                // Give pending unmaps a chance to satisfy the request before evicting.
                crate::flush_async_host_decommits();
                self.host_balance().map(short)
            }
        }
    }

    /// Makes room in the system's commit for `bytes` of device memory that is about to be
    /// created, for a device whose memory the system backs with commit. The commit is taken
    /// when the memory is created, whether or not the device ever pages it out to the
    /// host, so memory that is available says nothing about it. Idle host copies give way
    /// as they do for required host bytes, down to the pool's floor and what running work
    /// was admitted to allocate. The device memory is never refused here. Returns the
    /// bytes freed.
    pub fn make_commit_room_for_device(&self, bytes: usize) -> usize {
        // With nothing held there is nothing to give up, however short the commit is.
        if self.held_bytes() == 0 || self.commit_shortfall_for_device(bytes) == 0 {
            return 0;
        }
        crate::flush_async_host_decommits();
        // Copies the system has paged out hold commit like any other, and go first.
        if self.give_up_paged_out_if_due(usize::MAX) > 0 {
            crate::flush_async_host_decommits();
        }
        let freed = match self.commit_shortfall_for_device(bytes) {
            0 => 0,
            shortfall => self.evict_idle_host_bytes(shortfall, usize::MAX),
        };
        // The commit comes back only once the copies are unmapped.
        crate::flush_async_host_decommits();
        freed
    }

    /// How far the system's commit is short of `bytes` of device memory. Nothing where the
    /// system sets no commit limit or does not say what it has, and nothing for a host
    /// declared to have memory to spare (`set_high_ram`).
    pub fn commit_shortfall_for_device(&self, bytes: usize) -> usize {
        if bytes == 0 || self.high_ram.load(Ordering::Acquire) {
            return 0;
        }
        let snap = self.os_memory();
        let Some(commit) = snap.commit_avail_bytes.filter(|_| snap.total_bytes != 0) else {
            return 0;
        };
        bytes
            .saturating_add(self.headroom_bytes())
            .saturating_add(self.required_bytes())
            .saturating_sub(commit)
    }

    /// Tier 2: ensures host-RAM headroom for `need_bytes` by evicting LRU idle disk-backed
    /// weight blocks to `EvictedToDisk`. Returns total bytes evicted.
    pub fn ensure_host_ram_budget(&self, need_bytes: usize, exclude_id: usize) -> usize {
        if need_bytes == 0 {
            return 0;
        }
        match self.shortfall_to_evict(need_bytes, exclude_id) {
            0 => 0,
            shortfall => self.evict_idle_host_bytes(shortfall, exclude_id),
        }
    }

    /// `shortfall_beside`, after the copies the system has paged out have been given up:
    /// they go before any copy that is still in memory. `exclude_id` is not asked for its.
    fn shortfall_to_evict(&self, need_bytes: usize, exclude_id: usize) -> usize {
        match self.shortfall_beside(need_bytes) {
            0 => 0,
            _ if self.give_up_paged_out_if_due(exclude_id) > 0 => {
                self.shortfall_beside(need_bytes)
            }
            shortfall => shortfall,
        }
    }

    /// Brings what idle holders keep on the host back within the budget, beside the models
    /// that are loading or announced. A model that runs holds on the host whatever the device
    /// does not, over the budget if it must; this is for when it stops. Returns the bytes
    /// freed.
    pub fn settle_idle(&self) -> usize {
        match self.shortfall_to_evict(self.expected_load_bytes(), usize::MAX) {
            0 => 0,
            over => self.evict_idle_host_bytes(over, usize::MAX),
        }
    }

    /// How far what is held on the host is past the budget, counting the models that are
    /// loading or announced.
    pub fn over_budget_bytes(&self) -> usize {
        self.shortfall_beside(self.expected_load_bytes())
    }

    /// Drops idle computed results without evicting model weights.
    pub fn discard_cached_results(&self) -> usize {
        let _as_it_came = crate::ThreadBinding::keep();
        self.snapshot_holders_lru()
            .iter()
            .map(|holder| holder.discard_cached_results(usize::MAX))
            .sum()
    }

    /// Returns memory from idle results and reloadable weights. Returns the bytes freed,
    /// which is less than requested when the idle holders do not have that much.
    pub fn release(&self, bytes: usize) -> usize {
        if bytes == 0 {
            return 0;
        }
        self.give_up_paged_out_if_due(usize::MAX);
        let freed = self.evict_idle_host_bytes(bytes, usize::MAX);
        crate::flush_async_host_decommits();
        freed
    }

    /// Frees about `shortfall` bytes, and a little more so that the next few bytes do not
    /// each ask again: idle transfer buffers first, then what holders that are not in use
    /// keep, those other than `exclude_id` before `exclude_id` itself.
    fn evict_idle_host_bytes(&self, shortfall: usize, exclude_id: usize) -> usize {
        let target = shortfall.saturating_add(HOST_RAM_EVICTION_HYSTERESIS_BYTES);
        #[cfg(dk_has_cuda_hal)]
        let mut trimmed_ram = unsafe { dk_cuda_trim_staging(shortfall) };
        #[cfg(not(dk_has_cuda_hal))]
        let mut trimmed_ram = 0usize;
        if trimmed_ram >= shortfall {
            return trimmed_ram;
        }
        let _as_it_came = crate::ThreadBinding::keep();
        let holders = self.snapshot_holders_lru();
        // Other holders in the first pass, `exclude_id` in the second.
        let in_pass = |pass: usize, holder: &Arc<dyn HostRamReclaimer>| {
            (pass == 1) == (holder.host_holder_id() == exclude_id)
        };

        // Without disk I/O: host pieces that merely duplicate bytes resident in GPU VRAM go
        // before any weights that would have to be read from disk again.
        for pass in 0..2 {
            for holder in holders.iter().filter(|holder| in_pass(pass, holder)) {
                if trimmed_ram >= target {
                    break;
                }
                if holder.is_active_in_dma() || holder.held_host_bytes() == 0 {
                    continue;
                }
                trimmed_ram += holder.trim_gpu_redundant_host_bytes(target - trimmed_ram);
            }
            if trimmed_ram >= shortfall {
                return trimmed_ram;
            }
        }

        // Recomputable results give way before weights that would require a file read.
        for holder in &holders {
            trimmed_ram += holder.discard_cached_results(target - trimmed_ram);
            if trimmed_ram >= shortfall {
                return trimmed_ram;
            }
        }

        let mut disk_evicted = 0usize;
        for pass in 0..2 {
            for holder in holders.iter().filter(|holder| in_pass(pass, holder)) {
                if trimmed_ram + disk_evicted >= target {
                    break;
                }
                if holder.is_active_in_dma() || !holder.can_evict_to_disk() {
                    continue;
                }
                if holder.held_host_bytes() == 0 {
                    continue;
                }
                let got = holder.evict_host_to_disk(target - (trimmed_ram + disk_evicted));
                if got > 0 {
                    disk_evicted += got;
                    self.tier2_eviction_events.fetch_add(1, Ordering::Relaxed);
                }
            }
            if trimmed_ram + disk_evicted >= shortfall {
                break;
            }
        }

        if disk_evicted > 0 {
            self.tier2_evicted_bytes
                .fetch_add(disk_evicted, Ordering::Relaxed);
        }
        trimmed_ram + disk_evicted
    }
}

/// Whether the system has taken any of `written` out of this process's memory, judged by
/// the first page of every `PAGED_OUT_SAMPLE_STRIDE_BYTES`. Pages that were never written
/// are not in memory either, so this is asked only of bytes that were. Memory the system
/// cannot be asked about counts as in memory.
pub fn any_page_out_of_memory(written: &[u8]) -> bool {
    let first = written.as_ptr() as usize;
    let pages = (0..written.len())
        .step_by(PAGED_OUT_SAMPLE_STRIDE_BYTES)
        .map(|at| first + at);
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
            fn sysconf(name: i32) -> isize;
        }
        const SC_PAGESIZE: i32 = 30;
        let page = unsafe { sysconf(SC_PAGESIZE) }.max(4096) as usize;
        for at in pages {
            let mut in_memory = 1u8;
            let rc = unsafe { mincore((at / page * page) as *mut _, 1, &mut in_memory) };
            if rc == 0 && in_memory & 1 == 0 {
                return true;
            }
        }
        false
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct WorkingSetExInformation {
            virtual_address: usize,
            /// Bit 0 is set for a page in the working set.
            virtual_attributes: usize,
        }
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32QueryWorkingSetEx(
                process: *mut std::ffi::c_void,
                info: *mut WorkingSetExInformation,
                bytes: u32,
            ) -> i32;
        }
        let in_memory = WorkingSetExInformation { virtual_address: 0, virtual_attributes: 1 };
        let mut asked = [in_memory; 512];
        let mut pages = pages.peekable();
        while pages.peek().is_some() {
            let mut count = 0;
            for (slot, at) in asked.iter_mut().zip(&mut pages) {
                *slot = WorkingSetExInformation { virtual_address: at, ..in_memory };
                count += 1;
            }
            let bytes = (count * std::mem::size_of::<WorkingSetExInformation>()) as u32;
            let answered =
                unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), asked.as_mut_ptr(), bytes) };
            if answered != 0 && asked[..count].iter().any(|page| page.virtual_attributes & 1 == 0)
            {
                return true;
            }
        }
        false
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = pages;
        false
    }
}

/// Has the system take the whole pages within `len` bytes at `first` out of this process's
/// memory, as it does to pages left unused while memory is short. For tests. On Linux
/// the pages are discarded and read as zero afterwards; elsewhere than Linux and Windows
/// nothing happens.
///
/// # Safety
/// The bytes must be mapped, and on Linux nothing may read what they held afterwards.
#[doc(hidden)]
pub unsafe fn page_out_for_test(first: *mut u8, len: usize) {
    const PAGE: usize = 64 << 10;
    let from = (first as usize).div_ceil(PAGE) * PAGE;
    let to = (first as usize + len) / PAGE * PAGE;
    if from >= to {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_DONTNEED: i32 = 4;
        madvise(from as *mut _, to - from, MADV_DONTNEED);
    }
    #[cfg(target_os = "windows")]
    {
        extern "system" {
            fn VirtualUnlock(addr: *mut std::ffi::c_void, len: usize) -> i32;
        }
        // Unlocking pages that are not locked removes them from the working set.
        VirtualUnlock(from as *mut _, to - from);
    }
}

/// Fast (`< 25 us`) cross-platform OS host-RAM + container-cgroup / Windows-pagefile query.
pub fn query_os_host_memory_snapshot() -> OsHostMemorySnapshot {
    #[cfg(target_os = "linux")]
    {
        query_linux_host_memory()
    }
    #[cfg(target_os = "windows")]
    {
        query_windows_host_memory()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let info = crate::query_host_ram_info();
        OsHostMemorySnapshot {
            total_bytes: info.total_bytes,
            avail_bytes: info.avail_bytes,
            swap_used_bp: 0,
            commit_avail_bytes: None,
        }
    }
}

#[cfg(target_os = "linux")]
fn query_linux_host_memory() -> OsHostMemorySnapshot {
    let mut mem_total = 0usize;
    let mut mem_avail = 0usize;
    let mut swap_total = 0usize;
    let mut swap_free = 0usize;
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let Some(key) = it.next() else { continue };
            let Some(val_str) = it.next() else { continue };
            let Ok(kb) = val_str.parse::<usize>() else {
                continue;
            };
            let bytes = kb.saturating_mul(1024);
            match key {
                "MemTotal:" => mem_total = bytes,
                "MemAvailable:" => mem_avail = bytes,
                "SwapTotal:" => swap_total = bytes,
                "SwapFree:" => swap_free = bytes,
                _ => {}
            }
        }
    }
    // Respect cgroup v2/v1 container limits (Docker / RunPod pods) when tighter than host RAM.
    if let Some((cg_max, cg_working_set)) = query_linux_cgroup_memory() {
        if mem_total == 0 || cg_max < mem_total {
            mem_total = cg_max;
            let cg_avail = cg_max.saturating_sub(cg_working_set);
            if mem_avail == 0 || cg_avail < mem_avail {
                mem_avail = cg_avail;
            }
        }
    }
    let swap_used_bp = if swap_total > 0 {
        swap_total
            .saturating_sub(swap_free)
            .saturating_mul(10_000)
            / swap_total
    } else {
        0
    };
    OsHostMemorySnapshot {
        total_bytes: mem_total,
        avail_bytes: mem_avail,
        swap_used_bp,
        commit_avail_bytes: None,
    }
}

#[cfg(target_os = "linux")]
fn query_linux_cgroup_memory() -> Option<(usize, usize)> {
    let cg_text = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let mut best_limit: Option<(usize, usize)> = None;
    for line in cg_text.lines() {
        let mut parts = line.splitn(3, ':');
        let _ = parts.next()?;
        let controllers = parts.next()?;
        let rel = parts.next()?.trim_start_matches('/');
        let (root, is_v2) = if controllers.is_empty() {
            ("/sys/fs/cgroup", true)
        } else if controllers.split(',').any(|c| c == "memory") {
            ("/sys/fs/cgroup/memory", false)
        } else {
            continue;
        };
        let dir = if rel.is_empty() {
            std::path::PathBuf::from(root)
        } else {
            std::path::Path::new(root).join(rel)
        };
        let max_file = if is_v2 {
            "memory.max"
        } else {
            "memory.limit_in_bytes"
        };
        let cur_file = if is_v2 {
            "memory.current"
        } else {
            "memory.usage_in_bytes"
        };
        let Some(limit) = std::fs::read_to_string(dir.join(max_file))
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0 && v < (1usize << 60))
        else {
            continue;
        };
        let usage = std::fs::read_to_string(dir.join(cur_file))
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
        // Only the inactive list counts as available, as in the working set that container
        // runtimes and ComfyUI compute, so this pool and its host agree on what is free. A
        // loader keeps the pages it has finished with off the active list
        // (`release_open_file_pages`), or a checkpoint just read would count as memory in use.
        let inactive_key = if is_v2 {
            "inactive_file"
        } else {
            "total_inactive_file"
        };
        let inactive = std::fs::read_to_string(dir.join("memory.stat"))
            .ok()
            .and_then(|st| {
                st.lines().find_map(|l| {
                    let mut w = l.split_whitespace();
                    (w.next()? == inactive_key)
                        .then(|| w.next()?.parse::<usize>().ok())
                        .flatten()
                })
            })
            .unwrap_or(0);
        let working = usage.saturating_sub(inactive);
        if best_limit.map_or(true, |(b, _)| limit < b) {
            best_limit = Some((limit, working));
        }
    }
    best_limit
}

#[cfg(target_os = "windows")]
fn query_windows_host_memory() -> OsHostMemorySnapshot {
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
    let mut ms = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut ms) };
    if ok == 0 {
        return OsHostMemorySnapshot::default();
    }
    // In Win32 MEMORYSTATUSEX, `ull_total_page_file` is total system CommitLimit (physical RAM +
    // pagefile.sys), so `commit_used = ull_total_page_file - ull_avail_page_file` includes all
    // normal VirtualAlloc RAM commits. This estimate does not measure paging activity.
    let commit_used = ms
        .ull_total_page_file
        .saturating_sub(ms.ull_avail_page_file);
    let pagefile_cap = ms.ull_total_page_file.saturating_sub(ms.ull_total_phys);
    let pagefile_spill = commit_used.saturating_sub(ms.ull_total_phys);
    let swap_used_bp = if pagefile_spill == 0 {
        0
    } else if pagefile_cap > 0 {
        ((pagefile_spill.saturating_mul(10_000)).min(pagefile_cap * 10_000) / pagefile_cap) as usize
    } else {
        10_000
    };
    OsHostMemorySnapshot {
        total_bytes: ms.ull_total_phys as usize,
        avail_bytes: ms.ull_avail_phys as usize,
        swap_used_bp,
        // What this process can still commit: the system's limit less what every process
        // has committed, or what a limit on the process itself leaves when that is less.
        commit_avail_bytes: Some(ms.ull_avail_page_file as usize),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    /// What the system says it has, for a test that says it in the system's place.
    pub(super) static OS_MEMORY: Mutex<Option<OsHostMemorySnapshot>> = Mutex::new(None);

    /// Puts the system's own word back when the test ends.
    struct OsSays;

    impl Drop for OsSays {
        fn drop(&mut self) {
            *OS_MEMORY.lock().unwrap() = None;
        }
    }

    fn os_says(snap: OsHostMemorySnapshot) -> OsSays {
        *OS_MEMORY.lock().unwrap() = Some(snap);
        OsSays
    }

    /// The system has `avail` bytes of memory and `commit` bytes of commit left above the
    /// pool's floor, or no commit limit.
    fn os_has(avail: usize, commit: Option<usize>) -> OsSays {
        let floor = HostRamPool::global().headroom_bytes();
        os_says(OsHostMemorySnapshot {
            total_bytes: 64 << 30,
            avail_bytes: floor + avail,
            swap_used_bp: 0,
            commit_avail_bytes: commit.map(|commit| floor + commit),
        })
    }

    /// A copy that is given up goes back to the pool and to the system.
    fn give_back(bytes: usize) {
        HostRamPool::global().note_free(bytes);
        if let Some(snap) = OS_MEMORY.lock().unwrap().as_mut() {
            snap.avail_bytes += bytes;
            if let Some(commit) = snap.commit_avail_bytes.as_mut() {
                *commit += bytes;
            }
        }
    }

    /// A model's host copies: counted in the pool, given up when it is not running.
    struct Copies {
        held: AtomicUsize,
        running: AtomicBool,
        /// Bytes of `held` the system has paged out, and how often the pool asked for them.
        paged_out: AtomicUsize,
        asked_for_paged_out: AtomicUsize,
    }

    impl Copies {
        fn holding(bytes: usize) -> Arc<Self> {
            let copies = Arc::new(Self {
                held: AtomicUsize::new(bytes),
                running: AtomicBool::new(false),
                paged_out: AtomicUsize::new(0),
                asked_for_paged_out: AtomicUsize::new(0),
            });
            let pool = HostRamPool::global();
            pool.note_alloc(bytes);
            pool.register_holder(Arc::downgrade(&copies) as Weak<dyn HostRamReclaimer>);
            copies
        }

        fn held(&self) -> usize {
            self.held.load(Ordering::Acquire)
        }
    }

    impl Drop for Copies {
        fn drop(&mut self) {
            HostRamPool::global().note_free(self.held());
        }
    }

    impl HostRamReclaimer for Copies {
        fn host_holder_id(&self) -> usize {
            self as *const Self as usize
        }
        fn last_used_tick(&self) -> u64 {
            0
        }
        fn is_active_in_dma(&self) -> bool {
            self.running.load(Ordering::Acquire)
        }
        fn can_evict_to_disk(&self) -> bool {
            true
        }
        fn held_host_bytes(&self) -> usize {
            self.held()
        }
        fn registered_pinned_bytes(&self) -> usize {
            0
        }
        fn unregister_pinned_bytes(&self, _: usize) -> usize {
            0
        }
        fn evict_host_to_disk(&self, target_bytes: usize) -> usize {
            let freed = self.held().min(target_bytes);
            self.held.fetch_sub(freed, Ordering::AcqRel);
            give_back(freed);
            freed
        }
        fn drop_paged_out_host_bytes(&self) -> usize {
            self.asked_for_paged_out.fetch_add(1, Ordering::AcqRel);
            let freed = self.paged_out.swap(0, Ordering::AcqRel).min(self.held());
            self.held.fetch_sub(freed, Ordering::AcqRel);
            give_back(freed);
            freed
        }
    }

    /// What the system has paged out is found wherever it lies in a copy, and bytes still
    /// in memory are not mistaken for it.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn a_paged_out_page_is_found_anywhere_in_a_copy_and_not_among_pages_in_memory() {
        let mut copy = vec![1u8; 6 * MIB];
        assert!(!any_page_out_of_memory(&copy));
        // Neither the first page nor the last: the copy's second and third MiB.
        unsafe { page_out_for_test(copy[MIB..].as_mut_ptr(), 2 * MIB) };
        assert!(any_page_out_of_memory(&copy));
        assert!(!any_page_out_of_memory(&copy[..MIB]));
        assert!(!any_page_out_of_memory(&copy[3 * MIB..]));
    }

    /// The pool is the process's: these tests take it in turn and measure against a cap
    /// they set, with the machine's own memory left out.
    fn pool_with_room(room: usize) -> (std::sync::MutexGuard<'static, ()>, &'static HostRamPool) {
        let guard = crate::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_high_ram(true);
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + room));
        (guard, pool)
    }

    fn restore(pool: &HostRamPool) {
        pool.set_explicit_cap_bytes(None);
        pool.set_high_ram(false);
    }

    #[test]
    fn an_optional_copy_leaves_the_room_running_work_was_admitted_for() {
        let (_guard, pool) = pool_with_room(10 * MIB);
        assert_eq!(pool.optional_room_bytes(), 10 * MIB);
        assert!(pool.admit_optional(10 * MIB, 0));
        assert!(!pool.admit_optional(10 * MIB + 1, 0));

        let required = pool.admit_required(8 * MIB);
        assert_eq!(pool.optional_room_bytes(), 2 * MIB);
        assert!(pool.admit_optional(2 * MIB, 0));
        assert!(!pool.admit_optional(4 * MIB, 0), "a copy took room admitted to running work");
        // A second job's admission counts beside the first.
        let other = pool.admit_required(2 * MIB);
        assert!(!pool.admit_optional(MIB, 0));
        drop(other);

        // What the work has allocated is held, and is not left room for a second time.
        let allocated = Copies::holding(6 * MIB);
        allocated.running.store(true, Ordering::Release);
        assert_eq!(pool.optional_room_bytes(), 0);
        assert_eq!(required.note_allocated(6 * MIB), 6 * MIB);
        assert_eq!((required.bytes(), pool.optional_room_bytes()), (2 * MIB, 2 * MIB));
        assert_eq!(required.note_allocated(6 * MIB), 2 * MIB, "an admission gave back more than it counted");
        assert_eq!(pool.optional_room_bytes(), 4 * MIB);
        drop(required);
        assert!(pool.admit_optional(4 * MIB, 0));
        assert_eq!(pool.required_bytes(), 0);
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() - MIB));
        assert_eq!(pool.optional_room_bytes(), 0);
        assert_eq!(pool.over_budget_bytes(), MIB);
        assert_eq!(pool.compute_tier2_shortfall(2 * MIB), 3 * MIB);
        restore(pool);
    }

    /// An optional copy asks no holder for its paged-out copies. Room that running work
    /// requires does, but not of the holder it is for, which may be in the middle of its
    /// own work; and a call that is admitted before it runs asks every holder.
    #[test]
    fn the_holder_an_admission_is_for_is_not_asked_for_its_paged_out_copies() {
        let (_guard, pool) = pool_with_room(64 * MIB);
        let paged_out = |bytes| {
            let copies = Copies::holding(bytes);
            copies.paged_out.store(bytes, Ordering::Release);
            copies
        };
        let (own, other) = (paged_out(8 * MIB), paged_out(8 * MIB));
        let asked = |copies: &Copies| copies.asked_for_paged_out.swap(0, Ordering::AcqRel);
        // The pool looks at most once in a while; each step here is due a look.
        let due = || pool.paged_out_probe_ms.store(0, Ordering::Release);

        due();
        assert!(pool.admit_optional(MIB, own.host_holder_id()));
        assert_eq!((asked(&own), asked(&other)), (0, 0));
        assert_eq!((own.held(), other.held()), (8 * MIB, 8 * MIB));

        // Required room for the same holder, with none left under the cap.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));
        due();
        pool.ensure_host_ram_budget(MIB, own.host_holder_id());
        assert_eq!((asked(&own), asked(&other)), (0, 1));
        assert_eq!((own.held(), other.held()), (8 * MIB, 0));

        // A call admitted before it runs is no holder's: everyone is asked.
        assert_eq!(pool.give_up_paged_out(), 8 * MIB);
        assert_eq!((asked(&own), own.held()), (1, 0));
        restore(pool);
    }

    /// A cap and the system's available memory are each honored whatever room the other
    /// leaves: an optional copy needs room under both.
    #[test]
    fn an_optional_copy_needs_room_under_the_cap_and_in_available_memory() {
        // Held until the copies below are let go: they count in the pool until then.
        let _guard = crate::device_test_guard();
        let pool = HostRamPool::global();
        let total = query_os_host_memory_snapshot().total_bytes;
        if total == 0 {
            // The system does not say what it has: only a cap can be honored.
            return;
        }
        pool.set_high_ram(false);
        let idle = Copies::holding(8 * MIB);
        let busy = Copies::holding(4 * MIB);
        busy.running.store(true, Ordering::Release);

        // The cap has room, and the floor is more memory than the machine has.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + 64 * MIB));
        pool.set_headroom_bytes(Some(total));
        assert!(!pool.admit_optional(MIB, usize::MAX), "a copy was kept under the floor");
        assert_eq!(pool.optional_room_bytes(), 0);
        // Required work is not refused; idle copies give way to it.
        let required = pool.admit_required(MIB);
        assert_eq!((idle.held(), busy.held()), (0, 4 * MIB));
        drop(required);

        // The pool's own floor again, and a cap with no room.
        pool.set_headroom_bytes(None);
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));
        assert!(!pool.admit_optional(MIB, usize::MAX), "a copy was kept past the cap");
        assert_eq!(pool.optional_room_bytes(), 0);

        pool.set_explicit_cap_bytes(None);
    }

    /// The pool's own measure, with no cap: what the system says it has.
    fn pool_on_the_systems_word() -> (std::sync::MutexGuard<'static, ()>, &'static HostRamPool) {
        let guard = crate::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_high_ram(false);
        pool.set_explicit_cap_bytes(None);
        (guard, pool)
    }

    /// Commit and available memory are each honored whatever room the other leaves: half
    /// a machine's memory can be free with no commit left, and the other way round.
    #[test]
    fn an_optional_copy_needs_room_in_commit_whatever_memory_is_available() {
        let (_guard, pool) = pool_on_the_systems_word();
        let idle = Copies::holding(8 * MIB);
        let busy = Copies::holding(4 * MIB);
        busy.running.store(true, Ordering::Release);

        let os = os_has(32 << 30, Some(2 * MIB));
        assert_eq!(pool.optional_room_bytes(), 2 * MIB);
        assert!(pool.admit_optional(2 * MIB, usize::MAX));
        // No copy gives its commit up for an optional copy, idle or in use.
        assert!(!pool.admit_optional(4 * MIB, usize::MAX));
        assert_eq!((idle.held(), busy.held()), (8 * MIB, 4 * MIB));
        drop(os);

        let os = os_has(MIB, Some(32 << 30));
        assert_eq!(pool.optional_room_bytes(), MIB);
        drop(os);
        // A system with no commit limit goes by its memory alone.
        let os = os_has(3 * MIB, None);
        assert_eq!(pool.optional_room_bytes(), 3 * MIB);
        drop(os);

        // Required work is not refused for want of commit; idle copies give way to it.
        let _os = os_has(32 << 30, Some(0));
        let required = pool.admit_required(MIB);
        assert_eq!((idle.held(), busy.held()), (0, 4 * MIB));
        drop(required);
    }

    /// Device memory the system backs with commit takes it when the memory is created.
    /// Idle copies give theirs up first when what is left would not do, however much
    /// memory is available, and nothing gives way while it does.
    #[test]
    fn idle_copies_give_way_before_device_memory_takes_the_commit_left() {
        let (_guard, pool) = pool_on_the_systems_word();
        let idle = Copies::holding(8 * MIB);
        let busy = Copies::holding(4 * MIB);
        busy.running.store(true, Ordering::Release);

        // Commit to spare and no memory available: a device page costs no memory.
        let os = os_has(0, Some(64 * MIB));
        assert_eq!(pool.make_commit_room_for_device(32 * MIB), 0);
        assert_eq!(idle.held(), 8 * MIB);
        drop(os);

        // Memory to spare and 16 MiB of commit, 4 of them admitted to running work.
        let os = os_has(32 << 30, Some(16 * MIB));
        let required = pool.admit_required(4 * MIB);
        assert_eq!(idle.held(), 8 * MIB);
        assert_eq!(pool.commit_shortfall_for_device(32 * MIB), 20 * MIB);
        assert_eq!(pool.make_commit_room_for_device(32 * MIB), 8 * MIB);
        assert_eq!((idle.held(), busy.held()), (0, 4 * MIB));
        drop((required, os));

        // No commit limit, or a host declared to have memory to spare: nothing is asked.
        let idle = Copies::holding(8 * MIB);
        let os = os_has(0, None);
        assert_eq!(pool.commit_shortfall_for_device(32 * MIB), 0);
        drop(os);
        let _os = os_has(0, Some(0));
        pool.set_high_ram(true);
        assert_eq!(pool.make_commit_room_for_device(32 * MIB), 0);
        assert_eq!(idle.held(), 8 * MIB);
        pool.set_high_ram(false);
    }

    /// When the system does not say what it has, no optional copy is made and none that is
    /// held gives way for one; required work goes on. A cap or `high_ram` is the caller's
    /// own word for the room there is.
    #[test]
    fn no_optional_copy_is_made_when_nothing_says_there_is_room() {
        let (_guard, pool) = pool_on_the_systems_word();
        let idle = Copies::holding(8 * MIB);
        let _os = os_says(OsHostMemorySnapshot::default());

        assert!(!pool.admit_optional(MIB, usize::MAX));
        assert_eq!(pool.optional_room_bytes(), 0);
        assert_eq!(pool.compute_tier2_shortfall(MIB), MIB);
        let required = pool.admit_required(MIB);
        assert_eq!(idle.held(), 8 * MIB);
        drop(required);

        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + 2 * MIB));
        assert_eq!(pool.optional_room_bytes(), 2 * MIB);
        assert!(pool.admit_optional(2 * MIB, usize::MAX));
        assert_eq!(pool.compute_tier2_shortfall(3 * MIB), MIB);

        pool.set_explicit_cap_bytes(None);
        pool.set_high_ram(true);
        assert!(pool.admit_optional(64 * MIB, usize::MAX));
        assert_eq!(idle.held(), 8 * MIB);
        pool.set_high_ram(false);
    }

    /// Room that running work requires is made by idle copies, those of other holders
    /// before the holder's own, and never by copies in use. An optional copy makes none:
    /// it is kept only in room that is already there.
    #[test]
    fn required_work_displaces_idle_copies_and_an_optional_copy_displaces_none() {
        let (_guard, pool) = pool_with_room(0);
        let idle = Copies::holding(8 * MIB);
        let own = Copies::holding(8 * MIB);
        let busy = Copies::holding(8 * MIB);
        busy.running.store(true, Ordering::Release);
        // The cap is what the three hold: nothing more fits until something gives way.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));

        assert!(!pool.admit_optional(4 * MIB, own.host_holder_id()));
        assert_eq!(pool.optional_room_bytes(), 0);
        assert_eq!((idle.held(), own.held(), busy.held()), (8 * MIB, 8 * MIB, 8 * MIB));

        // Bytes `own` must allocate: the idle copies of another holder go first, and the
        // room they leave is there for an optional copy too.
        pool.ensure_host_ram_budget(4 * MIB, own.host_holder_id());
        assert_eq!((idle.held(), own.held(), busy.held()), (0, 8 * MIB, 8 * MIB));
        assert!(pool.admit_optional(4 * MIB, own.host_holder_id()));

        // With no other idle holder left its own idle copies go, and still none in use.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));
        let required = pool.admit_required(4 * MIB);
        assert_eq!((own.held(), busy.held()), (0, 8 * MIB));
        drop(required);
        restore(pool);
    }
}
