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
//!   explicit host-RAM cap is exceeded or live OS available RAM drops below ComfyUI's
//!   platform floor (`2.0 GiB` `MemAvailable`/cgroup floor on Linux; `1.0 GiB` physical
//!   available or `>= 5.0%` swap/pagefile growth on Windows), with `256 MiB` hysteresis.
//!   A host application raises the floor with `set_headroom_bytes` (or
//!   `DK_HOST_RAM_HEADROOM_MIB`) and asks for memory back with `release`.
//!
//! The same budget decides which host copies may stay. A copy that only saves a later read
//! is optional: it is kept while it fits (`admit_optional`), whichever model or device it
//! belongs to, with idle copies of other models giving way to the model that runs, and it
//! is given up when memory runs short. What running work must allocate is required: its
//! admission (`admit_required`) makes idle copies give way and keeps optional copies from
//! taking that room before the work has allocated it.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

pub const REGISTERABLE_PIN_HYSTERESIS_BYTES: usize = 2 << 30;
pub const HOST_RAM_EVICTION_HYSTERESIS_BYTES: usize = 256 << 20;
pub const LINUX_MIN_AVAIL_HOST_RAM_BYTES: usize = 2 << 30;
pub const WINDOWS_EMERGENCY_AVAIL_HOST_RAM_BYTES: usize = 1 << 30;
pub const WINDOWS_SWAP_GROWTH_THRESHOLD_BP: usize = 500; // 5.00% in basis points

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
    pub tier1_unregistered_bytes: usize,
    pub tier2_evicted_bytes: usize,
    pub tier2_reloaded_bytes: usize,
    pub tier2_eviction_events: usize,
    pub tier2_reload_events: usize,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct OsHostMemorySnapshot {
    pub total_bytes: usize,
    pub avail_bytes: usize,
    /// Pagefile / swap usage in basis points (`0..=10000`, where `500` = `5.00%`).
    pub swap_used_bp: usize,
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
    baseline_swap_bp: AtomicUsize,
    tier1_unregistered_bytes: AtomicUsize,
    tier2_evicted_bytes: AtomicUsize,
    tier2_reloaded_bytes: AtomicUsize,
    tier2_eviction_events: AtomicUsize,
    tier2_reload_events: AtomicUsize,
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
            let snap = query_os_host_memory_snapshot();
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
                baseline_swap_bp: AtomicUsize::new(snap.swap_used_bp),
                tier1_unregistered_bytes: AtomicUsize::new(0),
                tier2_evicted_bytes: AtomicUsize::new(0),
                tier2_reloaded_bytes: AtomicUsize::new(0),
                tier2_eviction_events: AtomicUsize::new(0),
                tier2_reload_events: AtomicUsize::new(0),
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

    pub fn set_explicit_cap_bytes(&self, cap: Option<usize>) {
        self.explicit_cap_bytes
            .store(cap.unwrap_or(0), Ordering::Release);
    }

    pub fn explicit_cap_bytes(&self) -> Option<usize> {
        let v = self.explicit_cap_bytes.load(Ordering::Acquire);
        (v > 0).then_some(v)
    }

    /// Sets how much host memory the pool leaves available to the rest of the system, for a
    /// host application that needs more than the platform's own floor: one that drops its
    /// caches when available memory falls under a threshold sets that threshold here.
    /// `None` returns to the platform floor.
    pub fn set_headroom_bytes(&self, headroom: Option<usize>) {
        self.headroom_bytes
            .store(headroom.unwrap_or(0), Ordering::Release);
    }

    /// Host memory the pool leaves available: the platform floor, or what the host
    /// application asked for when that is more.
    pub fn headroom_bytes(&self) -> usize {
        let platform_floor = if cfg!(target_os = "windows") {
            WINDOWS_EMERGENCY_AVAIL_HOST_RAM_BYTES
        } else {
            LINUX_MIN_AVAIL_HOST_RAM_BYTES
        };
        self.headroom_bytes
            .load(Ordering::Acquire)
            .max(platform_floor)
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

    /// Whether the running model `holder_id` may keep a host copy of `bytes` that it does
    /// not need to run: the copy fits within the budget beside what running work was
    /// admitted to allocate, after idle copies of other holders have given way to it. Every
    /// model and device asks the same question of the same memory; nothing is set aside
    /// for one of them. A copy kept this way is given up again through `release` and the
    /// pool's own eviction.
    pub fn admit_optional(&self, bytes: usize, holder_id: usize) -> bool {
        let beside = bytes.saturating_add(self.required_bytes());
        match self.shortfall_beside(beside) {
            0 => true,
            shortfall => {
                self.evict_idle_host_bytes(shortfall, holder_id, false) > 0
                    && self.shortfall_beside(beside) == 0
            }
        }
    }

    /// How many bytes of optional copies fit now, for sizing work that can use more host
    /// memory when there is some: `admit_optional` answers for one copy when it is made.
    pub fn optional_room_bytes(&self) -> usize {
        self.room_bytes().saturating_sub(self.required_bytes())
    }

    /// Bytes that can be added to what is held before the budget is passed, as
    /// `shortfall_beside` measures it, without waiting for memory that is being returned.
    fn room_bytes(&self) -> usize {
        let held = self.held_bytes.load(Ordering::Relaxed);
        let cap = self.explicit_cap_bytes.load(Ordering::Acquire);
        let cap_room = if cap > 0 {
            cap.saturating_sub(held)
        } else {
            usize::MAX
        };
        if self.high_ram.load(Ordering::Acquire) {
            return cap_room;
        }
        let snap = query_os_host_memory_snapshot();
        if snap.total_bytes == 0 {
            return cap_room;
        }
        let headroom = self.headroom_bytes();
        let phys_ceiling = snap.total_bytes.saturating_sub(headroom.max(2 << 30));
        let phys_room = if phys_ceiling > 0 {
            phys_ceiling.saturating_sub(held)
        } else {
            usize::MAX
        };
        let mut avail_room = snap.avail_bytes.saturating_sub(headroom);
        if cfg!(target_os = "windows") {
            let base_swap = self.baseline_swap_bp.load(Ordering::Relaxed);
            if snap.swap_used_bp.saturating_sub(base_swap) >= WINDOWS_SWAP_GROWTH_THRESHOLD_BP {
                avail_room = avail_room.min(snap.avail_bytes.saturating_sub(4 << 30));
            }
        }
        cap_room.min(phys_room).min(avail_room)
    }

    /// How many bytes of file cache the system can take on before available memory falls
    /// under the pool's floor. File cache already held counts as available, so this is also
    /// how much a loader may read ahead of itself without pushing out pages it has not used.
    pub fn file_cache_room_bytes(&self) -> usize {
        if self.high_ram.load(Ordering::Acquire) {
            return usize::MAX;
        }
        let snap = query_os_host_memory_snapshot();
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
    }

    pub fn held_bytes(&self) -> usize {
        self.held_bytes.load(Ordering::Relaxed)
    }

    pub fn stats(&self) -> HostRamPoolStats {
        let snap = query_os_host_memory_snapshot();
        HostRamPoolStats {
            held_host_bytes: self.held_bytes(),
            peak_held_host_bytes: self.peak_held_bytes.load(Ordering::Relaxed),
            explicit_cap_bytes: self.explicit_cap_bytes.load(Ordering::Relaxed),
            headroom_bytes: self.headroom_bytes(),
            required_host_bytes: self.required_bytes(),
            high_ram: self.high_ram.load(Ordering::Relaxed),
            os_total_ram_bytes: snap.total_bytes,
            os_avail_ram_bytes: snap.avail_bytes,
            tier1_unregistered_bytes: self.tier1_unregistered_bytes.load(Ordering::Relaxed),
            tier2_evicted_bytes: self.tier2_evicted_bytes.load(Ordering::Relaxed),
            tier2_reloaded_bytes: self.tier2_reloaded_bytes.load(Ordering::Relaxed),
            tier2_eviction_events: self.tier2_eviction_events.load(Ordering::Relaxed),
            tier2_reload_events: self.tier2_reload_events.load(Ordering::Relaxed),
        }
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

    /// Computes how many bytes must be evicted to disk before allocating `need_bytes`.
    pub fn compute_tier2_shortfall(&self, need_bytes: usize) -> usize {
        if need_bytes == 0 {
            return 0;
        }
        self.shortfall_beside(need_bytes)
    }

    /// How far what is held on the host, with `need_bytes` more, is past the budget.
    fn shortfall_beside(&self, need_bytes: usize) -> usize {
        let held = self.held_bytes.load(Ordering::Relaxed);
        let cap = self.explicit_cap_bytes.load(Ordering::Acquire);
        let cap_shortfall = if cap > 0 {
            held.saturating_add(need_bytes).saturating_sub(cap)
        } else {
            0
        };

        let os_shortfall = if self.high_ram.load(Ordering::Acquire) {
            0
        } else {
            let snap = query_os_host_memory_snapshot();
            if snap.total_bytes == 0 {
                0
            } else {
                // Never hold more packed host weights in RAM than physical RAM minus the OS
                // reserve (e.g. 30 GiB ceiling on a 32 GiB PC), preventing 50+ GiB multi-stage
                // workflows from pushing Windows into pagefile.sys thrash or commit exhaustion.
                let headroom = self.headroom_bytes();
                let phys_ceiling = snap.total_bytes.saturating_sub(headroom.max(2 << 30));
                let phys_shortfall = if phys_ceiling > 0 {
                    held.saturating_add(need_bytes).saturating_sub(phys_ceiling)
                } else {
                    0
                };
                let avail_shortfall = if cfg!(target_os = "windows") {
                    let base_swap = self.baseline_swap_bp.load(Ordering::Relaxed);
                    let swap_growth = snap.swap_used_bp.saturating_sub(base_swap);
                    let emergency = headroom.saturating_add(need_bytes);
                    if snap.avail_bytes < emergency {
                        emergency - snap.avail_bytes
                    } else if swap_growth >= WINDOWS_SWAP_GROWTH_THRESHOLD_BP
                        && snap.avail_bytes < (4usize << 30).saturating_add(need_bytes)
                    {
                        need_bytes
                    } else {
                        0
                    }
                } else {
                    let floor = headroom.saturating_add(need_bytes);
                    floor.saturating_sub(snap.avail_bytes)
                };
                if avail_shortfall > 0 {
                    // Flush any background OS munmap/VirtualFree jobs before committing to a
                    // disk eviction so recently dropped buffers count toward OS free RAM.
                    crate::flush_async_host_decommits();
                    let snap2 = query_os_host_memory_snapshot();
                    let avail2 = if cfg!(target_os = "windows") {
                        let emergency = headroom.saturating_add(need_bytes);
                        emergency.saturating_sub(snap2.avail_bytes)
                    } else {
                        let floor = headroom.saturating_add(need_bytes);
                        floor.saturating_sub(snap2.avail_bytes)
                    };
                    phys_shortfall.max(avail2)
                } else {
                    phys_shortfall
                }
            }
        };

        cap_shortfall.max(os_shortfall)
    }

    /// Tier 2: ensures host-RAM headroom for `need_bytes` by evicting LRU idle disk-backed
    /// weight blocks to `EvictedToDisk`. Returns total bytes evicted.
    pub fn ensure_host_ram_budget(&self, need_bytes: usize, exclude_id: usize) -> usize {
        let shortfall = self.compute_tier2_shortfall(need_bytes);
        if shortfall == 0 {
            return 0;
        }
        self.evict_idle_host_bytes(shortfall, exclude_id, true)
    }

    /// Brings what idle holders keep on the host back within the budget, beside the models
    /// that are loading or announced. A model that runs holds on the host whatever the device
    /// does not, over the budget if it must; this is for when it stops. Returns the bytes
    /// freed.
    pub fn settle_idle(&self) -> usize {
        match self.over_budget_bytes() {
            0 => 0,
            over => self.evict_idle_host_bytes(over, usize::MAX, true),
        }
    }

    /// How far what is held on the host is past the budget, counting the models that are
    /// loading or announced.
    pub fn over_budget_bytes(&self) -> usize {
        self.shortfall_beside(self.expected_load_bytes())
    }

    /// Drops idle computed results without evicting model weights.
    pub fn discard_cached_results(&self) -> usize {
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
        let freed = self.evict_idle_host_bytes(bytes, usize::MAX, true);
        crate::flush_async_host_decommits();
        freed
    }

    /// Frees about `shortfall` bytes from holders that are not in use, those other than
    /// `exclude_id` first. For `required` bytes, idle transfer buffers and then
    /// `exclude_id` itself give way too; an optional copy of `exclude_id` displaces neither.
    fn evict_idle_host_bytes(&self, shortfall: usize, exclude_id: usize, required: bool) -> usize {
        // A cache handoff is not memory pressure. Keep unrelated idle blocks
        // instead of evicting an extra 256 MiB for every optional copy.
        let target = if required {
            shortfall.saturating_add(HOST_RAM_EVICTION_HYSTERESIS_BYTES)
        } else {
            shortfall
        };
        #[cfg(dk_has_cuda_hal)]
        let mut trimmed_ram = if required {
            unsafe { dk_cuda_trim_staging(shortfall) }
        } else {
            0
        };
        #[cfg(not(dk_has_cuda_hal))]
        let mut trimmed_ram = 0usize;
        if trimmed_ram >= shortfall {
            return trimmed_ram;
        }
        let holders = self.snapshot_holders_lru();
        let passes = if required { 2 } else { 1 };

        // Pass 0 (0 disk I/O): drop host pieces that merely duplicate bytes currently resident in
        // GPU VRAM before ever evicting non-resident weights to disk.
        for pass in 0..passes {
            for holder in &holders {
                if trimmed_ram >= target {
                    break;
                }
                let is_self = holder.host_holder_id() == exclude_id;
                if (pass == 0 && is_self) || (pass == 1 && !is_self) {
                    continue;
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
            if !required && holder.host_holder_id() == exclude_id {
                continue;
            }
            trimmed_ram += holder.discard_cached_results(target - trimmed_ram);
            if trimmed_ram >= shortfall {
                return trimmed_ram;
            }
        }

        let mut disk_evicted = 0usize;
        // Pass 1: evict from other idle disk-repackable holders before touching `exclude_id`.
        for pass in 0..passes {
            for holder in &holders {
                if trimmed_ram + disk_evicted >= target {
                    break;
                }
                let is_self = holder.host_holder_id() == exclude_id;
                if (pass == 0 && is_self) || (pass == 1 && !is_self) {
                    continue;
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
    // normal VirtualAlloc RAM commits. Only commits exceeding `ull_total_phys` represent actual
    // pagefile overflow beyond physical RAM.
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    /// A model's host copies: counted in the pool, given up when it is not running.
    struct Copies {
        held: AtomicUsize,
        running: AtomicBool,
    }

    impl Copies {
        fn holding(bytes: usize) -> Arc<Self> {
            let copies = Arc::new(Self {
                held: AtomicUsize::new(bytes),
                running: AtomicBool::new(false),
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
            HostRamPool::global().note_free(freed);
            freed
        }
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
        restore(pool);
    }

    #[test]
    fn the_running_model_displaces_idle_copies_of_others_and_never_copies_in_use() {
        let (_guard, pool) = pool_with_room(0);
        let idle = Copies::holding(8 * MIB);
        let own = Copies::holding(8 * MIB);
        let busy = Copies::holding(8 * MIB);
        busy.running.store(true, Ordering::Release);
        // The cap is what the three hold: nothing more fits until something gives way.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));

        // Its own idle copies are not traded for another copy of its own.
        idle.running.store(true, Ordering::Release);
        assert!(!pool.admit_optional(4 * MIB, own.host_holder_id()));
        assert_eq!((idle.held(), own.held(), busy.held()), (8 * MIB, 8 * MIB, 8 * MIB));

        idle.running.store(false, Ordering::Release);
        assert!(pool.admit_optional(4 * MIB, own.host_holder_id()));
        assert_eq!((idle.held(), own.held(), busy.held()), (4 * MIB, 8 * MIB, 8 * MIB));

        // Required bytes take the model's own idle copies too, and still none in use.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));
        let required = pool.admit_required(4 * MIB);
        assert_eq!((own.held(), busy.held()), (0, 8 * MIB));
        drop(required);
        restore(pool);
    }
}
