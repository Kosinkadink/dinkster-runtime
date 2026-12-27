//! `PhysicalVmmPool`: the one owner of a device's memory.
//!
//! Every allocation the runtime makes on a device is taken from that device's pool, which is
//! shared by every backend opened on the device in this process. The pool is the only code
//! that creates, maps, unmaps, and releases physical device memory, so it knows what is held
//! and for what, how much is free, and how many driver memory calls were made.
//!
//! Memory is handed out as spans of a reserved address range: a first span that brings the
//! length to a whole number of pages, then pages of `POOL_PAGE_BYTES`. The driver maps a
//! handle only whole and at offset zero, so one handle backs one span. Spans of equal size
//! are interchangeable, which lets a page taken back from weights back a workspace without
//! going through the driver's allocator.
//!
//! When a request does not fit, the pool asks the holders registered with it to give memory
//! back (`VramReclaimer`), and before them the application the process shares the device
//! with. A request is refused only when that leaves too little.
//!
//! Two kinds of device memory cannot be taken from the pool. What the driver and its
//! libraries allocate for themselves (the context, `cuBLASLt` plans, captured graphs) is
//! the device memory the process holds, as NVML reports it by process, less
//! `PoolStats::held_bytes`; it lowers `free_bytes` through the device's own free figure.
//! The temporary workspace a CUTLASS kernel allocates when the workspace it was given is
//! too small is counted by the kernel and reported as `PoolStats::kernel_fallback_bytes`.

use super::*;
use std::sync::atomic::AtomicU64;

/// Size of the pages large allocations are made of.
pub const POOL_PAGE_BYTES: usize = 32 << 20;

/// What a span of device memory is held for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum PoolUse {
    /// Model weights at their address in a weight arena. These give way to other uses.
    Weights = 0,
    /// The ring a weight arena streams weights through.
    WeightRing = 1,
    /// A model's scratch memory.
    Workspace = 2,
    /// The backend's own workspace for library calls.
    Library = 3,
    /// Memory another process opens by handle, which the driver cannot map by page.
    Exportable = 4,
    /// An allocation whose owner does not say what it is for.
    Unclassified = 5,
}

const USES: usize = 6;

/// A snapshot of one device's pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Bytes held for each `PoolUse`, indexed by its value.
    pub held: [usize; USES],
    /// Bytes in handles that are created and mapped nowhere, kept for a request in progress.
    pub spare_bytes: usize,
    /// The most the pool has held at once.
    pub peak_bytes: usize,
    /// Calls made to the driver that create, release, map, unmap, or set access on memory.
    pub driver_calls: u64,
    /// Requests refused after every holder was asked for memory.
    pub refused: u64,
    /// Bytes holders gave back when asked.
    pub reclaimed_bytes: u64,
    /// Bytes CUTLASS kernels have allocated for themselves since the process started.
    pub kernel_fallback_bytes: u64,
}

impl PoolStats {
    #[inline]
    pub fn held_for(&self, usage: PoolUse) -> usize {
        self.held[usage as usize]
    }

    /// Bytes of physical device memory the pool holds, mapped or spare.
    pub fn held_bytes(&self) -> usize {
        self.held.iter().sum::<usize>() + self.spare_bytes
    }
}

/// Placement reached under pressure. A larger grant or released memory lets
/// the same stage grow again without waiting for a model switch.
pub struct StageCeiling {
    held: usize,
    external: usize,
    beside: usize,
    budget: usize,
}

impl StageCeiling {
    pub fn latch(previous: &mut Option<Self>, be: &CudaBackend, held: usize) {
        let external = be.pool().external_phys_used_bytes(be);
        let beside = be.pool().held_beside(be, held);
        let budget = be.vram_budget_bytes();
        if let Some(prev) = previous {
            if held >= prev.held && budget == prev.budget {
                prev.external = prev.external.max(external);
                prev.note_beside(beside);
                return;
            }
        }
        *previous = Some(Self { held, external, beside, budget });
    }

    pub fn note_beside(&mut self, bytes: usize) {
        self.beside = self.beside.max(bytes);
    }

    pub fn active_limit(&self, be: &CudaBackend, held: usize) -> Option<usize> {
        if be.requires_host_grants() && be.vram_budget_bytes() > self.budget {
            return None;
        }
        let external = be.pool().external_phys_used_bytes(be);
        let beside = be.pool().held_beside(be, held);
        if self.external.saturating_sub(external) >= (512 << 20)
            || self.beside.saturating_sub(beside) >= (64 << 20)
        {
            None
        } else {
            Some(self.held)
        }
    }
}

struct Spare {
    ctx: usize,
    bytes: usize,
    handle: u64,
}

#[derive(Default)]
struct State {
    held: [usize; USES],
    spare: Vec<Spare>,
    // Includes handles taken from the list until the driver maps or releases them.
    spare_bytes: usize,
    /// Active `PoolRequest` nesting depth per context `(ctx, depth)`, so nested requests
    /// inside a reclaimer do not release an outer request's spare handles prematurely.
    request_depth: Vec<(usize, usize)>,
    peak: usize,
}

impl State {
    fn total(&self) -> usize {
        self.held.iter().sum::<usize>() + self.spare_bytes
    }
}

struct Holder {
    ctx: usize,
    reclaimer: Weak<dyn VramReclaimer>,
}

pub struct PhysicalVmmPool {
    id: u64,
    kind: BackendKind,
    device_ordinal: usize,
    /// Whether the device maps memory into a reserved address range page by page. Without
    /// it an allocation is one piece the driver places.
    maps_pages: std::sync::OnceLock<bool>,
    state: Mutex<State>,
    driver_calls: AtomicU64,
    refused_slack: AtomicUsize,
    refused: AtomicU64,
    reclaimed: AtomicU64,
    active_turn: std::sync::atomic::AtomicUsize,
    active_streaming_passes: std::sync::atomic::AtomicUsize,
    streaming_pass_mu: Mutex<()>,
    holders: Mutex<Vec<Holder>>,
    host_reclaimer: Mutex<Option<HostReclaimer>>,
}

static POOLS: Mutex<Vec<Weak<PhysicalVmmPool>>> = Mutex::new(Vec::new());

/// Reports the bytes kernels have allocated for themselves, bypassing the pool. Set once by
/// the crate that links the kernels.
static KERNEL_FALLBACK_PROBE: std::sync::OnceLock<fn() -> u64> = std::sync::OnceLock::new();

thread_local! {
    // Reclaim callbacks are synchronous. An unrelated lane returning pages to
    // the driver must not donate them to a concurrent allocation instead.
    static WANTED: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    // A pool-wide before/after delta would credit another thread's releases.
    static PHYSICAL_RETURN: std::cell::Cell<Option<(*const PhysicalVmmPool, i128)>> =
        const { std::cell::Cell::new(None) };
    static ELASTIC_REFIT_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static ELASTIC_FAIL_USED_BYTES: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// The error of a request for device memory that the device or the budget has no room for
/// after every holder was asked to give some back. Any other error of a request is a failure
/// of the device or its driver and says nothing about room.
#[derive(Debug)]
pub struct DeviceMemoryRefused(String);

impl std::fmt::Display for DeviceMemoryRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DeviceMemoryRefused {}

/// The error of a request for a model's device memory on a managed backend while no grant is
/// live. It says nothing about room, so a caller that streams when memory is short does not
/// take it for a reason to run another way.
#[derive(Debug)]
pub struct ManagedGrantRequired {
    pub device_ordinal: usize,
    pub usage: PoolUse,
    pub bytes: usize,
}

impl std::fmt::Display for ManagedGrantRequired {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Device {} is under managed execution and no grant is live: refused {} bytes for {:?}",
            self.device_ordinal, self.bytes, self.usage
        )
    }
}

impl std::error::Error for ManagedGrantRequired {}

/// The error of a request for device memory on a managed backend that does not say what
/// the memory is for. A managed call takes weights through a weight arena and scratch
/// through a workspace, so memory with no stated use is memory no plan counted.
#[derive(Debug)]
pub struct ManagedUseUnstated {
    pub device_ordinal: usize,
    pub bytes: usize,
}

impl std::fmt::Display for ManagedUseUnstated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Device {} is under managed execution: refused {} bytes that state no use",
            self.device_ordinal, self.bytes
        )
    }
}

impl std::error::Error for ManagedUseUnstated {}

/// The error of a request that returned `rc`: `DeviceMemoryRefused` when `rc` says the
/// budget (-100), the device (-102) or the display driver's share of it (-105) has no room,
/// and a plain error for a reservation, mapping or access call that failed.
fn request_error(rc: i32, message: String) -> anyhow::Error {
    if matches!(rc, -100 | -102 | -105) {
        DeviceMemoryRefused(message).into()
    } else {
        anyhow::anyhow!(message)
    }
}

/// Record where a recoverable mapping attempt ran out of physical pages.
pub fn with_elastic_refit<T>(f: impl FnOnce() -> T) -> T {
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            ELASTIC_REFIT_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        }
    }
    ELASTIC_REFIT_DEPTH.with(|d| {
        if d.get() == 0 {
            ELASTIC_FAIL_USED_BYTES.with(|u| u.set(None));
        }
        d.set(d.get() + 1);
    });
    let _g = Guard;
    f()
}

/// Bytes held before dropping a partially mapped ring unwinds the allocation.
pub fn take_elastic_fail_used_bytes() -> Option<usize> {
    ELASTIC_FAIL_USED_BYTES.with(|u| u.take())
}

pub fn set_kernel_fallback_probe(probe: fn() -> u64) {
    let _ = KERNEL_FALLBACK_PROBE.set(probe);
}

#[inline]
fn ctx_key(be: &CudaBackend) -> usize {
    be.ledger_key()
}

impl PhysicalVmmPool {
    /// The pool of device `device_ordinal` of `kind`, created on first use.
    pub(crate) fn for_device(kind: BackendKind, device_ordinal: usize) -> Arc<Self> {
        let mut pools = POOLS.lock().unwrap();
        pools.retain(|p| p.strong_count() > 0);
        if let Some(pool) = pools
            .iter()
            .filter_map(|p| p.upgrade())
            .find(|p| p.kind == kind && p.device_ordinal == device_ordinal)
        {
            return pool;
        }
        // Pool 1 is the process-wide host pool. A recreated device pool must
        // not inherit its predecessor's outstanding worker reports.
        static NEXT_ID: AtomicU64 = AtomicU64::new(2);
        let pool = Arc::new(Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            kind,
            device_ordinal,
            maps_pages: std::sync::OnceLock::new(),
            state: Mutex::new(State::default()),
            driver_calls: AtomicU64::new(0),
            refused_slack: AtomicUsize::new(0),
            refused: AtomicU64::new(0),
            reclaimed: AtomicU64::new(0),
            active_turn: std::sync::atomic::AtomicUsize::new(0),
            active_streaming_passes: std::sync::atomic::AtomicUsize::new(0),
            streaming_pass_mu: Mutex::new(()),
            holders: Mutex::new(Vec::new()),
            host_reclaimer: Mutex::new(None),
        });
        pools.push(Arc::downgrade(&pool));
        pool
    }

    #[inline]
    pub fn device_ordinal(&self) -> usize {
        self.device_ordinal
    }

    /// The page size on `be`: `POOL_PAGE_BYTES` rounded up to its mapping granularity.
    #[inline]
    pub fn page_bytes(&self, be: &CudaBackend) -> usize {
        let gran = be.vmm_granularity().max(1);
        POOL_PAGE_BYTES.div_ceil(gran) * gran
    }

    /// Whether the device maps memory into a reserved address range page by page, which
    /// weight arenas need.
    pub fn maps_pages(&self, be: &CudaBackend) -> bool {
        *self.maps_pages.get_or_init(|| {
            let gran = be.vmm_granularity().max(1);
            let mut base = std::ptr::null_mut();
            let rc = unsafe { (be.hal.vmm_range_reserve)(be.raw.as_ptr(), gran, &mut base) };
            if rc != 0 || base.is_null() {
                return false;
            }
            unsafe { (be.hal.vmm_range_free)(be.raw.as_ptr(), base, gran) };
            true
        })
    }

    #[inline]
    fn count_calls(&self, n: u64) {
        self.driver_calls.fetch_add(n, Ordering::Relaxed);
    }

    fn record_return(&self, delta: i128) {
        if let Some((pool, net)) = PHYSICAL_RETURN.get() {
            if std::ptr::eq(pool, self) {
                PHYSICAL_RETURN.set(Some((pool, net + delta)));
            }
        }
    }

    fn add_held(&self, usage: PoolUse, bytes: usize) {
        self.record_return(-(bytes as i128));
        let mut st = self.state.lock().unwrap();
        st.held[usage as usize] += bytes;
        st.peak = st.peak.max(st.total());
    }

    fn sub_held(&self, usage: PoolUse, bytes: usize) {
        self.record_return(bytes as i128);
        let mut st = self.state.lock().unwrap();
        let held = &mut st.held[usage as usize];
        *held = held.saturating_sub(bytes);
    }

    /// Device memory `be` can take without anything giving way: what its budget leaves and
    /// what the device has free, whichever is less.
    pub fn free_bytes(&self, be: &CudaBackend) -> usize {
        // The hardware probe also refreshes the CUDA context charge.
        let free = be.free_hardware_vram_bytes();
        be.vram_budget_bytes()
            .saturating_sub(be.allocated_vram_bytes())
            .min(free)
    }

    /// Device memory `be` can map right after reclaiming `freed` bytes from other holders when
    /// `pre_unused` bytes were free beforehand. On Linux/TCC, reclaimed pages may already
    /// be available as spares; on WDDM, any reclaimed bytes used
    /// to retire `NonLocal` spillover debt are excluded by reading live `free_bytes`.
    pub fn free_bytes_after_reclaim(
        &self,
        be: &CudaBackend,
        pre_unused: usize,
        freed: usize,
    ) -> usize {
        let now_free = self.free_bytes(be);
        if be.memory_telemetry().wddm_mode.is_wddm() {
            now_free
        } else {
            let budget_left = be
                .vram_budget_bytes()
                .saturating_sub(be.allocated_vram_bytes());
            now_free.max(pre_unused.saturating_add(freed).min(budget_left))
        }
    }

    /// Device memory `be` holds or could take without another process giving way.
    pub fn reachable_bytes(&self, be: &CudaBackend) -> usize {
        self.free_bytes(be) + be.allocated_vram_bytes()
    }

    /// Device memory `be` holds beside `bytes` of it that the caller accounts for.
    pub fn held_beside(&self, be: &CudaBackend, bytes: usize) -> usize {
        be.allocated_vram_bytes().saturating_sub(bytes)
    }

    /// Bytes `be` holds beyond what its budget and the operating system's own budget for
    /// the process allow with `headroom` to spare; holders give this much back.
    pub fn pressure_deficit(&self, be: &CudaBackend, headroom: usize) -> usize {
        be.vram_pressure_deficit(headroom)
    }

    /// True when `be` runs under Windows or WSL2 WDDM virtualized video memory management.
    pub fn is_wddm(&self, be: &CudaBackend) -> bool {
        let tel = be.memory_telemetry();
        tel.wddm_mode.is_wddm() && !tel.is_integrated
    }

    /// Bytes holders on a discrete Windows/WSL2 WDDM adapter give back at once, read from
    /// the system now (`CudaBackend::wddm_overcommit_bytes`): what the process holds beyond
    /// its budget or the device, whether or not the system has moved any of it to shared
    /// memory, and where the system does not count what it moved, an estimate of that.
    /// Nothing on other devices.
    pub fn wddm_overcommit_bytes(&self, be: &CudaBackend) -> usize {
        #[cfg(test)]
        if let Some(bytes) = *tests::WDDM_OVERCOMMIT.lock().unwrap() {
            return bytes;
        }
        be.wddm_overcommit_bytes()
    }

    /// True when holders on a discrete Windows/WSL2 WDDM adapter owe memory back
    /// (`wddm_overcommit_bytes > 0`). A process over its budget or the device owes the
    /// overage with nothing moved to shared memory, and one within both owes nothing for
    /// what the system moved and counted. Idle holders are then drained, and a model gives
    /// back what is owed, before more is mapped or run.
    pub fn is_wddm_vram_clamped(&self, be: &CudaBackend) -> bool {
        self.wddm_overcommit_bytes(be) > 0
    }

    #[inline]
    pub fn external_phys_used_bytes(&self, be: &CudaBackend) -> usize {
        be.external_phys_used_bytes()
    }

    #[inline]
    pub fn invalidate_pressure_poll(&self, be: &CudaBackend) {
        be.invalidate_pressure_poll();
    }

    /// Weight placement hint only. A workspace can still use every available page.
    pub fn driver_headroom(&self, be: &CudaBackend) -> usize {
        if be.kind() != BackendKind::Cuda && self.is_wddm(be) {
            64 << 20
        } else {
            self.refused_slack.load(Ordering::Relaxed)
        }
    }

    pub fn driver_deficit(&self, be: &CudaBackend) -> usize {
        let headroom = self.driver_headroom(be);
        let free = be.free_hardware_vram_bytes();
        if free >= headroom / 2 {
            0
        } else {
            2 * headroom - free
        }
    }

    /// The host counter is sampled while the device accounting is locked.
    /// Serialize only reports, so even two devices sharing the same host pool
    /// cannot publish an older host reading with a newer revision.
    pub fn residency(&self) -> PoolResidency {
        static REVISION: Mutex<u64> = Mutex::new(0);
        let host = HostRamPool::global();
        let mut revision = REVISION.lock().unwrap();
        let st = self.state.lock().unwrap();
        *revision += 1;
        PoolResidency {
            revision: *revision,
            host_pool: 1,
            host_bytes: host.held_bytes(),
            device_pool: self.id,
            held: st.held,
            spare_bytes: st.spare_bytes,
        }
    }

    pub fn stats(&self) -> PoolStats {
        let (held, spare_bytes, peak_bytes) = {
            let st = self.state.lock().unwrap();
            (st.held, st.spare_bytes, st.peak)
        };
        PoolStats {
            held,
            spare_bytes,
            peak_bytes,
            driver_calls: self.driver_calls.load(Ordering::Relaxed),
            refused: self.refused.load(Ordering::Relaxed),
            reclaimed_bytes: self.reclaimed.load(Ordering::Relaxed),
            kernel_fallback_bytes: KERNEL_FALLBACK_PROBE.get().map_or(0, |probe| probe()),
        }
    }

    pub(crate) fn register_reclaimer(&self, be: &CudaBackend, reclaimer: Weak<dyn VramReclaimer>) {
        let mut holders = self.holders.lock().unwrap();
        holders.retain(|h| h.reclaimer.strong_count() > 0);
        holders.push(Holder {
            ctx: ctx_key(be),
            reclaimer,
        });
    }

    /// Records `arena_key` (`Arc::as_ptr(arena) as usize`) as the active weight arena on
    /// this device, returning `true` when the active stage changed since the last pass.
    pub fn claim_stage_turn(&self, arena_key: usize) -> bool {
        self.active_turn.swap(arena_key, Ordering::AcqRel) != arena_key
    }

    /// Number of threads currently running or waiting to run a serialized streaming/tight-VRAM
    /// pass on this GPU. Zero when all active workflows are resident.
    #[inline]
    pub fn active_streaming_passes(&self) -> usize {
        self.active_streaming_passes.load(Ordering::Acquire)
    }

    /// Serializes streaming or tight-VRAM passes across concurrent `ExecutionContext` lanes on
    /// this GPU so workflows interleave step-by-step without ring races or pool refusals.
    pub fn lock_streaming_pass(&self) -> StreamingPassGuard<'_> {
        self.active_streaming_passes.fetch_add(1, Ordering::AcqRel);
        let guard = self.streaming_pass_mu.lock().unwrap();
        StreamingPassGuard {
            pool: self,
            _guard: guard,
        }
    }

    /// Device bytes held right now by idle workspaces or other idle, unleased weight arenas
    /// that can give way to `be`. Any arena whose lock is currently held by the caller returns
    /// `0` via `try_lock`, so the caller's own arena is automatically excluded.
    pub fn reclaimable_idle_bytes(&self, be: &CudaBackend) -> usize {
        let budget_left = be
            .vram_budget_bytes()
            .saturating_sub(be.allocated_vram_bytes());
        let only_ctx = (budget_left < be.free_hardware_vram_bytes()).then_some(ctx_key(be));
        let holders: Vec<Arc<dyn VramReclaimer>> = {
            let list = self.holders.lock().unwrap();
            list.iter()
                .filter(|h| only_ctx.map_or(true, |ctx| h.ctx == ctx))
                .filter_map(|h| h.reclaimer.upgrade())
                .collect()
        };
        holders.iter().map(|h| h.reclaimable_idle_bytes()).sum()
    }

    /// Bytes `be`'s holders keep off the device for lack of room.
    pub fn waiting_bytes(&self, be: &CudaBackend) -> usize {
        let ctx = ctx_key(be);
        let holders: Vec<Arc<dyn VramReclaimer>> = {
            let list = self.holders.lock().unwrap();
            list.iter()
                .filter(|h| h.ctx == ctx)
                .filter_map(|h| h.reclaimer.upgrade())
                .collect()
        };
        holders.iter().map(|h| h.waiting_bytes()).sum()
    }

    pub(crate) fn set_host_reclaimer(&self, reclaimer: Option<HostReclaimer>) {
        *self.host_reclaimer.lock().unwrap() = reclaimer;
    }

    /// Asks for `bytes` to be freed and returns the bytes freed. `only_ctx` limits the
    /// holders asked to one backend's, for a request its own budget refused. See
    /// `VramReclaimer::reclaim` for `idle`. While a model runs (`idle` false) the host
    /// application is asked first: what it keeps loaded is not in use, and giving it up
    /// costs the running model nothing. With the device idle it is the host that asks, so
    /// only the registered holders are asked, newest first.
    pub(crate) fn reclaim(&self, bytes: usize, idle: bool, only_be: Option<&CudaBackend>) -> Result<usize> {
        let only_ctx = only_be.map(ctx_key);
        let holders: Vec<Arc<dyn VramReclaimer>> = {
            let list = self.holders.lock().unwrap();
            list.iter()
                .rev()
                .filter(|h| only_ctx.map_or(true, |ctx| h.ctx == ctx))
                .filter_map(|h| h.reclaimer.upgrade())
                .collect()
        };
        let mut freed = 0usize;
        if !idle {
            let host = self.host_reclaimer.lock().unwrap().clone();
            if let Some(host) = host {
                match only_be {
                    None => freed += host(bytes),
                    Some(be) => {
                        let before = be.allocated_vram_bytes();
                        let _ = host(bytes);
                        freed += before.saturating_sub(be.allocated_vram_bytes());
                    }
                }
            }
        }
        // Count earlier releases even when a later holder reports failed device work.
        let result = (|| {
            for holder in &holders {
                if freed >= bytes {
                    break;
                }
                freed += holder.reclaim_idle_scratch()?;
            }
            for holder in &holders {
                if freed >= bytes {
                    break;
                }
                freed += holder.reclaim(bytes - freed, idle)?;
            }
            for holder in &holders {
                if freed >= bytes {
                    break;
                }
                freed += holder.give_way()?;
            }
            Ok(freed)
        })();
        self.reclaimed.fetch_add(freed as u64, Ordering::Relaxed);
        result
    }

    /// Releases idle workspaces and has idle weight arenas give memory back whenever
    /// holders on a Windows WDDM adapter owe memory (`wddm_overcommit_bytes`): the process
    /// holds more than its budget or the device allows, as under external overcommit, or
    /// `VidMm` has moved device handles into `NonLocal` Shared GPU Memory that it does not
    /// count. They give until nothing is owed, before new `Local` pages are mapped or
    /// kernels run.
    ///
    /// Each idle holder is first asked for as much as is owed, and what is owed is read
    /// again before the next is asked: a holder that keeps the rest of its weights does not
    /// read them again. Only while memory is still owed after that, as when another
    /// process holds the device or what was given back was not what the system had moved,
    /// do the holders leave the device whole, one at a time.
    pub fn drain_wddm_spilled_idle_holders(&self, be: &CudaBackend) -> usize {
        if !self.is_wddm_vram_clamped(be) {
            return 0;
        }
        let holders: Vec<Arc<dyn VramReclaimer>> = {
            let list = self.holders.lock().unwrap();
            list.iter()
                .rev()
                .filter_map(|h| h.reclaimer.upgrade())
                .collect()
        };
        let mut freed = 0usize;
        for holder in &holders {
            if !self.is_wddm_vram_clamped(be) {
                break;
            }
            freed += holder.reclaim_idle_scratch().unwrap_or(0);
        }
        for holder in &holders {
            let owed = self.wddm_overcommit_bytes(be);
            if owed == 0 {
                break;
            }
            freed += holder.reclaim(owed, true).unwrap_or(0);
        }
        for holder in &holders {
            if !self.is_wddm_vram_clamped(be) {
                break;
            }
            freed += holder.give_way().unwrap_or(0);
        }
        if freed > 0 {
            self.reclaimed.fetch_add(freed as u64, Ordering::Relaxed);
        }
        freed
    }

    /// Net driver releases during synchronous idle reclaim. A spare which only
    /// changed owners still counts against the execution host's grant.
    pub(crate) fn reclaim_physical(&self, be: &CudaBackend, bytes: usize) -> usize {
        if bytes == 0 || PHYSICAL_RETURN.get().is_some() {
            return 0;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                PHYSICAL_RETURN.set(None);
            }
        }
        let _reset = Reset;
        PHYSICAL_RETURN.set(Some((self, 0)));
        self.reclaim_for(be, bytes, true);
        PHYSICAL_RETURN.get().unwrap().1.max(0) as usize
    }

    /// `reclaim` on behalf of `be`: every holder on the device is asked, unless it is `be`'s
    /// budget that is short, which only `be`'s own holders count against.
    pub(crate) fn reclaim_for(&self, be: &CudaBackend, bytes: usize, idle: bool) -> usize {
        let mut drained = 0usize;
        if self.is_wddm_vram_clamped(be) {
            drained = self.drain_wddm_spilled_idle_holders(be);
            if drained >= bytes {
                return drained;
            }
        }
        let budget_left = be
            .vram_budget_bytes()
            .saturating_sub(be.allocated_vram_bytes());
        let only_be = (budget_left < be.free_hardware_vram_bytes()).then_some(be);
        drained + self.reclaim(bytes - drained, idle, only_be).unwrap_or(0)
    }

    /// Asks for `bytes` for a model of `be` that is about to run and holds no addresses yet.
    /// The host application is asked first, since the models it keeps loaded are not in use
    /// while this one runs, then the holders as when idle. A backend short on its own
    /// budget gains nothing from the host.
    pub(crate) fn reclaim_to_run(&self, be: &CudaBackend, bytes: usize) -> usize {
        let budget_left = be
            .vram_budget_bytes()
            .saturating_sub(be.allocated_vram_bytes());
        let mut freed = 0usize;
        if budget_left >= be.free_hardware_vram_bytes() {
            let host = self.host_reclaimer.lock().unwrap().clone();
            if let Some(host) = host {
                freed += host(bytes);
            }
        }
        if freed < bytes {
            freed += self.reclaim_for(be, bytes - freed, true);
        }
        freed
    }

    /// Starts a request by `be` for `bytes` in all. When they are not free, holders are
    /// asked to give way first, and pages `be`'s own holders unmap go straight to the
    /// request. Dropping the request returns what it did not use to the driver. A backend
    /// short on its own budget asks only its own holders: what another backend gives up
    /// does not raise its budget, and the holders of other models would lose weights for
    /// nothing.
    pub(crate) fn request<'a>(&'a self, be: &'a CudaBackend, bytes: usize) -> PoolRequest<'a> {
        let page = self.page_bytes(be);
        self.request_with_page(be, bytes, page)
    }

    /// Starts a request by `be` for `bytes` made of spans of `span_bytes`. Spans unmapped
    /// while making room are kept as spares only as far as `span_bytes` equals the pool's page
    /// size, so smaller-granularity requests release freed pages directly to the driver.
    pub(crate) fn request_with_page<'a>(
        &'a self,
        be: &'a CudaBackend,
        bytes: usize,
        span_bytes: usize,
    ) -> PoolRequest<'a> {
        let wddm_def = if be.memory_telemetry().wddm_mode.is_wddm() {
            if self.is_wddm_vram_clamped(be) {
                self.drain_wddm_spilled_idle_holders(be);
            }
            self.pressure_deficit(be, 0)
        } else {
            0
        };
        if wddm_def > 0 {
            self.release_spares(be);
        }
        let ctx = ctx_key(be);
        let matching_spares = {
            let mut st = self.state.lock().unwrap();
            if let Some(entry) = st.request_depth.iter_mut().find(|e| e.0 == ctx) {
                entry.1 += 1;
            } else {
                st.request_depth.push((ctx, 1));
            }
            st.spare
                .iter()
                .filter(|s| s.ctx == ctx && s.bytes == span_bytes)
                .map(|s| s.bytes)
                .sum::<usize>()
        };
        let free = self.free_bytes(be) + matching_spares;
        let needed = bytes.saturating_add(wddm_def);
        if needed > free {
            let budget_left = be
                .vram_budget_bytes()
                .saturating_sub(be.allocated_vram_bytes())
                + matching_spares;
            let only_be = (wddm_def == 0
                && budget_left < be.free_hardware_vram_bytes() + matching_spares)
                .then_some(be);
            let page = self.page_bytes(be);
            let keep = if wddm_def == 0 && span_bytes == page {
                (bytes.saturating_sub(matching_spares) / page) * page
            } else {
                0
            };
            self.make_room(be, needed - free, keep, only_be);
        }
        PoolRequest { pool: self, be }
    }

    /// Asks holders for `short` bytes and keeps up to `keep` bytes of the pages `be`
    /// unmaps meanwhile as spares. Returns the bytes freed.
    fn make_room(
        &self,
        be: &CudaBackend,
        short: usize,
        keep: usize,
        only_be: Option<&CudaBackend>,
    ) -> usize {
        struct Restore(Option<(usize, usize)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                WANTED.set(self.0);
            }
        }
        let _restore = Restore(WANTED.replace(Some((ctx_key(be), keep))));
        self.reclaim(short, false, only_be).unwrap_or(0)
    }

    /// Has idle host copies give way before `bytes` of new device memory are created, when
    /// the system's commit would not take them. The Windows display driver model backs
    /// device memory with the system's commit, charged when the memory is created; a spare
    /// that is mapped again was charged when it was made.
    fn make_commit_room(&self, be: &CudaBackend, bytes: usize) {
        // Only Windows limits what is committed. Elsewhere this runs for every span a
        // device maps and must not read the system's memory to learn that it has no limit.
        if !cfg!(target_os = "windows") {
            return;
        }
        let host = HostRamPool::global();
        if host.commit_shortfall_for_device(bytes) > 0
            && be.memory_telemetry().wddm_mode.is_wddm()
        {
            host.make_commit_room_for_device(bytes);
        }
    }

    fn take_spare(&self, be: &CudaBackend, bytes: usize) -> Option<u64> {
        let mut st = self.state.lock().unwrap();
        let ctx = ctx_key(be);
        let at = st
            .spare
            .iter()
            .position(|s| s.ctx == ctx && s.bytes == bytes)?;
        Some(st.spare.swap_remove(at).handle)
    }

    fn release_one_other_spare(&self, be: &CudaBackend, wanted_bytes: usize) -> bool {
        let other = {
            let mut st = self.state.lock().unwrap();
            let ctx = ctx_key(be);
            st.spare
                .iter()
                .position(|s| s.ctx == ctx && s.bytes != wanted_bytes)
                .map(|at| st.spare.swap_remove(at))
        };
        if let Some(s) = other {
            self.release_handle(be, s.bytes, s.handle)
        } else {
            false
        }
    }

    fn release_handle(&self, be: &CudaBackend, bytes: usize, handle: u64) -> bool {
        let rc = unsafe {
            (be.hal.vmm_page_unmap)(be.raw.as_ptr(), std::ptr::null_mut(), bytes, handle, 1)
        };
        self.count_calls(1);
        let mut st = self.state.lock().unwrap();
        if rc == 0 {
            st.spare_bytes -= bytes;
            self.record_return(bytes as i128);
        } else {
            st.spare.push(Spare {
                ctx: ctx_key(be),
                bytes,
                handle,
            });
        }
        rc == 0
    }

    fn finish_request(&self, be: &CudaBackend) {
        let ctx = ctx_key(be);
        let outermost = {
            let mut st = self.state.lock().unwrap();
            if let Some(pos) = st.request_depth.iter().position(|e| e.0 == ctx) {
                if st.request_depth[pos].1 > 1 {
                    st.request_depth[pos].1 -= 1;
                    false
                } else {
                    st.request_depth.swap_remove(pos);
                    true
                }
            } else {
                true
            }
        };
        if outermost {
            self.release_spares(be);
        }
    }
    /// Returns every spare handle `be`'s ledger created to the driver when no request is active
    /// on another lane sharing that ledger.
    pub(crate) fn release_spares(&self, be: &CudaBackend) {
        let ctx = ctx_key(be);
        let spares: Vec<Spare> = {
            let mut st = self.state.lock().unwrap();
            if st.request_depth.iter().any(|e| e.0 == ctx && e.1 > 0) {
                return;
            }
            let (mine, rest) = std::mem::take(&mut st.spare)
                .into_iter()
                .partition(|s| s.ctx == ctx);
            st.spare = rest;
            mine
        };
        for s in spares {
            self.release_handle(be, s.bytes, s.handle);
        }
    }

    /// Reserves `bytes` of device address space, a multiple of the mapping granularity.
    /// Holds no memory.
    pub(crate) fn reserve_range(&self, be: &CudaBackend, bytes: usize) -> Result<*mut c_void> {
        let mut base = std::ptr::null_mut();
        let rc = unsafe { (be.hal.vmm_range_reserve)(be.raw.as_ptr(), bytes, &mut base) };
        if rc != 0 || base.is_null() {
            bail!(
                "reserving a {:.2} MiB device address range was refused (rc={rc})",
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
        Ok(base)
    }

    /// Frees a reserved range in which nothing is mapped.
    pub(crate) fn free_range(&self, be: &CudaBackend, base: *mut c_void, bytes: usize) {
        let _ = unsafe { (be.hal.vmm_range_free)(be.raw.as_ptr(), base, bytes) };
    }

    /// Refuses memory for a model on a managed backend while none of its grants is live,
    /// and memory that states no use on a managed backend at any time.
    /// The first only stops a model once every grant on the backend has closed. It cannot
    /// tell which grant a request is made for, so it is not what authorizes one: each call
    /// is checked against its own grant where it enters, and holds that grant until it
    /// returns. Freeing, parking and reclaiming memory are never refused, and neither is
    /// the backend's own library workspace, which is not a model's memory.
    fn require_grant(&self, be: &CudaBackend, bytes: usize, usage: PoolUse) -> Result<()> {
        if !be.is_managed() {
            return Ok(());
        }
        if usage == PoolUse::Unclassified {
            return Err(ManagedUseUnstated { device_ordinal: self.device_ordinal, bytes }.into());
        }
        if usage != PoolUse::Library && !be.has_live_grant() {
            return Err(ManagedGrantRequired {
                device_ordinal: self.device_ordinal,
                usage,
                bytes,
            }
            .into());
        }
        Ok(())
    }

    /// Gives the span of `bytes` at `ptr`, inside a reserved range, physical memory for
    /// `usage`, and returns its handle. Holders are asked for memory when the device or the
    /// budget refuses.
    pub(crate) fn map_new(
        &self,
        be: &CudaBackend,
        ptr: *mut c_void,
        bytes: usize,
        usage: PoolUse,
    ) -> Result<u64> {
        self.require_grant(be, bytes, usage)?;
        let mut asked = 0u32;
        let mapped = self.map_new_in_request(be, ptr, bytes, usage, &mut asked, true);
        if asked > 0 {
            self.release_spares(be);
        }
        mapped
    }

    /// `map_new` for a caller that holds a `PoolRequest`, which returns unused spares.
    /// `asked` counts the times holders were asked for memory. Without `counted`, a
    /// `DeviceMemoryRefused` is left out of `PoolStats::refused`.
    fn map_new_in_request(
        &self,
        be: &CudaBackend,
        ptr: *mut c_void,
        bytes: usize,
        usage: PoolUse,
        asked: &mut u32,
        counted: bool,
    ) -> Result<u64> {
        loop {
            if let Some(spare) = self.take_spare(be, bytes) {
                let mut handle = spare;
                let rc = unsafe { (be.hal.vmm_page_map)(be.raw.as_ptr(), ptr, bytes, &mut handle) };
                self.count_calls(2);
                if rc == 0 {
                    let mut st = self.state.lock().unwrap();
                    st.spare_bytes -= bytes;
                    st.held[usage as usize] += bytes;
                    return Ok(handle);
                }
                self.release_handle(be, bytes, spare);
                bail!("mapping a pooled span of {bytes} bytes failed (rc={rc})");
            }
            self.make_commit_room(be, bytes);
            let mut handle = 0u64;
            let rc = unsafe { (be.hal.vmm_page_map)(be.raw.as_ptr(), ptr, bytes, &mut handle) };
            if rc == 0 {
                self.count_calls(3);
                self.add_held(usage, bytes);
                return Ok(handle);
            }
            self.count_calls(1);
            // If this request holds a spare of another size (such as a 32 MiB page while
            // mapping a short first span), return it to the driver before asking holders again.
            if self.release_one_other_spare(be, bytes) {
                continue;
            }
            if rc == -105 && be.memory_telemetry().wddm_mode.is_wddm() && *asked < 64 {
                let drained = self.drain_wddm_spilled_idle_holders(be);
                if drained > 0 {
                    *asked += 1;
                    continue;
                }
            }
            // A budget refusal is answered only by this backend's own holders.
            let only_be = (rc == -100).then_some(be);
            let page = self.page_bytes(be);
            let wddm_def = if rc == -105 {
                self.pressure_deficit(be, 0)
            } else {
                0
            };
            let keep = if rc == -105 {
                0
            } else if bytes == page {
                bytes
            } else {
                0
            };
            let physical_refusal = rc == -102 && be.kind() == BackendKind::Cuda;
            let short = if physical_refusal {
                let free = be.free_hardware_vram_bytes();
                let gran = be.vmm_granularity();
                // Bound the observation to one page: another process may have
                // released memory between cuMemCreate and the free-space query.
                if free >= bytes {
                    self.refused_slack.store(
                        (free - bytes).saturating_add(gran).min(page),
                        Ordering::Relaxed,
                    );
                }
                // Each trim can remap an entire streaming ring. If the smallest
                // release failed, ask for a span we can reuse directly.
                if *asked == 0 { bytes.saturating_sub(free).max(gran) } else { bytes }
            } else {
                wddm_def.saturating_add(bytes + 2 * be.vmm_granularity())
            };
            let freed = if *asked < 64 {
                self.make_room(be, short, keep, only_be)
            } else {
                0
            };
            *asked += 1;
            if freed == 0 {
                let in_elastic = (physical_refusal || (rc == -105 && self.is_wddm(be)))
                    && ELASTIC_REFIT_DEPTH.with(|d| d.get() > 0);
                if in_elastic {
                    let used_now = be.allocated_vram_bytes();
                    ELASTIC_FAIL_USED_BYTES.with(|u| u.set(Some(used_now)));
                }
                let error = request_error(rc, format!(
                    "{:.0} MiB of device memory was refused (rc={rc}, used={:.2} MiB / budget={:.2} MiB, device reports {:.2} MiB free)",
                    bytes as f64 / (1024.0 * 1024.0),
                    be.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
                    be.vram_budget_bytes() as f64 / (1024.0 * 1024.0),
                    be.free_hardware_vram_bytes() as f64 / (1024.0 * 1024.0),
                ));
                if !in_elastic && (counted || !error.is::<DeviceMemoryRefused>()) {
                    self.refused.fetch_add(1, Ordering::Relaxed);
                }
                if std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1") {
                    eprintln!(
                        "device memory refused on device {}: {error}\n{}",
                        be.device_ordinal(),
                        std::backtrace::Backtrace::force_capture()
                    );
                }
                return Err(error);
            }
        }
    }

    /// Maps `handle`, which is mapped elsewhere already, a further time at `ptr`. The new
    /// mapping holds no memory of its own.
    pub(crate) fn map_alias(
        &self,
        be: &CudaBackend,
        ptr: *mut c_void,
        bytes: usize,
        handle: u64,
    ) -> Result<()> {
        let mut handle = handle;
        let rc = unsafe { (be.hal.vmm_page_map)(be.raw.as_ptr(), ptr, bytes, &mut handle) };
        self.count_calls(2);
        if rc != 0 {
            bail!("the device refused a further mapping of a span (rc={rc})");
        }
        Ok(())
    }

    /// Removes a mapping `map_alias` made. No queued device work may still read through it.
    pub(crate) fn unmap_alias(&self, be: &CudaBackend, ptr: *mut c_void, bytes: usize) {
        let _ = unsafe { (be.hal.vmm_page_unmap)(be.raw.as_ptr(), ptr, bytes, 0, 0) };
        self.count_calls(1);
    }

    /// Takes the physical memory away from the span `map_new` mapped at `ptr`. The caller
    /// has made sure no queued device work still reads the span: the driver unmaps at once.
    pub(crate) fn unmap(
        &self,
        be: &CudaBackend,
        ptr: *mut c_void,
        bytes: usize,
        handle: u64,
        usage: PoolUse,
    ) {
        // Only a span of the pool's page size can back the request in progress: a span of
        // another size kept as a spare would be memory neither free nor usable.
        let keep = WANTED.get().filter(|&(ctx, left)| {
            ctx == ctx_key(be) && left >= bytes && bytes == self.page_bytes(be)
        });
        let rc = unsafe {
            (be.hal.vmm_page_unmap)(
                be.raw.as_ptr(),
                ptr,
                bytes,
                handle,
                i32::from(keep.is_none()),
            )
        };
        self.count_calls(if keep.is_some() { 1 } else { 2 });
        if rc != 0 {
            return;
        }
        let mut st = self.state.lock().unwrap();
        let held = &mut st.held[usage as usize];
        *held = held.saturating_sub(bytes);
        if let Some((ctx, left)) = keep {
            WANTED.set(Some((ctx, left - bytes)));
            st.spare_bytes += bytes;
            st.spare.push(Spare { ctx, bytes, handle });
        } else {
            self.record_return(bytes as i128);
        }
    }

    /// An allocation of `bytes` in one piece the driver places, on a device that does not
    /// map pages into a reserved range. Returns its address, mapped length, and handle.
    fn alloc_whole(
        &self,
        be: &CudaBackend,
        bytes: usize,
        usage: PoolUse,
        counted: bool,
    ) -> Result<(*mut c_void, usize, u64)> {
        let mut ptr = std::ptr::null_mut();
        let mut mapped = 0usize;
        let mut handle = 0u64;
        let mut rc = -1;
        for attempt in 0..2 {
            self.make_commit_room(be, bytes);
            rc = unsafe {
                (be.hal.vmm_alloc)(be.raw.as_ptr(), bytes, &mut ptr, &mut mapped, &mut handle)
            };
            if (rc == 0 && !ptr.is_null()) || attempt == 1 {
                break;
            }
            // A budget refusal is answered only by this backend's own holders.
            let only_be = (rc == -100).then_some(be);
            if self.reclaim(bytes + 2 * be.vmm_granularity(), false, only_be)? == 0 {
                break;
            }
        }
        if rc != 0 || ptr.is_null() {
            let error = request_error(rc, format!(
                "VMM alloc of {:.2} MiB refused (rc={rc}, used={:.2} MiB / budget={:.2} MiB)",
                bytes as f64 / (1024.0 * 1024.0),
                be.allocated_vram_bytes() as f64 / (1024.0 * 1024.0),
                be.vram_budget_bytes() as f64 / (1024.0 * 1024.0),
            ));
            if counted || !error.is::<DeviceMemoryRefused>() {
                self.refused.fetch_add(1, Ordering::Relaxed);
            }
            return Err(error);
        }
        self.count_calls(3);
        self.add_held(usage, mapped);
        Ok((ptr, mapped, handle))
    }

    /// Allocates `bytes` for `usage` at one address. See `PoolSpan`.
    pub(crate) fn alloc(&self, be: &CudaBackend, bytes: usize, usage: PoolUse) -> Result<PoolSpan> {
        self.alloc_counting(be, bytes, usage, true)
    }

    /// `alloc` for a caller that has another way to run when there is no room. The request
    /// goes through every check and asks every holder as any request does; when it is
    /// refused all the same (`DeviceMemoryRefused`), `PoolStats::refused` does not count it,
    /// because the work it was for goes on. Requests that holders make while they give way
    /// are counted as their own.
    pub(crate) fn alloc_if_room(
        &self,
        be: &CudaBackend,
        bytes: usize,
        usage: PoolUse,
    ) -> Result<PoolSpan> {
        self.alloc_counting(be, bytes, usage, false)
    }

    fn alloc_counting(
        &self,
        be: &CudaBackend,
        bytes: usize,
        usage: PoolUse,
        counted: bool,
    ) -> Result<PoolSpan> {
        self.require_grant(be, bytes, usage)?;
        if !self.maps_pages(be) {
            let (ptr, mapped, handle) = self.alloc_whole(be, bytes, usage, counted)?;
            return Ok(PoolSpan {
                ptr,
                mapped_bytes: mapped,
                usage,
                backing: SpanBacking::Whole(handle),
            });
        }
        let gran = be.vmm_granularity().max(1);
        let len = bytes.max(1).div_ceil(gran) * gran;
        let page = self.page_bytes(be);
        let req = self.request(be, len);
        let base = self.reserve_range(be, len)?;
        let mut handles = Vec::with_capacity(len.div_ceil(page));
        let mut at = 0usize;
        while at < len {
            let span = span_len(len, page, at);
            let ptr = unsafe { (base as *mut u8).add(at) as *mut c_void };
            let mut asked = 0u32;
            match self.map_new_in_request(be, ptr, span, usage, &mut asked, counted) {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    let mut span = PoolSpan {
                        ptr: base,
                        mapped_bytes: len,
                        usage,
                        backing: SpanBacking::Paged(handles),
                    };
                    self.free(be, &mut span);
                    return Err(e);
                }
            }
            at += span;
        }
        drop(req);
        Ok(PoolSpan {
            ptr: base,
            mapped_bytes: len,
            usage,
            backing: SpanBacking::Paged(handles),
        })
    }

    /// Returns the memory and the addresses of `span`, which nothing queued may still use.
    pub(crate) fn free(&self, be: &CudaBackend, span: &mut PoolSpan) {
        if span.ptr.is_null() {
            return;
        }
        match std::mem::replace(&mut span.backing, SpanBacking::Paged(Vec::new())) {
            SpanBacking::Whole(handle) => {
                let rc = unsafe {
                    (be.hal.vmm_free)(be.raw.as_ptr(), span.ptr, span.mapped_bytes, handle)
                };
                self.count_calls(2);
                if rc == 0 {
                    self.sub_held(span.usage, span.mapped_bytes);
                }
            }
            SpanBacking::Paged(handles) => {
                let page = self.page_bytes(be);
                let mut at = 0usize;
                for handle in handles {
                    let len = span_len(span.mapped_bytes, page, at);
                    let ptr = unsafe { (span.ptr as *mut u8).add(at) as *mut c_void };
                    self.unmap(be, ptr, len, handle, span.usage);
                    at += len;
                }
                self.free_range(be, span.ptr, span.mapped_bytes);
            }
        }
        span.ptr = std::ptr::null_mut();
        span.mapped_bytes = 0;
    }

    /// Counts `bytes` the driver allocated for `usage` by a call that cannot take pool
    /// memory. `admit` makes the call; when it fails, holders are asked for memory and it is
    /// made once more.
    pub(crate) fn admit_external<T>(
        &self,
        be: &CudaBackend,
        bytes: usize,
        usage: PoolUse,
        mut admit: impl FnMut() -> Result<(T, usize)>,
    ) -> Result<T> {
        self.require_grant(be, bytes, usage)?;
        let req = self.request(be, bytes);
        self.make_commit_room(be, bytes);
        let first = admit();
        let out = match first {
            Ok(out) => Ok(out),
            Err(e) => {
                if self.reclaim(bytes + 2 * be.vmm_granularity(), false, None)? > 0 {
                    admit()
                } else {
                    Err(e)
                }
            }
        };
        drop(req);
        match out {
            Ok((value, counted)) => {
                self.add_held(usage, counted);
                Ok(value)
            }
            Err(e) => {
                self.refused.fetch_add(1, Ordering::Relaxed);
                Err(e)
            }
        }
    }

    pub(crate) fn release_external(&self, bytes: usize, usage: PoolUse) {
        self.sub_held(usage, bytes);
    }
}

/// Length of the span that starts at `at` in an allocation of `len` bytes made of `page`
/// pages: the first span takes what `len` has beyond whole pages.
#[inline]
pub(crate) fn span_len(len: usize, page: usize, at: usize) -> usize {
    let odd = len % page;
    if at == 0 && odd > 0 {
        odd
    } else {
        page
    }
}

/// A request in progress. See `PhysicalVmmPool::request`.
pub(crate) struct PoolRequest<'a> {
    pool: &'a PhysicalVmmPool,
    be: &'a CudaBackend,
}

impl Drop for PoolRequest<'_> {
    fn drop(&mut self) {
        self.pool.finish_request(self.be);
    }
}

enum SpanBacking {
    /// One piece the driver placed, with its handle.
    Whole(u64),
    /// Handles of the spans mapped into a reserved range, in address order.
    Paged(Vec<u64>),
}

/// Pool identifiers and revisions are scoped to this runtime process.
pub struct PoolResidency {
    pub revision: u64,
    pub host_pool: u64,
    pub host_bytes: usize,
    pub device_pool: u64,
    pub held: [usize; USES],
    pub spare_bytes: usize,
}

pub struct StreamingPassGuard<'a> {
    pool: &'a PhysicalVmmPool,
    _guard: std::sync::MutexGuard<'a, ()>,
}

impl Drop for StreamingPassGuard<'_> {
    fn drop(&mut self) {
        self.pool
            .active_streaming_passes
            .fetch_sub(1, Ordering::AcqRel);
    }
}

/// Device memory at one address, taken from a pool with `PhysicalVmmPool::alloc` and given
/// back with `PhysicalVmmPool::free`.
pub(crate) struct PoolSpan {
    pub(crate) ptr: *mut c_void,
    pub(crate) mapped_bytes: usize,
    usage: PoolUse,
    backing: SpanBacking,
}

impl PoolSpan {
    /// A span that holds nothing.
    pub(crate) fn empty(usage: PoolUse) -> Self {
        Self {
            ptr: std::ptr::null_mut(),
            mapped_bytes: 0,
            usage,
            backing: SpanBacking::Paged(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `wddm_overcommit_bytes` reads in place of the system, for tests of what follows
    /// when memory is owed. Set only with the device test guard held.
    pub(super) static WDDM_OVERCOMMIT: Mutex<Option<usize>> = Mutex::new(None);

    /// An idle holder of device memory under a spill: `backs` says how much of the spill
    /// each byte it gives back takes away.
    struct SpilledHolder {
        held: AtomicUsize,
        backs: usize,
        asked: Mutex<Vec<usize>>,
        left_whole: AtomicBool,
    }

    impl SpilledHolder {
        fn new(held: usize, backs: usize) -> Arc<Self> {
            Arc::new(Self {
                held: AtomicUsize::new(held),
                backs,
                asked: Mutex::new(Vec::new()),
                left_whole: AtomicBool::new(false),
            })
        }

        fn gives(&self, bytes: usize) -> usize {
            let given = bytes.min(self.held.load(Ordering::Relaxed));
            self.held.fetch_sub(given, Ordering::Relaxed);
            let mut spill = WDDM_OVERCOMMIT.lock().unwrap();
            *spill = spill.map(|s| s.saturating_sub(given * self.backs));
            given
        }
    }

    impl VramReclaimer for SpilledHolder {
        fn reclaim(&self, bytes: usize, _idle: bool) -> Result<usize> {
            self.asked.lock().unwrap().push(bytes);
            Ok(self.gives(bytes))
        }

        fn give_way(&self) -> Result<usize> {
            self.left_whole.store(true, Ordering::Relaxed);
            Ok(self.gives(usize::MAX))
        }
    }

    /// When the system has moved some device memory away, idle holders give back that much
    /// and keep the rest. They leave whole only while the spill stays, as when what they
    /// gave back was not what the system had moved.
    #[test]
    fn idle_holders_give_back_what_spilled_before_any_leaves_whole() {
        const MIB: usize = 1 << 20;
        let _device = crate::device_test_guard();
        let Some(be) = cuda_backend(1 << 30) else {
            return;
        };
        let pool = be.pool();
        struct NoSpill;
        impl Drop for NoSpill {
            fn drop(&mut self) {
                *WDDM_OVERCOMMIT.lock().unwrap() = None;
            }
        }
        let _no_spill = NoSpill;
        // Each case registers an older and a newer holder of 4 and 8 GiB under a spill of
        // 160 MiB, drains, and drops them.
        let drain = |older_backs: usize, newer_backs: usize| {
            let older = SpilledHolder::new(4096 * MIB, older_backs);
            let newer = SpilledHolder::new(8192 * MIB, newer_backs);
            let registered = [&older, &newer].map(|holder| {
                let holder: Arc<dyn VramReclaimer> = holder.clone();
                be.register_reclaimer(Arc::downgrade(&holder));
                holder
            });
            *WDDM_OVERCOMMIT.lock().unwrap() = Some(160 * MIB);
            let freed = pool.drain_wddm_spilled_idle_holders(&be);
            drop(registered);
            let asked = |holder: &SpilledHolder| holder.asked.lock().unwrap().clone();
            let left = |holder: &SpilledHolder| holder.left_whole.load(Ordering::Relaxed);
            (freed, [asked(&older), asked(&newer)], [left(&older), left(&newer)])
        };

        // The newest holder's memory is what spilled: it gives 160 MiB of its 8 GiB, and
        // the older holder is not asked at all.
        assert_eq!(
            drain(1, 1),
            (160 * MIB, [vec![], vec![160 * MIB]], [false, false])
        );
        // What the newest holder gives back takes nothing off the spill, so the older one
        // is asked for as much, and still nothing leaves whole.
        assert_eq!(
            drain(1, 0),
            (320 * MIB, [vec![160 * MIB], vec![160 * MIB]], [false, false])
        );
        // Nothing the holders give back takes the spill away: both leave whole, as before.
        assert_eq!(
            drain(0, 0),
            ((4096 + 8192) * MIB, [vec![160 * MIB], vec![160 * MIB]], [true, true])
        );
    }

    /// One reading of a discrete WDDM adapter's memory for a process, and what the CUDA
    /// layer's rules make of it.
    #[cfg(dk_has_cuda_hal)]
    #[derive(Clone, Copy)]
    struct WddmReading {
        budget: usize,
        usage: usize,
        spill: usize,
        /// The system counted the spill itself, as native Windows does; otherwise it is an
        /// estimate from growth of the shared segment.
        counted: bool,
        ledger: usize,
        /// What the device has free, `usize::MAX` when it is not known.
        device_free: usize,
        headroom: usize,
    }

    #[cfg(dk_has_cuda_hal)]
    impl WddmReading {
        /// The local budget left, whether `request` more bytes are refused, and the bytes
        /// holders give back at once.
        fn rules(&self, request: usize) -> (usize, bool, usize) {
            self.rules_after_returning(request, 0)
        }

        /// `rules` when the process has returned `returned` bytes since the reading.
        fn rules_after_returning(&self, request: usize, returned: usize) -> (usize, bool, usize) {
            extern "C" {
                fn dk_cuda_wddm_policy_probe(
                    local_budget: usize,
                    local_usage: usize,
                    spill: usize,
                    spill_counted: i32,
                    ledger_usage: usize,
                    raw_phys_free: usize,
                    headroom: usize,
                    request_bytes: usize,
                    returned_bytes: usize,
                    out_local_avail: *mut usize,
                    out_refused: *mut i32,
                    out_overcommit: *mut usize,
                );
            }
            let (mut avail, mut refused, mut owed) = (0usize, 0i32, 0usize);
            unsafe {
                dk_cuda_wddm_policy_probe(
                    self.budget,
                    self.usage,
                    self.spill,
                    self.counted as i32,
                    self.ledger,
                    self.device_free,
                    self.headroom,
                    request,
                    returned,
                    &mut avail,
                    &mut refused,
                    &mut owed,
                );
            }
            (avail, refused != 0, owed)
        }

        fn owed(&self) -> usize {
            self.rules(0).2
        }

        fn owed_after_returning(&self, returned: usize) -> usize {
            self.rules_after_returning(0, returned).2
        }
    }

    /// Windows goes on counting device memory in the process's local usage after moving it
    /// to shared memory. A process within its budget that has had 64 or 162 MiB moved owes
    /// nothing back and keeps the room its budget leaves; counting what was moved a second
    /// time left it 24 and 8 MiB and had whole models leave the device. Only what is held
    /// beyond the budget or the device is owed, and giving that much back ends it.
    #[cfg(dk_has_cuda_hal)]
    #[test]
    fn memory_windows_moved_within_the_budget_is_not_owed_back() {
        const MIB: usize = 1 << 20;
        // Two readings a 24 GiB adapter gave between the stages of one workflow. They have
        // no figure for what the device had free.
        let recorded = |usage: usize, spill: usize, ledger: usize| WddmReading {
            budget: 24_570_707_968,
            usage,
            spill,
            counted: true,
            ledger,
            device_free: usize::MAX,
            headroom: 0,
        };
        let moved_64 = recorded(24_477_958_144, 67_108_864, 24_245_174_272);
        let moved_162 = recorded(24_391_974_912, 169_869_312, 24_159_191_040);

        // Within the budget: nothing is owed, and what the budget leaves can be mapped.
        assert_eq!(moved_64.rules(64 * MIB), (92_749_824, false, 0));
        assert_eq!(moved_64.rules(96 * MIB), (92_749_824, true, 0));
        assert_eq!(moved_162.rules(162 * MIB), (178_733_056, false, 0));
        assert_eq!(moved_162.rules(176 * MIB), (178_733_056, true, 0));

        // An estimate of what moved is not part of local usage: it is owed whole and comes
        // off the room, which gives the free memory the adapter was reported to have.
        let estimated = |reading: WddmReading| WddmReading { counted: false, ..reading };
        assert_eq!(estimated(moved_64).rules(32 * MIB), (25_640_960, true, 67_108_864));
        assert_eq!(estimated(moved_162).rules(16 * MIB), (8_863_744, true, 169_869_312));
        // Without a budget there is nothing to hold the usage against.
        let no_budget = WddmReading { budget: 0, ..moved_64 };
        assert_eq!(no_budget.owed(), 67_108_864);

        // Beyond the budget by 300 MiB: that is owed, once, whatever has been moved, and
        // nothing more is mapped. Giving it back leaves nothing owed.
        let over = |spill: usize| WddmReading {
            usage: moved_64.budget + 300 * MIB,
            ledger: moved_64.budget + 78 * MIB,
            spill,
            ..moved_64
        };
        for spill in [0, 64 * MIB, 2048 * MIB] {
            assert_eq!(over(spill).rules(2 * MIB), (0, true, 300 * MIB), "{spill}");
        }
        let gave_back = WddmReading {
            usage: over(0).usage - 300 * MIB,
            ledger: over(0).ledger - 300 * MIB,
            ..over(0)
        };
        assert_eq!(gave_back.rules(2 * MIB), (0, true, 0));
        // The ledger counts a map before the system's usage shows it.
        let mapped_ahead = WddmReading { ledger: moved_64.budget + 100 * MIB, ..moved_64 };
        assert_eq!(mapped_ahead.rules(2 * MIB), (0, true, 100 * MIB));

        // Another process holds the device: a request is refused by what the device has
        // free, though the budget would take it.
        let crowded = WddmReading { device_free: 32 * MIB, ..moved_64 };
        assert_eq!(crowded.rules(64 * MIB), (92_749_824, true, 0));
        assert_eq!(crowded.rules(16 * MIB), (92_749_824, false, 0));
        // A configured headroom is kept free of the budget and of the device.
        let guarded = WddmReading { headroom: 256 * MIB, ..moved_64 };
        assert_eq!(guarded.rules(2 * MIB), (0, true, 256 * MIB - 92_749_824));
        let roomy_budget = WddmReading {
            usage: 8192 * MIB,
            ledger: 8000 * MIB,
            device_free: 32 * MIB,
            headroom: 256 * MIB,
            ..moved_64
        };
        assert_eq!(roomy_budget.owed(), 224 * MIB);
    }

    /// Only the CUDA layer built into this binary is asked what is owed. A context of any
    /// other driver is not one of its own, and what that driver reports as moved stands.
    #[cfg(dk_has_cuda_hal)]
    #[test]
    fn only_the_built_in_cuda_layer_is_asked_what_is_owed() {
        use crate::vtable::{builtin_cuda_wddm_overcommit_bytes as owed, CPU_HAL_VTABLE};
        let _device = crate::device_test_guard();
        assert_eq!(owed(&CPU_HAL_VTABLE, std::ptr::null_mut()), None);
        let Some(be) = cuda_backend(1 << 30) else {
            return;
        };
        assert_eq!(owed(&CPU_HAL_VTABLE, be.raw.as_ptr()), None);
        assert_eq!(owed(be.hal, be.raw.as_ptr()), Some(be.wddm_overcommit_bytes()));
    }

    /// A process 107.5 MiB beyond its budget, with 166 MiB moved to shared memory and
    /// nothing free on the device, owes the 107.5 MiB. Once it has returned that much
    /// nothing is owed, whether the system is read again or the bytes returned are credited
    /// against the earlier reading, though Windows goes on counting 166 MiB moved. While
    /// that count was the debt, returning memory could not pay it, and the model left the
    /// device whole.
    #[cfg(dk_has_cuda_hal)]
    #[test]
    fn memory_returned_ends_what_is_owed_while_windows_still_counts_it_moved() {
        const MIB: usize = 1 << 20;
        // Readings one 24 GiB adapter gave around the first step of a warm sampler, to the
        // MiB. Its ledger stood 222 MiB under its local usage in every reading recorded.
        let reading = |usage_mib: usize, moved_mib: usize, device_free: usize| WddmReading {
            budget: 24_570_707_968,
            usage: usage_mib * MIB,
            spill: moved_mib * MIB,
            counted: true,
            ledger: (usage_mib - 222) * MIB,
            device_free,
            headroom: 0,
        };
        let over = reading(23_540, 166, 0);
        assert_eq!(over.rules(2 * MIB), (0, true, 112_771_072));

        // Returned memory is credited before the system is read again.
        assert_eq!(over.owed_after_returning(64 * MIB), 112_771_072 - 64 * MIB);
        assert_eq!(over.owed_after_returning(112_771_072), 0);
        assert_eq!(over.owed_after_returning(274 * MIB), 0);
        // The reading after 274 MiB went back: within the budget, 166 MiB still moved.
        let returned = reading(23_266, 166, 333 * MIB / 2);
        assert_eq!(returned.rules(166 * MIB), (174_538_752, false, 0));

        // With the moved bytes as the debt, as an estimate of them is, it is the same
        // before and after the memory went back.
        let as_debt = |reading: WddmReading| WddmReading { counted: false, ..reading };
        assert_eq!(as_debt(over).owed(), 166 * MIB);
        assert_eq!(as_debt(over).owed_after_returning(274 * MIB), 166 * MIB);
        assert_eq!(as_debt(returned).owed(), 166 * MIB);

        // Later readings within the budget, with 166 and 102 MiB moved, owe nothing. They
        // have no figure for what the device had free.
        let budget_cut = WddmReading {
            budget: 234_298 * MIB / 10,
            ..reading(23_266, 166, usize::MAX)
        };
        assert_eq!(budget_cut.owed(), 0);
        assert_eq!(reading(22_992, 102, usize::MAX).owed(), 0);
    }

    /// Only a request the budget or the device had no room for is a refusal that a caller
    /// with another layout may pass over; a reservation, mapping or access call that failed
    /// is an error of its own.
    #[test]
    fn only_a_lack_of_room_is_a_refusal() {
        for rc in [-100, -102, -105] {
            assert!(
                request_error(rc, String::new()).is::<DeviceMemoryRefused>(),
                "{rc}"
            );
        }
        for rc in [-1, -101, -103, -104] {
            assert!(
                !request_error(rc, String::new()).is::<DeviceMemoryRefused>(),
                "{rc}"
            );
        }
    }

    fn cuda_backend(budget: usize) -> Option<Arc<CudaBackend>> {
        if CudaBackend::device_count() == 0 {
            return None;
        }
        let be = CudaBackend::new(budget).unwrap();
        // Only CUDA maps memory into a reserved range so far.
        (be.kind() == BackendKind::Cuda).then_some(be)
    }

    /// An allocation made of a short first span and several pages is one run of memory: a
    /// pattern written across it reads back the same, and dropping it returns every byte.
    #[test]
    fn an_allocation_of_several_spans_reads_back_whole_and_returns_its_memory() {
        let _device = crate::device_test_guard();
        let Some(be) = cuda_backend(2 << 30) else {
            return;
        };
        let before = be.allocated_vram_bytes();
        let page = be.pool().page_bytes(&be);
        let len = 3 * page + be.vmm_granularity() + 4096;
        {
            let ws = VmmAllocation::alloc_for(&be, len, PoolUse::Workspace).unwrap();
            assert!(ws.mapped_bytes() >= len);
            assert_eq!(be.allocated_vram_bytes(), before + ws.mapped_bytes());
            let data: Vec<u8> = (0..len)
                .map(|i| ((i * 13 + i / 8191) % 251) as u8)
                .collect();
            ws.copy_from_host_async(0, &data, be.compute_stream())
                .unwrap();
            be.sync_compute().unwrap();
            let back: Vec<u8> = ws.download_vec(0, len).unwrap();
            assert!(back == data);
        }
        assert_eq!(be.allocated_vram_bytes(), before);
    }

    /// Pages held as weights, which give `count` pages back when asked.
    struct WeightPages {
        range: Mutex<VmmSpanRange>,
        page: usize,
    }

    impl VramReclaimer for WeightPages {
        fn reclaim(&self, bytes: usize, _idle: bool) -> Result<usize> {
            let mut range = self.range.lock().unwrap();
            let mut freed = 0usize;
            let mut at = 0usize;
            while freed < bytes && at < range.len_bytes() {
                freed += range.unmap(at);
                at += self.page;
            }
            Ok(freed)
        }
    }

    /// Two backends on one device share its pool: the pool's count of held bytes moves by
    /// what either backend's own counter moves, and returns to where it was when both have
    /// given their memory back.
    #[test]
    fn two_backends_on_one_device_are_counted_by_one_pool() {
        let _device = crate::device_test_guard();
        let Some(a) = cuda_backend(1 << 30) else {
            return;
        };
        let b = CudaBackend::new(1 << 30).unwrap();
        assert!(Arc::ptr_eq(a.pool(), b.pool()));
        let pool = a.pool();
        let held = pool.stats().held_bytes();
        let (a0, b0) = (a.allocated_vram_bytes(), b.allocated_vram_bytes());
        let page = pool.page_bytes(&a);
        let wa = VmmAllocation::alloc_for(&a, 3 * page, PoolUse::Workspace).unwrap();
        let wb = VmmAllocation::alloc_for(&b, 5 * page, PoolUse::Weights).unwrap();
        assert_eq!(a.allocated_vram_bytes() - a0, wa.mapped_bytes());
        assert_eq!(b.allocated_vram_bytes() - b0, wb.mapped_bytes());
        let stats = pool.stats();
        let first = a.pool().residency();
        let second = b.pool().residency();
        assert_eq!(first.device_pool, second.device_pool);
        assert_eq!(first.held, second.held);
        assert_eq!(first.held, stats.held);
        assert!(first.revision < second.revision);
        assert_eq!(
            stats.held_bytes() - held,
            wa.mapped_bytes() + wb.mapped_bytes()
        );
        assert!(stats.held_for(PoolUse::Weights) >= wb.mapped_bytes());
        drop(wa);
        assert_eq!(pool.stats().held_bytes() - held, wb.mapped_bytes());
        drop(wb);
        assert_eq!(pool.stats().held_bytes(), held);
        assert_eq!(
            (a.allocated_vram_bytes(), b.allocated_vram_bytes()),
            (a0, b0)
        );
    }

    /// On a device that allocates in one piece, a request past one backend's budget asks
    /// that backend's holders for memory and no other's: what a second backend on the
    /// device holds is counted against a budget of its own and frees no room in the
    /// first's. A request the system cannot map says nothing of a budget, and every
    /// holder on the device is asked as before.
    #[test]
    fn a_budget_refusal_of_a_whole_allocation_asks_only_its_own_backends_holders() {
        const MIB: usize = 1 << 20;
        let _device = crate::device_test_guard();
        let a = CudaBackend::open_kind(BackendKind::Cpu, 0, 64 * MIB).unwrap();
        let b = CudaBackend::open_kind(BackendKind::Cpu, 0, 64 * MIB).unwrap();
        assert!(Arc::ptr_eq(a.pool(), b.pool()) && !a.pool().maps_pages(&a));
        let idle = |be: &Arc<CudaBackend>| {
            let mut workspace = crate::ManagedWorkspace::with_bytes(be, 32 * MIB).unwrap();
            workspace.leave_idle();
            workspace
        };
        let (_own, _other) = (idle(&a), idle(&b));
        let held = || (a.allocated_vram_bytes() / MIB, b.allocated_vram_bytes() / MIB);
        assert_eq!(held(), (32, 32));

        // Room the backend's own idle workspace makes: the other's stays.
        let fits = VmmAllocation::alloc(&a, 48 * MIB).unwrap();
        assert_eq!(held(), (48, 32));
        drop(fits);

        // No room whatever gives way: refused, and the other's still stays.
        let refused = VmmAllocation::alloc(&a, 128 * MIB).err().expect("past the budget");
        assert!(refused.is::<DeviceMemoryRefused>(), "{refused:#}");
        assert_eq!(held(), (0, 32));

        // Within the budget, and more than a system maps: every holder is asked.
        a.set_budget_bytes(usize::MAX);
        let unmapped = VmmAllocation::alloc(&a, 1 << 60).err().expect("an exbibyte");
        assert!(!unmapped.is::<DeviceMemoryRefused>(), "{unmapped:#}");
        assert_eq!(held(), (0, 0));
    }

    /// Cloned execution lanes share one device budget ledger and pool without duplicating
    /// context overhead, while owning distinct CUDA streams and independent cancellation flags.
    #[test]
    fn create_lane_shares_pool_and_device_budget_ledger() {
        let _device = crate::device_test_guard();
        let Some(base) = cuda_backend(1 << 30) else {
            return;
        };
        // CUDA can retain memory after first use. Pool allocations must
        // return immediately, and repeating the same workload must not grow the ledger.
        let held = base.pool().stats().held_bytes();
        drop([base.create_lane().unwrap(), base.create_lane().unwrap()]);
        assert_eq!(base.pool().stats().held_bytes(), held);
        let before = base.allocated_vram_bytes();
        let lane_a = base.create_lane().unwrap();
        let lane_b = base.create_lane().unwrap();
        assert!(Arc::ptr_eq(base.pool(), lane_a.pool()));
        assert!(Arc::ptr_eq(base.pool(), lane_b.pool()));
        assert_ne!(lane_a.compute_stream(), lane_b.compute_stream());
        assert_ne!(lane_a.dma_stream(), lane_b.dma_stream());
        let workspaces = lane_a.workspace_ptr_and_cap().1 + lane_b.workspace_ptr_and_cap().1;
        assert_eq!(base.pool().stats().held_bytes() - held, workspaces);
        assert_eq!(base.allocated_vram_bytes() - before, workspaces);
        assert_eq!(base.allocated_vram_bytes(), lane_a.allocated_vram_bytes());
        assert_eq!(base.allocated_vram_bytes(), lane_b.allocated_vram_bytes());

        lane_a.trip_cancel();
        assert!(lane_a.check_cancelled().is_err());
        assert!(lane_b.check_cancelled().is_ok());
        assert!(base.check_cancelled().is_ok());
        lane_a.clear_cancel();
        assert!(lane_a.check_cancelled().is_ok());

        drop(lane_a);
        drop(lane_b);
        assert_eq!(base.pool().stats().held_bytes(), held);
        assert_eq!(base.allocated_vram_bytes(), before);
        // Reopening in this process must still charge the shared primary context.
        drop(base);
        let reopened = CudaBackend::new(1 << 30).unwrap();
        assert_eq!(reopened.pool().stats().held_bytes(), held);
        assert_eq!(reopened.allocated_vram_bytes(), before);
        let independent = CudaBackend::new(1 << 30).unwrap();
        assert_eq!(
            independent.allocated_vram_bytes() + reopened.allocated_vram_bytes(),
            independent.pool().stats().held_bytes() + independent.shared_context_bytes()
        );
        drop(reopened);
        assert_eq!(independent.allocated_vram_bytes(), before);
        assert_eq!(CudaBackend::idle_context_bytes(0), 0);
        drop(independent);
        let idle = CudaBackend::idle_context_bytes(0);
        assert!(idle <= before - held);
        let next = CudaBackend::new(1 << 30).unwrap();
        assert_eq!(CudaBackend::idle_context_bytes(0), 0);
        assert_eq!(next.allocated_vram_bytes(), before);
    }

    #[test]
    fn refused_unmap_keeps_the_page_charged() {
        let _device = crate::device_test_guard();
        let Some(be) = cuda_backend(1 << 30) else {
            return;
        };
        let page = be.pool().page_bytes(&be);
        let before = be.allocated_vram_bytes();
        let mut range = VmmSpanRange::reserve(&be, 2 * page).unwrap();
        range.map(0, page).unwrap();
        let held = be.pool().stats().held_bytes();
        // CUDA rejects an unaligned address. The valid mapping and its handle
        // must survive so the owner can release them at the correct address.
        be.pool().unmap(
            &be,
            range.ptr_offset(1),
            page,
            range.spans[0].2,
            PoolUse::Weights,
        );
        assert_eq!(be.pool().stats().held_bytes(), held);
        assert_eq!(be.allocated_vram_bytes(), before + page);
        range.unmap(0);
        assert_eq!(be.allocated_vram_bytes(), before);
    }

    #[test]
    fn idle_reclaim_counts_only_its_net_driver_returns() {
        struct Holder {
            be: Arc<CudaBackend>,
            own: Mutex<VmmAllocation>,
            other: Mutex<VmmAllocation>,
            page: usize,
        }
        impl VramReclaimer for Holder {
            fn reclaim(&self, bytes: usize, idle: bool) -> Result<usize> {
                assert!(idle);
                std::thread::scope(|s| {
                    s.spawn(|| self.other.lock().unwrap().unmap())
                        .join()
                        .unwrap();
                });
                let mut own = self.own.lock().unwrap();
                if own.mapped_bytes() > self.page {
                    *own = VmmAllocation::alloc_for(&self.be, self.page, PoolUse::Weights).unwrap();
                }
                // An optimistic holder claims success even when it kept the last page.
                Ok(bytes)
            }
        }
        let _device = crate::device_test_guard();
        let be = cuda_backend(1 << 30)
            .unwrap_or_else(|| CudaBackend::open_kind(BackendKind::Cpu, 0, 1 << 30).unwrap());
        let page = be.pool().page_bytes(&be);
        let before = be.allocated_vram_bytes();
        let holder: Arc<dyn VramReclaimer> = Arc::new(Holder {
            be: be.clone(),
            own: Mutex::new(VmmAllocation::alloc_for(&be, 3 * page, PoolUse::Weights).unwrap()),
            other: Mutex::new(VmmAllocation::alloc_for(&be, 2 * page, PoolUse::Workspace).unwrap()),
            page,
        });
        be.register_reclaimer(Arc::downgrade(&holder));
        assert_eq!(be.reclaim_physical_vram(0), 0);
        assert_eq!(be.allocated_vram_bytes(), before + 5 * page);
        assert_eq!(be.reclaim_physical_vram(5 * page), 2 * page);
        assert_eq!(be.allocated_vram_bytes(), before + page);
        assert_eq!(be.reclaim_physical_vram(page), 0);
        drop(holder);
        assert_eq!(be.allocated_vram_bytes(), before);
    }

    #[test]
    fn only_pages_returned_by_the_request_become_spares() {
        let _device = crate::device_test_guard();
        let Some(be) = cuda_backend(1 << 30) else {
            return;
        };
        let before = be.allocated_vram_bytes();
        let pool = be.pool();
        let page = pool.page_bytes(&be);
        let other = Mutex::new(VmmAllocation::alloc_for(&be, page, PoolUse::Workspace).unwrap());
        let own = Mutex::new(VmmAllocation::alloc_for(&be, page, PoolUse::Weights).unwrap());
        be.set_host_reclaimer(Some(Arc::new(move |_| {
            std::thread::scope(|s| s.spawn(|| other.lock().unwrap().unmap()).join().unwrap());
            own.lock().unwrap().unmap()
        })));
        let request = pool.request_with_page(&be, be.vram_budget_bytes(), page);
        be.set_host_reclaimer(None);
        assert_eq!(pool.stats().spare_bytes, page);
        assert_eq!(pool.residency().spare_bytes, page);
        assert_eq!(be.allocated_vram_bytes(), before + page);
        drop(request);
        assert_eq!(pool.stats().spare_bytes, 0);
        assert_eq!(be.allocated_vram_bytes(), before);
    }

    /// A workspace that does not fit beside the weights on the device is granted out of
    /// pages the weights give back, and a request nothing can make room for is refused and
    /// leaves nothing held.
    #[test]
    fn a_workspace_that_does_not_fit_takes_pages_the_weights_give_back() {
        let _device = crate::device_test_guard();
        let Some(be) = cuda_backend(1 << 30) else {
            return;
        };
        let before = be.allocated_vram_bytes();
        let page = be.pool().page_bytes(&be);
        let pages = (be.vram_budget_bytes() - before) / page - 1;
        let mut range = VmmSpanRange::reserve(&be, pages * page).unwrap();
        for i in 0..pages {
            range.map(i * page, page).unwrap();
        }
        let weights = Arc::new(WeightPages {
            range: Mutex::new(range),
            page,
        });
        let holder: Arc<dyn VramReclaimer> = weights.clone();
        be.register_reclaimer(Arc::downgrade(&holder));

        let refused_before = be.pool().stats().refused;
        let ws = VmmAllocation::alloc_for(&be, 5 * page, PoolUse::Workspace).unwrap();
        assert!(be.allocated_vram_bytes() <= be.vram_budget_bytes());
        assert!(weights.range.lock().unwrap().mapped_bytes() <= (pages - 4) * page);
        assert_eq!(be.pool().stats().refused, refused_before);

        // More than the whole budget: the weights give everything and it is still refused.
        assert!(VmmAllocation::alloc_for(&be, 2 << 30, PoolUse::Workspace).is_err());
        assert_eq!(weights.range.lock().unwrap().mapped_bytes(), 0);
        assert_eq!(be.allocated_vram_bytes(), before + ws.mapped_bytes());
        drop(ws);
        assert_eq!(be.allocated_vram_bytes(), before);
    }

    /// Concurrent pinned and mapped host buffers are tracked so WDDM NonLocal aperture usage is
    /// never mistaken for VRAM spillover, and pushing up to and past the hardware WDDM ceiling
    /// reclaims weight pages first and refuses before spilling a byte into Shared GPU Memory.
    #[test]
    fn wddm_ceiling_reclaims_weights_and_refuses_spill_with_concurrent_pinned_host() {
        let _device = crate::device_test_guard();
        let Some(probe) = cuda_backend(1 << 30) else {
            return;
        };
        let probe_tel = probe.memory_telemetry();
        let is_discrete_wddm =
            probe_tel.wddm_mode != WddmDriverMode::None && !probe_tel.is_integrated;
        drop(probe);

        // On Windows/WSL2 WDDM, open with an unbounded software budget so the ceiling comes
        // purely from real D3DKMT Local.Budget and physical hardware free VRAM.
        let target_budget = if is_discrete_wddm {
            usize::MAX
        } else {
            2 << 30
        };
        let be = CudaBackend::new(target_budget).unwrap();
        let before = be.allocated_vram_bytes();
        let pin0 = be.memory_telemetry().pinned_host_bytes;

        let pin_buf = PinnedHostBuffer::alloc(128 << 20).unwrap();
        let map_buf = MappedPortableBuffer::alloc(16 << 20).unwrap();
        let tel_pin = be.memory_telemetry();
        if pin_buf.is_registered() {
            assert!(
                tel_pin.pinned_host_bytes >= pin0 + (128 << 20) + (16 << 20),
                "pinned_host_bytes ({}) did not track registered + mapped host buffers above baseline ({pin0})",
                tel_pin.pinned_host_bytes
            );
        }
        assert_eq!(
            tel_pin.nonlocal_spill_bytes, 0,
            "concurrent pinned/mapped host buffers caused false WDDM NonLocal spill"
        );

        let page = be.pool().page_bytes(&be);
        let weight_pages = 16usize; // 512 MiB of reclaimable weights
        let mut range = VmmSpanRange::reserve(&be, weight_pages * page).unwrap();
        for i in 0..weight_pages {
            range.map(i * page, page).unwrap();
        }
        let weights = Arc::new(WeightPages {
            range: Mutex::new(range),
            page,
        });
        let holder: Arc<dyn VramReclaimer> = weights.clone();
        be.register_reclaimer(Arc::downgrade(&holder));

        // Fill remaining free VRAM with 128 MiB workspace chunks until less than 128 MiB is free.
        let chunk = 4 * page;
        let max_chunks = (be.vram_budget_bytes() / chunk) + 16;
        let mut fillers = Vec::new();
        while be.pool().free_bytes(&be) >= chunk && fillers.len() < max_chunks {
            match VmmAllocation::alloc_for(&be, chunk, PoolUse::Workspace) {
                Ok(a) => fillers.push(a),
                Err(_) => break,
            }
        }
        assert_eq!(be.memory_telemetry().nonlocal_spill_bytes, 0);

        // Request 384 MiB of workspace past the remaining free space: WeightPages must give way
        // with zero refused requests and zero WDDM NonLocal spill.
        let refused_before = be.pool().stats().refused;
        let ws_over = VmmAllocation::alloc_for(&be, 12 * page, PoolUse::Workspace).unwrap();
        assert_eq!(be.pool().stats().refused, refused_before);
        assert!(weights.range.lock().unwrap().mapped_bytes() < weight_pages * page);
        assert_eq!(be.memory_telemetry().nonlocal_spill_bytes, 0);

        // Push past all remaining reclaimable weights until the ceiling refuses cleanly.
        let mut hit_refusal = false;
        for _ in 0..max_chunks {
            match VmmAllocation::alloc_for(&be, chunk, PoolUse::Workspace) {
                Ok(a) => fillers.push(a),
                Err(_) => {
                    hit_refusal = true;
                    break;
                }
            }
        }
        assert!(
            hit_refusal,
            "expected ceiling refusal once physical VRAM / budget was exhausted"
        );
        assert_eq!(weights.range.lock().unwrap().mapped_bytes(), 0);
        let tel_ceil = be.memory_telemetry();
        assert_eq!(
            tel_ceil.nonlocal_spill_bytes, 0,
            "WDDM spilled {} bytes into Shared GPU Memory at physical VRAM ceiling",
            tel_ceil.nonlocal_spill_bytes
        );
        if is_discrete_wddm && tel_ceil.local_budget_bytes > 0 {
            assert!(
                tel_ceil.local_usage_bytes <= tel_ceil.local_budget_bytes,
                "WDDM Local usage ({}) exceeded Local budget ({})",
                tel_ceil.local_usage_bytes,
                tel_ceil.local_budget_bytes
            );
        }

        drop(ws_over);
        drop(fillers);
        drop(holder);
        drop(weights);
        assert_eq!(be.allocated_vram_bytes(), before);

        drop(pin_buf);
        drop(map_buf);
        let tel_end = be.memory_telemetry();
        assert_eq!(tel_end.pinned_host_bytes, pin0);
        assert_eq!(tel_end.nonlocal_spill_bytes, 0);
    }
}
