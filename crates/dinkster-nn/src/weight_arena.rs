//! One model's weight blocks on the device (`WeightArena`).
//!
//! Under memory pressure a step costs at least the bytes that are not on the device divided
//! by the link rate, and exactly that when the link never idles. The arena is built for both:
//!
//! - Every block has a fixed address in one reserved range, whatever part of it is on the
//!   device, so code and captured graphs read a block at one address for the model's life.
//! - A block is resident from its start up to some page boundary. The rest, its tail, is
//!   copied each pass into one ring of device memory, and the ring's pages are mapped a
//!   further time at the tail's place in the block. No block's tail is longer than a common
//!   limit, so the ring is that limit plus a lookahead, where a ring for whole blocks needs
//!   the largest block. What the limit leaves over goes to the blocks page by page.
//! - Every block larger than the limit streams the same number of bytes, so the link copies
//!   the next tail while the current block computes and never waits behind a run of resident
//!   blocks.
//!
//! Nothing in a pass waits on the host: a copy that would overwrite a tail still in use is
//! queued behind that block's completion event.
//!
//! When the largest block cannot fit, the arena streams by operation (`OpPaging`). It can
//! also do so when all weights stream from RAM without checkpoint staging. Each block is then
//! read through a ring that may be smaller than the block: page `j` of
//! a block reads ring page `(first + j) % ring pages`, so each byte still has one address.
//! A placement that gives memory to another user maps those pages when the model is next
//! used, so a model asked several times before it runs maps them once.
//! The code that runs an operation announces its weights (`weights_in_use`) and the arena
//! copies in the pages the ring does not hold, behind the completion of whatever read those
//! ring pages last. The order of announcements is recorded each pass and replayed in the
//! next, so the pages of the operations to come are copied while the current one computes.
//! Bytes that no operation announces, such as norm weights a model reads itself, sit in
//! pages that stay resident. The pack functions say which bytes belong to an operation
//! (`BlobSink::note_op`); bytes of a block packed any other way are never streamed this
//! way.

use super::*;
use crate::shared_host::{
    AccountedHostBuffer, HostSliceHandle, Keep, NoPageLockedStaging, SharedHostActiveGuard,
    SharedHostWeights, StagingCache,
};
use dinkster_hal::pool::StageCeiling;
use dinkster_hal::{HostRamPool, HostRamReclaimer, VmmRing, VmmSpanRange, VramReclaimer};
use std::sync::Weak;

const DEFAULT_PAGE_MIB: usize = 32;
const DEFAULT_LOOKAHEAD_MIB: usize = 128;
const DEFAULT_SLACK_MIB: usize = 0;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

enum SaveReason {
    Park,
    /// A park a pass makes of its own model on its way to a smaller placement. The pass
    /// was running before any managed call it now runs beside, and goes on as it would.
    ParkForOwnPass,
    Refit { drops_parts: bool },
    PreserveBeforeMerge,
}

/// A placement that did not complete.
struct Unplaced {
    error: anyhow::Error,
    /// Present when the device or the budget had no room for the placement, so that a
    /// smaller placement may succeed.
    refused: Option<Refused>,
}

impl Unplaced {
    fn failed(error: anyhow::Error) -> Self {
        Self { error, refused: None }
    }
}

/// What the arena held when the device refused it more, and what the system then budgeted
/// this process and counted against it, both zero where it keeps no such budget.
struct Refused {
    held: usize,
    local_budget: usize,
    local_usage: usize,
}

/// What stays resident of each block, and the ring for the rest.
struct Plan {
    /// Ring pages each block's tail takes; `0` for a block that is resident whole.
    tail_pages: Vec<usize>,
    ring_pages: usize,
    /// Set when blocks are streamed by operation: `ring_pages` then counts pages of the
    /// device's mapping granularity and `tail_pages` is every block whole.
    by_op: bool,
}

/// The ring pages each block's tail takes when the blocks of `caps` bytes are taken in
/// `order` and each stays on the device whole while it still fits in `room` bytes: none
/// for a block that stays, and the block whole in pages of `page` bytes for the others.
fn tails_of_blocks_without_room(
    caps: &[usize],
    page: usize,
    order: impl Iterator<Item = usize>,
    mut room: usize,
) -> Vec<usize> {
    let mut tail_pages = vec![0; caps.len()];
    for i in order {
        if caps[i] <= room {
            room -= caps[i];
        } else {
            tail_pages[i] = caps[i].div_ceil(page);
        }
    }
    tail_pages
}

/// The device memory a model that holds `held` of its `total` bytes takes in all when
/// `unused` bytes are free and `keep_free` of them stay free, or `None` when less than
/// `growth` bytes would be gained. `ceiling` is asked for a limit a stage set on what the
/// model holds only when there is memory to gain.
fn grown_bytes(
    held: usize,
    unused: usize,
    keep_free: usize,
    growth: usize,
    total: usize,
    ceiling: impl FnOnce() -> Option<usize>,
) -> Option<usize> {
    if unused < keep_free + growth {
        return None;
    }
    let mut target = (held + unused - keep_free).min(total);
    if let Some(cap) = ceiling() {
        target = target.min(cap);
    }
    (target > held).then_some(target)
}

/// Whether a reading of `now_unused` free bytes shows less than `pre_unused` free bytes
/// and a release of `freed` leave. What the process may map is never more than
/// `budget_left` of its own budget, so a reading that budget bounds is not short.
pub(crate) fn reading_short_of_release(
    pre_unused: usize,
    freed: usize,
    budget_left: usize,
    now_unused: usize,
) -> bool {
    freed > 0 && now_unused < pre_unused.saturating_add(freed).min(budget_left)
}

/// Whether a model placed a moment ago grows at once into a placement that keeps
/// `planned` bytes of each block resident where it has `resident`. Not when the device
/// `refused` part of the placement: the growth would ask it for that memory again. Not
/// when a block would keep less than it has: that block would be read again.
fn grows_at_once(
    refused: bool,
    resident: &[usize],
    planned: impl Iterator<Item = usize>,
) -> bool {
    !refused && resident.iter().zip(planned).all(|(&has, keeps)| keeps >= has)
}

const NONE: u32 = u32::MAX;

/// How many times a model gives memory back for what it owes on a WDDM device before it
/// leaves the device whole instead.
const SPILL_ROUNDS: usize = 3;

/// The least ring an operation read in row tiles runs through.
const ROW_TILE_RING_BYTES: usize = 32 << 20;

/// The runs of adjacent pages for which `kept` is `which`: the first page of each and the
/// page past its last.
fn page_runs(kept: &[bool], which: bool) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut p = 0usize;
    std::iter::from_fn(move || {
        p += kept[p..].iter().take_while(|&&k| k != which).count();
        (p < kept.len()).then(|| {
            let from = p;
            p += kept[p..].iter().take_while(|&&k| k == which).count();
            (from, p)
        })
    })
}

/// Pages `WeightArena::map_ring_behind` has mapped onto rings in this process, for tests
/// that tell whether a placement mapped them.
#[cfg(test)]
static RING_PAGES_MAPPED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Has the next wait for the device to read staged blocks (`device_has_read_staged`)
/// fail. A test that sets it holds the device guard.
#[cfg(test)]
pub(crate) static DEVICE_WAIT_FAILS: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
pub(crate) fn ring_pages_mapped_in_tests() -> usize {
    RING_PAGES_MAPPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// State of streaming by operation; see the module documentation.
struct OpPaging {
    /// Page size: the device's mapping granularity.
    small: usize,
    ring_pages: usize,
    /// Ring page behind page `0` of each block.
    first: Vec<usize>,
    /// Pages of each block that hold bytes no operation announces and stay resident.
    kept: Vec<Vec<bool>>,
    /// Fixed pages awaiting their block's first use, so they share its checkpoint read.
    pending_fixed: Vec<Vec<(usize, usize)>>,
    /// Offset in the arena's range of each resident run mapped for `kept` pages.
    kept_spans: Vec<usize>,
    /// Whether the pages that are not `kept` are still to be mapped onto the ring. A
    /// placement that gives memory to another user leaves that to the model's next use
    /// (`map_ring_behind_blocks`): mapping them costs by the model's size, and a model
    /// asked again before it runs is placed again without their having been mapped.
    /// Nothing reads such a page before `op_fill` has copied into it.
    ring_unmapped: bool,
    /// Block and page each ring page holds or is queued to hold.
    content: Vec<Option<(u32, u32)>>,
    /// Number in the pass of the announcement that last read each ring page.
    reader: Vec<u32>,
    /// Number in the pass of the copy that last wrote each ring page.
    filled: Vec<u32>,
    /// Position in the sequence of all announcements of the one each ring page is copied
    /// for; a position at or after `consumed` is still to be read.
    claim: Vec<u64>,
    /// Monotonic generation stamped on each ring page whenever `op_fill` copies from host.
    page_gen: Vec<u64>,
    next_gen: u64,
    compute_ev: Vec<GpuEvent>,
    dma_ev: Vec<GpuEvent>,
    /// Announcements and copies made in this pass.
    anns: u32,
    batches: u32,
    /// The announcement whose work is being queued.
    open: Option<u32>,
    /// The latest announcement the copy stream waits on, and the latest copy the compute
    /// stream waits on.
    dma_waited: u32,
    compute_waited: u32,
    last_compute: u32,
    last_batch: u32,
    /// Block and page range of each announcement of the last finished pass, and of this one.
    tape: Vec<(u32, u32, u32)>,
    cur: Vec<(u32, u32, u32)>,
    /// This pass has followed `tape` so far.
    tape_ok: bool,
    /// Position of this pass's first announcement, of the one that is open, and index in
    /// `tape` of the first one not copied ahead.
    pass_abs: u64,
    consumed: u64,
    ahead: usize,
    /// The announcement at `ahead` was left uncopied because its copy holds the thread that
    /// queues it: it is copied once the work of the announcement that is open is queued.
    held_back: bool,
}

static NEXT_ARENA_ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

pub(crate) struct WeightArena {
    arena_id: usize,
    backend: Arc<CudaBackend>,
    range: VmmSpanRange,
    /// Size of a ring page; a block's resident part changes by this much.
    page: usize,
    /// Ring bytes beyond the longest tail when `whole_lookahead` is not set: what the link
    /// copies of the next tail while the current block computes.
    lookahead: usize,
    /// The ring has room for a whole further tail, so no block waits for the one before.
    whole_lookahead: bool,
    /// `whole_lookahead` is chosen from what passes measure unless the environment set
    /// `lookahead`.
    tune_lookahead: bool,
    /// Bytes a second the link copied into the ring when last measured.
    link_rate: Option<f64>,
    /// When the last pass began.
    pass_began: Option<std::time::Instant>,
    /// What passes of the shape being run have measured.
    timing: ShapeTiming,
    /// The same for other shapes run lately. A workflow that alternates between shapes, as
    /// a two-stage one does on every prompt, meets each with the lookahead its own passes
    /// showed to be faster, where a stage of three passes is over before both can be timed.
    other_shapes: Vec<ShapeTiming>,
    /// Present while blocks are streamed by operation.
    by_op: Option<OpPaging>,
    /// Byte ranges of each block that belong to one operation each, in address order.
    /// The flag says the operation's executor reads its weight in row tiles.
    ops: Vec<Vec<(usize, usize, bool)>>,
    /// Device byte offset in `range` and packed length of each block.
    dev: Vec<(usize, usize)>,
    /// Bytes of device memory each block takes when resident whole, a multiple of the
    /// mapping granularity. Its address slot is this rounded up to a page.
    caps: Vec<usize>,
    /// Bytes of each block mapped at its start.
    prefix: Vec<usize>,
    /// Ring pages each block's tail takes.
    tail_pages: Vec<usize>,
    /// The blocks `start..end` this device runs when the model's other blocks run on
    /// another device. Those blocks are resident whole or the placement is refused
    /// (`BlockWindowDoesNotFit`); the others hold no device memory and are never streamed.
    window: Option<(usize, usize)>,
    /// Shared `1x` portable host copy across multi-GPU ranks and concurrent handles, with
    /// Two-Tier `HostRamPool` pin-unregistration and `EvictedToDisk` reload.
    host: Arc<SharedHostWeights>,
    staged: crate::shared_host::StagingCache,
    active_host_guard: Option<SharedHostActiveGuard>,
    /// The backend of the pass the arena was last in, when not its own: host copies are
    /// read on its compute stream too.
    pass_backend: Weak<CudaBackend>,
    /// The blocks with a tail, in order.
    streamed: Vec<usize>,
    /// Each streamed block's index in `streamed`.
    stream_idx: Vec<usize>,
    /// Backs the tails during a pass. A managed arena can shed weights between
    /// grants but cannot allocate a new ring until the next grant.
    ring: Option<VmmRing>,
    ring_deferred: bool,
    /// Start of each tail in the ring, counted from `0` at the start of a pass and not
    /// wrapped; a multiple of the page size.
    ring_pos: Vec<usize>,
    /// Index in `streamed` of the first block whose copy the current pass has not queued.
    next_copy: usize,
    /// Index in `streamed` of the first block of the current pass whose completion the copy
    /// stream does not wait on yet.
    wait_cursor: usize,
    /// A pass started and its last block has not been queued.
    pass_open: bool,
    /// The first tail's copy for the next pass is already queued.
    prefetched: bool,
    dma_done: Vec<GpuEvent>,
    compute_done: Vec<GpuEvent>,
    parked: bool,
    /// Blocks whose resident part is mapped and not read yet. A placement made for a pass
    /// that is about to run leaves each block to be read when the pass asks for it
    /// (`acquire`), so the device computes on the first blocks while the next are read.
    /// Until then the block's device memory holds nothing: the block is resident for no
    /// one, nothing is saved from it, and a pass that stops leaves it awaited.
    awaited: Vec<bool>,
    /// Present while a pass reads the blocks it awaits one ahead of the block it asks for.
    read_ahead: Option<ReadAhead>,
    /// The system gave no memory for a buffer to read ahead into: the pass reads the rest
    /// of its blocks through the arena's own buffer, and the next pass asks again.
    read_ahead_refused: bool,
    /// The placement in hand is for a pass that is about to run (`resume_for_pass`).
    for_pass: bool,
    /// Device memory to leave free at the first placement of weights whose load placed
    /// nothing (`defer_placement`).
    deferred_headroom: usize,
    /// A pass is running; memory is not given back until it ends.
    busy: bool,
    /// Memory is being given back for another user of the device, with no pass of this
    /// model known to follow. What leaves the device is then copied to the host only while
    /// the host has room for it, and nothing is read back from the checkpoint ahead of the
    /// next pass, which reads what it finds missing.
    yielding: bool,
    /// Leases on block addresses held outside a pass; memory is not given back while one
    /// is alive.
    leases: Arc<std::sync::atomic::AtomicUsize>,
    /// Counts changes of what is resident, so holders of block addresses can tell.
    epoch: u64,
    /// The most device memory a pass has needed beyond what it kept, once one has finished.
    transient: Option<usize>,
    /// Device memory left unused after growing, on top of `transient`.
    slack: usize,
    /// Under `DK_ARENA_TRACE=1`: when the pass began. Tracing waits for the device at both
    /// ends of a pass, which slows it slightly.
    trace: Option<std::time::Instant>,
    /// Bytes copied while streaming by operation: queued before the operation that reads
    /// them was announced, and queued when it was. Then what the trace has reported of each.
    copied_ahead: std::cell::Cell<usize>,
    copied_late: std::cell::Cell<usize>,
    traced_copies: (usize, usize),
    /// Avoid repeatedly reloading weights while the same pressure persists.
    stage_ceiling: Option<StageCeiling>,
    /// A pass has streamed since this model last took the device's stage turn from another
    /// (`begin_stage_turn`).
    streamed_in_turn: bool,
    /// The device refused part of the last placement, which was then made smaller.
    placed_after_refusal: bool,
    /// Deduplicated `(out_features, in_features, flags)` shapes packed into this arena.
    linear_scratch_shapes: Vec<(u32, u32, u8)>,
    /// `compute_stream` addresses of `CudaBackend` lanes already probed for `linear_scratch_shapes`.
    probed_streams: Vec<usize>,
    pub(crate) static_lora: Option<crate::static_lora::StaticLoraArenaController>,
}

/// What passes of one shape have measured.
#[derive(Clone, Copy, Default)]
struct ShapeTiming {
    shape: u64,
    /// Set once the shape's initial cold pass (or a prefix-graph-recapturing residency
    /// change) has run, so the next pass measures steady-state timing directly.
    warmed: bool,
    /// The shortest time from one pass's start to the next since the lookahead was last
    /// changed, with how many such times were seen.
    pass_period: Option<(f64, u32)>,
    /// That time with room in the ring for a whole further tail, and with the short
    /// lookahead.
    whole_s: Option<f64>,
    short_s: Option<f64>,
    /// Arena device bytes held when those were measured.
    held: usize,
}

/// Shapes whose timing is kept besides the one in hand.
const SHAPES_KEPT: usize = 8;

/// A `WeightArena` shared between the streamer that runs it and the backend, which asks it
/// for memory when an allocation is refused.
pub(crate) struct SharedArena(pub(crate) Mutex<WeightArena>);

thread_local! {
    /// The arenas whose passes this thread is running, while they stream by operation: a
    /// model's, and beside it those of weights it reads during its pass, such as adapters.
    static PAGING: std::cell::Cell<[*const SharedArena; PAGING_SLOTS]> =
        const { std::cell::Cell::new([std::ptr::null(); PAGING_SLOTS]) };
}

const PAGING_SLOTS: usize = 4;

/// While alive, `weights_in_use` on this thread reaches the arena it was made for.
pub(crate) struct PagingScope(Option<usize>);

impl PagingScope {
    /// The arena must outlive the scope and must not be locked by this thread while an
    /// operation runs.
    pub(crate) fn enter(arena: &Arc<SharedArena>) -> Self {
        let ptr = Arc::as_ptr(arena);
        PAGING.with(|p| {
            let mut slots = p.get();
            if slots.contains(&ptr) {
                return Self(None);
            }
            let free = slots
                .iter()
                .position(|s| s.is_null())
                .expect("more weight arenas page on one thread than there are slots for");
            slots[free] = ptr;
            p.set(slots);
            Self(Some(free))
        })
    }
}

impl Drop for PagingScope {
    fn drop(&mut self) {
        if let Some(slot) = self.0 {
            PAGING.with(|p| {
                let mut slots = p.get();
                slots[slot] = std::ptr::null();
                p.set(slots);
            });
        }
    }
}

/// The arenas paging on this thread. An address belongs to at most one of them, and an
/// arena does nothing for an address outside its range.
#[inline]
fn paging_arenas() -> impl Iterator<Item = *const SharedArena> {
    PAGING.with(|p| p.get()).into_iter().filter(|a| !a.is_null())
}

/// Announces that work about to be queued on `compute_stream` reads the weights of the
/// operation at `addr`, the address of its weight matrix. Every executor of an operation
/// whose pack function calls `BlobSink::note_op` calls this first. It costs one thread-local
/// read unless the model on this thread is streamed by operation.
#[inline]
pub fn weights_in_use(addr: *const c_void, compute_stream: *mut c_void) -> Result<()> {
    for arena in paging_arenas() {
        // SAFETY: `PagingScope` keeps the arena alive while the pointer is set.
        unsafe { (*arena).0.lock().unwrap().bring_in(addr, None, compute_stream)? };
    }
    Ok(())
}

/// Bytes of the weight matrix at `addr` that can be on the device at once, when the model on
/// this thread is streamed by operation through a ring smaller than the operation. The
/// executor then reads the matrix in runs of rows no longer than this, each announced with
/// `weight_bytes_in_use`, and any other part of the operation it needs the same way. `None`
/// when `weights_in_use` makes all of the operation readable.
#[inline]
pub fn weights_at_once(addr: *const c_void) -> Option<usize> {
    // SAFETY: `PagingScope` keeps the arena alive while the pointer is set.
    paging_arenas().find_map(|arena| unsafe { (*arena).0.lock().unwrap().at_once(addr) })
}

/// Announces that work about to be queued on `compute_stream` reads the `len` bytes of
/// weights at `addr`, part of one operation. What an earlier call made readable may be gone.
#[inline]
pub fn weight_bytes_in_use(
    addr: *const c_void,
    len: usize,
    compute_stream: *mut c_void,
) -> Result<()> {
    for arena in paging_arenas() {
        // SAFETY: `PagingScope` keeps the arena alive while the pointer is set.
        unsafe { (*arena).0.lock().unwrap().bring_in(addr, Some(len), compute_stream)? };
    }
    Ok(())
}

/// When an `OnArrival` static LoRA merge is active on a row-tiled `OpPaging` operation, merges
/// rows `row_start .. row_start + row_count` of the weight matrix starting at `w_base_addr` in
/// place on `compute_stream` (updating `staged_i8_scales_row_start` when non-null).
#[inline]
pub fn merge_weight_row_tile_on_arrival(
    w_base_addr: *const c_void,
    row_start: usize,
    row_count: usize,
    staged_i8_scales_row_start: *mut f32,
    compute_stream: *mut c_void,
) -> Result<()> {
    for arena in paging_arenas() {
        unsafe {
            (*arena).0.lock().unwrap().merge_on_arrival_row_tile(
                w_base_addr,
                row_start,
                row_count,
                staged_i8_scales_row_start,
                compute_stream,
            )?;
        }
    }
    Ok(())
}

/// Invalidates in-place-mutated ring pages of the row-tiled operation at `w_base_addr` once its
/// row loop completes, when an `OnArrival` static LoRA merge is active.
#[inline]
pub fn finish_weight_row_tiles_on_arrival(w_base_addr: *const c_void) {
    for arena in paging_arenas() {
        unsafe {
            (*arena)
                .0
                .lock()
                .unwrap()
                .finish_on_arrival_row_tiled_op(w_base_addr);
        }
    }
}

/// While alive, the arena it was taken from gives no memory back.
pub struct AddressLease(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for AddressLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

impl VramReclaimer for SharedArena {
    fn reclaimable_idle_bytes(&self) -> usize {
        match self.0.try_lock() {
            Ok(arena)
                if !arena.parked
                    && !arena.busy
                    && arena.leases.load(std::sync::atomic::Ordering::Acquire) == 0 =>
            {
                arena.held_bytes()
            }
            _ => 0,
        }
    }

    fn reclaim(&self, bytes: usize, idle: bool) -> Result<usize> {
        match self.0.try_lock() {
            Ok(mut arena) => arena
                .reclaim(bytes, idle)
                .map_err(|e| e.context("shrinking weight arena")),
            Err(_) => Ok(0),
        }
    }

    fn give_way(&self) -> Result<usize> {
        match self.0.try_lock() {
            Ok(mut arena) => arena.give_way().map_err(|e| e.context("parking weight arena")),
            Err(_) => Ok(0),
        }
    }

    fn waiting_bytes(&self) -> usize {
        match self.0.try_lock() {
            Ok(arena) if !arena.parked => arena.streamed_bytes(),
            _ => 0,
        }
    }
}

impl WeightArena {
    /// Reserves addresses for blocks of `aligned_caps` bytes, in order. Maps nothing. A block
    /// is taken to be `raw_caps[i]` bytes long until it is packed.
    pub(crate) fn reserve(
        backend: &Arc<CudaBackend>,
        aligned_caps: &[usize],
        raw_caps: &[usize],
    ) -> Result<Self> {
        Self::reserve_with_shared_host(
            backend,
            aligned_caps,
            raw_caps,
            SharedHostWeights::new(raw_caps),
        )
    }

    pub(crate) fn reserve_with_shared_host(
        backend: &Arc<CudaBackend>,
        aligned_caps: &[usize],
        raw_caps: &[usize],
        host: Arc<SharedHostWeights>,
    ) -> Result<Self> {
        let gran = backend.vmm_granularity().max(1);
        let page =
            (env_usize("DK_ARENA_PAGE_MIB", DEFAULT_PAGE_MIB).max(1) << 20).div_ceil(gran) * gran;
        let n = aligned_caps.len();
        host.attach_backend(backend);
        host.note_arena_attach();
        let mut dev = Vec::with_capacity(n);
        let mut total = 0usize;
        for (i, (&cap, &raw)) in aligned_caps.iter().zip(raw_caps).enumerate() {
            let known_len = host.packed_len(i);
            dev.push((total, if known_len > 0 { known_len } else { raw }));
            total += cap.div_ceil(page) * page;
        }
        let range = VmmSpanRange::reserve(backend, total)?;
        let mut dma_done = Vec::with_capacity(n);
        let mut compute_done = Vec::with_capacity(n);
        for _ in 0..n {
            dma_done.push(GpuEvent::new_on(backend)?);
            compute_done.push(GpuEvent::new_on(backend)?);
        }
        Ok(Self {
            arena_id: NEXT_ARENA_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            backend: Arc::clone(backend),
            range,
            page,
            lookahead: env_usize("DK_ARENA_LOOKAHEAD_MIB", DEFAULT_LOOKAHEAD_MIB) << 20,
            whole_lookahead: std::env::var_os("DK_ARENA_LOOKAHEAD_MIB").is_none(),
            tune_lookahead: std::env::var_os("DK_ARENA_LOOKAHEAD_MIB").is_none(),
            link_rate: None,
            pass_began: None,
            timing: ShapeTiming::default(),
            other_shapes: Vec::new(),
            by_op: None,
            ops: vec![Vec::new(); n],
            ring_pos: vec![0; n],
            prefix: vec![0; n],
            tail_pages: vec![0; n],
            window: None,
            streamed: Vec::new(),
            stream_idx: vec![0; n],
            caps: aligned_caps.to_vec(),
            dev,
            host,
            staged: Mutex::new(None),
            active_host_guard: None,
            pass_backend: Weak::new(),
            ring: None,
            ring_deferred: false,
            next_copy: 0,
            wait_cursor: 0,
            pass_open: false,
            prefetched: false,
            dma_done,
            compute_done,
            parked: true,
            awaited: vec![false; n],
            read_ahead: None,
            read_ahead_refused: false,
            for_pass: false,
            deferred_headroom: 0,
            busy: false,
            yielding: false,
            leases: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            epoch: 0,
            transient: None,
            slack: env_usize("DK_ARENA_SLACK_MIB", DEFAULT_SLACK_MIB) << 20,
            copied_ahead: std::cell::Cell::new(0),
            copied_late: std::cell::Cell::new(0),
            traced_copies: (0, 0),
            stage_ceiling: None,
            streamed_in_turn: false,
            placed_after_refusal: false,
            linear_scratch_shapes: Vec::new(),
            probed_streams: Vec::new(),
            static_lora: None,
            trace: (std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1"))
                .then(std::time::Instant::now),
        })
    }

    #[inline]
    pub(crate) fn arena_id(&self) -> usize {
        self.arena_id
    }

    /// Device memory that holds every block this device runs whole.
    #[inline]
    pub(crate) fn total_bytes(&self) -> usize {
        let (start, end) = self.window.unwrap_or((0, self.caps.len()));
        self.caps[start..end].iter().sum()
    }

    #[inline]
    pub(crate) fn window(&self) -> Option<(usize, usize)> {
        self.window
    }

    /// Whether adapters are merged into these weights, on the device or in the host copy.
    fn has_merged_adapters(&self) -> bool {
        self.static_lora.as_ref().is_some_and(|c| {
            c.has_on_arrival()
                || c.has_merged_host_dirty()
                || c.merged_host_source().is_some()
                || c.restore_pending
        })
    }

    /// Whether this device runs block `i`.
    #[inline]
    fn in_window(&self, i: usize) -> bool {
        self.window.is_none_or(|(start, end)| start <= i && i < end)
    }

    /// Device memory each block takes when resident whole.
    pub(crate) fn block_caps(&self) -> &[usize] {
        &self.caps
    }

    /// The address of a block that is on the device whole, when there is one.
    pub(crate) fn any_resident_ptr(&self) -> Option<*const c_void> {
        let (start, end) = self.window.unwrap_or((0, self.dev.len()));
        (start..end).find(|&i| self.is_resident(i)).map(|i| self.block_ptr(i))
    }

    /// Limits the arena to blocks `start..end`, or lifts the limit with `None`. A placed
    /// arena moves within the memory it holds and the device has free: what leaves is
    /// unmapped, what joins is read from the host copy, and what stays is not read again.
    /// When that memory cannot run the new blocks the arena is parked instead, so that the
    /// next pass places them with whatever other holders give up, and fails with
    /// `BlockWindowDoesNotFit` when a window still does not fit. No device work may be
    /// queued against the arena.
    pub(crate) fn set_window(&mut self, window: Option<(usize, usize)>) -> Result<()> {
        if self.window == window {
            return Ok(());
        }
        if let Some((start, end)) = window {
            if start >= end || end > self.dev.len() {
                bail!(
                    "block window {start}..{end} is not a range of this model's {} blocks",
                    self.dev.len()
                );
            }
        }
        if self.busy || self.leases.load(std::sync::atomic::Ordering::Acquire) > 0 {
            bail!("the block window cannot change while a pass or a holder of block addresses uses the weights");
        }
        if window.is_some() && self.has_merged_adapters() {
            // Merged adapters are tracked per site of every block; a window has not been
            // taught which of them left the device.
            bail!("a block window is not supported on weights with merged adapters");
        }
        self.window = window;
        self.epoch = self.epoch.wrapping_add(1);
        if self.parked {
            return Ok(());
        }
        let avail = self.held_bytes() + self.backend.free_device_bytes();
        if self.can_run_in(avail) {
            // A placement that stops leaves the arena parked, which the next pass resumes.
            self.refit(avail.min(self.total_bytes()))?;
            return self.backend.sync_dma();
        }
        self.park_for(SaveReason::ParkForOwnPass).map(drop)
    }

    #[inline]
    pub(crate) fn is_parked(&self) -> bool {
        self.parked
    }

    /// Physical device memory this arena holds.
    #[inline]
    pub(crate) fn held_bytes(&self) -> usize {
        self.range.mapped_bytes() + self.ring.as_ref().map_or(0, |r| r.len_bytes())
    }

    /// How many blocks are on the device whole.
    #[inline]
    pub(crate) fn num_resident(&self) -> usize {
        if self.parked || self.by_op.is_some() || self.restore_pending() || self.awaits_blocks() {
            0
        } else {
            self.dev.len() - self.streamed.len()
        }
    }

    /// How many blocks from the first on are all on the device whole.
    #[inline]
    pub(crate) fn resident_prefix(&self) -> usize {
        if self.parked || self.by_op.is_some() {
            0
        } else {
            self.streamed.first().copied().unwrap_or(self.dev.len())
        }
    }

    /// How many blocks from the first on a pass reads where they are, without asking for
    /// them: those of `resident_prefix` before the first one still to be read (`awaited`).
    pub(crate) fn ready_prefix(&self) -> usize {
        let whole = self.resident_prefix();
        self.awaited[..whole].iter().position(|&awaited| awaited).unwrap_or(whole)
    }

    #[inline]
    pub(crate) fn is_resident(&self, i: usize) -> bool {
        !self.parked
            && self.by_op.is_none()
            && self.tail_pages[i] == 0
            && self.in_window(i)
            && !self.restore_pending()
            && !self.awaits_blocks()
    }

    /// Whether the resident part of any block is still to be read (`awaited`).
    fn awaits_blocks(&self) -> bool {
        self.awaited.iter().any(|&awaited| awaited)
    }

    // Resident pointer users can bypass begin_pass, where interrupted writes are repaired.
    fn restore_pending(&self) -> bool {
        self.static_lora.as_ref().is_some_and(|c| c.restore_pending)
    }

    /// The address block `i` is read at; the tail of a streamed block is valid for work
    /// queued between its `acquire` and `done`.
    #[inline]
    pub(crate) fn block_ptr(&self, i: usize) -> *const c_void {
        if self.parked {
            return std::ptr::null();
        }
        self.range.ptr_offset(self.dev[i].0) as *const c_void
    }

    pub(crate) fn block_lens(&self) -> Vec<usize> {
        self.dev.iter().map(|&(_, len)| len).collect()
    }

    /// Bytes of block `i` that stay mapped when its tail takes `tail_pages` ring pages. A
    /// tail of fewer pages than the block has whole ends at the block's end; a block
    /// streamed whole starts its tail at the block's start.
    fn prefix_for(&self, i: usize, tail_pages: usize) -> usize {
        if !self.in_window(i) {
            return 0;
        }
        self.caps[i].saturating_sub(tail_pages * self.page)
    }

    /// The ring pages block `i`'s tail takes beside what the device holds of the block now.
    fn tail_beside_held(&self, i: usize) -> usize {
        if !self.in_window(i) {
            return 0;
        }
        (self.caps[i] - self.prefix[i]).div_ceil(self.page)
    }

    /// The most ring pages block `i` can take: the block streamed whole.
    fn max_tail_pages(&self, i: usize) -> usize {
        self.caps[i].div_ceil(self.page)
    }

    /// The tail of block `i` when no tail may be longer than `limit` pages.
    fn tail_under(&self, i: usize, limit: usize) -> usize {
        let whole = self.max_tail_pages(i);
        if whole <= limit {
            whole
        } else {
            limit.min(self.caps[i] / self.page)
        }
    }

    /// Ring pages beyond the longest tail of `limit` pages.
    fn lookahead_pages_for(&self, limit: usize, whole_lookahead: bool) -> usize {
        if whole_lookahead {
            limit
        } else {
            self.lookahead.div_ceil(self.page)
        }
    }

    /// What stays resident in `avail_bytes`, falling back to operation paging when
    /// even a single whole tail cannot fit.
    fn plan(&self, avail_bytes: usize) -> Result<Plan> {
        self.plan_with_lookahead(avail_bytes, self.whole_lookahead)
    }

    fn plan_with_lookahead(&self, avail_bytes: usize, whole_lookahead: bool) -> Result<Plan> {
        if let Some((start, end)) = self.window {
            let needed_bytes = self.total_bytes();
            if needed_bytes > avail_bytes {
                return Err(crate::BlockWindowDoesNotFit {
                    start,
                    end,
                    needed_bytes,
                    available_bytes: avail_bytes,
                }
                .into());
            }
            return Ok(Plan {
                tail_pages: vec![0; self.dev.len()],
                ring_pages: 0,
                by_op: false,
            });
        }
        let staged = self.stages_blocks();
        match self.plan_blocks(avail_bytes, whole_lookahead, staged) {
            // Keep checkpoint reads contiguous whenever a staged block fits.
            Ok(plan) if !staged && self.streams_everything(&plan) => {
                Ok(self.plan_by_op(avail_bytes).unwrap_or(plan))
            }
            Ok(plan) => Ok(plan),
            Err(e) => self.plan_by_op(avail_bytes).ok_or(e),
        }
    }

    /// Whether `plan` keeps no block's bytes resident and streams each through the ring.
    fn streams_everything(&self, plan: &Plan) -> bool {
        plan.ring_pages > 0
            && (0..self.dev.len()).all(|i| self.prefix_for(i, plan.tail_pages[i]) == 0)
    }

    /// Records which bytes of block `i` belong to one operation each: `(start, end)` in
    /// address order, as the block was packed.
    pub(crate) fn set_block_ops(&mut self, i: usize, mut ops: Vec<(usize, usize, bool)>) {
        ops.sort_unstable();
        self.ops[i] = ops;
    }

    pub(crate) fn set_linear_scratch_shapes(&mut self, shapes: Vec<(u32, u32, u8)>) {
        self.linear_scratch_shapes = shapes;
        self.probed_streams.clear();
    }

    pub(crate) fn take_unprobed_linear_shapes(
        &mut self,
        be: &CudaBackend,
    ) -> Option<Vec<(u32, u32, u8)>> {
        if self.linear_scratch_shapes.is_empty() {
            return None;
        }
        let key = be.compute_stream() as usize;
        if self.probed_streams.contains(&key) {
            return None;
        }
        self.probed_streams.push(key);
        Some(self.linear_scratch_shapes.clone())
    }

    #[inline]
    pub(crate) fn reset_stage_ceiling(&mut self) {
        self.stage_ceiling = None;
    }

    /// Another stage has run on the device since this model's last pass, so its next pass
    /// is the first of a stage turn.
    pub(crate) fn begin_stage_turn(&mut self) {
        self.streamed_in_turn = false;
    }

    /// Notes a pass that streams, and returns whether one has streamed before it in the
    /// same stage turn. A model that streams again is taken to go on streaming, and the
    /// passes to come are what page-locking its host copies is paid back by. A model that
    /// runs one pass a turn, as a text encoder does, is never paid back, however long the
    /// host has held its copies. A pass that takes no stage turn counts with the pass
    /// before it.
    fn streams_again_in_turn(&mut self) -> bool {
        std::mem::replace(&mut self.streamed_in_turn, true)
    }

    pub(crate) fn latch_stage_ceiling(&mut self) {
        let held = self.held_bytes();
        StageCeiling::latch(&mut self.stage_ceiling, &self.backend, held);
    }

    pub(crate) fn active_stage_ceiling(&self) -> Option<usize> {
        self.stage_ceiling.as_ref()?.active_limit(&self.backend, self.held_bytes())
    }

    /// Pages of the mapping granularity `small` in block `i` that hold bytes outside every
    /// operation's range.
    fn kept_pages(&self, i: usize, small: usize) -> Vec<bool> {
        let pages = self.caps[i].div_ceil(small);
        let mut kept = vec![false; pages];
        let mut mark = |from: usize, to: usize| {
            if from < to {
                for k in kept.iter_mut().take(to.div_ceil(small)).skip(from / small) {
                    *k = true;
                }
            }
        };
        let len = self.dev[i].1;
        let mut at = 0usize;
        for &(start, end, _) in &self.ops[i] {
            mark(at, start.min(len));
            at = at.max(end);
        }
        mark(at, len);
        kept
    }

    /// The least ring pages of `small` block `i` runs with: all of its largest operation,
    /// or `ROW_TILE_RING_BYTES` of an operation that is read in row tiles.
    fn largest_op_pages(&self, i: usize, small: usize) -> usize {
        self.ops[i]
            .iter()
            .map(|&(start, end, row_tiles)| {
                let pages = end.div_ceil(small) - start / small;
                if row_tiles {
                    pages.min(ROW_TILE_RING_BYTES.div_ceil(small))
                } else {
                    pages
                }
            })
            .max()
            .unwrap_or(0)
    }

    /// Bytes kept resident and the least ring pages when streaming by operation.
    fn by_op_floor(&self) -> (usize, usize) {
        let small = self.backend.vmm_granularity().max(1);
        let n = self.dev.len();
        let kept: usize = (0..n)
            .map(|i| self.kept_pages(i, small).iter().filter(|&&k| k).count() * small)
            .sum();
        let ring = (0..n)
            .map(|i| self.largest_op_pages(i, small))
            .max()
            .unwrap_or(0);
        (kept, ring)
    }

    /// Device memory that streams by operation through a ring of `ring_ops` times the
    /// largest operation. `None` when no bytes of a block were packed as operations.
    pub(crate) fn bytes_for_op_ring(&self, ring_ops: usize) -> Option<usize> {
        let (kept, least_ring) = self.by_op_floor();
        (least_ring > 0)
            .then(|| kept + ring_ops * least_ring * self.backend.vmm_granularity().max(1))
    }

    /// The plan that streams by operation in `avail_bytes`, when the pages that must stay
    /// resident and a ring for the largest operation fit.
    fn plan_by_op(&self, avail_bytes: usize) -> Option<Plan> {
        if self.window.is_some() {
            return None;
        }
        let small = self.backend.vmm_granularity().max(1);
        let n = self.dev.len();
        let (kept, least_ring) = self.by_op_floor();
        if least_ring == 0 {
            return None;
        }
        let ring = avail_bytes.checked_sub(kept)? / small;
        if ring < least_ring {
            return None;
        }
        // A ring of two blocks holds all of the next block while one computes.
        let top = (0..n)
            .map(|i| self.caps[i].div_ceil(small))
            .max()
            .unwrap_or(0);
        Some(Plan {
            tail_pages: (0..n).map(|i| self.max_tail_pages(i)).collect(),
            ring_pages: ring.min(2 * top),
            by_op: true,
        })
    }

    /// What stays resident in `avail_bytes` with whole tails streamed: the lowest tail limit
    /// that fits, then the pages left over handed to blocks at the limit, spread through
    /// the model.
    fn plan_blocks(
        &self,
        avail_bytes: usize,
        whole_lookahead: bool,
        stage_blocks: bool,
    ) -> Result<Plan> {
        let n = self.dev.len();
        if self.total_bytes() <= avail_bytes {
            return Ok(Plan {
                tail_pages: vec![0; n],
                ring_pages: 0,
                by_op: false,
            });
        }
        let top = (0..n).map(|i| self.max_tail_pages(i)).max().unwrap_or(0);
        // A checkpoint repack produces the entire block even for a short tail.
        // Keep missing blocks whole on the device before duplicating RAM copies.
        if stage_blocks && self.dev.iter().all(|&(_, len)| len > 0) {
            // The short lookahead must not displace a block when even the
            // largest transfer is smaller than the link's lookahead distance.
            let ahead = self.lookahead_pages_for(top, whole_lookahead);
            let desired = top + if self.tune_lookahead { ahead.min(top) } else { ahead };
            // A partial prefix would need a second pack for its tail. Spend spare
            // pages on lookahead instead when no complete block can stay resident.
            let ring_pages = desired.min((avail_bytes / self.page).max(top));
            if let Some(room) = avail_bytes.checked_sub(ring_pages * self.page) {
                // On first placement the packed lengths are still unknown.
                let (missing, cached): (Vec<_>, Vec<_>) = (0..n).partition(|&i| {
                    self.host.packed_len(i) == 0 || self.host_start(i) == self.dev[i].1
                });
                let tail_pages = tails_of_blocks_without_room(
                    &self.caps,
                    self.page,
                    missing.into_iter().chain(cached),
                    room,
                );
                return Ok(Plan { tail_pages, ring_pages, by_op: false });
            }
        }
        let need = |limit: usize, ahead: usize| -> usize {
            let resident: usize = (0..n)
                .map(|i| self.prefix_for(i, self.tail_under(i, limit)))
                .sum();
            resident + (limit + ahead) * self.page
        };
        // The lookahead gives way before the model is refused.
        let fit = (1..=top)
            .map(|limit| (limit, self.lookahead_pages_for(limit, whole_lookahead)))
            .find(|&(limit, ahead)| need(limit, ahead) <= avail_bytes)
            .or_else(|| {
                (0..self.lookahead_pages_for(top, whole_lookahead))
                    .rev()
                    .map(|ahead| (top, ahead))
                    .find(|&(limit, ahead)| need(limit, ahead) <= avail_bytes)
            });
        let Some((limit, ahead)) = fit else {
            bail!(
                "device memory too tight for the largest block: {:.0} MiB available, {:.0} MiB needed",
                avail_bytes as f64 / 1048576.0,
                need(top, 0) as f64 / 1048576.0
            );
        };
        let mut tail_pages: Vec<usize> = (0..n).map(|i| self.tail_under(i, limit)).collect();
        let spare = (avail_bytes - need(limit, ahead)) / self.page;
        let at_limit: Vec<usize> = (0..n)
            .filter(|&i| tail_pages[i] == limit && self.caps[i] >= limit * self.page)
            .collect();
        if spare > 0 && !at_limit.is_empty() {
            let take = spare.min(at_limit.len());
            for k in 0..take {
                tail_pages[at_limit[k * at_limit.len() / take]] -= 1;
            }
        }
        Ok(Plan {
            tail_pages,
            ring_pages: limit + ahead,
            by_op: false,
        })
    }

    /// Whether `avail_bytes` can run this model at all.
    pub(crate) fn can_run_in(&self, avail_bytes: usize) -> bool {
        self.plan(avail_bytes).is_ok()
    }

    /// Whether blocks are streamed by operation.
    #[inline]
    #[cfg(test)]
    pub(crate) fn bytes_copied_late(&self) -> usize {
        self.copied_late.get()
    }

    pub(crate) fn pages_by_op(&self) -> bool {
        self.by_op.is_some()
    }

    /// Offset in the block and length of each span that backs bytes `from..to` of block
    /// `i`'s resident part: a first span that brings the block's size to whole pages, then
    /// pages.
    fn spans_between(&self, i: usize, from: usize, to: usize) -> Vec<(usize, usize)> {
        let odd = self.caps[i] % self.page;
        let mut spans = Vec::new();
        let mut at = 0usize;
        while at < to {
            let len = if at == 0 && odd > 0 { odd } else { self.page };
            if at >= from {
                spans.push((at, len));
            }
            at += len;
        }
        spans
    }

    /// Maps block `i` from its resident part's end up to `to` bytes.
    fn map_prefix(&mut self, i: usize, to: usize) -> Result<()> {
        for (at, len) in self.spans_between(i, self.prefix[i], to) {
            self.range.map(self.dev[i].0 + at, len)?;
            self.prefix[i] = at + len;
        }
        Ok(())
    }

    /// Unmaps block `i` from `to` bytes up to its resident part's end.
    fn unmap_prefix(&mut self, i: usize, to: usize) {
        for (at, _) in self.spans_between(i, to, self.prefix[i]) {
            self.range.unmap(self.dev[i].0 + at);
        }
        self.prefix[i] = to;
        if to == 0 {
            self.awaited[i] = false;
        }
    }

    #[inline]
    pub(crate) fn shared_host(&self) -> &Arc<SharedHostWeights> {
        &self.host
    }

    #[inline]
    pub(crate) fn set_known_packed_len(&mut self, i: usize, len: usize) {
        self.dev[i].1 = len;
        self.host.set_packed_len(i, len);
    }

    pub(crate) fn load_resident_prefix_from_shared(&self, i: usize) -> Result<()> {
        let end = self.prefix[i].min(self.dev[i].1);
        if end == 0 {
            return Ok(());
        }
        self.load_from_host_on_stream(i, 0, end, self.backend.dma_stream())
    }

    /// Copies what is resident of block `i` from `src`, which must stay alive until `stream`
    /// has run the copy (`pinned` indicates whether `src` is CUDA page-locked).
    pub(crate) fn copy_block_in(
        &mut self,
        i: usize,
        src: &[u8],
        stream: *mut c_void,
        pinned: bool,
    ) -> Result<()> {
        self.dev[i].1 = src.len();
        self.host.set_packed_len(i, src.len());
        let resident = self.prefix[i].min(src.len());
        self.range
            .copy_from_host(self.dev[i].0, &src[..resident], stream, pinned)
    }

    /// Adopts `buf`, which holds block `i` from the end of its resident part on, as the host
    /// copy of that part. `copy_block_in` has run for the block.
    pub(crate) fn set_host_tail(&mut self, i: usize, buf: AccountedHostBuffer) {
        let start = self.prefix[i].min(self.dev[i].1);
        let len = self.dev[i].1 - start;
        self.host.set_accounted_tail(i, start, len, buf);
    }

    /// A host buffer of `len` bytes, page-locked for the device when the quota allows. The
    /// pool counts it from here until it is dropped, whoever holds it meanwhile.
    pub(crate) fn host_buffer(shared_host: &SharedHostWeights, len: usize) -> Result<AccountedHostBuffer> {
        // Ordinary pages: another user of the device is waiting for the memory these
        // buffers free.
        let mut buf = AccountedHostBuffer::for_repack(len)?;
        buf.inner_mut().touch_on_every_core();
        shared_host.try_register_with_tier1(buf.inner());
        Ok(buf)
    }

    /// Adopts `buf`, whose first `len` bytes are block `i` as packed, as the host copy of a
    /// block that is streamed whole.
    pub(crate) fn set_host_block(&mut self, i: usize, buf: AccountedHostBuffer, len: usize) {
        self.dev[i].1 = len;
        self.host.set_accounted_block(i, len, buf);
    }

    /// Where the host copy of block `i` starts; the block's length when it has none.
    fn host_start(&self, i: usize) -> usize {
        self.host.host_start(i).min(self.dev[i].1)
    }

    /// The host copy of bytes `from..to` of block `i`, in order, each with whether it is
    /// page-locked for the device.
    fn host_slices(
        &self,
        i: usize,
        from: usize,
        to: usize,
        upload: Option<&mut dyn FnMut(&[u8]) -> Result<()>>,
    ) -> Result<Vec<HostSliceHandle>> {
        self.slices(i, from, to, self.stages_blocks(), upload)
    }

    /// `host_slices`, read through the staging buffer when `staged`, whatever the arena
    /// does for its other blocks.
    fn slices(
        &self,
        i: usize,
        from: usize,
        to: usize,
        staged: bool,
        upload: Option<&mut dyn FnMut(&[u8]) -> Result<()>>,
    ) -> Result<Vec<HostSliceHandle>> {
        if staged {
            let keep = self.staged_keep(i, to);
            return self.host.staged_slices(i, from, to, &self.staged, keep, upload);
        }
        self.host.host_slices(i, from, to)
    }

    /// What may stay on the host of bytes of block `i` up to `to` that are read through a
    /// staging buffer. An arena that is giving memory back keeps nothing. Otherwise a block
    /// that has been read whole may stay on the host. Bytes read into the block's resident
    /// part are the device's from here on, and a block its checkpoint holds then stays
    /// there; bytes past it are read again for every pass.
    fn staged_keep(&self, i: usize, to: usize) -> Keep {
        if self.yielding {
            Keep::Nothing
        } else if to <= self.prefix[i] {
            Keep::Resident
        } else {
            Keep::Streamed
        }
    }

    /// The backend `stream` is a stream of: this arena's, or that of the pass it is in.
    fn stream_backend(&self, stream: *mut c_void) -> Option<Arc<CudaBackend>> {
        let of = |be: &CudaBackend| stream == be.dma_stream() || stream == be.compute_stream();
        if of(&self.backend) {
            return Some(Arc::clone(&self.backend));
        }
        self.pass_backend.upgrade().filter(|be| of(be))
    }

    /// Gives `copy` the host copy of bytes `from..to` of block `i`, piece by piece, to
    /// queue on `stream`, and whether each piece is to be copied as page-locked memory.
    fn upload_slices(
        &self,
        i: usize,
        from: usize,
        to: usize,
        stream: *mut c_void,
        copy: impl FnMut(&[u8], bool) -> Result<()>,
    ) -> Result<()> {
        self.upload_slices_from(i, from, to, self.stages_blocks(), stream, copy)
    }

    /// `upload_slices`, read through the staging buffer when `staged`.
    ///
    /// A copy from page-locked memory reads it when `stream` runs the copy, so each such
    /// piece is handed to the host to keep until then, after its copies are queued and
    /// before its handle is dropped, also when queueing fails part way. A piece on a
    /// stream nobody could wait for is copied as memory that is not page-locked: such a
    /// copy has read the piece when it returns.
    fn upload_slices_from(
        &self,
        i: usize,
        from: usize,
        to: usize,
        staged: bool,
        stream: *mut c_void,
        mut copy: impl FnMut(&[u8], bool) -> Result<()>,
    ) -> Result<()> {
        // Never block a Rayon worker that the checkpoint reader needs.
        let pieces = if cfg!(windows)
            && from == 0
            && to == self.dev[i].1
            && to >= 64 << 20
            && rayon::current_thread_index().is_none()
        {
            self.slices(i, from, to, staged, Some(&mut |src| copy(src, false)))?
        } else {
            self.slices(i, from, to, staged, None)?
        };
        self.queue_pieces(pieces, stream, copy)
    }

    /// Gives `copy` each of `pieces` to queue on `stream`, as `upload_slices_from` says.
    fn queue_pieces(
        &self,
        pieces: Vec<HostSliceHandle>,
        stream: *mut c_void,
        mut copy: impl FnMut(&[u8], bool) -> Result<()>,
    ) -> Result<()> {
        let backend = self.stream_backend(stream);
        for piece in pieces {
            let queued = backend
                .as_ref()
                .filter(|_| piece.is_registered())
                .map(|backend| self.host.queueing_from(backend, stream, &piece));
            copy(piece.as_slice(), queued.is_some())?;
        }
        Ok(())
    }

    /// Queues the load of bytes `from..to` of each block of `grown`, which are mapped, read
    /// from the checkpoint through a staging buffer, one block after another: a request
    /// that was cancelled does not wait for the rest of them.
    ///
    /// Blocks of which no copy stays on the host are read through two staging buffers:
    /// the next block is read while the device copies the current one, both buffers
    /// page-locked so that the copy is the device's own work. Read into one pageable
    /// buffer and copied from there once the read had returned, 6.2 GiB of a text encoder
    /// took 0.56 s to read from the file cache and 0.62 s to copy. The two buffers are
    /// made while the pool has room for a second with nothing giving way, and are dropped
    /// once the device has read the last block.
    ///
    /// Otherwise each block is read into the arena's one staging buffer once the block
    /// before it has been copied:
    /// - without that room, so that reading ahead takes no host memory from anything else,
    ///   and from the block on for which the system had no memory for one of the buffers;
    /// - when a block may leave its buffer on the host as its copy, because a host copy is
    ///   page-locked only once a pass streams it again, and a page-locked staging buffer
    ///   would lock it at the load;
    /// - on Windows, where `upload_slices_from` already hands each tensor of a block to
    ///   the device while the reader fills the rest of it. The two buffers would replace
    ///   that overlap, and they have been measured on Linux only.
    fn load_staged(&self, grown: &[(usize, usize, usize)]) -> Result<()> {
        let stream = self.backend.dma_stream();
        let reads: Vec<(usize, usize, usize, Keep)> = grown
            .iter()
            .map(|&(i, from, to)| {
                let to = to.min(self.dev[i].1);
                (i, from, to, self.staged_keep(i, to))
            })
            .collect();
        let leaves_no_copy =
            |&(i, _, to, _): &(usize, usize, usize, Keep)| self.staged_leaves_no_copy(i, to);
        let largest = grown.iter().map(|&(i, ..)| self.dev[i].1).max().unwrap_or(0);
        if cfg!(windows)
            || grown.len() < 2
            || !reads.iter().all(leaves_no_copy)
            || HostRamPool::global().optional_room_bytes() < largest
        {
            for &(i, from, to) in grown {
                self.backend.check_cancelled()?;
                self.load_on_stream(i, from, to, stream, true)?;
            }
            return Ok(());
        }
        self.backend.check_cancelled()?;
        // What the arena's own staging buffer holds is not asked for by these loads.
        self.staged.lock().unwrap().take();
        let caches = [StagingCache::default(), StagingCache::default()];
        let (host, backend) = (&*self.host, &self.backend);
        let read = |k: usize| {
            let (i, from, to, keep) = reads[k];
            // A buffer is mapped and page-locked by the driver of the device its thread is on.
            backend.bind_thread();
            host.staged_slices_page_locked(i, from, to, &caches[k % 2], keep, 0)
        };
        let read = &read;
        let device_has_read = || self.device_has_read_staged();
        // The first of the loads the system gave no page-locked buffer for, if any.
        let loaded = std::thread::scope(|scope| -> Result<Option<usize>> {
            let mut next = Some(scope.spawn(move || read(0)));
            for (k, &(i, from, ..)) in reads.iter().enumerate() {
                let block = next
                    .take()
                    .unwrap()
                    .join()
                    .map_err(|_| anyhow::anyhow!("reading weight block {i} panicked"))?;
                let pieces = match block {
                    Ok(pieces) => pieces,
                    Err(error) if error.is::<NoPageLockedStaging>() => return Ok(Some(k)),
                    Err(error) => return Err(error),
                };
                self.backend.check_cancelled()?;
                if k + 1 < reads.len() {
                    // The next block goes into the buffer the block before this one was
                    // copied from.
                    device_has_read()?;
                    next = Some(scope.spawn(move || read(k + 1)));
                }
                let mut at = from;
                self.queue_pieces(pieces, stream, |src, pinned| {
                    self.range
                        .copy_from_host(self.dev[i].0 + at, src, stream, pinned)?;
                    at += src.len();
                    Ok(())
                })?;
            }
            Ok(None)
        });
        // The buffers go only once the device has read them, however the loads went.
        let waited = device_has_read();
        let refused = loaded.and_then(|refused| waited.map(|()| refused))?;
        drop(caches);
        // The pool had room for the two buffers and the system then gave none for one of
        // them, before anything of its block was read. They are a gain and not a need:
        // that block and those after it are read through the arena's one buffer. Every
        // other failure of a read is the placement's.
        for &(i, from, to) in &grown[refused.unwrap_or(grown.len())..] {
            self.backend.check_cancelled()?;
            self.load_on_stream(i, from, to, stream, true)?;
        }
        Ok(())
    }

    /// Whether bytes of block `i` up to `to` leave no copy on the host when they are read
    /// through a staging buffer (`staged_keep`).
    fn staged_leaves_no_copy(&self, i: usize, to: usize) -> bool {
        match self.staged_keep(i, to) {
            Keep::Nothing => true,
            Keep::Resident => self.host.stays_in_file(i),
            Keep::Streamed => false,
        }
    }

    /// Waits until the device has read the page-locked staging buffers copies were queued
    /// from, which are then free to be read into again or dropped.
    fn device_has_read_staged(&self) -> Result<()> {
        #[cfg(test)]
        if DEVICE_WAIT_FAILS.swap(false, std::sync::atomic::Ordering::Relaxed) {
            bail!("the wait for the device failed for a test");
        }
        if !self.host.release_sources_run_on(&self.backend) {
            bail!("the device could not be waited for to read a staged weight block");
        }
        Ok(())
    }

    fn stages_blocks(&self) -> bool {
        self.backend.requires_host_grants() && self.host.has_disk_repacker()
    }

    /// Queues copies to new host buffers of what the host lacks of each block from
    /// `keep(i)` bytes on, synchronizes `dma_stream`, and publishes the completed pieces into
    /// `SharedHostWeights`.
    ///
    /// Registering adapter sites does not modify the checkpoint. Only an actual
    /// merge needs its original weights preserved before it writes device pages.
    fn save_to_host(
        &mut self,
        keep: impl Fn(usize) -> usize,
        reason: SaveReason,
    ) -> Result<()> {
        // A parked arena has no weights on the device: memory that a placement which
        // stopped part way left mapped was never loaded.
        if self.parked {
            return Ok(());
        }
        let _active = self.host.enter_active();
        let _save_guard = self.host.lock_save();
        let is_parking_all = matches!(reason, SaveReason::Park | SaveReason::ParkForOwnPass);
        let drops_parts = matches!(reason, SaveReason::Refit { drops_parts: true });
        if matches!(reason, SaveReason::Park) && host_copy_is_uncounted(&self.backend) {
            return self.give_back_to_checkpoint();
        }
        if is_parking_all {
            self.host.clear_gpu_resident_prefixes();
        } else {
            self.host.clamp_gpu_resident_prefixes(&keep);
        }
        // On-arrival merges change device pages only. The checkpoint remains
        // the source of missing base weights, even before the first merge.
        if self.backend.requires_host_grants()
            && !self.static_lora.as_ref().is_some_and(|c| c.has_merged_host_dirty())
            && self.host.can_park_without_copy()
        {
            return Ok(());
        }
        let unsaved: Vec<(usize, usize, usize)> = (0..self.dev.len())
            .filter_map(|i| {
                let from = keep(i);
                let to = self.on_device_alone(i).min(self.dev[i].1);
                (from < to).then_some((i, from, to))
            })
            .collect();
        if unsaved.is_empty() {
            return Ok(());
        }
        // A block given back below without a copy takes its host pieces along. Those this
        // backend's streams have read go at once; one another reader's stream has yet to
        // read lives until that stream has run, and what an earlier such block left goes
        // first.
        self.host.release_sources_run_on(&self.backend);
        self.host.release_unheld_sources();
        let total_need: usize = unsaved.iter().map(|&(_, from, to)| to - from).sum();
        HostRamPool::global().ensure_host_ram_budget(total_need, self.host.id());

        // A copy that would not fit beside a model that is loading or about to load is not
        // made: the load would push it out again.
        let expected_load = HostRamPool::global().expected_load_bytes();
        // A block that leaves in part takes what the host held of it along, which another
        // arena on the same host copies may be reading.
        let drops_parts = drops_parts && !self.host.is_shared_between_arenas();
        let mut to_dtoh = Vec::with_capacity(unsaved.len());
        let mut planned_dtoh_bytes = 0usize;
        for (i, from, to) in unsaved {
            let need_i = to - from;
            if self.host.is_evicted_to_disk(i)
                && to < self.dev[i].1
                && self.host.can_block_evict_directly_on_park(i)
            {
                // Block `i`'s tail `to..dev[i].1` was already evicted to disk; saving only a
                // partial middle slice `from..to` would still require repacking from disk.
                continue;
            }
            if ((is_parking_all && from == 0) || drops_parts)
                && self.host.can_block_evict_directly_on_park(i)
                && HostRamPool::global().compute_tier2_shortfall(
                    planned_dtoh_bytes
                        .saturating_add(need_i)
                        .saturating_add(expected_load),
                ) > 0
                && self.host.try_evict_on_park(i)
            {
                continue;
            }
            planned_dtoh_bytes += need_i;
            to_dtoh.push((i, from, to));
        }
        if to_dtoh.is_empty() {
            return Ok(());
        }

        // `DK_LOAD_TRACE=1` prints where the time of a save went.
        let trace = (std::env::var("DK_LOAD_TRACE").as_deref() == Ok("1"))
            .then(std::time::Instant::now);
        // Host buffers are made side by side: page-locking one takes from tens of
        // milliseconds to over a second.
        let shared_host = Arc::clone(&self.host);
        let backend = &self.backend;
        let bufs: Vec<Result<AccountedHostBuffer>> = to_dtoh
            .par_iter()
            .map(|&(_, from, to)| {
                backend.bind_thread();
                Self::host_buffer(&shared_host, to - from)
            })
            .collect();
        let buffers_s = trace.map(|t| t.elapsed().as_secs_f64());
        let mut locked_bytes = 0usize;
        let mut pending: Vec<(usize, usize, usize, AccountedHostBuffer)> =
            Vec::with_capacity(to_dtoh.len());
        let mut copy_err: Option<anyhow::Error> = None;
        for ((i, from, to), buf_res) in to_dtoh.into_iter().zip(bufs) {
            let mut buf = match buf_res {
                Ok(b) => b,
                Err(e) => {
                    copy_err = Some(e);
                    break;
                }
            };
            let pinned = buf.is_registered();
            if pinned {
                locked_bytes += to - from;
            }
            let res = self.range.copy_to_host(
                self.dev[i].0 + from,
                &mut buf.as_mut_slice()[..to - from],
                self.backend.dma_stream(),
                pinned,
            );
            pending.push((i, from, to - from, buf));
            if let Err(e) = res {
                copy_err = Some(e);
                break;
            }
        }
        // Always drain `dma_stream` BEFORE publishing or dropping any host buffer that had
        // an asynchronous DtoH transfer queued against it!
        let sync_res = self.backend.sync_dma();
        if sync_res.is_err() {
            // The device may still write to these buffers: the host keeps them until the
            // stream has run.
            for (_, _, _, buf) in pending.drain(..) {
                self.host
                    .keep_source(&self.backend, self.backend.dma_stream(), &Arc::new(buf));
            }
        }
        if let Some(e) = copy_err {
            return Err(e);
        }
        sync_res?;
        if let (Some(t), Some(buffers_s)) = (trace, buffers_s) {
            eprintln!(
                "weight save to the host of {} MiB ({} MiB page-locked): making host buffers {:.2} s, copying {:.2} s",
                planned_dtoh_bytes >> 20,
                locked_bytes >> 20,
                buffers_s,
                t.elapsed().as_secs_f64() - buffers_s
            );
        }
        for (i, from, len, buf) in pending {
            self.host.prepend_accounted_piece(i, from, len, buf);
        }
        Ok(())
    }

    /// What the host lacks of block `i` and the device holds.
    fn on_device_alone(&self, i: usize) -> usize {
        if self.awaited[i] {
            return 0;
        }
        self.prefix[i].min(self.host_start(i))
    }

    /// What a park would have to copy to the host: the bytes only the device holds of
    /// each block that the checkpoint cannot give back.
    pub(crate) fn park_copy_bytes(&self) -> usize {
        if self.parked {
            return 0;
        }
        (0..self.dev.len())
            .filter(|&i| !self.host.can_block_evict_directly_on_park(i))
            .map(|i| self.on_device_alone(i))
            .sum()
    }

    /// `save_to_host` for a park that may take no host memory, because no admission would
    /// count it: each block that only the device holds whole is left to its checkpoint,
    /// which the next pass reads it from. When the checkpoint cannot give a block back
    /// the park is refused with `UncountedHostCopy`, before anything is given up.
    fn give_back_to_checkpoint(&self) -> Result<()> {
        let bytes = self.park_copy_bytes();
        if bytes > 0 {
            return Err(UncountedHostCopy { bytes }.into());
        }
        let leaving: Vec<usize> =
            (0..self.dev.len()).filter(|&i| self.on_device_alone(i) > 0).collect();
        if !leaving.is_empty() {
            self.host.release_sources_run_on(&self.backend);
            self.host.release_unheld_sources();
        }
        for i in leaving {
            // An admission that holds these host copies keeps the block's pieces.
            if !self.host.try_evict_on_park(i) {
                let bytes = self.on_device_alone(i);
                return Err(UncountedHostCopy { bytes }.into());
            }
        }
        self.host.clear_gpu_resident_prefixes();
        Ok(())
    }

    /// Queues the load of bytes `from..to` of block `i`, which are mapped, from the host.
    fn load_from_host(&self, i: usize, from: usize, to: usize) -> Result<()> {
        self.load_from_host_on_stream(i, from, to, self.backend.dma_stream())
    }

    fn load_from_host_on_stream(
        &self,
        i: usize,
        from: usize,
        to: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        self.load_on_stream(i, from, to, stream, self.stages_blocks())
    }

    /// Queues the load of bytes `from..to` of block `i`, which are mapped, read from the
    /// checkpoint through the staging buffer, for a block the pool had no room to copy.
    fn load_through_staging(&self, i: usize, from: usize, to: usize) -> Result<()> {
        self.load_on_stream(i, from, to, self.backend.dma_stream(), true)
    }

    fn load_on_stream(
        &self,
        i: usize,
        from: usize,
        to: usize,
        stream: *mut c_void,
        staged: bool,
    ) -> Result<()> {
        let to = to.min(self.dev[i].1);
        let mut at = from;
        self.upload_slices_from(i, from, to, staged, stream, |src, pinned| {
            self.range
                .copy_from_host(self.dev[i].0 + at, src, stream, pinned)?;
            at += src.len();
            Ok(())
        })
    }

    /// Sets up the ring for `plan` and maps its pages at every tail. The resident parts are
    /// already those of `plan`.
    fn place_tails(&mut self, plan: Plan) -> Result<()> {
        let n = self.dev.len();
        self.tail_pages = plan.tail_pages;
        self.streamed = (0..n).filter(|&i| self.tail_pages[i] > 0).collect();
        if self.streamed.is_empty() {
            return Ok(());
        }
        self.ring = Some(VmmRing::alloc(&self.backend, plan.ring_pages * self.page, self.page)?);
        let ring = self.ring.as_ref().unwrap();
        let mut pos = 0usize;
        for (k, &i) in self.streamed.iter().enumerate() {
            self.stream_idx[i] = k;
            self.ring_pos[i] = pos;
            self.range.map_ring_pages(
                self.dev[i].0 + self.prefix[i],
                ring,
                pos / self.page,
                self.tail_pages[i],
            )?;
            pos += self.tail_pages[i] * self.page;
        }
        Ok(())
    }

    pub(crate) fn publish_gpu_resident_prefixes(&self) {
        if self.parked
            || self.by_op.is_some()
            || self
                .static_lora
                .as_ref()
                .is_some_and(|c| c.has_on_arrival())
        {
            self.host.clear_gpu_resident_prefixes();
        } else {
            let eff: Vec<usize> = (0..self.dev.len())
                .map(|i| if self.awaited[i] { 0 } else { self.prefix[i].min(self.dev[i].1) })
                .collect();
            self.host.set_gpu_resident_prefixes(&eff);
        }
    }

    fn settle(&mut self) {
        self.pass_open = false;
        self.prefetched = false;
        self.parked = false;
        self.deferred_headroom = 0;
        // The time since the last pass now includes this change.
        self.pass_began = None;
        self.epoch = self.epoch.wrapping_add(1);
        self.publish_gpu_resident_prefixes();
    }

    /// Decides what stays resident in `avail_bytes`, maps it, and sets up the ring, before
    /// any block is packed. Returns the bytes of each block that are resident and whether it
    /// has a tail: the caller gives a block with a resident part to `copy_block_in` and the
    /// rest of it, when it has a tail, to `set_host_tail`; a block with nothing resident goes
    /// to `set_host_block`. Then it calls `finish_load`.
    pub(crate) fn begin_load(
        &mut self,
        mut avail: usize,
        stage_blocks: bool,
    ) -> Result<Vec<(usize, bool)>> {
        // Before packing there is no data to copy back. Retry the placement
        // using only the bytes actually mapped before a refused page.
        while let Ok(plan) = self.plan_blocks(avail, self.whole_lookahead, stage_blocks) {
            let beside = self.backend.pool().held_beside(&self.backend, 0);
            let result = dinkster_hal::pool::with_elastic_refit(|| {
                for i in 0..self.dev.len() {
                    self.map_prefix(i, self.prefix_for(i, plan.tail_pages[i]))?;
                }
                self.place_tails(plan)
            });
            let used = dinkster_hal::pool::take_elastic_fail_used_bytes();
            let Err(error) = result else {
                self.parked = false;
                return Ok((0..self.dev.len())
                    .map(|i| (self.prefix[i], self.tail_pages[i] > 0))
                    .collect());
            };
            if self.backend.pool().is_wddm(&self.backend) {
                break;
            }
            let Some(next) = used.map(|u| u.saturating_sub(beside)).filter(|&n| n < avail) else {
                return Err(error);
            };
            self.release_all();
            avail = next.min(self.backend.free_device_bytes());
        }
        // Operation paging needs packed block metadata. Load parked and let
        // the first pass place the model once that metadata is available.
        self.release_all();
        Ok(vec![(0, true); self.dev.len()])
    }

    /// Leaves the arena as it was reserved, with nothing placed, for a load that only
    /// laid its blocks out: `resume` or `hold_whole` places them when they are first read.
    /// `headroom_bytes` is the device memory the load was to leave free, for whoever
    /// places them first (`take_deferred_headroom`).
    pub(crate) fn defer_placement(&mut self, headroom_bytes: usize) {
        self.deferred_headroom = headroom_bytes;
    }

    pub(crate) fn take_deferred_headroom(&mut self) -> usize {
        std::mem::take(&mut self.deferred_headroom)
    }

    /// Ends the load `begin_load` started, once every block has been handed over.
    pub(crate) fn finish_load(&mut self) {
        self.settle();
        let _ = self.measure_link();
    }

    /// Times a copy into the ring once, for `wanted_lookahead`. Nothing may be queued that
    /// reads the ring.
    fn measure_link(&mut self) -> Result<()> {
        if self.by_op.is_some() || self.yielding || self.backend.requires_host_grants() {
            return Ok(());
        }
        let (Some(ring), Some(&first), None) = (&self.ring, self.streamed.first(), self.link_rate)
        else {
            return Ok(());
        };
        let _active = self.host.enter_active();
        let pieces = self.host_slices(first, self.prefix[first], self.dev[first].1, None)?;
        let Some(first_piece) = pieces.first() else {
            return Ok(());
        };
        let src = first_piece.as_slice();
        let pinned = first_piece.is_registered();
        let len = src
            .len()
            .min(128 << 20)
            .min(ring.len_bytes())
            .min(self.tail_pages[first] * self.page);
        if len < (16 << 20) {
            return Ok(());
        }
        let dst_off = self.dev[first].0 + self.prefix[first];
        self.backend.sync_dma()?;
        let t = std::time::Instant::now();
        let dma_stream = self.backend.dma_stream();
        // Kept by the host should the wait below fail.
        let _queued =
            pinned.then(|| self.host.queueing_from(&self.backend, dma_stream, first_piece));
        self.range.copy_from_host(dst_off, &src[..len], dma_stream, pinned)?;
        self.backend.sync_dma()?;
        self.link_rate = Some(len as f64 / t.elapsed().as_secs_f64().max(1e-6));
        Ok(())
    }

    /// The lookahead the shape in hand should run with, when it is not the one in use.
    ///
    /// Each shape is timed both ways and keeps the faster. With room in the ring for a whole
    /// further tail no block waits for the part of its tail the ring could not take while
    /// the block before was in use; with the short lookahead more weights stay resident.
    /// Which wins is not told by how the pass compares with the link: on LTX-2.5 at 8 GiB
    /// the whole tail is 16% faster where compute takes twice what the link does, 10% slower
    /// on the first stage without guidance and 15% faster on the same stage with it.
    fn alt_lookahead_changes_plan(&self) -> bool {
        let Ok(alt) = self.plan_with_lookahead(self.held_bytes(), !self.whole_lookahead) else {
            return false;
        };
        let cur_ring_pages = self
            .ring
            .as_ref()
            .map_or(0, |r| r.len_bytes() / self.page.max(1));
        alt.by_op != self.by_op.is_some()
            || alt.ring_pages != cur_ring_pages
            || alt.tail_pages != self.tail_pages
    }

    fn streamed_bytes(&self) -> usize {
        self.streamed
            .iter()
            .map(|&i| self.dev[i].1.saturating_sub(self.prefix[i]))
            .sum()
    }

    fn wanted_whole_lookahead(&self) -> Option<bool> {
        if !self.tune_lookahead || self.streamed.is_empty() || self.by_op.is_some() {
            return None;
        }
        let want = match (self.timing.whole_s, self.timing.short_s) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(whole), Some(short)) => whole <= short,
        };
        if want == self.whole_lookahead || !self.alt_lookahead_changes_plan() {
            return None;
        }
        Some(want)
    }

    /// Closes the last pass's timing period when called between passes (right before checking
    /// `wanted_lookahead_pending`), waiting on the last streamed block's completion event only
    /// on the one or two passes per shape that still need a lookahead sample.
    pub(crate) fn note_between_passes(&mut self) {
        if self.pass_open || self.pass_began.is_none() {
            return;
        }
        if self.tune_lookahead
            && !self.streamed.is_empty()
            && self.by_op.is_none()
            && (self.timing.whole_s.is_none() || self.timing.short_s.is_none())
        {
            if let Some(&last) = self.streamed.last() {
                let _ = self.compute_done[last].synchronize();
            }
        }
        self.close_pass_period(std::time::Instant::now());
    }

    pub(crate) fn note_pass_footprint(&mut self, beside: usize) {
        // A workspace asks us to shrink before its own pages are charged.
        if let Some(ceiling) = &mut self.stage_ceiling {
            ceiling.note_beside(beside);
        }
        let shape = (beside >> 26) as u64;
        if shape == self.timing.shape {
            return;
        }
        // The pass that began last had the shape being left.
        self.close_pass_period(std::time::Instant::now());
        let known = self.other_shapes.iter().position(|t| t.shape == shape);
        let timing = match known {
            Some(at) => self.other_shapes.remove(at),
            None => ShapeTiming {
                shape,
                ..ShapeTiming::default()
            },
        };
        if self.other_shapes.len() == SHAPES_KEPT {
            self.other_shapes.remove(0);
        }
        self.other_shapes
            .push(std::mem::replace(&mut self.timing, timing));
    }

    /// Counts the time since the last pass began, if one did, as one pass of the shape in
    /// hand under the lookahead in use.
    fn close_pass_period(&mut self, now: std::time::Instant) {
        let Some(began) = self.pass_began.take() else {
            return;
        };
        if !self.timing.warmed {
            self.timing.warmed = true;
            return;
        }
        let period = (now - began).as_secs_f64();
        let (least, seen) = match self.timing.pass_period {
            Some((least, seen)) => (least.min(period), seen + 1),
            None => (period, 1),
        };
        self.timing.pass_period = Some((least, seen));
        if !self.tune_lookahead {
            return;
        }
        // A quarter more or less device memory held by the arena is another trade: both
        // lookaheads are timed again.
        let held = self.held_bytes();
        if self.timing.held > 0 && self.timing.held.abs_diff(held) * 4 > self.timing.held {
            self.timing.whole_s = None;
            self.timing.short_s = None;
        }
        self.timing.held = held;
        let slot = if self.whole_lookahead {
            &mut self.timing.whole_s
        } else {
            &mut self.timing.short_s
        };
        *slot = Some(slot.map_or(least, |s: f64| s.min(least)));
    }

    pub(crate) fn wanted_lookahead_pending(&self) -> bool {
        !self.parked && !self.busy && self.wanted_whole_lookahead().is_some()
    }

    /// Applies `wanted_whole_lookahead` within the memory held now. Returns whether
    /// anything changed. No device work may be queued against the arena.
    pub(crate) fn retune(&mut self) -> Result<bool> {
        if self.parked || self.busy {
            return Ok(false);
        }
        let Some(want) = self.wanted_whole_lookahead() else {
            return Ok(false);
        };
        let before = self.whole_lookahead;
        self.whole_lookahead = want;
        if let Err(e) = self.refit(self.held_bytes()) {
            self.whole_lookahead = before;
            return Err(e);
        }
        self.backend.sync_dma()?;
        self.timing.pass_period = None;
        if self.trace.is_some() {
            eprintln!(
                "weight arena lookahead: {}",
                if want { "a whole tail" } else { "short" }
            );
        }
        Ok(true)
    }

    /// Changes the memory held to fit `avail_bytes`: what stops being resident is copied to
    /// the host unless it is there already and unmapped, what becomes resident is mapped and
    /// loaded, and the ring is sized and mapped at the tails. No device work may be queued
    /// against the arena.
    ///
    /// When the device refuses memory for the placement, a smaller one is tried in the
    /// memory the device did give. A refused placement by blocks read nothing, and what was
    /// resident before it stays where the smaller placement keeps it, so no block is read
    /// twice. Any other failure is returned as it is, with the arena parked
    /// (`park_unplaced`).
    fn refit(&mut self, avail_bytes: usize) -> Result<()> {
        self.remake_lost_merges()?;
        let is_wddm = self.backend.pool().is_wddm(&self.backend);
        let max_attempts = 6usize;
        let mut cur_avail = avail_bytes;
        for attempt in 0..max_attempts {
            let plan = self.plan(cur_avail)?;
            let held_before = self.held_bytes();
            let beside_before = self.backend.pool().held_beside(&self.backend, held_before);
            let moved = if attempt + 1 < max_attempts {
                dinkster_hal::pool::with_elastic_refit(|| self.apply(plan, cur_avail))
            } else {
                self.apply(plan, cur_avail)
            };
            self.staged.get_mut().unwrap().take();
            let fail_used = dinkster_hal::pool::take_elastic_fail_used_bytes();
            let unplaced = match moved {
                Ok(()) => {
                    self.placed_after_refusal = attempt > 0;
                    if attempt > 0 {
                        // What is resident changed by way of a placement that was refused.
                        self.timing.warmed = false;
                    }
                    if !self.yielding {
                        // The model is about to run: with the host past its budget, the copies of
                        // what the device now holds go, and what the model streams stays.
                        let over = HostRamPool::global().over_budget_bytes();
                        if over > 0 {
                            self.host.trim_gpu_redundant_host_bytes(over);
                        }
                    }
                    return Ok(());
                }
                Err(unplaced) => unplaced,
            };
            // Adapter refreshes also queue copies on the compute stream.
            if let Err(err) = self.backend.sync_all() {
                self.parked = true;
                return Err(err);
            }
            let next = unplaced
                .refused
                .as_ref()
                .filter(|_| attempt + 1 < max_attempts)
                .and_then(|refused| {
                    self.smaller_placement(
                        cur_avail,
                        held_before,
                        beside_before,
                        fail_used,
                        refused,
                        is_wddm,
                    )
                });
            let Some(next) = next else {
                self.park_unplaced()?;
                return Err(unplaced.error);
            };
            cur_avail = next;
        }
        unreachable!()
    }

    /// Parks the arena after a placement that did not complete and is not tried again:
    /// the tails have no ring behind them, so everything goes to the host and the arena
    /// is whole again. What cannot be saved there stays on the device, where it may be the
    /// only copy; a pass then fails for want of a ring until the arena is placed again.
    fn park_unplaced(&mut self) -> Result<()> {
        if !self.parked {
            self.clear_ring();
            match self.save_to_host(|_| 0, SaveReason::Park) {
                Err(e) if e.is::<UncountedHostCopy>() => return Ok(()),
                result => result?,
            }
            self.backend.sync_dma()?;
        }
        self.release_all();
        Ok(())
    }

    /// The memory to place in after the device refused a placement in `cur_avail`, or
    /// `None` when no smaller placement can run. `held_before` is what the arena held when
    /// the refused placement began, `beside_before` what the backend held beside it, and
    /// `fail_used` what the backend held at the refusal.
    fn smaller_placement(
        &self,
        cur_avail: usize,
        held_before: usize,
        beside_before: usize,
        fail_used: Option<usize>,
        refused: &Refused,
        is_wddm: bool,
    ) -> Option<usize> {
        // What the arena still holds was not refused, and the rest is whatever is free.
        let room = self.held_bytes() + self.backend.free_device_bytes();
        if !is_wddm {
            let next = fail_used?.saturating_sub(beside_before).min(room);
            return (next < cur_avail && self.can_run_in(next)).then_some(next);
        }
        // `VidMm` contracts the budget it reports while the refused placement is mapped,
        // and the arena's footprint peaks right at the `-105` refusal, so both were read
        // then.
        let peak_arena = fail_used
            .map(|u| u.saturating_sub(beside_before))
            .unwrap_or(0)
            .max(refused.held);
        let hit = if peak_arena > 0 {
            peak_arena.min(cur_avail)
        } else {
            cur_avail
        };
        let step = (hit / 6).max(self.page);
        let mut from_hit = hit.saturating_sub(step);
        if !self.can_run_in(from_hit)
            && hit > self.page
            && self.can_run_in(hit.saturating_sub(self.page))
        {
            from_hit = hit.saturating_sub(self.page);
        }
        if held_before < cur_avail {
            // The arena was growing: what it held before was not what the device refused.
            from_hit = from_hit.max(held_before);
        }
        let from_budget = if refused.local_budget > 0 {
            let beside_local = refused.local_usage.saturating_sub(refused.held);
            let beside = beside_local.max(beside_before);
            refused.local_budget.saturating_sub(beside)
        } else {
            usize::MAX
        };
        let contracted = from_hit.min(from_budget);
        let mut retry_avail = contracted.min(room.saturating_sub(64 << 20));
        if !self.can_run_in(retry_avail) {
            retry_avail = contracted.min(room.saturating_sub(self.page));
        }
        if !self.can_run_in(retry_avail) {
            retry_avail = contracted.min(room);
        }
        if !self.can_run_in(retry_avail) && fail_used.is_some() && self.can_run_in(contracted) {
            retry_avail = contracted;
        }
        (retry_avail < cur_avail && self.can_run_in(retry_avail)).then_some(retry_avail)
    }

    /// Places `plan`. A placement by blocks maps all its device memory, the resident parts
    /// and the ring, before anything is read for it, so a refusal by the device costs no
    /// read. One that streams by operation on a backend without a budget reads host copies
    /// first: their packed lengths say which pages stay resident.
    ///
    /// When the placement does not complete, what was resident before it and stays under
    /// `plan` is still resident and holds its weights, nothing else of a block is mapped,
    /// no ring is behind the tails, and each block's tail is all that its resident part
    /// leaves of it: the caller places again or parks.
    fn apply(&mut self, plan: Plan, avail_bytes: usize) -> std::result::Result<(), Unplaced> {
        let old_res_prefix = self.resident_prefix();
        let old_by_op = self.by_op.is_some();
        let n = self.dev.len();
        let target: Vec<usize> = (0..n)
            .map(|i| self.prefix_for(i, plan.tail_pages[i]))
            .collect();
        let _active = self.host.enter_active();
        // Streaming by operation places what it keeps resident from the host copies, so the
        // blocks are copied there and the host is brought back within its budget afterwards.
        self.save_to_host(
            |i| target[i],
            SaveReason::Refit { drops_parts: self.yielding && !plan.by_op },
        )
        .map_err(Unplaced::failed)?;
        self.backend.sync_dma().map_err(Unplaced::failed)?;
        self.clear_ring();
        for i in 0..n {
            if target[i] < self.prefix[i] {
                self.unmap_prefix(i, target[i]);
            }
        }
        // What is resident from here on was loaded before this placement began.
        let before = self.prefix.clone();
        if plan.by_op {
            // Streaming by operation maps and reads what it keeps itself.
            self.awaited.fill(false);
            let placed = (|| {
                if !self.yielding && !self.stages_blocks() {
                    let reqs: Vec<(usize, usize, usize)> =
                        (0..n).map(|i| (i, 0, self.dev[i].1)).collect();
                    self.host.ensure_ranges_in_ram(&reqs).map_err(Unplaced::failed)?;
                }
                for i in 0..n {
                    let pl = self.host.packed_len(i);
                    if pl > 0 {
                        self.dev[i].1 = pl;
                    }
                }
                self.place_by_op(plan.ring_pages)
            })();
            if let Err(unplaced) = placed {
                return Err(self.unmap_placement(&before, unplaced));
            }
            if let Some(ctrl) = self.static_lora.as_mut() {
                if let Some((_, _, _, oa)) = ctrl.on_arrival_plan_mut() {
                    oa.resident_merged.fill(false);
                    oa.op_merged_gen.fill(0);
                }
            }
            // The weights are placed, so an arena that was parked is no longer: the merge
            // on arrival below does nothing for a parked arena.
            self.parked = false;
            self.sync_on_arrival_resident(false, None).map_err(Unplaced::failed)?;
            // Said at each such change, traced or not: whoever runs a model whose step time
            // changed should be able to tell why.
            let op = self.by_op.as_ref().unwrap();
            let largest = self.caps.iter().copied().max().unwrap_or(0);
            let why = if avail_bytes < largest {
                format!(
                    "{} MiB of device memory is less than the largest block of {} MiB",
                    avail_bytes >> 20,
                    largest >> 20
                )
            } else {
                format!(
                    "{} MiB of device memory keeps no block resident beside a ring",
                    avail_bytes >> 20
                )
            };
            eprintln!(
                "weight arena: {why}, so weights are read one operation at a time: {} MiB resident, ring {} MiB",
                self.range.mapped_bytes() >> 20,
                (op.ring_pages * op.small) >> 20
            );
            self.settle();
            if self.by_op.is_some() != old_by_op || self.resident_prefix() != old_res_prefix {
                self.timing.warmed = false;
            }
            return Ok(());
        }
        let mut needed_host: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..n {
            let from = if self.awaited[i] { 0 } else { before[i] };
            let need_end = if plan.tail_pages[i] > 0 && !self.yielding {
                self.dev[i].1
            } else {
                target[i].min(self.dev[i].1)
            };
            if need_end > from {
                needed_host.push((i, from, need_end));
            }
        }
        let ring_pages = plan.ring_pages;
        // The device says here whether it has the memory, before any block is read or
        // packed for it: a placement refused at its last page has then read nothing.
        let mapped = (0..n)
            .try_for_each(|i| self.map_prefix(i, target[i]))
            .and_then(|()| self.place_tails(plan));
        if let Err(error) = mapped {
            let unplaced = self.stopped_mapping(error);
            return Err(self.unmap_placement(&before, unplaced));
        }
        if let Err(error) = self.load_placed(&before, needed_host) {
            return Err(self.unmap_placement(&before, Unplaced::failed(error)));
        }
        if self.trace.is_some() {
            let resident: usize = self.prefix.iter().sum();
            eprintln!(
                "weight arena residency for {} MiB: {} MiB resident, ring {} MiB",
                avail_bytes >> 20,
                resident >> 20,
                (ring_pages * self.page) >> 20
            );
        }
        // As above: placed weights are merged, a parked arena's are not.
        self.parked = false;
        self.sync_on_arrival_resident(false, Some(&before)).map_err(Unplaced::failed)?;
        self.settle();
        if self.by_op.is_some() != old_by_op || self.resident_prefix() != old_res_prefix {
            self.timing.warmed = false;
        }
        self.measure_link().map_err(Unplaced::failed)
    }

    /// Reads what a placement mapped of each block beyond `before`, queues it onto the
    /// device, and waits until the device holds it. `needed_host` is what the host has to
    /// hold of each block for that and for the tails.
    fn load_placed(
        &mut self,
        before: &[usize],
        mut needed_host: Vec<(usize, usize, usize)>,
    ) -> Result<()> {
        let n = self.dev.len();
        // A block the device is about to hold whole needs the host only on its way there.
        // Host copies of such blocks are read side by side, and stay, while the pool has
        // room for them. The others are read one after another through the staging buffer,
        // so a model that comes back to the device is not held on the host as well
        // meanwhile; one of them leaves a copy only if room for it has appeared since.
        let mut through_staging: Vec<usize> = Vec::new();
        if !needed_host.is_empty() && !self.stages_blocks() {
            let whole: Vec<(usize, usize, usize)> = needed_host
                .iter()
                .copied()
                .filter(|&(i, _, to)| self.tail_pages[i] == 0 && to == self.dev[i].1)
                .collect();
            through_staging = self.host.blocks_without_room_for_copies(&whole);
            needed_host.retain(|&(i, _, _)| !through_staging.contains(&i));
            self.host.ensure_ranges_in_ram(&needed_host)?;
            for i in 0..n {
                let pl = self.host.packed_len(i);
                if pl > 0 {
                    self.dev[i].1 = pl;
                }
            }
        }
        // A block that was awaited has nothing of what was mapped before.
        let grown: Vec<(usize, usize, usize)> = (0..n)
            .map(|i| (i, if self.awaited[i] { 0 } else { before[i] }, self.prefix[i]))
            .filter(|&(_, from, to)| to > from)
            .collect();
        if self.reads_at_acquire() {
            // The pass reads these blocks as it asks for each. A request that was
            // cancelled places nothing, as when the blocks are read here.
            if !grown.is_empty() {
                self.backend.check_cancelled()?;
            }
            for &(i, ..) in &grown {
                self.awaited[i] = true;
            }
            return Ok(());
        }
        if self.stages_blocks() {
            self.load_staged(&grown)?;
        } else {
            for &(i, from, to) in &grown {
                if through_staging.contains(&i) {
                    self.load_through_staging(i, from, to)?;
                } else {
                    self.load_from_host(i, from, to)?;
                }
            }
        }
        for &(i, ..) in &grown {
            self.awaited[i] = false;
        }
        if !grown.is_empty() {
            self.backend.sync_dma()?;
        }
        if !through_staging.is_empty() {
            self.staged.get_mut().unwrap().take();
        }
        Ok(())
    }

    /// Whether the placement in hand leaves the resident part of each block it maps to be
    /// read when a pass asks for the block (`awaited`). It does for a pass that is about
    /// to run, and while blocks are awaited from such a placement, so that a change made
    /// before the pass reads nothing either. Only blocks staged from a checkpoint that
    /// gives every one of them again are left so: what a pass that stops has not read is
    /// then missing from nowhere else. A model that gives memory back reads nothing, and
    /// one with adapters merged into its weights merges into what a placement has read.
    fn reads_at_acquire(&self) -> bool {
        (self.for_pass || self.awaits_blocks())
            && !self.yielding
            && !self.static_lora.as_ref().is_some_and(|c| c.merges_adapters())
            && self.stages_blocks()
            && self.host.can_park_without_copy()
    }

    /// Queues the read of block `i`'s resident part, which a placement left to the pass.
    /// The block stays awaited when the read stops part way.
    fn read_awaited(&mut self, i: usize) -> Result<()> {
        // A request that was cancelled does not wait for the blocks still to be read.
        self.backend.check_cancelled()?;
        if self.read_ahead.is_some() {
            self.read_awaited_ahead(i)?;
        } else {
            // The first block a pass awaits is read through the arena's own staging
            // buffer, and the read of the next one begins once the device has it: the
            // device has nothing to compute on until then, and a page-locked buffer made
            // first, or meanwhile, kept a block of 368 MiB from it for 40 to 120 ms longer.
            self.load_from_host(i, 0, self.prefix[i])?;
            let next = (i + 1..self.dev.len())
                .find(|&j| self.awaited[j])
                .filter(|_| self.reads_awaited_ahead());
            if let Some(j) = next {
                // The blocks after this one are read through the buffers of `ReadAhead`.
                self.staged.get_mut().unwrap().take();
                self.start_awaited_read(j, self.prefix[j].min(self.dev[j].1));
            }
        }
        self.awaited[i] = false;
        if !self.awaits_blocks() {
            self.publish_gpu_resident_prefixes();
        }
        Ok(())
    }

    /// Whether a pass reads the blocks it awaits one ahead of the block it asks for, through
    /// two page-locked staging buffers, on the terms `load_staged` reads a placement's
    /// blocks so: no block leaves a copy on the host, and the pool has room for the second
    /// buffer with nothing giving way. Not on Windows, where each block's tensors are
    /// handed to the device while the reader fills the rest of the block.
    fn reads_awaited_ahead(&self) -> bool {
        if cfg!(windows) || self.read_ahead_refused {
            return false;
        }
        let awaited = || (0..self.dev.len()).filter(|&i| self.awaited[i]);
        let largest = awaited().map(|i| self.caps[i]).max().unwrap_or(0);
        awaited().nth(1).is_some()
            && awaited().all(|i| self.staged_leaves_no_copy(i, self.prefix[i].min(self.dev[i].1)))
            && HostRamPool::global().optional_room_bytes() >= largest
    }

    /// Starts reading the first `to` bytes of block `i`, its resident part, into the
    /// staging buffer the device is not copying from.
    fn start_awaited_read(&mut self, i: usize, to: usize) {
        let keep = self.staged_keep(i, to);
        if self.read_ahead.is_none() {
            let room = (0..self.dev.len()).filter(|&j| self.awaited[j]).map(|j| self.caps[j]).max();
            let caches = Arc::default();
            self.read_ahead = Some(ReadAhead { caches, room: room.unwrap_or(0), free: 0, next: None });
        }
        let ahead = self.read_ahead.as_mut().unwrap();
        let (host, backend) = (Arc::clone(&self.host), Arc::clone(&self.backend));
        let (caches, cache, room) = (Arc::clone(&ahead.caches), ahead.free, ahead.room);
        let read = std::thread::spawn(move || {
            // A buffer is mapped and page-locked by the driver of the device its thread is on.
            backend.bind_thread();
            host.staged_slices_page_locked(i, 0, to, &caches[cache], keep, room)
        });
        ahead.next = Some(AwaitedRead { block: i, to, cache, read });
    }

    /// `read_awaited` through the page-locked staging buffers (`ReadAhead`): queues block
    /// `i`'s resident part from the buffer it was read into while the block before it was
    /// copied, and starts the read of the awaited block after it, which goes on while the
    /// device copies this one and computes on those before. A block read ahead is in a
    /// host buffer alone: it stays awaited until a pass asks for it, and a pass that stops
    /// or asks for another block first drops what was read.
    fn read_awaited_ahead(&mut self, i: usize) -> Result<()> {
        let to = self.prefix[i].min(self.dev[i].1);
        let begun = match self.read_ahead.as_mut().and_then(|ahead| ahead.next.take()) {
            Some(read) if (read.block, read.to) == (i, to) => read,
            other => {
                if let Some(unasked) = other {
                    // Its buffer is free once the read has returned.
                    let _ = unasked.read.join();
                }
                self.start_awaited_read(i, to);
                self.read_ahead.as_mut().and_then(|ahead| ahead.next.take()).unwrap()
            }
        };
        let read = begun
            .read
            .join()
            .map_err(|_| anyhow::anyhow!("reading weight block {i} panicked"))?;
        let pieces = match read {
            Ok(pieces) => pieces,
            // The pool had room for a second buffer and the system then gave none. Reading
            // ahead is a gain and not a need: the block is read through the arena's own
            // buffer, as are the rest for this pass. Every other failure of the read is
            // the pass's.
            Err(error) if error.is::<NoPageLockedStaging>() => {
                // The buffers go once the device has read what was queued from them.
                self.device_has_read_staged()?;
                self.end_read_ahead();
                self.read_ahead_refused = true;
                return self.load_from_host(i, 0, self.prefix[i]);
            }
            Err(error) => return Err(error),
        };
        let next = (i + 1..self.dev.len()).find(|&j| self.awaited[j]);
        if let Some(j) = next {
            // The next block goes into the buffer the block before this one was copied from.
            self.device_has_read_staged()?;
            if let Some(ahead) = self.read_ahead.as_mut() {
                ahead.free = 1 - begun.cache;
            }
            self.start_awaited_read(j, self.prefix[j].min(self.dev[j].1));
        }
        let stream = self.backend.dma_stream();
        let mut at = 0;
        self.queue_pieces(pieces, stream, |src, pinned| {
            self.range
                .copy_from_host(self.dev[i].0 + at, src, stream, pinned)?;
            at += src.len();
            Ok(())
        })?;
        if next.is_none() {
            // The buffers go once the device has read the last block.
            self.end_read_ahead();
        }
        Ok(())
    }

    /// Lets go of the buffers a pass read awaited blocks ahead through, once the device
    /// has read them, and of the block that was read ahead and not asked for.
    ///
    /// A page-locked buffer is let go of only once the device has run all that is queued
    /// on it: after the last of 30 awaited blocks of 62 this took 3.99 s, the time the
    /// device needed for the blocks queued before. The pass queues nothing meanwhile and
    /// the device is not kept waiting, as it has that work to run.
    fn end_read_ahead(&mut self) {
        if self.read_ahead.take().is_some() {
            self.host.release_sources_run_on(&self.backend);
        }
    }

    /// Reads every block a placement left to a pass, for whoever reads the resident parts
    /// without one, and waits until the device holds them. The buffers the blocks were
    /// read through are let go of before it returns.
    fn read_awaited_blocks(&mut self) -> Result<()> {
        if !self.awaits_blocks() {
            return Ok(());
        }
        self.end_read_ahead();
        for i in 0..self.dev.len() {
            if self.awaited[i] {
                self.read_awaited(i)?;
            }
        }
        self.staged.get_mut().unwrap().take();
        self.backend.sync_dma()
    }

    /// Makes each block's tail all that its resident part leaves of it, as when no ring is
    /// behind the tails. The stopped placement's plan said which blocks are whole, and so
    /// did the plan before it for a block whose resident part was shortened since: with
    /// neither true any longer, only a block that is mapped whole counts as resident, and a
    /// pass over any other fails for want of a ring where it would read memory that is not
    /// mapped.
    fn tails_follow_prefixes(&mut self) {
        let n = self.dev.len();
        for i in 0..n {
            self.tail_pages[i] = self.tail_beside_held(i);
        }
        self.streamed = (0..n).filter(|&i| self.tail_pages[i] > 0).collect();
        for (k, &i) in self.streamed.iter().enumerate() {
            self.stream_idx[i] = k;
        }
        self.pass_open = false;
        self.prefetched = false;
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// A placement that stopped at `error` from a mapping. It counts as refused only when
    /// `error` says the device or the budget has no room (`DeviceMemoryRefused`): a mapping
    /// or access call that failed says nothing about room, and is not tried again smaller.
    /// The readings are taken while what the placement did map is still mapped: unmapping
    /// lets the system report an idle budget again.
    fn stopped_mapping(&self, error: anyhow::Error) -> Unplaced {
        if !error.is::<dinkster_hal::DeviceMemoryRefused>() {
            return Unplaced::failed(error);
        }
        let telemetry = self.backend.memory_telemetry();
        Unplaced {
            error,
            refused: Some(Refused {
                held: self.held_bytes(),
                local_budget: telemetry.local_budget_bytes,
                local_usage: telemetry.local_usage_bytes,
            }),
        }
    }

    /// Takes back what a placement that stopped part way mapped: each block's resident
    /// part beyond `before`, the ring, and what streaming by operation kept. Mapped memory
    /// holds no weights until the load queued for it completes, so none of it outlives the
    /// placement, where a later save could copy it to the host as weights. Returns why the
    /// placement stopped. When the device cannot finish what was queued, that failure is
    /// what is returned, and no smaller placement follows it: the mappings stay and the
    /// arena counts as parked, so that nothing reads or saves them, until `resume`
    /// discards them.
    fn unmap_placement(&mut self, before: &[usize], unplaced: Unplaced) -> Unplaced {
        if let Err(wait) = self.backend.sync_dma() {
            self.parked = true;
            return Unplaced::failed(wait.context(format!(
                "the device did not finish a placement that stopped: {:#}",
                unplaced.error
            )));
        }
        self.clear_ring();
        for (i, &kept) in before.iter().enumerate() {
            if kept < self.prefix[i] {
                self.unmap_prefix(i, kept);
            }
        }
        // With no block resident, all that is mapped is what streaming by operation kept.
        if self.prefix.iter().all(|&p| p == 0) {
            self.range.unmap_all();
        }
        self.tails_follow_prefixes();
        self.backend.pool().invalidate_pressure_poll(&self.backend);
        self.invalidate_unmapped_merges();
        unplaced
    }

    fn invalidate_unmapped_merges(&mut self) {
        // A merge made on the device left with the bytes it was made in.
        if let Some((_, _, _, oa)) = self
            .static_lora
            .as_mut()
            .and_then(|ctrl| ctrl.on_arrival_plan_mut())
        {
            for (i, sites) in oa.sites_by_block.iter().enumerate() {
                for site in sites {
                    if site.span_end > self.prefix[i] {
                        oa.resident_merged[site.site_idx] = false;
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Bytes to give back so the driver has room for its own allocations.
    pub(crate) fn driver_deficit(&self) -> usize {
        if self.parked {
            0
        } else {
            // CUDA already charges context growth to the device budget. A loaded
            // module does not need the same amount of spare memory every pass.
            self.backend.pool().driver_deficit(&self.backend)
        }
    }

    /// Keep the ceiling for actual pressure, not for a first-pass estimate.
    pub(crate) fn shrink_for_pass(&mut self, deficit: usize, driver: usize) -> Result<usize> {
        let pressure = deficit > 0 || self.backend.pool().driver_deficit(&self.backend) > 0;
        let freed = self.shrink(deficit)?;
        let total = freed + self.shrink_of_own_accord(driver.saturating_sub(freed))?;
        if pressure && total > 0 && !self.parked {
            self.latch_stage_ceiling();
        }
        Ok(total)
    }

    /// The memory to take when free memory exceeds what a pass has been seen to need: the
    /// allowance a model leaves at load is a guess, and every spare GiB kept off the device
    /// costs about 45 ms a step on a PCIe 4 link.
    pub(crate) fn stage_turn_shortfall_and_floor(
        &self,
        headroom_bytes: usize,
    ) -> Option<(usize, usize)> {
        if self.parked || self.busy || (self.by_op.is_none() && self.streamed.is_empty()) {
            return None;
        }
        let keep_free = self.stage_floor(headroom_bytes);
        let want_total = self.total_bytes() + keep_free;
        let have_now = self.held_bytes() + self.backend.free_device_bytes();
        Some((want_total.saturating_sub(have_now), keep_free))
    }

    /// The free memory a model leaves beside itself when it takes memory at the start of
    /// a stage: what a pass has been seen to need, when one has run, and room for the
    /// driver.
    pub(crate) fn stage_floor(&self, headroom_bytes: usize) -> usize {
        self.transient.unwrap_or(0)
            + self.slack
            + headroom_bytes.max(self.backend.pool().driver_headroom(&self.backend))
    }

    pub(crate) fn growth_target(&self) -> Option<usize> {
        self.growth_target_with_unused(
            self.backend.free_device_bytes(),
            self.transient? + self.slack + self.backend.pool().driver_headroom(&self.backend),
        )
    }

    pub(crate) fn growth_target_with_unused(
        &self,
        unused: usize,
        keep_free: usize,
    ) -> Option<usize> {
        self.planned_growth(unused, keep_free).map(|(target, _)| target)
    }

    /// The memory `growth_target_with_unused` takes and the placement that makes of it.
    fn planned_growth(&self, unused: usize, keep_free: usize) -> Option<(usize, Plan)> {
        if self.parked || self.busy || (self.by_op.is_none() && self.streamed.is_empty()) {
            return None;
        }
        // Operation rings map at device granularity. Waiting for two whole arena
        // pages can strand enough memory to overlap the next operation.
        let growth = 2 * self.by_op.as_ref().map_or(self.page, |op| op.small);
        // Worth a refit, which drops captured graphs, only when more weights end up resident
        // or the arena leaves operation-at-a-time paging for whole-block streaming.
        let target = grown_bytes(
            self.held_bytes(),
            unused,
            keep_free,
            growth,
            self.total_bytes(),
            || self.active_stage_ceiling(),
        )?;
        let plan = self.plan(target).ok()?;
        let resident: usize = (0..self.dev.len())
            .map(|i| self.prefix_for(i, plan.tail_pages[i]))
            .sum();
        let grows_by_op_ring = match (&self.by_op, plan.by_op) {
            (Some(op), true) => {
                plan.ring_pages >= op.ring_pages + 2
            }
            _ => false,
        };
        ((self.by_op.is_some() && !plan.by_op)
            || grows_by_op_ring
            || resident > self.prefix.iter().sum())
        .then_some((target, plan))
    }

    /// `growth_target_with_unused` for a model that was placed a moment ago from a reading
    /// of free memory that showed less than other holders had just given back, with
    /// `unused` read now that the placement is done. Nothing is credited: only memory the
    /// device now reports free is taken, so memory another process took stays with it. A
    /// model whose placement the device refused in part stays as it is, as does one that
    /// streams by operation, and the growth is taken only when every block keeps what it
    /// has resident, so that no block placed a moment ago is read a second time.
    pub(crate) fn growth_target_after_short_reclaim(
        &self,
        unused: usize,
        keep_free: usize,
    ) -> Option<usize> {
        if self.by_op.is_some() {
            return None;
        }
        let (target, plan) = self.planned_growth(unused, keep_free)?;
        let planned = (0..self.dev.len()).map(|i| self.prefix_for(i, plan.tail_pages[i]));
        (!plan.by_op && grows_at_once(self.placed_after_refusal, &self.prefix, planned))
            .then_some(target)
    }

    /// Takes `target_bytes` of device memory in all. No device work may be queued against the
    /// arena.
    pub(crate) fn grow_to(&mut self, target_bytes: usize) -> Result<()> {
        self.refit(target_bytes)?;
        self.backend.sync_dma()
    }

    /// Keeps the arena from giving memory back until the lease is dropped, for code that
    /// holds block addresses outside a pass.
    pub(crate) fn lease_addresses(&self) -> AddressLease {
        self.leases
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        AddressLease(Arc::clone(&self.leases))
    }

    /// Frees about `bytes` for another user of the device. Refuses during a pass and while
    /// block addresses are leased. A fully resident model starts streaming when it gives
    /// memory back: its blocks keep their addresses and what it holds is told by `epoch`.
    fn reclaim(&mut self, bytes: usize, idle: bool) -> Result<usize> {
        if self.parked
            || self.busy
            || self.leases.load(std::sync::atomic::Ordering::Acquire) > 0
            || self.backend.is_capturing_graph()
        {
            return Ok(0);
        }
        wait_for_weights(&self.backend)?;
        // Blocks awaited by a pass that has not read them hold nothing, and the checkpoint
        // gives the others again: the model leaves whole, with nothing to copy or read.
        if self.awaits_blocks() && self.host.can_park_without_copy() {
            let held = self.held_bytes();
            self.release_all();
            HostRamPool::global().settle_idle();
            return Ok(held);
        }
        // A copy of what leaves in part would be counted by no admission. The model then
        // gives way whole (`give_way`), which leaves the blocks to their checkpoint.
        if host_copy_is_uncounted(&self.backend)
            && (0..self.dev.len()).any(|i| self.on_device_alone(i) > 0)
        {
            return Ok(0);
        }
        // A refit can repack missing blocks even while yielding (for example
        // when switching to operation paging). Nothing is read from a checkpoint while
        // memory is given back: an arena whose host lacks blocks gives back only what it
        // can without reading, and otherwise defers to give_way.
        let mut hold = dinkster_hal::HostWeightHold::default();
        let mut in_place = false;
        if self.backend.requires_host_grants() {
            let owner: Arc<dyn dinkster_hal::HostWeightOwner> = self.host.clone();
            hold.protect(&owner);
            in_place = (0..self.dev.len()).any(|i| self.host_start(i) != 0);
        }
        self.yielding = true;
        let freed = if in_place {
            self.shrink_in_place(bytes)
        } else {
            self.shrink(bytes)
        };
        self.yielding = false;
        drop(hold);
        let freed = match freed {
            Err(e) if e.is::<dinkster_hal::DeviceMemoryRefused>()
                || e.is::<UncountedHostCopy>()
                || e.is::<crate::BlockWindowDoesNotFit>()
                || e.is::<NoPageLockedStaging>() => 0,
            result => result?,
        };
        if in_place && freed == 0 {
            return Ok(0);
        }
        if !idle && freed > 0 && !self.parked {
            self.latch_stage_ceiling();
        }
        // Host copies this model held past the host's budget while it ran go now.
        HostRamPool::global().settle_idle();
        Ok(freed)
    }

    /// Gives all device memory back when no pass is running; the next pass puts back what
    /// then fits.
    fn give_way(&mut self) -> Result<usize> {
        if self.parked
            || self.busy
            || self.leases.load(std::sync::atomic::Ordering::Acquire) > 0
            || self.backend.is_capturing_graph()
        {
            return Ok(0);
        }
        wait_for_weights(&self.backend)?;
        let mut freed = if self.backend.requires_host_grants() {
            if !self.host.can_park_without_copy() {
                return Ok(0);
            }
            let held = self.held_bytes();
            self.release_all();
            held
        } else {
            match self.park() {
                Err(e) if e.is::<UncountedHostCopy>() => 0,
                result => result?,
            }
        };
        // The asker gets the LoRA factors and the merge scratch along with the weights.
        if let Some(ctrl) = self.static_lora.as_mut() {
            freed += ctrl.release_scratch()?;
        }
        HostRamPool::global().settle_idle();
        Ok(freed)
    }

    /// Makes every block resident, or leaves the arena parked when that fails. No device
    /// work may be queued against the arena.
    pub(crate) fn hold_whole(&mut self) -> Result<()> {
        if self.parked && self.held_bytes() != 0 {
            self.discard_failed_placement()?;
        }
        self.remake_lost_merges()?;
        let total = self.total_bytes();
        let plan = self.plan(total)?;
        if let Err(unplaced) = self.apply(plan, total) {
            if let Err(wait) = self.backend.sync_all() {
                self.parked = true;
                return Err(wait.context(format!(
                    "the device did not finish a placement that stopped: {:#}",
                    unplaced.error
                )));
            }
            self.park_unplaced()?;
            return Err(unplaced.error);
        }
        self.read_awaited_blocks()?;
        self.backend.sync_dma()
    }

    /// Takes the ring and what streaming by operation keeps resident off the device. No
    /// device work may be queued against the arena.
    fn clear_ring(&mut self) {
        self.range.unmap_ring_pages();
        self.ring = None;
        self.ring_deferred = false;
        if let Some(op) = self.by_op.take() {
            for at in op.kept_spans {
                self.range.unmap(at);
            }
        }
    }

    /// Sets up streaming by operation through a ring of `ring_pages` pages of the mapping
    /// granularity. Nothing of any block is mapped yet. The ring and the pages that stay
    /// resident are mapped before any of those pages is loaded. The other pages are mapped
    /// onto the ring here too, unless the placement gives memory to another user
    /// (`yielding`): they are then mapped when the model is next used.
    fn place_by_op(&mut self, ring_pages: usize) -> std::result::Result<(), Unplaced> {
        let small = self.backend.vmm_granularity().max(1);
        let n = self.dev.len();
        // A merge can access fixed pages before acquire. Otherwise load staged
        // pages with their block instead of repacking it at every refit.
        let defer_fixed = self.stages_blocks() && self.static_lora.is_none();
        let ring = VmmRing::alloc(&self.backend, ring_pages * small, small)
            .map_err(|error| self.stopped_mapping(error))?;
        self.ring = Some(ring);
        let mut first = Vec::with_capacity(n);
        let mut kept = Vec::with_capacity(n);
        let mut pending_fixed = vec![Vec::new(); n];
        let mut kept_spans = Vec::new();
        let mut to_load: Vec<(usize, usize, usize)> = Vec::new();
        let mut at_ring = 0usize;
        for (i, pending) in pending_fixed.iter_mut().enumerate() {
            let k = self.kept_pages(i, small);
            first.push(at_ring);
            for (p, q) in page_runs(&k, true) {
                let at = self.dev[i].0 + p * small;
                self.range.map(at, (q - p) * small).map_err(|error| self.stopped_mapping(error))?;
                kept_spans.push(at);
                if defer_fixed {
                    pending.push((p * small, q * small));
                } else {
                    to_load.push((i, p * small, q * small));
                }
            }
            at_ring = (at_ring + k.len()) % ring_pages;
            kept.push(k);
        }
        let ring_unmapped = self.yielding;
        if !ring_unmapped {
            let ring = self.ring.as_ref().unwrap();
            Self::map_ring_behind(&mut self.range, ring, &self.dev, &first, &kept)
                .map_err(|error| self.stopped_mapping(error))?;
        }
        for (i, from, to) in to_load {
            self.load_from_host(i, from, to).map_err(Unplaced::failed)?;
        }
        for i in 0..n {
            self.tail_pages[i] = self.max_tail_pages(i);
            self.stream_idx[i] = i;
        }
        self.streamed = (0..n).collect();
        self.by_op = Some(OpPaging {
            small,
            ring_pages,
            first,
            kept,
            pending_fixed,
            kept_spans,
            ring_unmapped,
            content: vec![None; ring_pages],
            reader: vec![NONE; ring_pages],
            filled: vec![NONE; ring_pages],
            claim: vec![0; ring_pages],
            page_gen: vec![1; ring_pages],
            next_gen: 2,
            compute_ev: Vec::new(),
            dma_ev: Vec::new(),
            anns: 0,
            batches: 0,
            open: None,
            dma_waited: NONE,
            compute_waited: NONE,
            last_compute: NONE,
            last_batch: NONE,
            tape: Vec::new(),
            cur: Vec::new(),
            tape_ok: false,
            pass_abs: 1,
            consumed: 1,
            ahead: 0,
            held_back: false,
        });
        Ok(())
    }

    /// Maps every page of every block that is not `kept` onto `ring`: page `j` of block `i`
    /// onto ring page `(first[i] + j) % ring pages`, which is where `op_fill` puts it. When
    /// the device refuses a mapping, the ones made are taken back and none is left.
    fn map_ring_behind(
        range: &mut VmmSpanRange,
        ring: &VmmRing,
        dev: &[(usize, usize)],
        first: &[usize],
        kept: &[Vec<bool>],
    ) -> Result<()> {
        let small = ring.page_bytes();
        let ring_pages = ring.len_bytes() / small;
        for (i, k) in kept.iter().enumerate() {
            for (p, q) in page_runs(k, false) {
                let at = dev[i].0 + p * small;
                let mapped = range.map_ring_pages(at, ring, (first[i] + p) % ring_pages, q - p);
                if let Err(error) = mapped {
                    range.unmap_ring_pages();
                    return Err(error);
                }
                #[cfg(test)]
                RING_PAGES_MAPPED.fetch_add(q - p, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// Maps the pages streamed by operation onto the ring when the placement left that to
    /// the model's next use (`OpPaging::ring_unmapped`). Runs before anything is copied
    /// into the ring: when a pass begins, before the arena counts as in one, and when an
    /// operation is announced. When it fails no page is mapped, the arena is as it was,
    /// and the next use tries again.
    fn map_ring_behind_blocks(&mut self) -> Result<()> {
        let Some(op) = self.by_op.as_mut().filter(|op| op.ring_unmapped) else {
            return Ok(());
        };
        let ring = self.ring.as_ref().ok_or_else(|| {
            anyhow::anyhow!("weight arena has no ring to stream an operation through")
        })?;
        Self::map_ring_behind(&mut self.range, ring, &self.dev, &op.first, &op.kept)?;
        op.ring_unmapped = false;
        Ok(())
    }

    fn release_all(&mut self) {
        self.end_read_ahead();
        self.read_ahead_refused = false;
        self.staged.get_mut().unwrap().take();
        self.host.clear_gpu_resident_prefixes();
        self.clear_ring();
        self.range.unmap_all();
        self.prefix.fill(0);
        self.awaited.fill(false);
        for i in 0..self.dev.len() {
            self.tail_pages[i] = self.max_tail_pages(i);
        }
        self.streamed = (0..self.dev.len()).collect();
        self.pass_open = false;
        self.prefetched = false;
        self.parked = true;
        self.stage_ceiling = None;
        self.backend.pool().invalidate_pressure_poll(&self.backend);
        if let Some(ctrl) = self.static_lora.as_mut() {
            if let Some((_, _, _, oa)) = ctrl.on_arrival_plan_mut() {
                oa.resident_merged.fill(false);
                oa.op_merged_gen.fill(0);
            }
            // With no weights on the device nothing is merged there, so the LoRA factors
            // and the merge scratch may go to whoever asks. While weights are placed they
            // stay mapped: every pass that streams merges with them, at a time when the
            // weights cannot give memory back to map them again.
            ctrl.leave_idle();
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Gives all device memory back, keeping every block on the host. Returns the bytes freed.
    /// No device work may be queued against the arena.
    ///
    /// Beside an open managed call an arena that was loaded without a grant leaves the
    /// blocks only the device holds to their checkpoint, and is refused with
    /// `UncountedHostCopy`, as it was, when the checkpoint cannot give one back.
    pub(crate) fn park(&mut self) -> Result<usize> {
        self.park_for(SaveReason::Park)
    }

    fn park_for(&mut self, reason: SaveReason) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = self.held_bytes();
        self.save_to_host(|_| 0, reason)?;
        self.backend.sync_dma()?;
        self.release_all();
        Ok(freed)
    }

    /// Maps what fits in `avail_bytes` and loads it from the host copy.
    pub(crate) fn resume(&mut self, avail_bytes: usize) -> Result<()> {
        if !self.parked {
            return Ok(());
        }
        if self.held_bytes() != 0 {
            self.discard_failed_placement()?;
        }
        let result = self.refit(avail_bytes).and_then(|_| self.backend.sync_dma());
        if result.is_err() && !self.parked {
            self.discard_failed_placement()?;
        }
        result
    }

    /// `resume` for a pass that is about to run and asks for every block it reads
    /// (`acquire`): the blocks are mapped as `resume` maps them, and each one's resident
    /// part is read when the pass asks for it (`awaited`), where `resume` reads them all
    /// before it returns.
    pub(crate) fn resume_for_pass(&mut self, avail_bytes: usize) -> Result<()> {
        self.for_pass = true;
        let result = self.resume(avail_bytes);
        self.for_pass = false;
        result
    }

    fn discard_failed_placement(&mut self) -> Result<()> {
        // Hide partial weights immediately. If draining fails, keep the mappings
        // until a later resume can safely discard them and reload from scratch.
        self.parked = true;
        self.backend.sync_all()?;
        self.release_all();
        Ok(())
    }

    /// The least device memory the model runs in: a ring for the longest tail, with no
    /// lookahead, and what each block keeps resident beside it.
    pub(crate) fn min_bytes(&self) -> usize {
        if self.window.is_some() {
            return self.total_bytes();
        }
        let n = self.dev.len();
        let top = (0..n).map(|i| self.max_tail_pages(i)).max().unwrap_or(0);
        let resident: usize = (0..n)
            .map(|i| self.prefix_for(i, self.tail_under(i, top)))
            .sum();
        let by_block = resident + top * self.page;
        match self.by_op_floor() {
            (_, 0) => by_block,
            (kept, ring) => by_block.min(kept + ring * self.backend.vmm_granularity().max(1)),
        }
    }

    /// The least device memory the model runs in with every operation's weights on the
    /// device whole while it runs. Below it layers are read in row tiles, which takes
    /// scratch memory for their output.
    fn min_bytes_whole_ops(&self) -> usize {
        if self.window.is_some() {
            return self.total_bytes();
        }
        let small = self.backend.vmm_granularity().max(1);
        let (kept, least_ring) = self.by_op_floor();
        if least_ring == 0 {
            // No block names its operations, so none is read by operation.
            return self.min_bytes();
        }
        let ring = (0..self.dev.len())
            .flat_map(|i| self.ops[i].iter())
            .map(|&(start, end, _)| end.div_ceil(small) - start / small)
            .max()
            .unwrap_or(0);
        (kept + ring * small).max(self.min_bytes())
    }

    /// `shrink` for memory the arena gives up of its own accord, to leave the driver room:
    /// it stops where layers would have to be read in row tiles, because the scratch that
    /// takes is more than the memory given up. Memory over the budget is not given up this
    /// way: `shrink` goes as far as the model can run.
    pub(crate) fn shrink_of_own_accord(&mut self, bytes: usize) -> Result<usize> {
        let spare = self.held_bytes().saturating_sub(self.min_bytes_whole_ops());
        self.shrink(bytes.min(spare))
    }

    /// Gives back `bytes` of device memory or more, or as much as leaves the model able to
    /// run, copying weights off the device only the first time they leave. Returns the bytes
    /// freed. No device work may be queued against the arena.
    pub(crate) fn shrink(&mut self, bytes: usize) -> Result<usize> {
        if self.parked || bytes == 0 {
            return Ok(0);
        }
        let held = self.held_bytes();
        let max_keep = held.saturating_sub(bytes);
        if self.backend.pool().is_wddm_vram_clamped(&self.backend) {
            // The system says how much the process owes back, held over its budget or moved
            // off the device, so that much goes first and the rest of the model stays where
            // it is. A model that gives memory to another does no more than that: if memory
            // is still owed, the asker has it leave whole (`give_way`), and it is not read
            // back in between.
            if self.give_back_spill(bytes)? || self.yielding {
                return Ok(held.saturating_sub(self.held_bytes()));
            }
            // On Windows WDDM, unsigned free VRAM clamps at 0 under external overcommit, hiding
            // how many GiB another process took until this arena releases its handles. Park to
            // host once so the driver unclamps to true remaining physical VRAM, then resume into
            // what genuinely fits (never exceeding `max_keep`) when at least `min_bytes()` remains.
            let reason =
                if self.yielding { SaveReason::Park } else { SaveReason::ParkForOwnPass };
            self.park_for(reason)?;
            let avail = self.backend.free_device_bytes().min(max_keep);
            if self.can_run_in(avail) {
                self.resume(avail)?;
            }
            return Ok(held.saturating_sub(self.held_bytes()));
        }
        let target = max_keep.max(self.min_bytes());
        if target >= held {
            return Ok(0);
        }
        self.refit(target)?;
        self.backend.sync_dma()?;
        Ok(held.saturating_sub(self.held_bytes()))
    }

    /// `shrink_out_of_spill` against what the device's system says is owed back now
    /// (`PhysicalVmmPool::wddm_overcommit_bytes`).
    pub(crate) fn give_back_spill(&mut self, at_least: usize) -> Result<bool> {
        let backend = Arc::clone(&self.backend);
        self.shrink_out_of_spill(at_least, &|| backend.pool().wddm_overcommit_bytes(&backend))
    }

    /// Gives back the device memory this process owes on a WDDM device, which `spill` reads
    /// in bytes: what it holds beyond its budget or the device, with or without any of it
    /// moved to shared memory, or what the system has moved where that is the debt. That
    /// much, and `at_least`, go in a smaller placement that leaves the other blocks where
    /// they are. What is owed is then read again, and what is left of it is given back the
    /// same way, up to `SPILL_ROUNDS` times while it shrinks. When nothing is owed by the
    /// first reading, `at_least` is given back all the same.
    ///
    /// Returns whether nothing is owed any more. Memory still is when giving it back did
    /// not lessen the debt, as when another process holds the device or the memory moved
    /// was not this model's, or when the model has no more to give and still run. The
    /// caller then takes the model off the device whole, which is what lets the system say
    /// what the device has. No device work may be queued against the arena.
    fn shrink_out_of_spill(&mut self, at_least: usize, spill: &dyn Fn() -> usize) -> Result<bool> {
        let mut spilled = spill();
        let mut ask = at_least.max(spilled);
        for _ in 0..SPILL_ROUNDS {
            if ask == 0 {
                return Ok(true);
            }
            let held = self.held_bytes();
            let target = held.saturating_sub(ask).max(self.min_bytes());
            if self.parked || target >= held {
                return Ok(spilled == 0);
            }
            self.refit(target)?;
            self.backend.sync_dma()?;
            self.backend.pool().invalidate_pressure_poll(&self.backend);
            if spilled == 0 {
                // Nothing had spilled by the time it was read: only `at_least` was owed.
                return Ok(true);
            }
            let left = spill();
            if left >= spilled {
                return Ok(false);
            }
            spilled = left;
            ask = left;
        }
        Ok(spilled == 0)
    }

    /// `shrink` for an arena whose host lacks copies of blocks the device holds: gives back
    /// `bytes` or more through a smaller placement that reads nothing from the checkpoint
    /// and copies nothing to the host (`plan_without_reads`), because the checkpoint has
    /// what leaves. The blocks that leave are read from the checkpoint by the pass that
    /// next needs them, and the others stay where they are. Returns 0 with nothing changed
    /// when that cannot be done.
    fn shrink_in_place(&mut self, bytes: usize) -> Result<usize> {
        if self.by_op.is_some() || self.restore_pending() || !self.host.can_park_without_copy() {
            return Ok(0);
        }
        let held = self.held_bytes();
        let target = held.saturating_sub(bytes).max(self.min_bytes());
        if target >= held {
            return Ok(0);
        }
        // Between grants a new ring cannot be mapped. With adapters a refit can
        // also read base weights or use merge scratch checked out by the asker.
        // Only drop mappings here; let the next placement rebuild the ring.
        if self.has_merged_adapters()
            || (self.backend.is_managed() && !self.backend.has_live_grant())
        {
            self.clear_ring();
            for i in (0..self.prefix.len()).rev() {
                if self.held_bytes() <= target {
                    break;
                }
                self.unmap_prefix(i, 0);
            }
            // A site crossing an existing prefix must still restore that prefix
            // before merging with a freshly loaded tail.
            self.tails_follow_prefixes();
            self.invalidate_unmapped_merges();
            self.ring_deferred = true;
            self.publish_gpu_resident_prefixes();
            self.backend.pool().invalidate_pressure_poll(&self.backend);
            self.timing.warmed = false;
            return Ok(held.saturating_sub(self.held_bytes()));
        }
        let Some(plan) = self.plan_without_reads(target) else {
            return Ok(0);
        };
        if let Err(unplaced) = self.apply(plan, target) {
            self.parked = true;
            if unplaced.refused.is_none() {
                return Err(unplaced.error);
            }
            // A refused partial placement has no host copy to put back.
            self.discard_failed_placement()?;
        } else if let Err(error) = self.backend.sync_dma() {
            self.parked = true;
            return Err(error);
        }
        self.staged.get_mut().unwrap().take();
        Ok(held.saturating_sub(self.held_bytes()))
    }

    /// A placement by blocks in `target` bytes for which nothing is read: each block keeps
    /// no more than the device holds of it, or the host has the rest. It is the placement
    /// planned for `target`, except that a block of which that one would read keeps the
    /// tail it has. The room this leaves goes, in the order of the blocks, to blocks of
    /// which the device holds more than was planned for them: they keep what they have.
    /// The planned placement alone would have a block that left come back wherever blocks
    /// of unequal size fit a smaller memory differently, which the device's memory cannot
    /// be given back for. `None` when `target` is run in by operation.
    fn plan_without_reads(&self, target: usize) -> Option<Plan> {
        let mut plan = self.plan(target).ok().filter(|plan| !plan.by_op)?;
        let n = self.dev.len();
        let planned = |plan: &Plan, i: usize| self.prefix_for(i, plan.tail_pages[i]);
        for i in 0..n {
            let to = planned(&plan, i).min(self.dev[i].1);
            if to > self.prefix[i] && !self.host.holds_range(i, self.prefix[i], to) {
                plan.tail_pages[i] = self.tail_beside_held(i);
            }
        }
        let placed: usize = (0..n).map(|i| planned(&plan, i)).sum();
        let mut room = target.checked_sub(placed + plan.ring_pages * self.page)?;
        for i in 0..n {
            let more = self.prefix[i].saturating_sub(planned(&plan, i));
            if more > 0 && more <= room {
                plan.tail_pages[i] = self.tail_beside_held(i);
                room -= more;
            }
        }
        // The ring holds the longest tail whole.
        (0..n).all(|i| plan.tail_pages[i] <= plan.ring_pages).then_some(plan)
    }

    /// Whether the first tail's copy is left to `acquire`, which makes it once the caller
    /// has queued the resident blocks that run before the first streamed block.
    ///
    /// Under host grants a copy from host memory that is not page-locked holds the thread
    /// that queues it until the device has the bytes. Queued when a pass ends or begins,
    /// nothing is queued behind it and the device waits for it. Queued at `acquire`, it runs
    /// while the device works through the resident blocks. A tail in page-locked memory is
    /// copied without its caller, and without host grants the device layer stages a copy
    /// from other memory: those are queued as early as they can be.
    fn first_tail_waits_for_acquire(&self) -> bool {
        let Some(&first) = self.streamed.first() else {
            return false;
        };
        self.backend.requires_host_grants()
            && first > 0
            && !self
                .host
                .holds_range_registered(first, self.prefix[first], self.dev[first].1)
    }

    /// Queues the copy of the `k`th tail into the ring. Ring bytes still read by an earlier
    /// tail of this pass are written only after that block's completion event.
    ///
    /// `k == streamed.len()` queues the first tail again, for the next pass, at the next
    /// whole lap of the ring: the link then works through the end of this pass and the time
    /// between passes, where it would otherwise idle.
    fn queue_streamed(&mut self, k: usize) -> Result<()> {
        let ring = self
            .ring
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("weight arena has no ring for a streamed block"))?;
        let ring_len = ring.len_bytes();
        let dma_stream = self.backend.dma_stream();
        let count = self.streamed.len();
        let i = self.streamed[k % count];
        let start = if k < count {
            self.ring_pos[i]
        } else {
            let last = self.streamed[count - 1];
            (self.ring_pos[last] + self.tail_pages[last] * self.page).div_ceil(ring_len) * ring_len
        };
        let mut p = start;
        let mut j = self.wait_cursor;
        let dst_base = self.dev[i].0 + self.prefix[i];
        self.upload_slices(i, self.prefix[i], self.dev[i].1, dma_stream, |src, pinned| {
            let end = p + src.len();
            let piece_start = p;
            while p < end {
                // Writing position x overwrites what was at x - ring_len, so an earlier
                // tail's bytes are safe below its start plus the ring length.
                let limit = if j < k.min(count) {
                    self.ring_pos[self.streamed[j]] + ring_len
                } else {
                    usize::MAX
                };
                if limit > p {
                    let q = end.min(limit);
                    // Write directly through block `i`'s mapped range VA (`VA_block`) rather than
                    // `VmmRing`'s secondary virtual alias (`VA_ring`), guaranteeing L2 cache-tag
                    // coherency across 72 MiB L2 architectures (`sm_89`).
                    self.range.copy_from_host(
                        dst_base + (p - start),
                        &src[p - piece_start..q - piece_start],
                        dma_stream,
                        pinned,
                    )?;
                    p = q;
                }
                if p < end {
                    self.compute_done[self.streamed[j]].wait_on(dma_stream)?;
                    j += 1;
                }
            }
            Ok(())
        })?;
        self.wait_cursor = j;
        self.dma_done[i].record(dma_stream)?;
        if k < count {
            self.next_copy = k + 1;
        } else {
            self.prefetched = true;
        }
        Ok(())
    }

    /// Starts a pass in which blocks are streamed by operation.
    fn op_begin_pass(&mut self, pass_backend: &CudaBackend) -> Result<()> {
        let aborted = self.pass_open;
        if aborted {
            // The last pass stopped part way; its queued work is not covered by an event.
            pass_backend.sync_all()?;
            self.backend.sync_all()?;
        }
        let dma_stream = self.backend.dma_stream();
        let compute_stream = pass_backend.compute_stream();
        let op = self.by_op.as_mut().unwrap();
        if aborted {
            op.pass_abs += (op.cur.len() + op.tape.len() + 1) as u64;
            op.consumed = op.pass_abs;
            op.tape.clear();
            op.tape_ok = false;
            op.ahead = 0;
        } else {
            // Every copy queued from here on follows all that the last pass read, and all
            // work queued from here on follows every copy queued so far.
            if op.last_compute != NONE {
                op.compute_ev[op.last_compute as usize].wait_on(dma_stream)?;
            }
            if op.last_batch != NONE {
                op.dma_ev[op.last_batch as usize].wait_on(compute_stream)?;
            }
        }
        op.reader.fill(NONE);
        op.filled.fill(NONE);
        op.cur.clear();
        op.anns = 0;
        op.batches = 0;
        op.open = None;
        op.dma_waited = NONE;
        op.compute_waited = NONE;
        op.last_compute = NONE;
        op.last_batch = NONE;
        self.pass_open = true;
        let now = std::time::Instant::now();
        self.close_pass_period(now);
        self.pass_began = Some(now);
        if let Some(t) = &mut self.trace {
            self.backend.sync_all()?;
            *t = std::time::Instant::now();
        }
        Ok(())
    }

    /// Records the completion of the open announcement's work on `compute_stream`.
    fn op_close(&self, op: &mut OpPaging, compute_stream: *mut c_void) -> Result<()> {
        if let Some(n) = op.open.take() {
            while op.compute_ev.len() <= n as usize {
                op.compute_ev.push(GpuEvent::new_on(&self.backend)?);
            }
            op.compute_ev[n as usize].record(compute_stream)?;
            op.last_compute = n;
        }
        Ok(())
    }

    /// Queues the copies that put pages `p0..p1` of block `i` in the ring for the
    /// announcement at position `claim` and returns the number of the latest copy those
    /// pages depend on, `NONE` when they were in place from an earlier pass.
    ///
    /// With `ahead` the pages are for an announcement still to come: nothing is queued and
    /// `None` is returned when a ring page they need is still to be read by an announcement
    /// at or after `op.consumed`.
    fn op_fill(
        &self,
        op: &mut OpPaging,
        i: usize,
        p0: usize,
        p1: usize,
        claim: u64,
        ahead: bool,
    ) -> Result<Option<u32>> {
        let ring = self.ring.as_ref().ok_or_else(|| {
            anyhow::anyhow!("weight arena has no ring to stream an operation through")
        })?;
        let dma_stream = self.backend.dma_stream();
        let rp_of = |p: usize| (op.first[i] + p) % op.ring_pages;
        let holds = |op: &OpPaging, p: usize| op.content[rp_of(p)] == Some((i as u32, p as u32));
        if ahead {
            for p in p0..p1 {
                if !op.kept[i][p] && !holds(op, p) && op.claim[rp_of(p)] >= op.consumed {
                    return Ok(None);
                }
            }
        }
        let len = self.dev[i].1;
        let mut depends = NONE;
        let mut queued = false;
        let mut p = p0;
        while p < p1 {
            if op.kept[i][p] {
                p += 1;
                continue;
            }
            if holds(op, p) {
                let f = op.filled[rp_of(p)];
                if f != NONE && (depends == NONE || f > depends) {
                    depends = f;
                }
                // An operation read again later in the pass has claimed the page already.
                let held_for = &mut op.claim[rp_of(p)];
                *held_for = (*held_for).max(claim);
                p += 1;
                continue;
            }
            // A run of pages the ring lacks, as long as the ring is, whose last readers are
            // done when the first page's is. A page read later in the pass starts a run of
            // its own: the pages before it are copied while that reader still computes,
            // where one run would hold the whole copy back until it is done.
            let unmet = |op: &OpPaging, j: usize| {
                let r = op.reader[rp_of(j)];
                (r != NONE && (op.dma_waited == NONE || r > op.dma_waited)).then_some(r)
            };
            let wait = unmet(op, p);
            let mut q = p + 1;
            while q < p1 && q - p < op.ring_pages && !op.kept[i][q] && !holds(op, q) {
                if unmet(op, q).is_some_and(|r| wait.map_or(true, |w| r > w)) {
                    break;
                }
                q += 1;
            }
            if let Some(wait) = wait {
                op.compute_ev[wait as usize].wait_on(dma_stream)?;
                op.dma_waited = wait;
            }
            let _ = ring;
            let from = p * op.small;
            let to = (q * op.small).min(len);
            let mut at = from;
            for piece in self.host_slices(i, from, to, None)? {
                let src = piece.as_slice();
                // Kept by the host until the stream has run the copy.
                let queued = piece
                    .is_registered()
                    .then(|| self.host.queueing_from(&self.backend, dma_stream, &piece));
                self.range
                    .copy_from_host(self.dev[i].0 + at, src, dma_stream, queued.is_some())?;
                at += src.len();
            }
            let counter = if ahead { &self.copied_ahead } else { &self.copied_late };
            counter.set(counter.get() + (to - from));
            for j in p..q {
                let rp = rp_of(j);
                op.content[rp] = Some((i as u32, j as u32));
                op.filled[rp] = op.batches;
                op.reader[rp] = NONE;
                op.claim[rp] = claim;
                op.page_gen[rp] = op.next_gen;
            }
            op.next_gen = op.next_gen.wrapping_add(1);
            queued = true;
            p = q;
        }
        if queued {
            while op.dma_ev.len() <= op.batches as usize {
                op.dma_ev.push(GpuEvent::new_on(&self.backend)?);
            }
            op.dma_ev[op.batches as usize].record(dma_stream)?;
            depends = op.batches;
            op.last_batch = op.batches;
            op.batches += 1;
        }
        Ok(Some(depends))
    }

    /// Whether copying pages `p0..p1` of block `i` into the ring holds the thread that
    /// queues the copy until the device has the bytes.
    ///
    /// Under host grants that is a copy from host memory that is not page-locked. Pages in
    /// page-locked memory are copied without their caller, and without host grants the
    /// device layer stages a copy from other memory.
    fn op_copy_holds_caller(&self, op: &OpPaging, i: usize, p0: usize, p1: usize) -> bool {
        self.backend.requires_host_grants()
            && (p0..p1).any(|p| {
                !op.kept[i][p]
                    && op.content[(op.first[i] + p) % op.ring_pages] != Some((i as u32, p as u32))
            })
            && !self.host.holds_range_registered(
                i,
                p0 * op.small,
                (p1 * op.small).min(self.dev[i].1),
            )
    }

    /// Copies ahead the pages of the announcements `tape` says come next, for as long as
    /// the ring has pages no pending announcement needs.
    ///
    /// A copy that holds the thread that queues it is made only with `holding`. Made while
    /// an announcement is open, it would keep that announcement's work from being queued
    /// until the device has the bytes of later ones, and the device would have nothing to
    /// run beside the copy. Without `holding` the first such announcement and those after
    /// it are left, and `op.held_back` says so.
    fn op_copy_ahead(&self, op: &mut OpPaging, holding: bool) -> Result<()> {
        op.held_back = false;
        while op.tape_ok && op.ahead < op.tape.len() {
            let (i, p0, p1) = op.tape[op.ahead];
            // A cache hit can overlap the current block without displacing its staging buffer.
            if self.stages_blocks()
                && op.cur.last().map(|r| r.0) != Some(i)
                && !self.host.holds_range(i as usize, p0 as usize * op.small, p1 as usize * op.small)
            {
                break;
            }
            if !holding && self.op_copy_holds_caller(op, i as usize, p0 as usize, p1 as usize) {
                op.held_back = true;
                break;
            }
            let claim = op.pass_abs + op.ahead as u64;
            if self
                .op_fill(op, i as usize, p0 as usize, p1 as usize, claim, true)?
                .is_none()
            {
                break;
            }
            op.ahead += 1;
        }
        Ok(())
    }

    /// The operation whose range holds `addr`: its block and its bytes in the block.
    fn op_at(&self, addr: *const c_void) -> Option<(usize, usize, usize, usize)> {
        let base = self.range.ptr_offset(0) as usize;
        let addr = addr as usize;
        if addr < base || addr >= base + self.range.len_bytes() {
            return None;
        }
        let off = addr - base;
        let i = self.dev.partition_point(|d| d.0 <= off) - 1;
        let rel = off - self.dev[i].0;
        let at = self.ops[i].partition_point(|r| r.1 <= rel);
        let &(start, end, _) = self.ops[i].get(at).filter(|r| r.0 <= rel)?;
        Some((i, rel, start, end))
    }

    /// Makes weights readable by work queued on `compute_stream` from now until the next
    /// call or the end of the pass: all of the operation whose range holds `addr`, or with
    /// `len` the bytes `addr..addr + len` of it. Does nothing unless blocks are streamed by
    /// operation and `addr` is in one of an operation's ranges.
    pub(crate) fn bring_in(
        &mut self,
        addr: *const c_void,
        len: Option<usize>,
        compute_stream: *mut c_void,
    ) -> Result<()> {
        let Some(small) = self.by_op.as_ref().map(|op| op.small) else {
            return Ok(());
        };
        let Some((i, rel, start, end)) = self.op_at(addr) else {
            return Ok(());
        };
        let (from, to) = match len {
            Some(len) => (rel, (rel + len).min(end)),
            None => (start, end),
        };
        let (p0, p1) = (from / small, to.div_ceil(small));
        self.map_ring_behind_blocks()?;
        let mut op = self.by_op.take().unwrap();
        let res = self.op_announce(&mut op, i, p0, p1, compute_stream);
        self.by_op = Some(op);
        res?;
        if len.is_none() && self.static_lora.as_ref().is_some_and(|c| c.has_on_arrival()) {
            self.merge_on_arrival_op(i, start, end, compute_stream)?;
        }
        Ok(())
    }

    /// Whether some operation is larger than the ring it is streamed through, so that its
    /// executor reads it in row tiles.
    pub(crate) fn reads_row_tiles(&self) -> bool {
        let Some(op) = self.by_op.as_ref() else {
            return false;
        };
        (0..self.dev.len()).any(|i| {
            self.ops[i].iter().any(|&(start, end, _)| {
                (start / op.small..end.div_ceil(op.small))
                    .filter(|&p| !op.kept[i][p])
                    .count()
                    > op.ring_pages
            })
        })
    }

    /// Bytes of the weight at `addr` that can be on the device at once, when its operation
    /// is larger than the ring it is streamed through. `None` when all of it can.
    pub(crate) fn at_once(&self, addr: *const c_void) -> Option<usize> {
        let op = self.by_op.as_ref()?;
        let (i, _, start, end) = self.op_at(addr)?;
        let through_ring = (start / op.small..end.div_ceil(op.small))
            .filter(|&p| !op.kept[i][p])
            .count();
        // A run of bytes covers up to two pages more than its length in pages.
        (through_ring > op.ring_pages).then(|| op.ring_pages.saturating_sub(2) * op.small)
    }

    fn op_announce(
        &self,
        op: &mut OpPaging,
        i: usize,
        p0: usize,
        p1: usize,
        compute_stream: *mut c_void,
    ) -> Result<()> {
        let through_ring = (p0..p1).filter(|&p| !op.kept[i][p]).count();
        if through_ring > op.ring_pages {
            bail!(
                "one operation's weights ({} MiB) do not fit the {} MiB of device memory left for streaming weights",
                (through_ring * op.small) >> 20,
                (op.ring_pages * op.small) >> 20
            );
        }
        self.op_close(op, compute_stream)?;
        let entry = (i as u32, p0 as u32, p1 as u32);
        let t = op.cur.len();
        if op.tape_ok && op.tape.get(t) != Some(&entry) {
            op.tape_ok = false;
        }
        if op.held_back {
            // The work of the announcement before this one is queued and runs beside these
            // copies. They are the ones that announcement left: its pages and those of this
            // one are not written over, so no copy waits for work queued a moment ago.
            self.op_copy_ahead(op, true)?;
        }
        op.cur.push(entry);
        op.consumed = op.pass_abs + t as u64;
        let depends = self
            .op_fill(op, i, p0, p1, op.consumed, false)?
            .unwrap_or(NONE);
        if depends != NONE && (op.compute_waited == NONE || depends > op.compute_waited) {
            op.dma_ev[depends as usize].wait_on(compute_stream)?;
            op.compute_waited = depends;
        }
        let n = op.anns;
        op.anns += 1;
        op.open = Some(n);
        for p in p0..p1 {
            if !op.kept[i][p] {
                op.reader[(op.first[i] + p) % op.ring_pages] = n;
            }
        }
        op.ahead = op.ahead.max(t + 1);
        self.op_copy_ahead(op, false)
    }

    /// Ends a pass in which blocks were streamed by operation, once the work that reads the
    /// last block is queued, and starts copying for the next pass.
    fn op_end_pass(&self, op: &mut OpPaging, compute_stream: *mut c_void) -> Result<()> {
        self.op_close(op, compute_stream)?;
        op.pass_abs += op.cur.len() as u64 + 1;
        op.consumed = op.pass_abs;
        op.tape = std::mem::take(&mut op.cur);
        op.tape_ok = true;
        op.ahead = 0;
        // The last announcement's work is queued: these copies run beside it.
        self.op_copy_ahead(op, true)
    }

    /// Starts a pass over the blocks and starts loading the first tail.
    pub(crate) fn begin_pass(&mut self) -> Result<()> {
        let be = Arc::clone(&self.backend);
        self.begin_pass_on(&be)
    }

    pub(crate) fn begin_pass_on(&mut self, pass_backend: &Arc<CudaBackend>) -> Result<()> {
        if self.parked {
            bail!("cannot begin pass on a parked weight arena");
        }
        if self.ring_deferred {
            // A normal growth or shrink before the pass already rebuilds the ring.
            self.refit(self.held_bytes().max(self.min_bytes()))?;
        }
        if dinkster_hal::multigpu::in_rank_pass() {
            // A rank lets go of no buffer once the ranks have met, which is no earlier
            // than the first block of a pass (`in_rank_pass`), so the pass reads no block
            // as it asks for it.
            self.read_awaited_blocks()?;
        }
        self.pass_backend = if Arc::ptr_eq(pass_backend, &self.backend) {
            Weak::new()
        } else {
            Arc::downgrade(pass_backend)
        };
        self.remake_lost_merges()?;
        // Before the arena counts as in a pass: when this fails there is no pass to end.
        self.map_ring_behind_blocks()?;
        self.busy = true;
        if self.active_host_guard.is_none() {
            self.active_host_guard = Some(self.host.enter_active());
        }
        if let Some(op) = &self.by_op {
            if self.stages_blocks() {
                // From the first page of each block that goes through the ring to the
                // last: a block the device holds whole has none.
                let reqs: Vec<(usize, usize, usize)> = (0..self.dev.len())
                    .filter_map(|i| {
                        let first = op.kept[i].iter().position(|&kept| !kept)?;
                        let last = op.kept[i].iter().rposition(|&kept| !kept)?;
                        let to = ((last + 1) * op.small).min(self.dev[i].1);
                        Some((i, first * op.small, to))
                    })
                    .collect();
                if !reqs.is_empty() && self.streams_again_in_turn() {
                    self.host.register_held_ranges(&reqs);
                }
            } else {
                let reqs: Vec<(usize, usize, usize)> =
                    (0..self.dev.len()).map(|i| (i, 0, self.dev[i].1)).collect();
                self.host.ensure_ranges_in_ram(&reqs)?;
            }
            self.backend.reset_vmm_high_water();
            return self.op_begin_pass(pass_backend);
        }
        let Some(&last) = self.streamed.last() else {
            return Ok(());
        };
        let reqs: Vec<(usize, usize, usize)> = self
            .streamed
            .iter()
            .map(|&i| (i, self.prefix[i], self.dev[i].1))
            .collect();
        if self.stages_blocks() {
            if self.streams_again_in_turn() {
                self.host.register_held_ranges(&reqs);
            }
        } else {
            self.host.ensure_ranges_in_ram(&reqs)?;
        }
        self.backend.reset_vmm_high_water();
        let dma_stream = self.backend.dma_stream();
        if self.pass_open {
            // The last pass stopped part way; its queued work is not covered by an event.
            pass_backend.sync_all()?;
            self.backend.sync_all()?;
            self.prefetched = false;
        } else {
            // Nothing later in this pass may overwrite a tail the last pass still reads.
            self.compute_done[last].wait_on(dma_stream)?;
        }
        self.wait_cursor = 0;
        self.pass_open = true;
        let now = std::time::Instant::now();
        self.close_pass_period(now);
        self.pass_began = Some(now);
        if let Some(t) = &mut self.trace {
            self.backend.sync_all()?;
            *t = std::time::Instant::now();
        }
        if self.prefetched {
            self.prefetched = false;
            self.next_copy = 1;
            Ok(())
        } else if self.first_tail_waits_for_acquire() {
            self.next_copy = 0;
            Ok(())
        } else {
            self.queue_streamed(0)
        }
    }

    /// Ends the pass `begin_pass` started, however it went.
    pub(crate) fn end_pass(&mut self) {
        self.busy = false;
        self.end_read_ahead();
        self.read_ahead_refused = false;
        self.staged.get_mut().unwrap().take();
        self.active_host_guard = None;
    }

    fn load_pending_fixed(&mut self, i: usize, compute_stream: *mut c_void) -> Result<()> {
        let pending = &self.by_op.as_ref().unwrap().pending_fixed[i];
        if pending.is_empty() {
            return Ok(());
        }
        for &(from, to) in pending {
            self.load_from_host(i, from, to)?;
        }
        self.dma_done[i].record(self.backend.dma_stream())?;
        self.dma_done[i].wait_on(compute_stream)?;
        self.by_op.as_mut().unwrap().pending_fixed[i].clear();
        Ok(())
    }

    /// `acquire`, with whether the block's resident part was read by this call (`awaited`).
    pub(crate) fn acquire_for_pass(
        &mut self,
        i: usize,
        compute_stream: *mut c_void,
    ) -> Result<(*const c_void, bool)> {
        let read_now = self.awaited[i];
        Ok((self.acquire(i, compute_stream)?, read_now))
    }

    /// Makes block `i` readable by work queued on `compute_stream` from now until `done(i)`,
    /// and returns its address.
    pub(crate) fn acquire(
        &mut self,
        i: usize,
        compute_stream: *mut c_void,
    ) -> Result<*const c_void> {
        if self.by_op.is_some() {
            self.load_pending_fixed(i, compute_stream)?;
            // The code that runs the block's operations announces each one.
            return Ok(self.block_ptr(i));
        }
        let awaited = self.awaited[i];
        if awaited {
            self.read_awaited(i)?;
        }
        if self.tail_pages[i] > 0 {
            let k = self.stream_idx[i];
            if self.next_copy <= k {
                self.queue_streamed(k)?;
            } else if awaited {
                // The tail's copy was queued before the resident part's.
                self.dma_done[i].record(self.backend.dma_stream())?;
            }
            self.dma_done[i].wait_on(compute_stream)?;
            if self.static_lora.as_ref().is_some_and(|c| c.has_on_arrival()) {
                self.merge_on_arrival_streamed_block(i, compute_stream)?;
            }
        } else if awaited {
            self.dma_done[i].record(self.backend.dma_stream())?;
            self.dma_done[i].wait_on(compute_stream)?;
        }
        Ok(self.block_ptr(i))
    }

    pub(crate) fn register_static_lora_sites(
        &mut self,
        sites: Vec<crate::static_lora::StaticLoraLayerSite>,
    ) {
        self.static_lora = Some(crate::static_lora::StaticLoraArenaController::new(
            &self.backend,
            self.dev.len(),
            sites,
        ));
    }

    /// Returns `(scratch_bytes, factors_bytes)` required by an active `OnArrivalPlan` so the
    /// caller can size both `ManagedWorkspace`s while the arena lock is released.
    pub(crate) fn prepare_on_arrival_scratch(&mut self) -> Option<(usize, usize)> {
        let ctrl = self.static_lora.as_mut()?;
        let (_, _, _, oa) = ctrl.on_arrival_plan_mut()?;
        Some((oa.max_scratch_bytes, oa.factors_bytes_len))
    }

    /// Preserve the unmerged base before changing resident device pages.
    pub(crate) fn ensure_full_host_backing(&mut self) -> Result<()> {
        self.host.clear_gpu_resident_prefixes();
        self.save_to_host(|_| 0, SaveReason::PreserveBeforeMerge)?;
        self.backend.sync_dma()
    }

    pub(crate) fn remove_on_arrival(&mut self) -> Result<()> {
        let Some(plan) = self.static_lora.as_mut().and_then(|c| c.clear_on_arrival()) else {
            return Ok(());
        };
        let result = self.restore_on_arrival_resident(&plan);
        self.staged.get_mut().unwrap().take();
        if result.is_err() {
            // A missing checkpoint can interrupt restoration between sites.
            // Never run a mixture of base and adapted weights on retry.
            self.static_lora.as_mut().unwrap().install_on_arrival(Some(plan));
            self.discard_failed_placement()?;
        }
        result
    }

    /// Restore resident spans from their unmerged backing.
    fn restore_on_arrival_resident(
        &mut self,
        old_plan: &crate::static_lora::OnArrivalPlan,
    ) -> Result<()> {
        if self.parked {
            return Ok(());
        }
        let dma = self.backend.dma_stream();
        if let Some(op) = self.by_op.as_mut() {
            let small = op.small;
            let mut kept_ranges: Vec<(usize, usize, usize)> = Vec::new();
            for (i, blk_sites) in old_plan.sites_by_block.iter().enumerate() {
                for s in blk_sites {
                    for pg in (s.span_start / small)..s.span_end.div_ceil(small) {
                        if op.kept[i][pg] {
                            let a = s.span_start.max(pg * small);
                            let b = s.span_end.min((pg + 1) * small);
                            if a < b {
                                kept_ranges.push((i, a, b));
                            }
                        }
                    }
                }
            }
            op.content.fill(None);
            op.tape_ok = false;
            op.ahead = 0;
            op.next_gen = op.next_gen.wrapping_add(1);
            let any = !kept_ranges.is_empty();
            for (i, a, b) in kept_ranges {
                self.load_from_host_on_stream(i, a, b, dma)?;
            }
            if any {
                self.backend.sync_dma()?;
            }
            return Ok(());
        }
        let mut any = false;
        for (i, blk_sites) in old_plan.sites_by_block.iter().enumerate() {
            let pfx = self.prefix[i];
            if pfx == 0 {
                continue;
            }
            for s in blk_sites {
                if s.span_start < pfx {
                    self.load_from_host_on_stream(i, s.span_start, s.span_end.min(pfx), dma)?;
                    any = true;
                }
            }
        }
        if any {
            self.backend.sync_dma()?;
        }
        Ok(())
    }

    pub(crate) fn refresh_on_arrival(&mut self, force_refresh: bool) -> Result<()> {
        let result = self.sync_on_arrival_resident(force_refresh, None);
        self.staged.get_mut().unwrap().take();
        if result.is_err() {
            self.discard_failed_placement()?;
        }
        result
    }

    /// Syncs resident layers on the device with the active `OnArrivalPlan` after initial
    /// installation (`force_refresh = true`) or after a `WeightArena::apply` residency change.
    fn sync_on_arrival_resident(
        &mut self,
        force_refresh: bool,
        before: Option<&[usize]>,
    ) -> Result<()> {
        if self.parked {
            return Ok(());
        }
        let ready = self
            .static_lora
            .as_mut()
            .and_then(|c| c.on_arrival_plan_mut())
            .is_some_and(|(_, _, _, oa)| oa.dev_factors_uploaded);
        if !ready {
            return Ok(());
        }
        self.read_awaited_blocks()?;
        self.backend.sync_dma()?;
        let stream = self.backend.compute_stream();
        let n_blocks = self.dev.len();

        if self.by_op.is_some() {
            if force_refresh {
                if let Some(op) = self.by_op.as_mut() {
                    op.content.fill(None);
                    op.tape_ok = false;
                    op.ahead = 0;
                    op.next_gen = op.next_gen.wrapping_add(1);
                }
            }
            let small = self.by_op.as_ref().unwrap().small;
            let mut wholly_kept: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
            let mut refreshes: Vec<(usize, usize, usize)> = Vec::new();
            {
                let op = self.by_op.as_ref().unwrap();
                let ctrl = self.static_lora.as_mut().unwrap();
                let (_, _, _, oa) = ctrl.on_arrival_plan_mut().unwrap();
                if force_refresh {
                    oa.op_merged_gen.fill(0);
                }
                for i in 0..n_blocks {
                    for (pos, s) in oa.sites_by_block[i].iter().enumerate() {
                        let all_kept = ((s.span_start / small)..s.span_end.div_ceil(small))
                            .all(|pg| op.kept[i][pg]);
                        if all_kept {
                            if force_refresh || !oa.resident_merged[s.site_idx] {
                                refreshes.push((i, s.span_start, s.span_end));
                                wholly_kept[i].push(pos);
                            }
                        } else {
                            oa.resident_merged[s.site_idx] = false;
                        }
                    }
                }
            }
            for (i, from, to) in refreshes {
                // Sites registered after placement must not be overwritten by
                // a deferred base-page upload on the first acquisition.
                self.load_pending_fixed(i, stream)?;
                self.load_from_host_on_stream(i, from, to, stream)?;
            }
            let block_ptrs: Vec<*mut u8> = (0..n_blocks)
                .map(|i| self.block_ptr(i) as *mut u8)
                .collect();
            let mut merged_any = false;
            {
                let ctrl = self.static_lora.as_mut().unwrap();
                let (be, ws, df, oa) = ctrl.on_arrival_plan_mut().unwrap();
                crate::static_lora::ensure_dev_factors_ready(be, df, oa)?;
                for (i, positions) in wholly_kept.into_iter().enumerate() {
                    for pos in positions {
                        let s = &oa.sites_by_block[i][pos];
                        unsafe {
                            crate::static_lora::merge_site_in_place_on_gpu(
                                be,
                                ws,
                                df,
                                block_ptrs[i],
                                &s.checkpoint_prefix,
                                &s.spec,
                                &s.factors,
                                stream,
                            )?;
                        }
                        oa.resident_merged[s.site_idx] = true;
                        merged_any = true;
                    }
                }
            }
            if merged_any {
                self.backend.sync_compute()?;
            }
            return Ok(());
        }

        // Collect copy-refresh ranges first so we don't borrow `self` while borrowing `static_lora`.
        let mut refreshes: Vec<(usize, usize, usize)> = Vec::new();
        {
            let ctrl = self.static_lora.as_mut().unwrap();
            let (_, _, _, oa) = ctrl.on_arrival_plan_mut().unwrap();
            for i in 0..n_blocks {
                let pfx = self.prefix[i];
                for s in &oa.sites_by_block[i] {
                    if s.span_end <= pfx {
                        // load_placed already copied the base beyond the old prefix.
                        // A site crossing that boundary can still hold merged bytes.
                        let fresh = before.is_some_and(|old| s.span_start >= old[i]);
                        if force_refresh || (!fresh && !oa.resident_merged[s.site_idx]) {
                            refreshes.push((i, s.span_start, s.span_end));
                        }
                    } else {
                        if s.span_start < pfx {
                            refreshes.push((i, s.span_start, pfx));
                        }
                        oa.resident_merged[s.site_idx] = false;
                    }
                }
            }
        }
        for (i, from, to) in refreshes {
            self.load_from_host_on_stream(i, from, to, stream)?;
        }

        let block_ptrs: Vec<*mut u8> = (0..n_blocks)
            .map(|i| self.block_ptr(i) as *mut u8)
            .collect();
        let prefixes = self.prefix.clone();
        let mut merged_any = false;
        {
            let ctrl = self.static_lora.as_mut().unwrap();
            let (be, ws, df, oa) = ctrl.on_arrival_plan_mut().unwrap();
            crate::static_lora::ensure_dev_factors_ready(be, df, oa)?;
            for i in 0..n_blocks {
                let pfx = prefixes[i];
                for s in &oa.sites_by_block[i] {
                    if s.span_end <= pfx && (force_refresh || !oa.resident_merged[s.site_idx]) {
                        unsafe {
                            crate::static_lora::merge_site_in_place_on_gpu(
                                be,
                                ws,
                                df,
                                block_ptrs[i],
                                &s.checkpoint_prefix,
                                &s.spec,
                                &s.factors,
                                stream,
                            )?;
                        }
                        oa.resident_merged[s.site_idx] = true;
                        merged_any = true;
                    }
                }
            }
        }
        if merged_any {
            self.backend.sync_compute()?;
        }
        Ok(())
    }

    fn merge_on_arrival_streamed_block(
        &mut self,
        i: usize,
        compute_stream: *mut c_void,
    ) -> Result<()> {
        let pfx = self.prefix[i];
        let mut straddle_refreshes: Vec<(usize, usize)> = Vec::new();
        if let Some(ctrl) = self.static_lora.as_mut() {
            if let Some((_, _, _, oa)) = ctrl.on_arrival_plan_mut() {
                for s in &oa.sites_by_block[i] {
                    if s.span_end > pfx && s.span_start < pfx {
                        straddle_refreshes.push((s.span_start, pfx));
                    }
                }
            }
        }
        for (from, to) in straddle_refreshes {
            self.load_from_host_on_stream(i, from, to, compute_stream)?;
        }
        let b_ptr = self.block_ptr(i) as *mut u8;
        if let Some(ctrl) = self.static_lora.as_mut() {
            if let Some((be, ws, df, oa)) = ctrl.on_arrival_plan_mut() {
                crate::static_lora::ensure_dev_factors_ready(be, df, oa)?;
                for s in &oa.sites_by_block[i] {
                    if s.span_end > pfx {
                        unsafe {
                            crate::static_lora::merge_site_in_place_on_gpu(
                                be,
                                ws,
                                df,
                                b_ptr,
                                &s.checkpoint_prefix,
                                &s.spec,
                                &s.factors,
                                compute_stream,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn merge_on_arrival_op(
        &mut self,
        i: usize,
        op_start: usize,
        op_end: usize,
        compute_stream: *mut c_void,
    ) -> Result<()> {
        let Some(op) = self.by_op.as_ref() else {
            return Ok(());
        };
        let small = op.small;
        let p0 = op_start / small;
        let p1 = op_end.div_ceil(small);
        let mut cur_gen = 0u64;
        let mut kept_refreshes: Vec<(usize, usize)> = Vec::new();
        for p in p0..p1 {
            if op.kept[i][p] {
                let a = (p * small).max(op_start);
                let b = ((p + 1) * small).min(op_end);
                if a < b {
                    kept_refreshes.push((a, b));
                }
            } else {
                let rp = (op.first[i] + p) % op.ring_pages;
                cur_gen = cur_gen.max(op.page_gen[rp]);
            }
        }
        if cur_gen == 0 {
            cur_gen = 1;
        }

        let need_merge = if let Some(ctrl) = self.static_lora.as_mut() {
            if let Some((_, _, _, oa)) = ctrl.on_arrival_plan_mut() {
                oa.sites_by_block[i].iter().any(|s| {
                    s.span_start >= op_start
                        && s.span_end <= op_end
                        && oa.op_merged_gen[s.site_idx] != cur_gen
                })
            } else {
                false
            }
        } else {
            false
        };
        if !need_merge {
            return Ok(());
        }
        for (from, to) in kept_refreshes {
            self.load_from_host_on_stream(i, from, to, compute_stream)?;
        }
        let b_ptr = self.block_ptr(i) as *mut u8;
        if let Some(ctrl) = self.static_lora.as_mut() {
            if let Some((be, ws, df, oa)) = ctrl.on_arrival_plan_mut() {
                crate::static_lora::ensure_dev_factors_ready(be, df, oa)?;
                for s in &oa.sites_by_block[i] {
                    if s.span_start >= op_start
                        && s.span_end <= op_end
                        && oa.op_merged_gen[s.site_idx] != cur_gen
                    {
                        unsafe {
                            crate::static_lora::merge_site_in_place_on_gpu(
                                be,
                                ws,
                                df,
                                b_ptr,
                                &s.checkpoint_prefix,
                                &s.spec,
                                &s.factors,
                                compute_stream,
                            )?;
                        }
                        oa.op_merged_gen[s.site_idx] = cur_gen;
                    }
                }
            }
        }
        Ok(())
    }

    fn merge_on_arrival_row_tile(
        &mut self,
        w_base_addr: *const c_void,
        row_start: usize,
        row_count: usize,
        staged_i8_scales_row_start: *mut f32,
        compute_stream: *mut c_void,
    ) -> Result<()> {
        if !self.static_lora.as_ref().is_some_and(|c| c.has_on_arrival()) {
            return Ok(());
        }
        let Some((i, rel, _, _)) = self.op_at(w_base_addr) else {
            return Ok(());
        };
        let Some(small) = self.by_op.as_ref().map(|op| op.small) else {
            return Ok(());
        };
        let row_bytes_opt = {
            let ctrl = self.static_lora.as_ref().unwrap();
            ctrl.sites_for_block_matching_weight_off(i, rel)
                .map(|s| match s.spec.encoding {
                    crate::LinearEncoding::Int8ConvRot { .. } => s.spec.in_features,
                    crate::LinearEncoding::Dense {
                        dtype: dinkster_hal::DType::BF16,
                        ..
                    } => s.spec.in_features * 2,
                    _ => 0,
                })
        };
        let Some(row_bytes) = row_bytes_opt.filter(|&rb| rb > 0) else {
            return Ok(());
        };
        let tile_from = rel + row_start * row_bytes;
        let tile_to = tile_from + row_count * row_bytes;
        let mut kept_refreshes: Vec<(usize, usize)> = Vec::new();
        if let Some(op) = self.by_op.as_ref() {
            for p in (tile_from / small)..tile_to.div_ceil(small) {
                if op.kept[i][p] {
                    let a = (p * small).max(tile_from);
                    let b = ((p + 1) * small).min(tile_to);
                    if a < b {
                        kept_refreshes.push((a, b));
                    }
                }
            }
        }
        for (from, to) in kept_refreshes {
            self.load_from_host_on_stream(i, from, to, compute_stream)?;
        }
        let b_ptr = self.block_ptr(i) as *mut u8;
        let custom_sc = (!staged_i8_scales_row_start.is_null()).then_some(staged_i8_scales_row_start);
        if let Some(ctrl) = self.static_lora.as_mut() {
            if let Some((be, ws, df, oa)) = ctrl.on_arrival_plan_mut() {
                crate::static_lora::ensure_dev_factors_ready(be, df, oa)?;
                for s in &oa.sites_by_block[i] {
                    if s.spec.weight_offset() == Some(rel) {
                        unsafe {
                            crate::static_lora::merge_rows_in_place_on_gpu(
                                be,
                                ws,
                                df,
                                b_ptr,
                                &s.checkpoint_prefix,
                                &s.spec,
                                row_start,
                                row_count,
                                custom_sc,
                                &s.factors,
                                compute_stream,
                            )?;
                        }
                        break;
                    }
                }
            }
        }
        Ok(())
    }

    fn finish_on_arrival_row_tiled_op(&mut self, w_base_addr: *const c_void) {
        if !self.static_lora.as_ref().is_some_and(|c| c.has_on_arrival()) {
            return;
        }
        let Some((i, rel, op_start, op_end)) = self.op_at(w_base_addr) else {
            return;
        };
        let matched = self
            .static_lora
            .as_ref()
            .and_then(|c| c.sites_for_block_matching_weight_off(i, rel))
            .is_some();
        if !matched {
            return;
        }
        if let Some(op) = self.by_op.as_mut() {
            let small = op.small;
            for p in (op_start / small)..op_end.div_ceil(small) {
                if !op.kept[i][p] {
                    let rp = (op.first[i] + p) % op.ring_pages;
                    if op.content[rp] == Some((i as u32, p as u32)) && op.claim[rp] <= op.consumed {
                        op.content[rp] = None;
                    }
                }
            }
        }
    }

    /// Makes the `MergedHost` merge again in the blocks that were given back with it in them,
    /// which the checkpoint gives back without it. Runs before the host copies are read: before
    /// the arena is placed and before a pass.
    fn remake_lost_merges(&mut self) -> Result<()> {
        let lost = self.host.merge_lost_blocks();
        let restore = self.restore_pending();
        if lost.is_empty() && !restore {
            return Ok(());
        }
        let Some(mut ctrl) = self.static_lora.take() else {
            bail!("merged weight blocks were given back and nothing is left to merge them again from");
        };
        let mut active = None;
        let res = match ctrl.merged_host_source().cloned() {
            Some(source) => source.verify().and_then(|()| {
                // A failed adapter change may also have overwritten resident blocks.
                let only = (!restore).then(|| lost.iter().copied().collect());
                ctrl.write_merged_host(source, only.as_ref(), |updates, dirty| {
                    self.apply_block_byte_updates(&mut active, updates, dirty)
                })
            }),
            None => Err(anyhow::anyhow!(
                "merged weight blocks were given back and what they were merged from was not kept"
            )),
        };
        self.static_lora = Some(ctrl);
        res?;
        self.host.clear_merge_lost(&lost);
        if restore {
            self.finish_host_merge();
        }
        Ok(())
    }

    pub(crate) fn finish_host_merge(&self) {
        let dirty = self.static_lora.as_ref().is_some_and(|c| c.has_merged_host_dirty());
        if dirty {
            self.host.clear_merge_lost(&self.host.merge_lost_blocks());
        } else {
            self.host.clear_dirty_host_mutations();
        }
        self.host.set_merges_can_be_made_again(dirty);
    }

    fn begin_host_merge(&mut self) -> Result<SharedHostActiveGuard> {
        self.backend.sync_all()?;
        // A buffer a stream has yet to read is kept by the host and would be copied
        // before it is written. One whose stream cannot be waited for still is.
        self.host.release_sources_run();
        if Arc::strong_count(&self.host) > 1 {
            let forked = self.host.fork_independent()?;
            self.host.note_arena_detach();
            // The weights left behind stay listed for the next model that opens the same
            // checkpoint. With no arena reading them they give up their copies now: the
            // fork then owns its buffers alone and is written in place, where otherwise
            // every merged block would be copied and the model held on the host twice.
            self.host.drop_copies_when_unread();
            forked.attach_backend(&self.backend);
            forked.note_arena_attach();
            self.host = forked;
            self.publish_gpu_resident_prefixes();
        }
        Ok(self.host.enter_active())
    }

    /// Keep the private host copy active across matrix writes. DMA must finish before
    /// the caller reuses the transfer buffer for the next matrix.
    pub(crate) fn apply_block_byte_updates(
        &mut self,
        active: &mut Option<SharedHostActiveGuard>,
        updates: &[(usize, usize, &[u8])],
        dirty: bool,
    ) -> Result<()> {
        if active.is_none() {
            *active = Some(self.begin_host_merge()?);
        }
        self.read_awaited_blocks()?;
        self.host.apply_host_byte_updates(updates, dirty)?;
        let dma = self.backend.dma_stream();
        let mut any_dev = false;
        for (i, off, data) in updates {
            let (i, off) = (*i, *off);
            let end = (off + data.len()).min(self.dev[i].1);
            if off >= end {
                continue;
            }
            let slice = &data[..end - off];
            if !self.parked {
                if let Some(op) = self.by_op.as_mut() {
                    let small = op.small;
                    for pg in (off / small)..end.div_ceil(small) {
                        if op.kept[i][pg] {
                            let a = off.max(pg * small);
                            let b = end.min((pg + 1) * small);
                            if a < b {
                                self.range.copy_from_host(
                                    self.dev[i].0 + a,
                                    &slice[a - off..b - off],
                                    dma,
                                    false,
                                )?;
                                any_dev = true;
                            }
                        }
                    }
                } else if off < self.prefix[i] {
                    let dev_end = end.min(self.prefix[i]);
                    self.range.copy_from_host(
                        self.dev[i].0 + off,
                        &slice[..dev_end - off],
                        dma,
                        false,
                    )?;
                    any_dev = true;
                }
            }
        }
        if let Some(op) = self.by_op.as_mut() {
            op.content.fill(None);
            op.tape_ok = false;
            op.ahead = 0;
            op.next_gen = op.next_gen.wrapping_add(1);
        }
        self.prefetched = false;
        if any_dev {
            self.backend.sync_dma()?;
        }
        Ok(())
    }

    /// Marks block `i`'s work as queued on `compute_stream` and, after a streamed block,
    /// starts loading the next tail.
    pub(crate) fn done(&mut self, i: usize, compute_stream: *mut c_void) -> Result<()> {
        if self.by_op.is_some() {
            if i + 1 == self.dev.len() && self.pass_open {
                let mut op = self.by_op.take().unwrap();
                let res = self.op_end_pass(&mut op, compute_stream);
                self.by_op = Some(op);
                res?;
            }
        } else if self.tail_pages[i] > 0 {
            self.compute_done[i].record(compute_stream)?;
            let k = self.stream_idx[i];
            // Do not repack a missing block speculatively for a future pass, and do not
            // read the first tail ahead where the next pass copies it at `acquire`.
            let first = self.streamed[0];
            let repacks = self.stages_blocks() && self.host_start(first) > self.prefix[first];
            if k + 1 < self.streamed.len() || !(repacks || self.first_tail_waits_for_acquire()) {
                self.queue_streamed(k + 1)?;
            }
        }
        if i + 1 == self.dev.len() && self.pass_open {
            self.pass_open = false;
            let needed = self.backend.vmm_transient_bytes();
            self.transient = Some(self.transient.map_or(needed, |t| t.max(needed)));
            if let Some(t) = self.trace {
                self.backend.sync_all()?;
                let streamed: usize = self
                    .streamed
                    .iter()
                    .map(|&b| self.dev[b].1.saturating_sub(self.prefix[b]))
                    .sum();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                let rate = self.link_rate.unwrap_or(0.0) / 1073741824.0;
                eprintln!(
                    "weight arena pass: pool has {} MiB free; {} MiB resident, ring {} MiB, held {} MiB, transient {} MiB; {} MiB streamed, pass {:.0} ms, link alone would take {:.0} ms at {:.1} GiB/s",
                    self.backend.free_device_bytes() >> 20,
                    self.prefix.iter().sum::<usize>() >> 20,
                    self.ring.as_ref().map_or(0, |r| r.len_bytes()) >> 20,
                    self.held_bytes() >> 20,
                    needed >> 20,
                    streamed >> 20,
                    ms,
                    if rate > 0.0 { streamed as f64 / 1073741824.0 / rate * 1e3 } else { 0.0 },
                    rate
                );
                if let Some(op) = self.by_op.as_ref() {
                    let (ahead, late) = (self.copied_ahead.get(), self.copied_late.get());
                    eprintln!(
                        "weight arena pass by operation: {} MiB copied before the operation that reads them was announced, {} MiB when it was; the pass {} the last one's order; ring {} bytes, context growth {} bytes",
                        (ahead - self.traced_copies.0) >> 20,
                        (late - self.traced_copies.1) >> 20,
                        if op.tape_ok { "followed" } else { "did not follow" },
                        op.ring_pages * op.small,
                        self.backend.context_growth_bytes()
                    );
                    self.traced_copies = (ahead, late);
                }
            }
        }
        Ok(())
    }
}

/// The staging buffers a pass reads the blocks it awaits through when it reads one block
/// ahead, and the read of the block it asks for next.
///
/// As for a placement that reads every block (`load_staged`), both buffers are page-locked
/// and the next block is read into one while the device copies the current block from the
/// other. Here the device computes on the blocks before meanwhile as well.
struct ReadAhead {
    caches: Arc<[StagingCache; 2]>,
    /// The size both buffers are made with, that of the largest block to read: neither
    /// is made again, and so let go of, for a block of another size.
    room: usize,
    /// The buffer the next read goes into: the one the device is not copying from.
    free: usize,
    next: Option<AwaitedRead>,
}

/// The read of an awaited block's first `to` bytes into staging buffer `cache`.
struct AwaitedRead {
    block: usize,
    to: usize,
    cache: usize,
    read: std::thread::JoinHandle<Result<Vec<HostSliceHandle>>>,
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        // The read writes into its buffer until it returns.
        if let Some(unasked) = self.next.take() {
            let _ = unasked.read.join();
        }
    }
}

#[cfg(test)]
thread_local! {
    static WEIGHT_WAIT_FAILS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn wait_for_weights(backend: &CudaBackend) -> Result<()> {
    #[cfg(test)]
    if WEIGHT_WAIT_FAILS.get() {
        bail!("queued weight work did not finish");
    }
    backend.sync_all()
}

impl Drop for WeightArena {
    fn drop(&mut self) {
        // A pass queues prefetches onto `dma_stream` after its last block (`queue_streamed`
        // and `op_copy_ahead`), and `self.range` aliases `self.ring`. Drain both streams and
        // unmap ring aliases before `range`, `host`, and `ring` drop. The host then lets go
        // of the buffers it kept for this backend's streams; after a wait that failed it
        // keeps them.
        self.read_ahead = None;
        let needs_wait = !self.parked
            || self.pass_open
            || self.prefetched
            || self.ring.is_some()
            || self.range.mapped_bytes() != 0;
        if needs_wait && wait_for_weights(&self.backend).is_err() {
            self.range.retain_after_failed_wait(self.ring.take());
            std::mem::forget(self.static_lora.take());
            std::mem::forget(self.staged.get_mut().unwrap().take());
            self.host.note_arena_detach();
            return;
        }
        self.host.release_sources_run_on(&self.backend);
        self.host.note_arena_detach();
        self.clear_ring();
    }
}

#[test]
fn unresolved_weight_wait_keeps_mappings_through_drop() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count_for(dinkster_hal::BackendKind::Cuda) == 0 {
        return Ok(());
    }
    // The failed teardown intentionally keeps memory until process exit. Isolate it
    // so other tests on this device start with their normal pool and budget.
    const CHILD: &str = "DK_TEST_UNRESOLVED_WEIGHT_WAIT";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe()?)
            .arg("unresolved_weight_wait_keeps_mappings_through_drop")
            .env(CHILD, "1")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cuda, 0, 1 << 30)?;
    let gran = be.vmm_granularity();
    for persistent in [false, true] {
        let before = be.allocated_vram_bytes();
        let weights = ResidentWeights::alloc(&be, gran)?;
        let mut arena = WeightArena::reserve(&be, &[2 * gran], &[2 * gran])?;
        arena.range.map(0, gran)?;
        let ring = VmmRing::alloc(&be, gran, gran)?;
        arena.range.map_ring_pages(gran, &ring, 0, 1)?;
        arena.ring = Some(ring);
        arena.parked = false;
        let mapped = be.allocated_vram_bytes();
        assert_eq!(mapped, before + 3 * gran);
        WEIGHT_WAIT_FAILS.set(true);
        assert!(weights.park().is_err());
        assert!(arena.reclaim(gran, false).is_err());
        assert!(arena.give_way().is_err());
        assert_eq!(be.allocated_vram_bytes(), mapped);
        let calls = be.pool().stats().driver_calls;
        WEIGHT_WAIT_FAILS.set(persistent);
        drop(weights);
        assert_eq!(
            be.allocated_vram_bytes(),
            if persistent { mapped } else { mapped - gran }
        );
        drop(arena);
        if persistent {
            // Aliases have no byte charge; unmapping one still calls the driver.
            assert_eq!(be.pool().stats().driver_calls, calls);
            assert_eq!(be.allocated_vram_bytes(), mapped);
        } else {
            assert_eq!(be.allocated_vram_bytes(), before);
        }
    }
    let weak = Arc::downgrade(&be);
    drop(be);
    assert!(weak.upgrade().is_some());
    Ok(())
}

#[test]
fn one_block_of_device_space_needs_only_one_pack_per_block() -> Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let _device = dinkster_hal::device_test_guard();
    if CudaBackend::device_count() == 0 {
        return Ok(());
    }
    let be = CudaBackend::new(2 << 30)?;
    if be.kind() != dinkster_hal::BackendKind::Cuda {
        return Ok(());
    }
    // No host memory to spare: every pass packs each block from its source again.
    be.require_host_grants();
    let pool = HostRamPool::global();
    pool.set_explicit_cap_bytes(Some(pool.held_bytes().max(1)));
    let block = 64 << 20;
    let caps = [block; 4];
    let mut arena = WeightArena::reserve(&be, &caps, &caps)?;
    let packs = Arc::new(AtomicUsize::new(0));
    let count = packs.clone();
    arena.host.set_adapter_repacker(Box::new(move |i, writer| {
        count.fetch_add(1, Ordering::Relaxed);
        writer.alloc_aligned_slice(block).1.fill(i as u8 + 1);
        Ok(())
    }));
    for i in 0..caps.len() {
        arena.set_known_packed_len(i, block);
        arena.set_block_ops(i, vec![(2 << 20, 32 << 20, false), (32 << 20, block, false)]);
    }
    assert!(!arena.plan(block)?.by_op);
    assert!(arena.plan(block - 1)?.by_op);
    arena.resume(block)?;
    assert!(!arena.pages_by_op());
    arena.begin_pass()?;
    for i in 0..caps.len() {
        let ptr = arena.acquire(i, be.compute_stream())?;
        be.sync_compute()?;
        let mut back = [0u8; 1];
        unsafe { be.d2h_copy_sync(&mut back, ptr)? };
        assert_eq!(back, [i as u8 + 1]);
        arena.done(i, be.compute_stream())?;
    }
    arena.end_pass();
    assert_eq!(packs.load(Ordering::Relaxed), caps.len());
    arena.park()?;
    packs.store(0, Ordering::Relaxed);
    arena.resume(block - 1)?;
    assert!(arena.pages_by_op());
    assert_eq!(packs.load(Ordering::Relaxed), 0);
    for pass in 1..=2 {
        arena.begin_pass()?;
        for i in 0..caps.len() {
            let ptr = arena.acquire(i, be.compute_stream())?;
            for offset in [0, 2 << 20, 32 << 20] {
                let addr = ptr.wrapping_byte_add(offset);
                if offset != 0 {
                    arena.bring_in(addr, None, be.compute_stream())?;
                }
                be.sync_compute()?;
                let mut back = [0u8; 1];
                unsafe { be.d2h_copy_sync(&mut back, addr)? };
                assert_eq!(back, [i as u8 + 1]);
            }
            arena.done(i, be.compute_stream())?;
        }
        arena.end_pass();
        assert_eq!(packs.load(Ordering::Relaxed), pass * caps.len());
    }
    pool.set_explicit_cap_bytes(None);
    Ok(())
}

/// Takes the device's memory for another user of it, in allocations no holder can be asked
/// for, until the device grants `leave` bytes more and nothing beyond them.
///
/// What a device reports free is not what it grants: it keeps back some of it, and more
/// of it the more a desktop or another process holds there. So `leave` bytes are held
/// while everything else the device grants is taken, down to the smallest allocation it
/// refuses, and are then given back.
#[cfg(test)]
fn take_device_memory_but(
    other: &Arc<CudaBackend>,
    leave: usize,
) -> Result<Vec<dinkster_hal::VmmAllocation>> {
    use dinkster_hal::{DeviceMemoryRefused, VmmAllocation};
    let gran = other.vmm_granularity();
    let left = if leave > 0 { Some(VmmAllocation::alloc(other, leave)?) } else { None };
    let mut taken = Vec::new();
    let mut most = 1usize << 30;
    loop {
        let ask = (other.free_device_bytes() / gran * gran).min(most);
        if ask == 0 {
            break;
        }
        match VmmAllocation::alloc(other, ask) {
            Ok(granted) => taken.push(granted),
            Err(refused) if refused.is::<DeviceMemoryRefused>() => most = ask / 2 / gran * gran,
            Err(error) => return Err(error),
        }
    }
    drop(left);
    Ok(taken)
}

/// Sets the device layer's quota of page-locked host memory until dropped, and then puts
/// back what the caller's environment had for it, or nothing where it had nothing. A test
/// that sets it holds the device guard.
#[cfg(test)]
pub(crate) struct PageLockQuota {
    callers: Option<std::ffi::OsString>,
}

#[cfg(test)]
impl PageLockQuota {
    const VARIABLE: &'static str = "DK_MAX_PINNED_HOST_MIB";

    pub(crate) fn of_mib(mib: usize) -> Self {
        let callers = std::env::var_os(Self::VARIABLE);
        std::env::set_var(Self::VARIABLE, mib.to_string());
        Self { callers }
    }

    /// A quota under which every request to page-lock one of a test's buffers is refused:
    /// less than any of them.
    fn refusing_every_lock() -> Self {
        Self::of_mib(1)
    }
}

#[cfg(test)]
impl Drop for PageLockQuota {
    fn drop(&mut self) {
        match &self.callers {
            Some(quota) => std::env::set_var(Self::VARIABLE, quota),
            None => std::env::remove_var(Self::VARIABLE),
        }
    }
}

#[test]
fn a_test_s_quota_of_page_locked_memory_gives_way_to_the_one_before_it() {
    let _device = dinkster_hal::device_test_guard();
    let now = || std::env::var_os(PageLockQuota::VARIABLE);
    let callers = now();
    let refusing = PageLockQuota::refusing_every_lock();
    assert_eq!(now(), Some("1".into()));
    let wider = PageLockQuota::of_mib(7);
    assert_eq!(now(), Some("7".into()));
    drop(wider);
    assert_eq!(now(), Some("1".into()));
    drop(refusing);
    assert_eq!(now(), callers);
}

/// Blocks with no host copies, for tests that count reads: every byte the device holds of
/// them was read from the block's source, which counts how often each block is read and
/// can be made to fail for block 1.
#[cfg(test)]
struct SourcedBlocks {
    be: Arc<CudaBackend>,
    arena: WeightArena,
    caps: Vec<usize>,
    reads: Arc<Vec<std::sync::atomic::AtomicUsize>>,
    source_fails: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(test)]
impl SourcedBlocks {
    const BLOCK: usize = 64 << 20;
    const BLOCKS: usize = 8;
    const TOTAL: usize = Self::BLOCKS * Self::BLOCK;

    /// Eight blocks of 64 MiB. `None` without a CUDA device.
    fn new() -> Result<Option<Self>> {
        Self::of(&[Self::BLOCK; Self::BLOCKS])
    }

    /// Blocks of `caps` bytes each. `None` without a CUDA device.
    fn of(caps: &[usize]) -> Result<Option<Self>> {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        if CudaBackend::device_count() == 0 {
            return Ok(None);
        }
        let be = CudaBackend::new(usize::MAX)?;
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return Ok(None);
        }
        be.require_host_grants();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(Some(pool.held_bytes().max(1)));
        let caps = caps.to_vec();
        let mut arena = WeightArena::reserve(&be, &caps, &caps)?;
        let reads: Arc<Vec<AtomicUsize>> =
            Arc::new(caps.iter().map(|_| AtomicUsize::new(0)).collect());
        let source_fails = Arc::new(AtomicBool::new(false));
        let (count, fails, lens) = (reads.clone(), source_fails.clone(), caps.clone());
        arena.host.set_adapter_repacker(Box::new(move |i, writer| {
            count[i].fetch_add(1, Ordering::Relaxed);
            if i == 1 && fails.load(Ordering::Relaxed) {
                bail!("the source of block 1 is gone");
            }
            let halves = writer.alloc_aligned_slice(lens[i]).1;
            let (first, last) = halves.split_at_mut(lens[i] / 2);
            first.fill(i as u8 + 1);
            last.fill(i as u8 + 0x81);
            Ok(())
        }));
        for (i, &cap) in caps.iter().enumerate() {
            arena.set_known_packed_len(i, cap);
        }
        Ok(Some(Self { be, arena, caps, reads, source_fails }))
    }

    /// How often each block was read from its source since this was last asked.
    fn reads(&self) -> Vec<usize> {
        self.reads
            .iter()
            .map(|r| r.swap(0, std::sync::atomic::Ordering::Relaxed))
            .collect()
    }

    fn resident(&self) -> Vec<bool> {
        (0..self.caps.len()).map(|i| self.arena.is_resident(i)).collect()
    }

    /// Checks that block `i`, read at `ptr`, holds its own bytes at both ends.
    fn holds_its_bytes(&self, i: usize, ptr: *const c_void) -> Result<()> {
        for (offset, want) in [(0, i as u8 + 1), (self.caps[i] - 1, i as u8 + 0x81)] {
            let mut back = [0u8; 1];
            unsafe { self.be.d2h_copy_sync(&mut back, ptr.wrapping_byte_add(offset))? };
            assert_eq!(back, [want], "block {i} at {offset}");
        }
        Ok(())
    }

    /// Runs a pass in which every block, resident or streamed, holds its own bytes.
    fn run_pass(&mut self) -> Result<()> {
        self.arena.begin_pass()?;
        for i in 0..self.caps.len() {
            let ptr = self.arena.acquire(i, self.be.compute_stream())?;
            self.be.sync_compute()?;
            self.holds_its_bytes(i, ptr)?;
            self.arena.done(i, self.be.compute_stream())?;
        }
        self.arena.end_pass();
        Ok(())
    }

    /// Runs a pass in which every block, resident or streamed, holds its own bytes from
    /// its first to its last.
    fn run_pass_reading_every_byte(&mut self) -> Result<()> {
        let mut back = vec![0u8; self.caps.iter().copied().max().unwrap_or(0)];
        self.arena.begin_pass()?;
        for i in 0..self.caps.len() {
            let ptr = self.arena.acquire(i, self.be.compute_stream())?;
            self.be.sync_compute()?;
            let back = &mut back[..self.caps[i]];
            unsafe { self.be.d2h_copy_sync(back, ptr)? };
            let (first, last) = back.split_at(self.caps[i] / 2);
            assert!(
                first.iter().all(|&b| b == i as u8 + 1),
                "block {i}, first half"
            );
            assert!(
                last.iter().all(|&b| b == i as u8 + 0x81),
                "block {i}, last half"
            );
            self.arena.done(i, self.be.compute_stream())?;
        }
        self.arena.end_pass();
        Ok(())
    }
}

#[cfg(test)]
impl Drop for SourcedBlocks {
    fn drop(&mut self) {
        HostRamPool::global().set_explicit_cap_bytes(None);
    }
}

/// A model comes back to a device that has less memory than the model was told, as when
/// another holder's memory is not yet the device's to give, and later grows the same way.
/// The device refuses each placement part way. Every block still reaches the device with
/// its own bytes and is read from its source once: the refused placement read nothing, and
/// the refused growth left the blocks that were resident where they were. A source that
/// fails is not a refusal: the model's caller gets that error, and nothing is tried again.
#[test]
fn a_placement_the_device_refuses_part_way_reads_no_block_twice() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let (block, blocks) = (SourcedBlocks::BLOCK, SourcedBlocks::BLOCKS);
    let total = SourcedBlocks::TOTAL;

    // Another user of the device leaves room for five and a half blocks.
    let other = CudaBackend::new(usize::MAX)?;
    let taken = take_device_memory_but(&other, 5 * block + block / 2)?;
    model.arena.resume(total)?;
    let resident = model.resident();
    let stayed = resident.iter().filter(|&&r| r).count();
    assert!(stayed > 0 && stayed < blocks, "{stayed} blocks are resident");
    assert_eq!(model.reads(), resident.iter().map(|&r| r as usize).collect::<Vec<_>>());
    model.run_pass()?;
    model.reads();

    // The other user gives back room for two more blocks, and the model is told it may
    // have the device whole.
    drop(taken);
    let taken = take_device_memory_but(&other, 2 * block + block / 2)?;
    model.arena.grow_to(total)?;
    let grown = model.resident();
    let now = grown.iter().filter(|&&r| r).count();
    assert!(now > stayed && now < blocks, "{now} blocks are resident after {stayed}");
    let newly: Vec<usize> = (0..blocks).map(|i| (grown[i] && !resident[i]) as usize).collect();
    assert_eq!(model.reads(), newly);
    model.run_pass()?;

    // A source that fails is no refusal by the device.
    model.arena.park()?;
    model.reads();
    model.source_fails.store(true, std::sync::atomic::Ordering::Relaxed);
    let room = (now + 2) * block;
    let error = model.arena.resume(room).unwrap_err();
    assert!(format!("{error:#}").contains("the source of block 1 is gone"), "{error:#}");
    assert!(model.arena.is_parked() && model.arena.held_bytes() == 0);
    assert!(model.reads().iter().all(|&r| r <= 1));
    model.source_fails.store(false, std::sync::atomic::Ordering::Relaxed);
    model.arena.resume(room)?;
    model.run_pass()?;
    drop(taken);
    Ok(())
}

/// A model under host grants whose host copies the device layer refuses to page-lock
/// streams the blocks that follow its resident ones from those copies as they are, which
/// the device copies while the thread that queues the copy waits. The first of those
/// copies is made when its block is asked for, once the
/// resident blocks before it are queued, and not ahead of the next pass, where nothing would
/// run beside it. Every byte of every block is its own in pass after pass: while the host
/// keeps no copy and each streamed block is read from its source once a pass, once the host
/// keeps the copies and nothing is read again, and after the model is parked and comes back,
/// comes back into less memory, and grows. Passes with nothing changed between them leave
/// the placement as it is.
#[test]
fn the_first_tail_in_pageable_memory_is_copied_when_its_block_is_asked_for() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let _pageable = PageLockQuota::refusing_every_lock();
    let (block, blocks) = (SourcedBlocks::BLOCK, SourcedBlocks::BLOCKS);
    let total = SourcedBlocks::TOTAL;
    // Two passes with nothing changed between them: every byte, and the same placement.
    let two_passes = |model: &mut SourcedBlocks| -> Result<()> {
        let placed = model.arena.epoch();
        model.run_pass_reading_every_byte()?;
        model.run_pass_reading_every_byte()?;
        assert_eq!(model.arena.epoch(), placed);
        Ok(())
    };

    // Five blocks and a ring of two blocks' size, with half a block to spare while placing.
    let room = 7 * block;
    let other = CudaBackend::new(usize::MAX)?;
    let taken = take_device_memory_but(&other, room + block / 2)?;
    model.arena.resume(room)?;
    assert_eq!(
        model.resident(),
        [true, true, true, true, true, false, false, false]
    );
    model.reads();
    let placed = model.arena.epoch();

    // The host keeps no copy: each streamed block is read from its source once a pass.
    for _ in 0..2 {
        model.run_pass_reading_every_byte()?;
        assert_eq!(model.reads(), [0, 0, 0, 0, 0, 1, 1, 1]);
        assert!(!model.arena.prefetched);
    }

    // The host keeps what it reads from here on, in memory that every pass asks to have
    // page-locked and that stays as it is. The first streamed block is not copied ahead of
    // the next pass, and nothing is read again.
    HostRamPool::global().set_explicit_cap_bytes(None);
    model.run_pass_reading_every_byte()?;
    assert_eq!(model.reads(), [0, 0, 0, 0, 0, 1, 1, 1]);
    assert!(model.arena.host.holds_range(5, 0, block));
    assert!(!model.arena.host.holds_range_registered(5, 0, block));
    assert!(!model.arena.prefetched);
    for _ in 0..3 {
        model.run_pass_reading_every_byte()?;
        assert_eq!(model.reads(), [0; 8]);
        assert!(!model.arena.host.holds_range_registered(5, 0, block));
        assert!(!model.arena.prefetched);
    }
    assert_eq!(model.arena.epoch(), placed);

    // Parked and back into the same memory.
    model.arena.park()?;
    model.arena.resume(room)?;
    let back = model.resident().iter().filter(|&&r| r).count();
    assert!(back > 0 && back < blocks, "{back} blocks are resident");
    two_passes(&mut model)?;

    // Parked and back into less: the device refuses the placement part way.
    model.arena.park()?;
    drop(taken);
    let taken = take_device_memory_but(&other, 5 * block + block / 2)?;
    model.arena.resume(total)?;
    let stayed = model.resident().iter().filter(|&&r| r).count();
    assert!(
        stayed > 0 && stayed < blocks,
        "{stayed} blocks are resident"
    );
    two_passes(&mut model)?;

    // The other user gives back room for two more blocks.
    drop(taken);
    let taken = take_device_memory_but(&other, 2 * block + block / 2)?;
    model.arena.grow_to(total)?;
    let now = model.resident().iter().filter(|&&r| r).count();
    assert!(now > stayed, "{now} blocks are resident after {stayed}");
    two_passes(&mut model)?;
    drop(taken);
    Ok(())
}

/// A pass of a model under host grants that has streamed a pass already in its stage turn
/// page-locks the host copies it holds of the blocks it streams, where they are. The
/// device then copies them without the thread that queues the copy, so the first is copied
/// ahead of the next pass again. The first pass of a stage turn locks nothing, whatever
/// the host holds, and leaves locked what is locked. Nothing is read from a source in
/// either, and every byte of every block is its own.
#[test]
fn a_pass_page_locks_the_host_copies_of_the_blocks_it_streams() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let block = SourcedBlocks::BLOCK;
    // Five blocks and a ring of two blocks' size, with half a block to spare while placing.
    let room = 7 * block;
    let other = CudaBackend::new(usize::MAX)?;
    let taken = take_device_memory_but(&other, room + block / 2)?;
    model.arena.resume(room)?;
    assert_eq!(
        model.resident(),
        [true, true, true, true, true, false, false, false]
    );
    model.reads();
    let locked = |model: &SourcedBlocks| -> Vec<bool> {
        (5..8).map(|i| model.arena.host.holds_range_registered(i, 0, block)).collect()
    };

    // The host keeps what this pass reads. The pass began with nothing to lock.
    HostRamPool::global().set_explicit_cap_bytes(None);
    model.run_pass_reading_every_byte()?;
    assert_eq!(model.reads(), [0, 0, 0, 0, 0, 1, 1, 1]);
    assert!((5..8).all(|i| model.arena.host.holds_range(i, 0, block)));
    assert_eq!(locked(&model), [false; 3]);
    assert!(!model.arena.prefetched);

    // Another stage has run meanwhile: this pass is the first of a turn, and streams from
    // the copies as they are.
    let placed = model.arena.epoch();
    model.arena.begin_stage_turn();
    model.run_pass_reading_every_byte()?;
    assert_eq!(model.reads(), [0; 8]);
    assert_eq!(locked(&model), [false; 3]);
    assert!(!model.arena.prefetched);

    // The passes that follow in the turn lock those copies and read nothing. The copies
    // stay locked in the first pass of the turn after it.
    for turn in [false, false, true, false] {
        if turn {
            model.arena.begin_stage_turn();
        }
        model.run_pass_reading_every_byte()?;
        assert_eq!(model.reads(), [0; 8]);
        assert_eq!(locked(&model), [true; 3]);
        assert!(model.arena.prefetched);
    }
    assert_eq!(model.arena.epoch(), placed);
    drop(taken);
    Ok(())
}

/// A model under host grants whose host copies the device layer refuses to page-lock
/// streams its operations from those copies as they are, which the device copies while the
/// thread that queues the copy waits. Once a pass has shown the order, the copies for later
/// operations are made after the caller has queued the work of the operation it announced,
/// and they leave that operation's pages alone: when an announcement returns, the pages of
/// the operation announced before it are still in the ring, so no copy was queued behind
/// work the caller had only just queued. Nothing is copied after the operation that reads
/// it was announced. Both hold when operations are read again within a block, and in the
/// pass after one that stopped part way. Every operation's bytes are its own in every pass,
/// read by work queued behind its announcement and compared once the pass is over, also
/// while the order is new, and once the copies are page-locked after all.
#[test]
fn copies_that_hold_their_caller_wait_until_the_announced_operation_is_queued() -> Result<()> {
    use dinkster_hal::VmmAllocation;

    const OP: usize = SourcedBlocks::BLOCK / 4;

    fn ring_holds(arena: &WeightArena, i: usize, from: usize, to: usize) -> bool {
        let op = arena.by_op.as_ref().unwrap();
        (from / op.small..to.div_ceil(op.small))
            .all(|p| op.content[(op.first[i] + p) % op.ring_pages] == Some((i as u32, p as u32)))
    }

    /// Announces the operations of each block in `order`, `stop_after` of them when the
    /// pass is to stop part way, and queues behind each the work that reads all of it.
    /// Returns how many announcements returned with the pages of the operation announced
    /// before them in the ring, and how many without.
    fn pass(
        model: &mut SourcedBlocks,
        read: &VmmAllocation,
        order: &[usize],
        stop_after: Option<usize>,
    ) -> Result<(usize, usize)> {
        let block = SourcedBlocks::BLOCK;
        let stream = model.be.compute_stream();
        let mut announced: Vec<(usize, usize)> = Vec::new();
        let (mut still_there, mut written_over) = (0, 0);
        read.zero_async(stream)?;
        model.arena.begin_pass()?;
        'blocks: for i in 0..model.caps.len() {
            let ptr = model.arena.acquire(i, stream)?;
            for &k in order {
                if stop_after == Some(announced.len()) {
                    break 'blocks;
                }
                let at = ptr.wrapping_byte_add(k * OP);
                model.arena.bring_in(at, None, stream)?;
                if let Some(&(j, before)) = announced.last().filter(|&&last| last != (i, k)) {
                    if ring_holds(&model.arena, j, before * OP, (before + 1) * OP) {
                        still_there += 1;
                    } else {
                        written_over += 1;
                    }
                }
                unsafe {
                    dinkster_hal::d2d_copy_async(
                        read.ptr_offset(i * block + k * OP),
                        at,
                        OP,
                        stream,
                    )?
                };
                announced.push((i, k));
            }
            model.arena.done(i, stream)?;
        }
        model.arena.end_pass();
        model.be.sync_all()?;
        let mut back = vec![0u8; OP];
        for &(i, k) in &announced {
            unsafe {
                model
                    .be
                    .d2h_copy_sync(&mut back, read.ptr_offset(i * block + k * OP))?
            };
            let want = if k < 2 { i as u8 + 1 } else { i as u8 + 0x81 };
            assert!(
                back.iter().all(|&b| b == want),
                "operation {k} of block {i}"
            );
        }
        Ok((still_there, written_over))
    }

    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let pageable = PageLockQuota::refusing_every_lock();
    let (block, blocks) = (SourcedBlocks::BLOCK, SourcedBlocks::BLOCKS);
    for i in 0..blocks {
        let ops = (0..4).map(|k| (k * OP, (k + 1) * OP, false)).collect();
        model.arena.set_block_ops(i, ops);
    }
    // The host keeps what it reads, in memory that every pass asks to have page-locked and
    // that stays as it is.
    HostRamPool::global().set_explicit_cap_bytes(None);
    let read = VmmAllocation::alloc(&model.be, SourcedBlocks::TOTAL)?;
    // Room for three operations: a ring that holds the one being read, the one before it
    // and one more.
    model.arena.resume(3 * OP)?;
    assert!(model.arena.pages_by_op());
    {
        let op = model.arena.by_op.as_ref().unwrap();
        assert!(op.ring_pages * op.small >= 2 * OP);
    }
    // A pass that follows the order of the one before it: no announcement returns with the
    // pages of the operation before it written over, and nothing is copied late.
    let follows = |model: &mut SourcedBlocks, order: &[usize]| -> Result<()> {
        let late = model.arena.bytes_copied_late();
        let (still_there, written_over) = pass(model, &read, order, None)?;
        assert_eq!(written_over, 0, "of {}", still_there + written_over);
        assert!(still_there > 0);
        assert_eq!(model.arena.bytes_copied_late(), late);
        Ok(())
    };

    let in_order = [0usize, 1, 2, 3];
    pass(&mut model, &read, &in_order, None)?;
    pass(&mut model, &read, &in_order, None)?;
    for i in 0..blocks {
        assert!(model.arena.host.holds_range(i, 0, block));
        assert!(!model.arena.host.holds_range_registered(i, 0, block));
    }
    follows(&mut model, &in_order)?;
    follows(&mut model, &in_order)?;

    // Two operations of each block read in turn, as a layer pair run a tile of rows at a
    // time reads its weights.
    let in_turn = [0usize, 1, 2, 3, 2, 3];
    pass(&mut model, &read, &in_turn, None)?;
    follows(&mut model, &in_turn)?;
    follows(&mut model, &in_turn)?;

    // Another order, and the first one again.
    let other = [2usize, 0, 3, 1];
    pass(&mut model, &read, &other, None)?;
    pass(&mut model, &read, &other, None)?;
    pass(&mut model, &read, &in_order, None)?;
    follows(&mut model, &in_order)?;

    // A pass that stops in its second block: the next one starts with no order to follow.
    pass(&mut model, &read, &in_order, Some(6))?;
    pass(&mut model, &read, &in_order, None)?;
    follows(&mut model, &in_order)?;
    for i in 0..blocks {
        assert!(!model.arena.host.holds_range_registered(i, 0, block));
    }

    // Once the device layer page-locks them, a pass that is the first of a stage turn
    // leaves them as they are. The next pass locks every copy where it is, and every
    // operation's bytes are still its own.
    drop(pageable);
    model.arena.begin_stage_turn();
    pass(&mut model, &read, &in_order, None)?;
    for i in 0..blocks {
        assert!(!model.arena.host.holds_range_registered(i, 0, block));
    }
    for order in [&in_order[..], &in_turn[..], &in_order[..]] {
        pass(&mut model, &read, order, None)?;
        for i in 0..blocks {
            assert!(model.arena.host.holds_range_registered(i, 0, block));
        }
    }
    Ok(())
}

/// A placement that stops part way and is neither tried again nor parked, as when what is
/// resident cannot be saved to the host, leaves resident only the blocks that are mapped
/// whole. Here five blocks are resident and the device is all but full. One placement
/// shortens block 0 and stops while it maps the three blocks it was to make whole; another
/// unmaps block 0 and stops at the ring, after it has mapped the two blocks it was to make
/// whole. Either way those blocks were unmapped again and block 0 is not whole: none of
/// them reads as resident and a pass fails, the four blocks left alone still hold their
/// bytes, and the next placement reads block 0 alone.
#[test]
fn a_placement_that_stops_leaves_resident_only_blocks_that_are_mapped_whole() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let block = SourcedBlocks::BLOCK;
    let pages_in_block = block / model.arena.page;
    // Five blocks and a ring of two blocks' size, with half a block to spare while placing.
    let room = 7 * block;
    let other = CudaBackend::new(usize::MAX)?;
    let taken = take_device_memory_but(&other, room + block / 2)?;
    model.arena.resume(room)?;
    let before = [true, true, true, true, true, false, false, false];
    assert_eq!(model.resident(), before);
    model.run_pass()?;
    model.reads();

    // Ring pages each block's tail takes, and the ring's size in pages.
    let stops_mapping_a_block = ([1, 0, 0, 0, 0, 0, 0, 0], pages_in_block);
    let stops_at_the_ring =
        ([pages_in_block, 0, 0, 0, 0, 0, 0, pages_in_block], 2 * pages_in_block);
    for (tail_pages, ring_pages) in [stops_mapping_a_block, stops_at_the_ring] {
        // Less than a page is left for the placement to take.
        let spare = take_device_memory_but(&other, block / 8)?;
        let plan = Plan { tail_pages: tail_pages.to_vec(), ring_pages, by_op: false };
        assert!(model.arena.apply(plan, room).is_err());
        model.be.sync_all()?;
        assert_eq!(
            model.resident(),
            [false, true, true, true, true, false, false, false],
            "after a placement with tails of {tail_pages:?} pages"
        );
        for i in 1..5 {
            model.holds_its_bytes(i, model.arena.block_ptr(i))?;
        }
        assert!(model.arena.begin_pass().is_err());
        model.arena.end_pass();

        drop(spare);
        model.arena.grow_to(room)?;
        assert_eq!(model.resident(), before);
        assert_eq!(model.reads(), [1, 0, 0, 0, 0, 0, 0, 0]);
        model.run_pass()?;
        model.reads();
    }
    drop(taken);
    Ok(())
}

/// A model with blocks of unequal size and no host copies is asked for device memory
/// twice. The placement that fits the second, smaller memory best would bring back a block
/// that left at the first ask, which only a read from its source can do, and nothing is
/// read while memory is given back: that block stays away, the model still gives back
/// what it was asked for, and what the device holds stays where there is room for it.
#[test]
fn a_model_with_unequal_blocks_gives_back_device_memory_at_every_ask() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let mib = 1usize << 20;
    let caps = [16 * mib, 64 * mib, 64 * mib, 64 * mib, 40 * mib];
    let Some(mut model) = SourcedBlocks::of(&caps)? else {
        return Ok(());
    };
    model.arena.resume(caps.iter().sum())?;
    assert_eq!(model.resident(), [true; 5]);
    model.run_pass()?;
    model.reads();

    // With the first ask the three blocks from the third on leave.
    assert!(model.arena.reclaim(10 * mib, true)? >= 10 * mib);
    assert_eq!(model.resident(), [true, true, false, false, false]);
    // The best fit now would be the first block and the last, and the last has left.
    let held = model.arena.held_bytes();
    assert!(model.arena.reclaim(20 * mib, true)? >= 20 * mib);
    assert!(model.arena.held_bytes() <= held - 20 * mib);
    assert_eq!(model.resident(), [true, false, false, false, false]);
    assert_eq!(model.reads(), [0; 5]);
    model.run_pass()?;
    assert_eq!(model.reads(), [0, 1, 1, 1, 1]);

    // The third and the last block are on the device, and the best fit after an ask would
    // be the first two. Neither of those is read, and the third has room to stay.
    let ring_pages = 2 * (64 * mib / model.arena.page);
    let tail_pages: Vec<usize> = (0..caps.len())
        .map(|i| if i == 2 || i == 4 { 0 } else { model.arena.max_tail_pages(i) })
        .collect();
    let total: usize = caps.iter().sum();
    let placed = model.arena.apply(Plan { tail_pages, ring_pages, by_op: false }, total);
    assert!(placed.is_ok());
    model.be.sync_all()?;
    assert_eq!(model.resident(), [false, false, true, false, true]);
    model.reads();
    assert!(model.arena.reclaim(24 * mib, true)? >= 24 * mib);
    assert_eq!(model.resident(), [false, false, true, false, false]);
    assert_eq!(model.reads(), [0; 5]);
    model.run_pass()?;
    assert_eq!(model.reads(), [1, 1, 0, 1, 1]);
    Ok(())
}

/// The system reports that it has moved some of a model's device memory to shared memory,
/// as a WDDM device does. The model gives back that much and keeps its other blocks where
/// they are, without reading any; it reads the spill again and gives back what is left of
/// it, a bounded number of times. It says the spill is not gone, so that its caller takes
/// it off the device whole, when giving memory back does not lessen the spill.
#[test]
fn a_model_gives_back_what_spilled_and_keeps_the_rest_while_that_lessens_the_spill() -> Result<()> {
    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let (mib, total) = (1usize << 20, SourcedBlocks::TOTAL);
    // What the system reports each time it is asked, and how often it was; the last
    // reading stays.
    struct Spill(std::cell::RefCell<Vec<usize>>, std::cell::Cell<usize>);
    impl Spill {
        fn of(readings: &[usize]) -> Self {
            Self(std::cell::RefCell::new(readings.to_vec()), std::cell::Cell::new(0))
        }
        fn read(&self) -> usize {
            self.1.set(self.1.get() + 1);
            let mut left = self.0.borrow_mut();
            if left.len() > 1 { left.remove(0) } else { left[0] }
        }
    }
    let whole = |model: &mut SourcedBlocks| -> Result<usize> {
        model.arena.grow_to(total)?;
        assert_eq!(model.resident(), [true; 8]);
        model.reads();
        Ok(model.arena.held_bytes())
    };
    model.arena.resume(total)?;

    // One give-back ends the spill: the blocks that stay are not read.
    let held = whole(&mut model)?;
    let spill = Spill::of(&[40 * mib, 0]);
    assert!(model.arena.shrink_out_of_spill(0, &|| spill.read())?);
    assert_eq!(spill.1.get(), 2);
    assert!(model.arena.held_bytes() + 40 * mib <= held);
    let stayed = model.resident();
    let kept = stayed.iter().filter(|&&r| r).count();
    assert!(kept >= 4 && kept < 8, "{kept} blocks stayed");
    assert_eq!(model.reads(), [0; 8]);
    model.run_pass()?;
    assert_eq!(model.reads(), stayed.iter().map(|&r| !r as usize).collect::<Vec<_>>());

    // What is left of the spill after one give-back goes with the next, and the caller's
    // own ask is met by the first.
    let held = whole(&mut model)?;
    let spill = Spill::of(&[40 * mib, 24 * mib, 0]);
    assert!(model.arena.shrink_out_of_spill(100 * mib, &|| spill.read())?);
    assert_eq!(spill.1.get(), 3);
    assert!(model.arena.held_bytes() + 124 * mib <= held);
    assert!(!model.arena.is_parked() && model.resident().contains(&true));
    assert_eq!(model.reads(), [0; 8]);

    // The spill is gone by the time it is read: what the caller asked for is still given.
    let held = whole(&mut model)?;
    let spill = Spill::of(&[0]);
    assert!(model.arena.shrink_out_of_spill(100 * mib, &|| spill.read())?);
    assert_eq!(spill.1.get(), 1);
    assert!(model.arena.held_bytes() + 100 * mib <= held && !model.arena.is_parked());
    assert_eq!(model.reads(), [0; 8]);
    let held = whole(&mut model)?;
    assert!(model.arena.shrink_out_of_spill(0, &|| 0)?);
    assert_eq!(model.arena.held_bytes(), held);

    // Giving memory back does not lessen the spill: the model says so after the first.
    let held = whole(&mut model)?;
    let spill = Spill::of(&[40 * mib]);
    assert!(!model.arena.shrink_out_of_spill(0, &|| spill.read())?);
    assert_eq!(spill.1.get(), 2);
    let after_one = model.arena.held_bytes();
    assert!(after_one + 40 * mib <= held && !model.arena.is_parked());

    // A spill that lessens and never ends is followed only so far.
    whole(&mut model)?;
    let spill = Spill::of(&[40 * mib, 39 * mib, 38 * mib, 37 * mib, 36 * mib, 35 * mib]);
    assert!(!model.arena.shrink_out_of_spill(0, &|| spill.read())?);
    assert_eq!(spill.1.get(), 1 + SPILL_ROUNDS);
    assert!(!model.arena.is_parked());
    model.run_pass()?;
    Ok(())
}

/// A text encoder of fifty equal blocks came back to a Windows device at a changed prompt
/// while the sampler gave memory back for it. The figures are that run's: the reading
/// right after the release showed 4.2 GB less than was released, the encoder was placed
/// in what it showed with 38 blocks on the device, and ran its one pass that way. Once the
/// placement is done, the device reporting the release in full, as the budget the adapter
/// gave before the release has it, puts 47 blocks on the device, which is what the same
/// encoder had on a device with nothing to release, and moves none of the 38.
///
/// The second reading is all that is taken: when another process holds what was released
/// no block is gained, a limit a stage set on the model holds, and so does what the stage
/// keeps free. A model the device refused part of stays as it was placed, and a placement
/// that would take a resident block off the device is not made.
#[test]
fn a_model_placed_by_a_reading_short_of_a_release_grows_into_what_the_device_then_reports() {
    const CAP: usize = 490_733_568;
    const RING: usize = 1_006_632_960;
    const PAGE: usize = 33_554_432;
    let caps = vec![CAP; 50];
    let total: usize = caps.iter().sum();
    let tails = |target: usize| {
        tails_of_blocks_without_room(&caps, PAGE, 0..caps.len(), target - RING)
    };
    let whole = |tails: &[usize]| tails.iter().filter(|&&pages| pages == 0).count();
    let resident = |tails: &[usize]| -> Vec<usize> {
        tails.iter().map(|&pages| CAP.saturating_sub(pages * PAGE)).collect()
    };

    // The stage turn: 1.99 GB held, 15.6 GB free, 6.6 GB given back, 18.0 GB then read,
    // with room for 23.5 GB in the process's budget.
    let (held, free_before, gave, read, budget_left) = (
        1_988_100_096usize,
        15_621_685_248usize,
        6_595_543_040usize,
        18_014_507_007usize,
        23_516_938_240usize,
    );
    assert!(reading_short_of_release(free_before, gave, budget_left, read));
    // A reading that shows the release is not short, nor is one the budget bounds, nor
    // one that shows less when nothing was given back.
    assert!(!reading_short_of_release(free_before, gave, budget_left, free_before + gave));
    let bound = free_before + gave - (1 << 30);
    assert!(!reading_short_of_release(free_before, gave, bound, bound));
    assert!(!reading_short_of_release(free_before, 0, budget_left, free_before - 1));

    let first = grown_bytes(held, read, 0, 2 * PAGE, total, || None).unwrap();
    assert_eq!(first, 20_002_607_103);
    let placed = tails(first);
    assert_eq!(whole(&placed), 38);
    let held_placed = 38 * CAP + RING;
    let took = held_placed - held;

    // The device reports the release in full.
    let free = free_before + gave - took;
    let second = grown_bytes(held_placed, free, 0, 2 * PAGE, total, || None).unwrap();
    let grown = tails(second);
    assert_eq!(whole(&grown), 47);
    assert!(grows_at_once(false, &resident(&placed), resident(&grown).into_iter()));
    // The device refused part of the placement: it is not asked again at once.
    assert!(!grows_at_once(true, &resident(&placed), resident(&grown).into_iter()));

    // Another process holds what was released: the device reports what the first reading
    // left, and no block is gained.
    let same = grown_bytes(held_placed, read - took, 0, 2 * PAGE, total, || None)
        .map_or(38, |target| whole(&tails(target)));
    assert_eq!(same, 38);
    // Less is free than a growth is worth.
    assert_eq!(grown_bytes(held_placed, 2 * PAGE - 1, 0, 2 * PAGE, total, || None), None);

    // The stage holds the model to what it has, or keeps free what the device reports.
    assert_eq!(grown_bytes(held_placed, free, 0, 2 * PAGE, total, || Some(held_placed)), None);
    assert_eq!(grown_bytes(held_placed, free, free, 2 * PAGE, total, || None), None);
    // What the stage keeps free comes off the growth: 3 GiB kept leaves room for 40 blocks.
    let kept = grown_bytes(held_placed, free, 3 << 30, 2 * PAGE, total, || None).unwrap();
    assert_eq!(whole(&tails(kept)), 40);

    // Unequal blocks: more room lets an early large block stay, and a later block that
    // was resident no longer fits. That placement would read the later block again.
    let caps = [5usize, 10, 5, 5];
    let resident_in = |room: usize| -> Vec<usize> {
        tails_of_blocks_without_room(&caps, 1, 0..4, room)
            .iter()
            .zip(caps)
            .map(|(&pages, cap)| cap - pages)
            .collect()
    };
    let (small, large) = (resident_in(10), resident_in(16));
    assert_eq!(small, [5, 0, 5, 0]);
    assert_eq!(large, [5, 10, 0, 0]);
    assert!(!grows_at_once(false, &small, large.into_iter()));
}

/// A model streamed by operation that gives memory up is placed without its blocks' pages
/// mapped onto the ring, however often it is asked before it runs, and its next pass maps
/// them. When the device refuses one of those mappings part way, the ones made are taken
/// back, the pass does not begin and the arena is not in one; the pass after it maps them
/// all, and every operation reads its own bytes at its block's address.
#[test]
fn ring_mappings_refused_part_way_are_made_again_by_the_next_pass() -> Result<()> {
    const OP: usize = SourcedBlocks::BLOCK / 4;

    /// Announces every operation of every block and reads both its ends back.
    fn pass(model: &mut SourcedBlocks) -> Result<()> {
        let stream = model.be.compute_stream();
        model.arena.begin_pass()?;
        for i in 0..model.caps.len() {
            let ptr = model.arena.acquire(i, stream)?;
            for k in 0..4 {
                let at = ptr.wrapping_byte_add(k * OP);
                model.arena.bring_in(at, None, stream)?;
                model.be.sync_compute()?;
                let want = if k < 2 { i as u8 + 1 } else { i as u8 + 0x81 };
                for offset in [0, OP - 1] {
                    let mut back = [0u8; 1];
                    unsafe { model.be.d2h_copy_sync(&mut back, at.wrapping_byte_add(offset))? };
                    assert_eq!(back, [want], "operation {k} of block {i} at {offset}");
                }
            }
            model.arena.done(i, stream)?;
        }
        model.arena.end_pass();
        model.be.sync_all()
    }

    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let (block, blocks) = (SourcedBlocks::BLOCK, SourcedBlocks::BLOCKS);
    for i in 0..blocks {
        let ops = (0..4).map(|k| (k * OP, (k + 1) * OP, false)).collect();
        model.arena.set_block_ops(i, ops);
    }
    // The host keeps what it reads, so the model can give memory up without reading.
    HostRamPool::global().set_explicit_cap_bytes(None);
    model.arena.resume(3 * OP)?;
    assert!(model.arena.pages_by_op());
    let small = model.arena.by_op.as_ref().unwrap().small;
    let all_pages = blocks * block / small;
    let unmapped = |model: &SourcedBlocks| model.arena.by_op.as_ref().unwrap().ring_unmapped;
    assert!(!unmapped(&model));
    pass(&mut model)?;
    pass(&mut model)?;
    for i in 0..blocks {
        assert!(model.arena.host.holds_range(i, 0, block));
    }

    // Asked twice before it runs: each placement has a ring and maps nothing onto it.
    let before = ring_pages_mapped_in_tests();
    for _ in 0..2 {
        let held = model.arena.held_bytes();
        assert_eq!(model.arena.reclaim(OP, true)?, OP);
        assert_eq!(model.arena.held_bytes(), held - OP);
        assert!(model.arena.pages_by_op() && unmapped(&model));
    }
    assert_eq!(ring_pages_mapped_in_tests(), before);

    // Memory at the first page of the last block: mapping that page onto the ring is
    // refused after the pages of every block before it were mapped.
    let taken = model.arena.dev[blocks - 1].0;
    model.arena.range.map(taken, small)?;
    assert!(model.arena.begin_pass().is_err());
    assert!(unmapped(&model) && !model.arena.busy);
    assert_eq!(ring_pages_mapped_in_tests() - before, (blocks - 1) * block / small);
    assert_eq!(model.arena.range.unmap(taken), small);

    // The pages mapped before the refusal were taken back: mapping one of them a second
    // time would be refused as well.
    let before = ring_pages_mapped_in_tests();
    pass(&mut model)?;
    assert!(!unmapped(&model));
    assert_eq!(ring_pages_mapped_in_tests() - before, all_pages);
    pass(&mut model)?;
    assert_eq!(ring_pages_mapped_in_tests() - before, all_pages);
    Ok(())
}

/// The pages of a block that stay resident and the pages mapped onto the ring are the
/// runs of `kept` and of the rest: between them they cover every page once, so a model
/// whose ring pages are mapped at its next use has no page left without memory behind it.
#[test]
fn the_runs_of_kept_pages_and_of_the_rest_cover_a_block_once() {
    let kept = [true, false, false, true, true, false];
    assert_eq!(page_runs(&kept, true).collect::<Vec<_>>(), [(0, 1), (3, 5)]);
    assert_eq!(page_runs(&kept, false).collect::<Vec<_>>(), [(1, 3), (5, 6)]);
    assert_eq!(page_runs(&[false, false], true).count(), 0);
    assert_eq!(page_runs(&[false, false], false).collect::<Vec<_>>(), [(0, 2)]);
    assert_eq!(page_runs(&[], false).count(), 0);
}
