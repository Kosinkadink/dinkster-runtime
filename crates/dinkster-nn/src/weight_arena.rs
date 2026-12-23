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
    AccountedHostBuffer, HostSliceHandle, Keep, SharedHostActiveGuard, SharedHostWeights,
};
use dinkster_hal::pool::StageCeiling;
use dinkster_hal::{HostRamPool, HostRamReclaimer, VmmRing, VmmSpanRange, VramReclaimer};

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

const NONE: u32 = u32::MAX;

/// How many times a model gives memory back for what it owes on a WDDM device before it
/// leaves the device whole instead.
const SPILL_ROUNDS: usize = 3;

/// The least ring an operation read in row tiles runs through.
const ROW_TILE_RING_BYTES: usize = 32 << 20;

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
    /// Shared `1x` portable host copy across multi-GPU ranks and concurrent handles, with
    /// Two-Tier `HostRamPool` pin-unregistration and `EvictedToDisk` reload.
    host: Arc<SharedHostWeights>,
    staged: crate::shared_host::StagingCache,
    active_host_guard: Option<SharedHostActiveGuard>,
    /// The blocks with a tail, in order.
    streamed: Vec<usize>,
    /// Each streamed block's index in `streamed`.
    stream_idx: Vec<usize>,
    /// Present while `streamed` is not empty and the arena is not parked.
    ring: Option<VmmRing>,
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
    /// Present under `DK_ARENA_PASS_TIMING=1` with `DK_ARENA_TRACE=1`.
    op_timing: Option<std::cell::RefCell<OpPassTiming>>,
    /// Avoid repeatedly reloading weights while the same pressure persists.
    stage_ceiling: Option<StageCeiling>,
    /// Deduplicated `(out_features, in_features, flags)` shapes packed into this arena.
    linear_scratch_shapes: Vec<(u32, u32, u8)>,
    /// `compute_stream` addresses of `CudaBackend` lanes already probed for `linear_scratch_shapes`.
    probed_streams: Vec<usize>,
    pub(crate) static_lora: Option<crate::static_lora::StaticLoraArenaController>,
}

/// One operation a pass streamed by operation announced. `T` is a timed event of the pass
/// while it runs and milliseconds on the device since the pass began once it is reported.
#[cfg_attr(not(test), allow(dead_code))]
struct OpTiming<T> {
    block: u32,
    p0: u32,
    p1: u32,
    /// Host milliseconds since the pass began: when the operation was announced, when the
    /// copies of its own pages had been queued, when copying ahead had returned, which is
    /// when the caller can first queue the operation's work, and when the next announcement
    /// or the end of the pass found that work queued.
    host_in: f64,
    host_filled: Option<f64>,
    host_out: Option<f64>,
    host_closed: Option<f64>,
    /// On the compute stream: once the operation's pages are there and the work before it
    /// is done, once copying ahead had returned as well, and once its own work is done.
    ready: Option<T>,
    dispatch: Option<T>,
    ended: Option<T>,
}

/// One copy call a pass streamed by operation made into the ring.
#[cfg_attr(not(test), allow(dead_code))]
struct OpCopyTiming<T> {
    /// The operation being announced when the copy was queued, counted from the pass's
    /// first; the number of operations the pass announced for a copy queued as it ended.
    during: usize,
    /// The operation the pages are for, counted the same way. An operation of the next
    /// pass counts on from one past this pass's number of operations.
    for_op: u64,
    /// Queued before the operation that reads the pages was announced.
    ahead: bool,
    block: u32,
    bytes: usize,
    pinned: bool,
    /// The operation whose work the copy stream was told to wait for before the run of
    /// pages this copy is part of.
    wait: Option<u32>,
    /// Host milliseconds since the pass began: when the host was asked for the bytes, when
    /// the copy call was made and when it returned.
    host_asked: f64,
    host_in: f64,
    host_out: f64,
    /// On the copy stream, before and after the copy.
    began: Option<T>,
    ended: Option<T>,
}

/// A finished pass streamed by operation, with device times read back.
#[cfg_attr(not(test), allow(dead_code))]
struct OpPassReport {
    ops: Vec<OpTiming<f32>>,
    copies: Vec<OpCopyTiming<f32>>,
    followed: bool,
    /// What `unpinned_h2d_path_counts` counted during the pass.
    unpinned: [u64; 5],
}

/// The run of pages a copy call is part of: the position its pages are claimed for in the
/// sequence of all announcements, whether it is queued ahead, its block, and the operation
/// the copy stream was told to wait for.
#[derive(Clone, Copy)]
struct OpCopyRun {
    claim: u64,
    ahead: bool,
    block: usize,
    wait: Option<u32>,
}

/// What marks one copy call for `OpPassTiming::copy_ends`.
struct OpCopyMark {
    run: OpCopyRun,
    host_asked: f64,
    host_in: f64,
    began: Option<usize>,
}

/// Under `DK_ARENA_PASS_TIMING=1` with `DK_ARENA_TRACE=1`: what each pass streamed by
/// operation queued, when the host queued it and when the device ran it. Device times are
/// those of timed events, read at the trace's own wait for the device at the end of the
/// pass, so no copy and no operation waits for them.
struct OpPassTiming {
    events: Vec<GpuEvent>,
    used: usize,
    active: bool,
    began: Option<usize>,
    host_began: std::time::Instant,
    began_unix_ms: u128,
    pass: u32,
    /// Position of the pass's first announcement in the sequence of all announcements.
    pass_abs: u64,
    /// What `during` is for a copy queued now.
    at: usize,
    /// The pass announced what the pass before it did, in the same order.
    followed: bool,
    ops: Vec<OpTiming<usize>>,
    copies: Vec<OpCopyTiming<usize>>,
    /// Host milliseconds since the pass began when its last work had been queued, before
    /// the trace waits for the device.
    host_all_queued: f64,
    unpinned_before: [u64; 5],
    last: Option<OpPassReport>,
}

fn unix_ms() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

impl OpPassTiming {
    fn new() -> Self {
        Self {
            events: Vec::new(),
            used: 0,
            active: false,
            began: None,
            host_began: std::time::Instant::now(),
            began_unix_ms: 0,
            pass: 0,
            pass_abs: 0,
            at: 0,
            followed: false,
            ops: Vec::new(),
            copies: Vec::new(),
            host_all_queued: 0.0,
            unpinned_before: [0; 5],
            last: None,
        }
    }

    fn from_env() -> Option<std::cell::RefCell<Self>> {
        if std::env::var("DK_ARENA_PASS_TIMING").as_deref() != Ok("1")
            || std::env::var("DK_ARENA_TRACE").as_deref() != Ok("1")
        {
            return None;
        }
        // Said once an arena: which library is timing its passes.
        let library = std::fs::read_to_string("/proc/self/maps")
            .ok()
            .and_then(|maps| {
                maps.lines()
                    .find(|line| line.contains("dinkster_ffi"))
                    .and_then(|line| line.split_whitespace().last().map(str::to_owned))
            })
            .unwrap_or_else(|| "unknown".to_owned());
        eprintln!("weight arena timing: on, library {library}");
        Some(std::cell::RefCell::new(Self::new()))
    }

    fn ms(&self) -> f64 {
        self.host_began.elapsed().as_secs_f64() * 1e3
    }

    /// Records a timed event on `stream`. `None` when the device has none to give.
    fn stamp(&mut self, backend: &Arc<CudaBackend>, stream: *mut c_void) -> Option<usize> {
        if self.used == self.events.len() {
            self.events
                .push(GpuEvent::new_timed_on(backend).ok().flatten()?);
        }
        self.events[self.used].record(stream).ok()?;
        self.used += 1;
        Some(self.used - 1)
    }

    /// A pass begins with nothing queued on the device and the copy stream idle.
    fn begin(&mut self, backend: &Arc<CudaBackend>, pass_abs: u64) {
        self.used = 0;
        self.ops.clear();
        self.copies.clear();
        self.pass += 1;
        self.pass_abs = pass_abs;
        self.at = 0;
        self.unpinned_before = dinkster_hal::unpinned_h2d_path_counts();
        self.began = self.stamp(backend, backend.dma_stream());
        self.host_began = std::time::Instant::now();
        self.began_unix_ms = unix_ms();
        self.active = true;
    }

    /// The work of the operation announced last is queued: `stream` reaches this once it
    /// is done.
    fn closed(&mut self, backend: &Arc<CudaBackend>, stream: *mut c_void) {
        let now = self.ms();
        let ended = self.stamp(backend, stream);
        if let Some(row) = self.ops.last_mut() {
            row.host_closed = Some(now);
            row.ended = ended;
        }
    }

    fn announced(&mut self, block: usize, p0: usize, p1: usize) {
        self.at = self.ops.len();
        self.ops.push(OpTiming {
            block: block as u32,
            p0: p0 as u32,
            p1: p1 as u32,
            host_in: self.ms(),
            host_filled: None,
            host_out: None,
            host_closed: None,
            ready: None,
            dispatch: None,
            ended: None,
        });
    }

    /// The copies of the announced operation's own pages are queued and `stream` waits for
    /// them.
    fn filled(&mut self, backend: &Arc<CudaBackend>, stream: *mut c_void) {
        let now = self.ms();
        let ready = self.stamp(backend, stream);
        if let Some(row) = self.ops.last_mut() {
            row.host_filled = Some(now);
            row.ready = ready;
        }
    }

    /// Copying ahead has returned: the caller queues the announced operation's work next.
    fn copied_ahead(&mut self, backend: &Arc<CudaBackend>, stream: *mut c_void) {
        let now = self.ms();
        let dispatch = self.stamp(backend, stream);
        if let Some(row) = self.ops.last_mut() {
            row.host_out = Some(now);
            row.dispatch = dispatch;
        }
    }

    /// The pass has announced its last operation; copies queued from here on are for the
    /// next pass.
    fn ending(&mut self, followed: bool) {
        self.at = self.ops.len();
        self.followed = followed;
    }

    fn copy_begins(
        &mut self,
        backend: &Arc<CudaBackend>,
        stream: *mut c_void,
        run: OpCopyRun,
        host_asked: f64,
    ) -> OpCopyMark {
        let host_in = self.ms();
        let began = self.stamp(backend, stream);
        OpCopyMark {
            run,
            host_asked,
            host_in,
            began,
        }
    }

    /// Returns the host time the call returned at, which is when the host is asked for the
    /// bytes of the next copy of the same run.
    fn copy_ends(
        &mut self,
        backend: &Arc<CudaBackend>,
        stream: *mut c_void,
        mark: OpCopyMark,
        bytes: usize,
        pinned: bool,
    ) -> f64 {
        let host_out = self.ms();
        let ended = self.stamp(backend, stream);
        self.copies.push(OpCopyTiming {
            during: self.at,
            for_op: mark.run.claim.saturating_sub(self.pass_abs),
            ahead: mark.run.ahead,
            block: mark.run.block as u32,
            bytes,
            pinned,
            wait: mark.run.wait,
            host_asked: mark.host_asked,
            host_in: mark.host_in,
            host_out,
            began: mark.began,
            ended,
        });
        host_out
    }

    fn all_queued(&mut self) {
        self.host_all_queued = self.ms();
    }

    /// Says what the pass queued and when, once the device has finished all of it.
    ///
    /// The sums are of this one pass. Of the compute stream they are, in device time,
    /// what it spent waiting for an operation's pages or for the host to announce it, what
    /// it then spent with those pages there while the host copied ahead, and the rest up to
    /// the end of each operation's work, which is the work and the host queueing it. Of
    /// the copy stream they are the device time inside copies, and the time from each copy
    /// call on the host's clock to the copy's start on the device's, which is the stream
    /// waiting for work that still reads the pages. Of the host they are the time inside
    /// copy calls, getting the bytes to copy, and in each announcement its own pages,
    /// copying ahead, and the caller between announcements.
    fn report(&mut self, arena: usize, ring_bytes: usize) {
        self.active = false;
        let followed = self.followed;
        let host_ended = self.ms();
        let events = &self.events;
        let began = self.began;
        let at = |event: Option<usize>| -> Option<f32> {
            events[event?].elapsed_ms_since(&events[began?])
        };
        let ops: Vec<OpTiming<f32>> = self
            .ops
            .drain(..)
            .map(|o| OpTiming {
                block: o.block,
                p0: o.p0,
                p1: o.p1,
                host_in: o.host_in,
                host_filled: o.host_filled,
                host_out: o.host_out,
                host_closed: o.host_closed,
                ready: at(o.ready),
                dispatch: at(o.dispatch),
                ended: at(o.ended),
            })
            .collect();
        let copies: Vec<OpCopyTiming<f32>> = self
            .copies
            .drain(..)
            .map(|c| OpCopyTiming {
                during: c.during,
                for_op: c.for_op,
                ahead: c.ahead,
                block: c.block,
                bytes: c.bytes,
                pinned: c.pinned,
                wait: c.wait,
                host_asked: c.host_asked,
                host_in: c.host_in,
                host_out: c.host_out,
                began: at(c.began),
                ended: at(c.ended),
            })
            .collect();
        let dev = |v: Option<f32>| v.map_or("null".to_owned(), |v| format!("{v:.3}"));
        let host = |v: Option<f64>| v.map_or("null".to_owned(), |v| format!("{v:.3}"));
        let sum = |v: Option<f64>| v.map_or("null".to_owned(), |v| format!("{v:.3}"));

        // Sums of the compute stream, each `None` once an event of it was not read back.
        let mut wait_pages = Some(0f64);
        let mut idle_ahead = Some(0f64);
        let mut work = Some(0f64);
        let mut stream_at = Some(0f32);
        let (mut host_own, mut host_ahead, mut host_caller) = (0f64, 0f64, 0f64);
        let mut op_rows = Vec::with_capacity(ops.len());
        for o in &ops {
            let span = |a: Option<f32>, b: Option<f32>| Some((b? - a?) as f64);
            wait_pages = wait_pages.zip(span(stream_at, o.ready)).map(|(s, d)| s + d);
            idle_ahead = idle_ahead
                .zip(span(o.ready, o.dispatch))
                .map(|(s, d)| s + d);
            work = work.zip(span(o.dispatch, o.ended)).map(|(s, d)| s + d);
            stream_at = o.ended;
            if let Some(filled) = o.host_filled {
                host_own += filled - o.host_in;
                if let Some(out) = o.host_out {
                    host_ahead += out - filled;
                    if let Some(closed) = o.host_closed {
                        host_caller += closed - out;
                    }
                }
            }
            op_rows.push(format!(
                "[{},{},{},{:.3},{},{},{},{},{},{}]",
                o.block,
                o.p0,
                o.p1,
                o.host_in,
                host(o.host_filled),
                host(o.host_out),
                host(o.host_closed),
                dev(o.ready),
                dev(o.dispatch),
                dev(o.ended)
            ));
        }
        let mut transfer = Some(0f64);
        let mut copy_waited = Some(0f64);
        let (mut host_in_copy, mut host_getting) = (0f64, 0f64);
        let (mut bytes_ahead, mut bytes_late, mut bytes_pinned) = (0usize, 0usize, 0usize);
        let mut copy_rows = Vec::with_capacity(copies.len());
        for c in &copies {
            transfer = transfer
                .zip(c.began.zip(c.ended))
                .map(|(s, (b, e))| s + (e - b) as f64);
            copy_waited = copy_waited
                .zip(c.began)
                .map(|(s, b)| s + (b as f64 - c.host_in).max(0.0));
            host_in_copy += c.host_out - c.host_in;
            host_getting += c.host_in - c.host_asked;
            if c.ahead {
                bytes_ahead += c.bytes;
            } else {
                bytes_late += c.bytes;
            }
            if c.pinned {
                bytes_pinned += c.bytes;
            }
            copy_rows.push(format!(
                "[{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{},{}]",
                c.during,
                c.for_op,
                c.ahead as u8,
                c.block,
                c.bytes,
                c.pinned as u8,
                c.wait.map_or(-1, |w| w as i64),
                c.host_asked,
                c.host_in,
                c.host_out,
                dev(c.began),
                dev(c.ended)
            ));
        }
        let now = dinkster_hal::unpinned_h2d_path_counts();
        let unpinned: [u64; 5] =
            std::array::from_fn(|i| now[i].saturating_sub(self.unpinned_before[i]));
        eprintln!(
            "weight arena timing: {{\"arena\":{arena},\"pass\":{},\"began_unix_ms\":{},\"followed\":{followed},\"ring_bytes\":{ring_bytes},\"operations\":{},\"copy_calls\":{},\"bytes_ahead\":{bytes_ahead},\"bytes_late\":{bytes_late},\"bytes_pinned\":{bytes_pinned},\"host_all_queued_ms\":{:.3},\"host_ended_ms\":{host_ended:.3},\"compute_wait_pages_ms\":{},\"compute_idle_copy_ahead_ms\":{},\"compute_work_ms\":{},\"copy_transfer_ms\":{},\"copy_waited_ms\":{},\"host_in_copy_ms\":{host_in_copy:.3},\"host_getting_bytes_ms\":{host_getting:.3},\"host_own_pages_ms\":{host_own:.3},\"host_copy_ahead_ms\":{host_ahead:.3},\"host_caller_ms\":{host_caller:.3},\"unpinned_stage_calls\":{},\"unpinned_stage_bytes\":{},\"unpinned_pageable_calls\":{},\"unpinned_pageable_bytes\":{},\"unpinned_stage_waits\":{},\"ops\":[{}],\"copies\":[{}]}}",
            self.pass,
            self.began_unix_ms,
            ops.len(),
            copies.len(),
            self.host_all_queued,
            sum(wait_pages),
            sum(idle_ahead),
            sum(work),
            sum(transfer),
            sum(copy_waited),
            unpinned[0],
            unpinned[1],
            unpinned[2],
            unpinned[3],
            unpinned[4],
            op_rows.join(","),
            copy_rows.join(",")
        );
        self.last = Some(OpPassReport {
            ops,
            copies,
            followed,
            unpinned,
        });
    }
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

    fn reclaim(&self, bytes: usize, idle: bool) -> usize {
        match self.0.try_lock() {
            Ok(mut arena) => arena.reclaim(bytes, idle),
            Err(_) => 0,
        }
    }

    fn give_way(&self) -> usize {
        match self.0.try_lock() {
            Ok(mut arena) => arena.give_way(),
            Err(_) => 0,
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
            streamed: Vec::new(),
            stream_idx: vec![0; n],
            caps: aligned_caps.to_vec(),
            dev,
            host,
            staged: Mutex::new(None),
            active_host_guard: None,
            ring: None,
            next_copy: 0,
            wait_cursor: 0,
            pass_open: false,
            prefetched: false,
            dma_done,
            compute_done,
            parked: true,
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
            op_timing: OpPassTiming::from_env(),
            stage_ceiling: None,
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

    #[inline]
    pub(crate) fn total_bytes(&self) -> usize {
        self.caps.iter().sum()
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
        if self.parked || self.by_op.is_some() || self.restore_pending() {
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

    #[inline]
    pub(crate) fn is_resident(&self, i: usize) -> bool {
        !self.parked && self.by_op.is_none() && self.tail_pages[i] == 0 && !self.restore_pending()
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
        self.caps[i].saturating_sub(tail_pages * self.page)
    }

    /// The ring pages block `i`'s tail takes beside what the device holds of the block now.
    fn tail_beside_held(&self, i: usize) -> usize {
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
            if let Some(mut room) = avail_bytes.checked_sub(ring_pages * self.page) {
                // On first placement the packed lengths are still unknown.
                let (missing, cached): (Vec<_>, Vec<_>) = (0..n).partition(|&i| {
                    self.host.packed_len(i) == 0 || self.host_start(i) == self.dev[i].1
                });
                let mut tail_pages = vec![0; n];
                for i in missing.into_iter().chain(cached) {
                    if self.caps[i] <= room {
                        room -= self.caps[i];
                    } else {
                        tail_pages[i] = self.max_tail_pages(i);
                    }
                }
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
            // An arena that is giving memory back keeps nothing. Otherwise a block that
            // has been read whole may stay on the host. Bytes read into the block's
            // resident part are the device's from here on, and a block its checkpoint
            // holds then stays there; bytes past it are read again for every pass.
            let keep = if self.yielding {
                Keep::Nothing
            } else if to <= self.prefix[i] {
                Keep::Resident
            } else {
                Keep::Streamed
            };
            return self.host.staged_slices(i, from, to, &self.staged, keep, upload);
        }
        self.host.host_slices(i, from, to)
    }

    fn upload_slices(
        &self,
        i: usize,
        from: usize,
        to: usize,
        copy: impl FnMut(&[u8], bool) -> Result<()>,
    ) -> Result<()> {
        self.upload_slices_from(i, from, to, self.stages_blocks(), copy)
    }

    fn upload_slices_from(
        &self,
        i: usize,
        from: usize,
        to: usize,
        staged: bool,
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
        for piece in pieces {
            copy(piece.as_slice(), piece.is_registered())?;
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
        let is_parking_all = matches!(reason, SaveReason::Park);
        let drops_parts = matches!(reason, SaveReason::Refit { drops_parts: true });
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
                let to = self.prefix[i].min(self.host_start(i)).min(self.dev[i].1);
                (from < to).then_some((i, from, to))
            })
            .collect();
        if unsaved.is_empty() {
            return Ok(());
        }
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
        self.upload_slices_from(i, from, to, staged, |src, pinned| {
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
                .map(|i| self.prefix[i].min(self.dev[i].1))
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
        self.range
            .copy_from_host(dst_off, &src[..len], self.backend.dma_stream(), pinned)?;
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
                self.park_unplaced();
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
    fn park_unplaced(&mut self) {
        if !self.parked {
            self.clear_ring();
            if self.save_to_host(|_| 0, SaveReason::Park).is_ok()
                && self.backend.sync_dma().is_ok()
            {
                self.release_all();
            }
        } else {
            self.release_all();
        }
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
        let placing = self.op_timing.is_some().then(std::time::Instant::now);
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
            self.sync_on_arrival_resident(false).map_err(Unplaced::failed)?;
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
            if let Some(placing) = placing {
                // When the placement a pass streamed by operation runs on was done, and how
                // long it took, so the passes that follow can be set against what ran before.
                eprintln!(
                    "weight arena timing: {{\"arena\":{},\"placed_by_operation_ms\":{:.3},\"ended_unix_ms\":{}}}",
                    self.arena_id,
                    placing.elapsed().as_secs_f64() * 1e3,
                    unix_ms()
                );
            }
            return Ok(());
        }
        let mut needed_host: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..n {
            let from = before[i];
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
        self.sync_on_arrival_resident(false).map_err(Unplaced::failed)?;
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
        let mut grew_any = false;
        for i in 0..n {
            let (from, to) = (before[i], self.prefix[i]);
            if to > from {
                // Blocks staged from their checkpoint are read here, one after another:
                // a request that was cancelled does not wait for the rest of them.
                if self.stages_blocks() {
                    self.backend.check_cancelled()?;
                }
                if through_staging.contains(&i) {
                    self.load_through_staging(i, from, to)?;
                } else {
                    self.load_from_host(i, from, to)?;
                }
                grew_any = true;
            }
        }
        if grew_any {
            self.backend.sync_dma()?;
        }
        if !through_staging.is_empty() {
            self.staged.get_mut().unwrap().take();
        }
        Ok(())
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
        unplaced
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
        let keep_free = self.transient.unwrap_or(0)
            + self.slack
            + headroom_bytes.max(self.backend.pool().driver_headroom(&self.backend));
        let want_total = self.total_bytes() + keep_free;
        let have_now = self.held_bytes() + self.backend.free_device_bytes();
        Some((want_total.saturating_sub(have_now), keep_free))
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
        if self.parked || self.busy || (self.by_op.is_none() && self.streamed.is_empty()) {
            return None;
        }
        // Operation rings map at device granularity. Waiting for two whole arena
        // pages can strand enough memory to overlap the next operation.
        let growth = 2 * self.by_op.as_ref().map_or(self.page, |op| op.small);
        if unused < keep_free + growth {
            return None;
        }
        // Worth a refit, which drops captured graphs, only when more weights end up resident
        // or the arena leaves operation-at-a-time paging for whole-block streaming.
        let mut target = (self.held_bytes() + unused - keep_free).min(self.total_bytes());
        if let Some(cap) = self.active_stage_ceiling() {
            target = target.min(cap);
        }
        if target <= self.held_bytes() {
            return None;
        }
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
    fn reclaim(&mut self, bytes: usize, idle: bool) -> usize {
        if self.parked
            || self.busy
            || self.leases.load(std::sync::atomic::Ordering::Acquire) > 0
            || self.backend.is_capturing_graph()
            || self.backend.sync_all().is_err()
        {
            return 0;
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
            self.shrink(bytes).unwrap_or(0)
        };
        self.yielding = false;
        drop(hold);
        if in_place && freed == 0 {
            return 0;
        }
        if !idle && freed > 0 && !self.parked {
            self.latch_stage_ceiling();
        }
        // Host copies this model held past the host's budget while it ran go now.
        HostRamPool::global().settle_idle();
        freed
    }

    /// Gives all device memory back when no pass is running; the next pass puts back what
    /// then fits.
    fn give_way(&mut self) -> usize {
        if self.parked
            || self.busy
            || self.leases.load(std::sync::atomic::Ordering::Acquire) > 0
            || self.backend.is_capturing_graph()
            || self.backend.sync_all().is_err()
        {
            return 0;
        }
        let mut freed = if self.backend.requires_host_grants() {
            if !self.host.can_park_without_copy() {
                return 0;
            }
            let held = self.held_bytes();
            self.release_all();
            held
        } else {
            self.park().unwrap_or(0)
        };
        // The asker gets the LoRA factors and the merge scratch along with the weights.
        if let Some(ctrl) = self.static_lora.as_mut() {
            freed += ctrl.release_scratch();
        }
        HostRamPool::global().settle_idle();
        freed
    }

    /// Makes every block resident, or leaves the arena parked when that fails. No device
    /// work may be queued against the arena.
    pub(crate) fn hold_whole(&mut self) -> Result<()> {
        if self.parked && self.held_bytes() != 0 {
            self.discard_failed_placement()?;
        }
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
            self.park_unplaced();
            return Err(unplaced.error);
        }
        self.backend.sync_dma()
    }

    /// Takes the ring and what streaming by operation keeps resident off the device. No
    /// device work may be queued against the arena.
    fn clear_ring(&mut self) {
        self.range.unmap_ring_pages();
        self.ring = None;
        if let Some(op) = self.by_op.take() {
            for at in op.kept_spans {
                self.range.unmap(at);
            }
        }
    }

    /// Sets up streaming by operation through a ring of `ring_pages` pages of the mapping
    /// granularity. Nothing of any block is mapped yet. The ring and the pages that stay
    /// resident are mapped before any of those pages is loaded.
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
            let mut p = 0usize;
            while p < k.len() {
                let q = (p..k.len()).find(|&j| k[j] != k[p]).unwrap_or(k.len());
                let at = self.dev[i].0 + p * small;
                if k[p] {
                    self.range.map(at, (q - p) * small).map_err(|error| self.stopped_mapping(error))?;
                    kept_spans.push(at);
                    if defer_fixed {
                        pending.push((p * small, q * small));
                    } else {
                        to_load.push((i, p * small, q * small));
                    }
                } else {
                    let ring = self.ring.as_ref().unwrap();
                    self.range
                        .map_ring_pages(at, ring, (at_ring + p) % ring_pages, q - p)
                        .map_err(|error| self.stopped_mapping(error))?;
                }
                p = q;
            }
            at_ring = (at_ring + k.len()) % ring_pages;
            kept.push(k);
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
        });
        Ok(())
    }

    fn release_all(&mut self) {
        self.staged.get_mut().unwrap().take();
        self.host.clear_gpu_resident_prefixes();
        self.clear_ring();
        self.range.unmap_all();
        self.prefix.fill(0);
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
    pub(crate) fn park(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = self.held_bytes();
        self.save_to_host(|_| 0, SaveReason::Park)?;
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
            self.park()?;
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
    fn shrink_in_place(&mut self, bytes: usize) -> usize {
        if self.by_op.is_some() || self.static_lora.is_some() || !self.host.can_park_without_copy()
        {
            return 0;
        }
        let held = self.held_bytes();
        let target = held.saturating_sub(bytes).max(self.min_bytes());
        if target >= held {
            return 0;
        }
        let Some(plan) = self.plan_without_reads(target) else {
            return 0;
        };
        let moved = self
            .apply(plan, target)
            .map_err(|unplaced| unplaced.error)
            .and_then(|()| self.backend.sync_dma());
        self.staged.get_mut().unwrap().take();
        if moved.is_err() {
            // Part way through, the host has nothing to put back: everything goes.
            self.release_all();
        }
        held.saturating_sub(self.held_bytes())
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
        self.upload_slices(i, self.prefix[i], self.dev[i].1, |src, pinned| {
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
        let pass_abs = op.pass_abs;
        self.pass_open = true;
        let now = std::time::Instant::now();
        self.close_pass_period(now);
        self.pass_began = Some(now);
        if let Some(t) = &mut self.trace {
            self.backend.sync_all()?;
            *t = std::time::Instant::now();
            if let Some(timing) = &self.op_timing {
                timing.borrow_mut().begin(&self.backend, pass_abs);
            }
        }
        Ok(())
    }

    /// The timing of the pass under way, when passes streamed by operation are timed.
    fn op_timed(&self) -> Option<&std::cell::RefCell<OpPassTiming>> {
        self.op_timing.as_ref().filter(|t| t.borrow().active)
    }

    /// Records the completion of the open announcement's work on `compute_stream`.
    fn op_close(&self, op: &mut OpPaging, compute_stream: *mut c_void) -> Result<()> {
        if let Some(n) = op.open.take() {
            while op.compute_ev.len() <= n as usize {
                op.compute_ev.push(GpuEvent::new_on(&self.backend)?);
            }
            // Stamped before the event a copy may wait for, so that copy begins after it.
            if let Some(timing) = self.op_timed() {
                timing.borrow_mut().closed(&self.backend, compute_stream);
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
            let timing = self.op_timed();
            let run = OpCopyRun {
                claim,
                ahead,
                block: i,
                wait,
            };
            let mut host_asked = timing.map_or(0.0, |t| t.borrow().ms());
            for piece in self.host_slices(i, from, to, None)? {
                let src = piece.as_slice();
                let pinned = piece.is_registered();
                let mark = timing.map(|t| {
                    t.borrow_mut()
                        .copy_begins(&self.backend, dma_stream, run, host_asked)
                });
                self.range
                    .copy_from_host(self.dev[i].0 + at, src, dma_stream, pinned)?;
                if let (Some(timing), Some(mark)) = (timing, mark) {
                    host_asked = timing.borrow_mut().copy_ends(
                        &self.backend,
                        dma_stream,
                        mark,
                        src.len(),
                        pinned,
                    );
                }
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

    /// Copies ahead the pages of the announcements `tape` says come next, for as long as
    /// the ring has pages no pending announcement needs.
    fn op_copy_ahead(&self, op: &mut OpPaging) -> Result<()> {
        while op.tape_ok && op.ahead < op.tape.len() {
            let (i, p0, p1) = op.tape[op.ahead];
            // A cache hit can overlap the current block without displacing its staging buffer.
            if self.stages_blocks()
                && op.cur.last().map(|r| r.0) != Some(i)
                && !self.host.holds_range(i as usize, p0 as usize * op.small, p1 as usize * op.small)
            {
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
        op.cur.push(entry);
        op.consumed = op.pass_abs + t as u64;
        let timing = self.op_timed();
        if let Some(timing) = timing {
            timing.borrow_mut().announced(i, p0, p1);
        }
        let depends = self
            .op_fill(op, i, p0, p1, op.consumed, false)?
            .unwrap_or(NONE);
        if depends != NONE && (op.compute_waited == NONE || depends > op.compute_waited) {
            op.dma_ev[depends as usize].wait_on(compute_stream)?;
            op.compute_waited = depends;
        }
        if let Some(timing) = timing {
            timing.borrow_mut().filled(&self.backend, compute_stream);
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
        self.op_copy_ahead(op)?;
        if let Some(timing) = timing {
            timing
                .borrow_mut()
                .copied_ahead(&self.backend, compute_stream);
        }
        Ok(())
    }

    /// Ends a pass in which blocks were streamed by operation, once the work that reads the
    /// last block is queued, and starts copying for the next pass.
    fn op_end_pass(&self, op: &mut OpPaging, compute_stream: *mut c_void) -> Result<()> {
        self.op_close(op, compute_stream)?;
        if let Some(timing) = self.op_timed() {
            timing.borrow_mut().ending(op.tape_ok);
        }
        op.pass_abs += op.cur.len() as u64 + 1;
        op.consumed = op.pass_abs;
        op.tape = std::mem::take(&mut op.cur);
        op.tape_ok = true;
        op.ahead = 0;
        self.op_copy_ahead(op)
    }

    /// Starts a pass over the blocks and starts loading the first tail.
    pub(crate) fn begin_pass(&mut self) -> Result<()> {
        let be = Arc::clone(&self.backend);
        self.begin_pass_on(&be)
    }

    pub(crate) fn begin_pass_on(&mut self, pass_backend: &CudaBackend) -> Result<()> {
        if self.parked {
            bail!("cannot begin pass on a parked weight arena");
        }
        self.remake_lost_merges()?;
        self.busy = true;
        if self.active_host_guard.is_none() {
            self.active_host_guard = Some(self.host.enter_active());
        }
        if self.by_op.is_some() {
            if !self.stages_blocks() {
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
        if !self.stages_blocks() {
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
        if self.tail_pages[i] > 0 {
            let k = self.stream_idx[i];
            if self.next_copy <= k {
                self.queue_streamed(k)?;
            }
            self.dma_done[i].wait_on(compute_stream)?;
            if self.static_lora.as_ref().is_some_and(|c| c.has_on_arrival()) {
                self.merge_on_arrival_streamed_block(i, compute_stream)?;
            }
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
        let result = self.sync_on_arrival_resident(force_refresh);
        self.staged.get_mut().unwrap().take();
        if result.is_err() {
            self.discard_failed_placement()?;
        }
        result
    }

    /// Syncs resident layers on the device with the active `OnArrivalPlan` after initial
    /// installation (`force_refresh = true`) or after a `WeightArena::apply` residency change.
    fn sync_on_arrival_resident(&mut self, force_refresh: bool) -> Result<()> {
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
                        if force_refresh || !oa.resident_merged[s.site_idx] {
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
                if let Some(timing) = self.op_timed() {
                    timing.borrow_mut().all_queued();
                }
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
                    if let Some(timing) = self.op_timed() {
                        timing
                            .borrow_mut()
                            .report(self.arena_id, op.ring_pages * op.small);
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for WeightArena {
    fn drop(&mut self) {
        // A pass queues prefetches onto `dma_stream` after its last block (`queue_streamed`
        // and `op_copy_ahead`), and `self.range` aliases `self.ring`. Drain both streams and
        // unmap ring aliases before `range`, `host`, and `ring` drop.
        self.host.note_arena_detach();
        if !self.parked || self.pass_open || self.prefetched || self.ring.is_some() {
            let _ = self.backend.sync_all();
        }
        self.clear_ring();
    }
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

/// A model under host grants streams the blocks that follow its resident ones from host
/// copies that are not page-locked, which the device copies while the thread that queues the
/// copy waits. The first of those copies is made when its block is asked for, once the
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

    // The host keeps what it reads from here on, in memory that is not page-locked. The
    // first streamed block is not copied ahead of the next pass, and nothing is read again.
    HostRamPool::global().set_explicit_cap_bytes(None);
    model.run_pass_reading_every_byte()?;
    assert_eq!(model.reads(), [0, 0, 0, 0, 0, 1, 1, 1]);
    assert!(model.arena.host.holds_range(5, 0, block));
    assert!(!model.arena.host.holds_range_registered(5, 0, block));
    assert!(!model.arena.prefetched);
    for _ in 0..3 {
        model.run_pass_reading_every_byte()?;
        assert_eq!(model.reads(), [0; 8]);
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
    assert!(model.arena.reclaim(10 * mib, true) >= 10 * mib);
    assert_eq!(model.resident(), [true, true, false, false, false]);
    // The best fit now would be the first block and the last, and the last has left.
    let held = model.arena.held_bytes();
    assert!(model.arena.reclaim(20 * mib, true) >= 20 * mib);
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
    assert!(model.arena.reclaim(24 * mib, true) >= 24 * mib);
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

#[cfg(test)]
impl WeightArena {
    /// Times passes streamed by operation as `DK_ARENA_PASS_TIMING=1` with
    /// `DK_ARENA_TRACE=1` does.
    fn time_op_passes(&mut self) {
        self.trace = Some(std::time::Instant::now());
        self.op_timing = Some(std::cell::RefCell::new(OpPassTiming::new()));
    }

    /// The device times of the last pass streamed by operation, once.
    fn last_op_pass_report(&self) -> Option<OpPassReport> {
        self.op_timing.as_ref()?.borrow_mut().last.take()
    }
}

/// A timed pass streamed by operation reads back from the device when it began and ended
/// every copy the pass queued and when each operation's pages were there, when the host had
/// done copying ahead and when the operation's work was done, without a wait of its own.
/// On each stream the times follow one another, and nothing ran on the device before the
/// host queued it. A copy begins after the work it was told to wait for, and an operation's
/// pages are there after the last copy made for it. The copies carry every byte the
/// operations read through the ring, each once, whether it was copied when its operation
/// was announced, ahead of it in the same pass, or as the pass before ended; they are the
/// bytes the arena counts as copied ahead and late, and those from memory that is not
/// page-locked are the bytes the device layer counted on its two paths for such memory.
#[test]
fn a_timed_pass_by_operation_reads_back_when_the_device_ran_each_copy_and_operation() -> Result<()>
{
    // The device runs nothing before the host queues it; the two clocks are set against
    // each other where the pass begins, to within the time the device takes to run an
    // event queued on an idle stream.
    const CLOCKS_AGREE_WITHIN_MS: f64 = 2.0;
    let _device = dinkster_hal::device_test_guard();
    let Some(mut model) = SourcedBlocks::new()? else {
        return Ok(());
    };
    let (block, blocks) = (SourcedBlocks::BLOCK, SourcedBlocks::BLOCKS);
    let mib = 1usize << 20;
    // Four operations a block and two resident megabytes before them. The ring holds
    // nearly three operations, so one is copied ahead while another is read.
    let ops = [
        (2 * mib, 16 * mib),
        (16 * mib, 32 * mib),
        (32 * mib, 48 * mib),
        (48 * mib, block),
    ];
    for i in 0..blocks {
        let ranges = ops
            .iter()
            .map(|&(start, end)| (start, end, false))
            .collect();
        model.arena.set_block_ops(i, ranges);
    }
    model.arena.resume(block - 1)?;
    assert!(model.arena.pages_by_op());
    let small = model.be.vmm_granularity();
    assert!(ops
        .iter()
        .all(|&(start, end)| start % small == 0 && end % small == 0));
    model.arena.time_op_passes();
    let wanted_ops: Vec<(usize, usize, usize)> = (0..blocks)
        .flat_map(|i| ops.iter().map(move |&(start, end)| (i, start, end)))
        .collect();
    let count = wanted_ops.len();
    let stream = model.be.compute_stream();

    // Bytes the pass before copied for each operation of this one.
    let mut carried = vec![0usize; count];
    let mut copied_across_blocks = 0usize;
    for pass in 0..4 {
        if pass == 2 {
            // From here on the host may keep what it packs, and pages of a block other
            // than the one being read can be copied ahead.
            HostRamPool::global().set_explicit_cap_bytes(None);
        }
        let counted = (
            model.arena.copied_ahead.get(),
            model.arena.copied_late.get(),
        );
        model.arena.begin_pass()?;
        for i in 0..blocks {
            let ptr = model.arena.acquire(i, stream)?;
            for &(start, end) in &ops {
                model
                    .arena
                    .bring_in(ptr.wrapping_byte_add(start), None, stream)?;
                model.be.sync_compute()?;
                for at in [start, end - 1] {
                    let want = if at < block / 2 {
                        i as u8 + 1
                    } else {
                        i as u8 + 0x81
                    };
                    let mut back = [0u8; 1];
                    unsafe {
                        model
                            .be
                            .d2h_copy_sync(&mut back, ptr.wrapping_byte_add(at))?
                    };
                    assert_eq!(back, [want], "pass {pass} block {i} at {at}");
                }
            }
            model.arena.done(i, stream)?;
        }
        model.arena.end_pass();
        let report = model
            .arena
            .last_op_pass_report()
            .expect("the pass was timed");
        assert_eq!(report.followed, pass > 0, "pass {pass}");

        // Every operation in the order announced, with its three times on the compute
        // stream in order and after the operation before it.
        let ran: Vec<(usize, usize, usize)> = report
            .ops
            .iter()
            .map(|o| {
                (
                    o.block as usize,
                    o.p0 as usize * small,
                    o.p1 as usize * small,
                )
            })
            .collect();
        assert_eq!(ran, wanted_ops, "pass {pass}");
        let mut stream_at = 0f32;
        let mut closest = f64::INFINITY;
        for (n, o) in report.ops.iter().enumerate() {
            let ready = o.ready.expect("an operation's pages were there");
            let dispatch = o.dispatch.expect("copying ahead returned");
            let ended = o.ended.expect("an operation's work ended");
            assert!(
                stream_at <= ready && ready <= dispatch && dispatch <= ended,
                "pass {pass} operation {n}: {stream_at} {ready} {dispatch} {ended}"
            );
            stream_at = ended;
            let filled = o.host_filled.expect("the host queued an operation's pages");
            let out = o.host_out.expect("the host returned from copying ahead");
            let closed = o.host_closed.expect("the host queued an operation's work");
            assert!(
                o.host_in <= filled && filled <= out && out <= closed,
                "pass {pass} operation {n}: {} {filled} {out} {closed}",
                o.host_in
            );
            for (device, host) in [(ready, filled), (dispatch, out), (ended, closed)] {
                closest = closest.min(device as f64 - host);
                assert!(
                    device as f64 >= host - CLOCKS_AGREE_WITHIN_MS,
                    "pass {pass} operation {n}: the device ran at {device} what the host queued at {host}"
                );
            }
        }

        // Every copy began and ended after the copy before it, after the host called for
        // it and after the work it waited for, and before the operation it was for.
        let mut copy_at = 0f32;
        let mut got = std::mem::replace(&mut carried, vec![0usize; count]);
        let (mut ahead, mut late, mut unpinned) = (0usize, 0usize, 0usize);
        for (at, c) in report.copies.iter().enumerate() {
            let (began, ended) = (
                c.began.expect("a copy began"),
                c.ended.expect("a copy ended"),
            );
            assert!(
                copy_at <= began && began <= ended,
                "pass {pass} copy {at}: {copy_at} {began} {ended}"
            );
            copy_at = ended;
            assert!(
                c.host_asked <= c.host_in && c.host_in <= c.host_out,
                "pass {pass} copy {at}: {} {} {}",
                c.host_asked,
                c.host_in,
                c.host_out
            );
            for (device, host) in [(began, c.host_in), (ended, c.host_out)] {
                closest = closest.min(device as f64 - host);
                assert!(
                    device as f64 >= host - CLOCKS_AGREE_WITHIN_MS,
                    "pass {pass} copy {at}: the device ran at {device} what the host queued at {host}"
                );
            }
            if let Some(waited) = c.wait {
                let work_ended = report.ops[waited as usize].ended.unwrap();
                assert!(
                    work_ended <= began,
                    "pass {pass} copy {at}: began at {began}, before operation {waited} ended at {work_ended}"
                );
            }
            assert!(c.during <= count, "pass {pass} copy {at}");
            let for_op = c.for_op as usize;
            assert_eq!(c.ahead, for_op != c.during, "pass {pass} copy {at}");
            if for_op < count {
                assert!(c.during <= for_op, "pass {pass} copy {at}");
                assert_eq!(
                    c.block as usize, wanted_ops[for_op].0,
                    "pass {pass} copy {at}"
                );
                let ready = report.ops[for_op].ready.unwrap();
                assert!(
                    ended <= ready,
                    "pass {pass} copy {at}: ended at {ended}, after operation {for_op} had its pages at {ready}"
                );
                got[for_op] += c.bytes;
            } else {
                // For the next pass, which counts on from one past this pass's operations.
                let next = for_op - count - 1;
                assert_eq!(
                    c.block as usize, wanted_ops[next].0,
                    "pass {pass} copy {at}"
                );
                carried[next] += c.bytes;
            }
            if c.during < count && c.block as usize != wanted_ops[c.during].0 {
                copied_across_blocks += c.bytes;
            }
            if c.ahead {
                ahead += c.bytes;
            } else {
                late += c.bytes;
            }
            if !c.pinned {
                unpinned += c.bytes;
            }
        }
        let wanted_bytes: Vec<usize> = wanted_ops
            .iter()
            .map(|&(_, start, end)| end - start)
            .collect();
        assert_eq!(got, wanted_bytes, "pass {pass}");
        assert_eq!(
            (ahead, late),
            (
                model.arena.copied_ahead.get() - counted.0,
                model.arena.copied_late.get() - counted.1
            ),
            "pass {pass}"
        );
        // A pass that follows the one before copies each block's later operations ahead.
        assert_eq!(ahead > 0, pass > 0, "pass {pass}");
        // The first pass also copies each block's resident pages, which no operation reads.
        let counted_unpinned = (report.unpinned[1] + report.unpinned[3]) as usize;
        if pass == 0 {
            assert!(
                unpinned <= counted_unpinned,
                "pass {pass}: {unpinned} {counted_unpinned}"
            );
        } else {
            assert_eq!(unpinned, counted_unpinned, "pass {pass}");
        }
        eprintln!(
            "timed pass {pass}: {} copies, {} MiB ahead, {} MiB late, {} MiB not page-locked, {} MiB for the next pass, {} MiB ahead across blocks so far; the device ran nothing sooner than {closest:.3} ms after the host queued it; device paths {:?}",
            report.copies.len(),
            ahead >> 20,
            late >> 20,
            unpinned >> 20,
            carried.iter().sum::<usize>() >> 20,
            copied_across_blocks >> 20,
            report.unpinned
        );
    }
    Ok(())
}
