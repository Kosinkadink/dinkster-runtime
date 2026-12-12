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

use super::*;
use dinkster_hal::{VmmRing, VmmSpanRange, VramReclaimer};

const DEFAULT_PAGE_MIB: usize = 32;
const DEFAULT_LOOKAHEAD_MIB: usize = 128;
const DEFAULT_SLACK_MIB: usize = 0;
/// Device memory left for the driver, which allocates for captured graphs and library
/// handles outside the backend's accounting; a graph launch fails when it finds none.
const DRIVER_FLOOR: usize = 64 << 20;
/// The most a fall in free memory between passes is taken to be the driver's doing; another
/// user of the device can cause a larger one.
const DRIVER_NEED_CAP: usize = 256 << 20;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default)
}

/// `DK_WEIGHT_ARENA=0` keeps the staging-slot streamer, for comparing the two.
pub(crate) fn weight_arena_enabled() -> bool {
    std::env::var("DK_WEIGHT_ARENA").as_deref() != Ok("0")
}

/// Bytes `start..start + len` of a block as packed, on the host.
struct HostPiece {
    start: usize,
    len: usize,
    buf: PinnedHostBuffer,
}

/// What stays resident of each block, and the ring for the rest.
struct Plan {
    /// Ring pages each block's tail takes; `0` for a block that is resident whole.
    tail_pages: Vec<usize>,
    ring_pages: usize,
}

pub(crate) struct WeightArena {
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
    /// Device byte offset in `range` and packed length of each block.
    dev: Vec<(usize, usize)>,
    /// Bytes of device memory each block takes when resident whole, a multiple of the
    /// mapping granularity. Its address slot is this rounded up to a page.
    caps: Vec<usize>,
    /// Bytes of each block mapped at its start.
    prefix: Vec<usize>,
    /// Ring pages each block's tail takes.
    tail_pages: Vec<usize>,
    /// Host copy of the part of each block that has ever been off the device, as pieces in
    /// order that reach the block's end. A block that has stayed on the device whole since
    /// it was packed has none, so host memory follows what is streamed.
    host: Vec<Vec<HostPiece>>,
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
    /// A pass is running; memory is not given back until it ends.
    busy: bool,
    /// Counts changes of what is resident, so holders of block addresses can tell.
    epoch: u64,
    /// The most device memory a pass has needed beyond what it kept, once one has finished.
    transient: Option<usize>,
    /// Free device memory when the first and the last pass since a change of residency had
    /// queued their work.
    free_at_pass_end: Option<(usize, usize)>,
    /// How far free memory fell from the first pass to a later one while residency last
    /// stayed unchanged for three passes or more: what the driver took outside the backend's
    /// accounting, mostly for the graphs a model captures over its first passes.
    driver_need: usize,
    /// The same for the residency in place now, and its passes so far.
    fall_since_change: usize,
    passes_since_change: usize,
    /// Passes in all.
    passes: usize,
    /// Device memory left unused after growing, on top of `transient`.
    slack: usize,
    /// Under `DK_ARENA_TRACE=1`: when the pass began. Tracing waits for the device at both
    /// ends of a pass, which slows it slightly.
    trace: Option<std::time::Instant>,
}

/// What passes of one shape have measured.
#[derive(Clone, Copy, Default)]
struct ShapeTiming {
    shape: u64,
    /// The shortest time from one pass's start to the next since the lookahead was last
    /// changed, with how many such times were seen.
    pass_period: Option<(f64, u32)>,
    /// That time with room in the ring for a whole further tail, and with the short
    /// lookahead.
    whole_s: Option<f64>,
    short_s: Option<f64>,
    /// Bytes streamed a pass when those were measured.
    streamed: usize,
}

/// Shapes whose timing is kept besides the one in hand.
const SHAPES_KEPT: usize = 8;

/// A `WeightArena` shared between the streamer that runs it and the backend, which asks it
/// for memory when an allocation is refused.
pub(crate) struct SharedArena(pub(crate) Mutex<WeightArena>);

impl VramReclaimer for SharedArena {
    fn reclaim(&self, bytes: usize, idle: bool) -> usize {
        match self.0.try_lock() {
            Ok(mut arena) => arena.reclaim(bytes, idle),
            Err(_) => 0,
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
        let gran = backend.vmm_granularity().max(1);
        let page =
            (env_usize("DK_ARENA_PAGE_MIB", DEFAULT_PAGE_MIB).max(1) << 20).div_ceil(gran) * gran;
        let n = aligned_caps.len();
        let mut dev = Vec::with_capacity(n);
        let mut total = 0usize;
        for (&cap, &raw) in aligned_caps.iter().zip(raw_caps) {
            dev.push((total, raw));
            total += cap.div_ceil(page) * page;
        }
        let range = VmmSpanRange::reserve(backend, total)?;
        let mut dma_done = Vec::with_capacity(n);
        let mut compute_done = Vec::with_capacity(n);
        for _ in 0..n {
            dma_done.push(GpuEvent::new()?);
            compute_done.push(GpuEvent::new()?);
        }
        Ok(Self {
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
            ring_pos: vec![0; n],
            prefix: vec![0; n],
            tail_pages: vec![0; n],
            streamed: Vec::new(),
            stream_idx: vec![0; n],
            caps: aligned_caps.to_vec(),
            dev,
            host: (0..n).map(|_| Vec::new()).collect(),
            ring: None,
            next_copy: 0,
            wait_cursor: 0,
            pass_open: false,
            prefetched: false,
            dma_done,
            compute_done,
            parked: true,
            busy: false,
            epoch: 0,
            transient: None,
            free_at_pass_end: None,
            driver_need: 0,
            fall_since_change: 0,
            passes_since_change: 0,
            passes: 0,
            slack: env_usize("DK_ARENA_SLACK_MIB", DEFAULT_SLACK_MIB) << 20,
            trace: (std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1"))
                .then(std::time::Instant::now),
        })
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
        self.dev.len() - self.streamed.len()
    }

    /// How many blocks from the first on are all on the device whole.
    #[inline]
    pub(crate) fn resident_prefix(&self) -> usize {
        self.streamed.first().copied().unwrap_or(self.dev.len())
    }

    #[inline]
    pub(crate) fn is_resident(&self, i: usize) -> bool {
        !self.parked && self.tail_pages[i] == 0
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
    fn lookahead_pages(&self, limit: usize) -> usize {
        if self.whole_lookahead {
            limit
        } else {
            self.lookahead.div_ceil(self.page)
        }
    }

    /// What stays resident in `avail_bytes`: the lowest tail limit that fits, then the pages
    /// left over handed to blocks at the limit, spread through the model.
    fn plan(&self, avail_bytes: usize) -> Result<Plan> {
        let n = self.dev.len();
        if self.total_bytes() <= avail_bytes {
            return Ok(Plan {
                tail_pages: vec![0; n],
                ring_pages: 0,
            });
        }
        let top = (0..n).map(|i| self.max_tail_pages(i)).max().unwrap_or(0);
        let need = |limit: usize, ahead: usize| -> usize {
            let resident: usize = (0..n)
                .map(|i| self.prefix_for(i, self.tail_under(i, limit)))
                .sum();
            resident + (limit + ahead) * self.page
        };
        // The lookahead gives way before the model is refused.
        let fit = (1..=top)
            .map(|limit| (limit, self.lookahead_pages(limit)))
            .find(|&(limit, ahead)| need(limit, ahead) <= avail_bytes)
            .or_else(|| {
                (0..self.lookahead_pages(top))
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
        })
    }

    /// Whether `avail_bytes` can run this model at all.
    pub(crate) fn can_run_in(&self, avail_bytes: usize) -> bool {
        self.plan(avail_bytes).is_ok()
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

    /// Maps every block whole; used when the model fits and blocks are then copied in one
    /// by one.
    pub(crate) fn map_all(&mut self) -> Result<()> {
        for i in 0..self.dev.len() {
            self.map_prefix(i, self.caps[i])?;
        }
        self.tail_pages.fill(0);
        self.streamed.clear();
        self.parked = false;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    /// Copies what is resident of block `i` from `src`, the block as packed in page-locked
    /// memory, which must stay alive until `stream` has run the copy.
    pub(crate) fn copy_block_in(&mut self, i: usize, src: &[u8], stream: *mut c_void) -> Result<()> {
        self.dev[i].1 = src.len();
        let resident = self.prefix[i].min(src.len());
        self.range
            .copy_from_host(self.dev[i].0, &src[..resident], stream, true)
    }

    /// Adopts `buf`, which holds block `i` from the end of its resident part on, as the host
    /// copy of that part. `copy_block_in` has run for the block.
    pub(crate) fn set_host_tail(&mut self, i: usize, buf: PinnedHostBuffer) {
        let start = self.prefix[i].min(self.dev[i].1);
        self.host[i] = vec![HostPiece {
            start,
            len: self.dev[i].1 - start,
            buf,
        }];
    }

    /// A host buffer of `len` bytes, page-locked for the device when the quota allows.
    fn host_buffer(len: usize) -> Result<PinnedHostBuffer> {
        let mut buf = PinnedHostBuffer::alloc_huge_unpinned(len.max(4096))?;
        buf.touch_on_every_core();
        buf.try_register_cuda();
        Ok(buf)
    }

    /// Adopts `buf`, whose first `len` bytes are block `i` as packed, as the host copy of a
    /// block that is streamed whole.
    pub(crate) fn set_host_block(&mut self, i: usize, buf: PinnedHostBuffer, len: usize) {
        self.dev[i].1 = len;
        self.host[i] = vec![HostPiece { start: 0, len, buf }];
    }

    /// Where the host copy of block `i` starts; the block's length when it has none.
    fn host_start(&self, i: usize) -> usize {
        self.host[i].first().map_or(self.dev[i].1, |p| p.start)
    }

    /// The host copy of bytes `from..to` of block `i`, in order, each with whether it is
    /// page-locked for the device.
    fn host_bytes(&self, i: usize, from: usize, to: usize) -> Result<Vec<(&[u8], bool)>> {
        if from >= to {
            return Ok(Vec::new());
        }
        if self.host_start(i) > from {
            bail!("weight block {i} has no host copy of byte {from} to load from");
        }
        Ok(self.host[i]
            .iter()
            .filter(|p| p.start < to && from < p.start + p.len)
            .map(|p| {
                let a = from.max(p.start) - p.start;
                let b = to.min(p.start + p.len) - p.start;
                (&p.buf.as_slice()[a..b], p.buf.is_registered())
            })
            .collect())
    }

    /// Queues copies to new host buffers of what the host lacks of each block from
    /// `keep(i)` bytes on. The copies have run once `dma_stream` is synchronized.
    fn save_to_host(&mut self, keep: impl Fn(usize) -> usize) -> Result<()> {
        let unsaved: Vec<(usize, usize, usize)> = (0..self.dev.len())
            .filter_map(|i| {
                let from = keep(i);
                let to = self.prefix[i].min(self.host_start(i)).min(self.dev[i].1);
                (from < to).then_some((i, from, to))
            })
            .collect();
        // Host buffers are made side by side: page-locking one takes from tens of
        // milliseconds to over a second.
        let bufs: Vec<Result<PinnedHostBuffer>> = unsaved
            .par_iter()
            .map(|&(_, from, to)| Self::host_buffer(to - from))
            .collect();
        for ((i, from, to), buf) in unsaved.into_iter().zip(bufs) {
            let mut buf = buf?;
            let pinned = buf.is_registered();
            self.range.copy_to_host(
                self.dev[i].0 + from,
                &mut buf.as_mut_slice()[..to - from],
                self.backend.dma_stream(),
                pinned,
            )?;
            self.host[i].insert(
                0,
                HostPiece {
                    start: from,
                    len: to - from,
                    buf,
                },
            );
        }
        Ok(())
    }

    /// Queues the load of bytes `from..to` of block `i`, which are mapped, from the host.
    fn load_from_host(&self, i: usize, from: usize, to: usize) -> Result<()> {
        let to = to.min(self.dev[i].1);
        let mut at = from;
        for (src, pinned) in self.host_bytes(i, from, to)? {
            self.range
                .copy_from_host(self.dev[i].0 + at, src, self.backend.dma_stream(), pinned)?;
            at += src.len();
        }
        Ok(())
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
        let ring = VmmRing::alloc(&self.backend, plan.ring_pages * self.page, self.page)?;
        let mut pos = 0usize;
        for (k, &i) in self.streamed.iter().enumerate() {
            self.stream_idx[i] = k;
            self.ring_pos[i] = pos;
            self.range.map_ring_pages(
                self.dev[i].0 + self.prefix[i],
                &ring,
                pos / self.page,
                self.tail_pages[i],
            )?;
            pos += self.tail_pages[i] * self.page;
        }
        self.ring = Some(ring);
        Ok(())
    }

    fn settle(&mut self) {
        self.pass_open = false;
        self.prefetched = false;
        self.parked = false;
        // The time since the last pass now includes this change.
        self.pass_began = None;
        self.free_at_pass_end = None;
        // A fall another user of the device caused is forgotten at the change after next.
        if self.passes_since_change >= 3 {
            self.driver_need = self.fall_since_change;
        }
        self.fall_since_change = 0;
        self.passes_since_change = 0;
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Decides what stays resident in `avail_bytes`, maps it, and sets up the ring, before
    /// any block is packed. Returns the bytes of each block that are resident and whether it
    /// has a tail: the caller gives a block with a resident part to `copy_block_in` and the
    /// rest of it, when it has a tail, to `set_host_tail`; a block with nothing resident goes
    /// to `set_host_block`. Then it calls `finish_load`.
    pub(crate) fn begin_load(&mut self, avail_bytes: usize) -> Result<Vec<(usize, bool)>> {
        let plan = self.plan(avail_bytes)?;
        for i in 0..self.dev.len() {
            self.map_prefix(i, self.prefix_for(i, plan.tail_pages[i]))?;
        }
        self.place_tails(plan)?;
        Ok((0..self.dev.len())
            .map(|i| (self.prefix[i], self.tail_pages[i] > 0))
            .collect())
    }

    /// Ends the load `begin_load` started, once every block has been handed over.
    pub(crate) fn finish_load(&mut self) {
        self.settle();
        let _ = self.measure_link();
    }

    /// Times a copy into the ring once, for `wanted_lookahead`. Nothing may be queued that
    /// reads the ring.
    fn measure_link(&mut self) -> Result<()> {
        let (Some(ring), Some(&first), None) = (&self.ring, self.streamed.first(), self.link_rate)
        else {
            return Ok(());
        };
        let pieces = self.host_bytes(first, self.prefix[first], self.dev[first].1)?;
        let Some(&(src, pinned)) = pieces.first() else {
            return Ok(());
        };
        let len = src.len().min(128 << 20).min(ring.len_bytes());
        if len < (16 << 20) {
            return Ok(());
        }
        self.backend.sync_dma()?;
        let t = std::time::Instant::now();
        ring.copy_from_host(0, &src[..len], self.backend.dma_stream(), pinned)?;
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
    fn wanted_whole_lookahead(&self) -> Option<bool> {
        if !self.tune_lookahead || self.streamed.is_empty() {
            return None;
        }
        let want = match (self.timing.whole_s, self.timing.short_s) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(whole), Some(short)) => whole <= short,
        };
        (want != self.whole_lookahead).then_some(want)
    }

    fn streamed_bytes(&self) -> usize {
        self.streamed
            .iter()
            .map(|&i| self.dev[i].1.saturating_sub(self.prefix[i]))
            .sum()
    }

    /// Says which shape the passes from here on have. Each shape keeps its own timing.
    pub(crate) fn set_shape(&mut self, shape: u64) {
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
        self.other_shapes.push(std::mem::replace(&mut self.timing, timing));
    }

    /// Counts the time since the last pass began, if one did, as one pass of the shape in
    /// hand under the lookahead in use.
    fn close_pass_period(&mut self, now: std::time::Instant) {
        let Some(began) = self.pass_began.take() else {
            return;
        };
        let period = (now - began).as_secs_f64();
        let (least, seen) = match self.timing.pass_period {
            Some((least, seen)) => (least.min(period), seen + 1),
            None => (period, 1),
        };
        self.timing.pass_period = Some((least, seen));
        // The first time after a change takes in the change.
        if seen < 2 || !self.tune_lookahead {
            return;
        }
        // A quarter more or fewer bytes to stream is another trade: both are timed again.
        let streamed = self.streamed_bytes();
        if self.timing.streamed.abs_diff(streamed) * 4 > self.timing.streamed {
            self.timing.whole_s = None;
            self.timing.short_s = None;
            self.timing.streamed = streamed;
        }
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
    fn refit(&mut self, avail_bytes: usize) -> Result<()> {
        let plan = self.plan(avail_bytes)?;
        let moved = self.apply(plan, avail_bytes);
        if moved.is_err() && !self.parked {
            // Part way through, the tails have no ring behind them. Everything goes to the
            // host so the arena is whole again, parked.
            self.range.unmap_ring_pages();
            self.ring = None;
            if self.save_to_host(|_| 0).is_ok() && self.backend.sync_dma().is_ok() {
                self.release_all();
            }
        }
        moved
    }

    fn apply(&mut self, plan: Plan, avail_bytes: usize) -> Result<()> {
        let n = self.dev.len();
        let target: Vec<usize> = (0..n)
            .map(|i| self.prefix_for(i, plan.tail_pages[i]))
            .collect();
        self.save_to_host(|i| target[i])?;
        self.backend.sync_dma()?;
        self.range.unmap_ring_pages();
        self.ring = None;
        for i in 0..n {
            if target[i] < self.prefix[i] {
                self.unmap_prefix(i, target[i]);
            }
        }
        for i in 0..n {
            let from = self.prefix[i];
            if target[i] > from {
                self.map_prefix(i, target[i])?;
                self.load_from_host(i, from, target[i])?;
            }
        }
        if self.trace.is_some() {
            let resident: usize = self.prefix.iter().sum();
            eprintln!(
                "weight arena residency for {} MiB: {} MiB resident, ring {} MiB",
                avail_bytes >> 20,
                resident >> 20,
                (plan.ring_pages * self.page) >> 20
            );
        }
        self.place_tails(plan)?;
        self.settle();
        self.measure_link()
    }

    #[inline]
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Bytes to give back so the driver has twice its floor, once the device has less than
    /// half of it free: what took the memory may take more.
    pub(crate) fn driver_deficit(&self) -> usize {
        let free = self.backend.free_hardware_vram_bytes();
        if self.parked || free >= DRIVER_FLOOR / 2 {
            0
        } else {
            2 * DRIVER_FLOOR - free
        }
    }

    /// The memory to take when free memory exceeds what a pass has been seen to need: the
    /// allowance a model leaves at load is a guess, and every spare GiB kept off the device
    /// costs about 45 ms a step on a PCIe 4 link.
    pub(crate) fn growth_target(&self) -> Option<usize> {
        if self.parked || self.busy || self.streamed.is_empty() {
            return None;
        }
        let keep_free = self.transient? + self.slack + DRIVER_FLOOR;
        // The driver takes memory outside the backend's accounting for the graphs a model
        // captures over its first passes (`MiniMax-H3`: 100 MiB over three passes), frees it
        // when a change of residency drops them, and takes it again. Growing after the first
        // pass left the third nothing. So a model's first three passes only show what the
        // driver takes, that much stays free beside the floor from then on, and no more is
        // taken than was free with the last pass queued.
        if self.passes < 3 {
            return None;
        }
        // The driver's memory comes out of what the device has free and is no part of the
        // budget. The floor covers a need of up to half of itself.
        let need = self.driver_need.max(self.fall_since_change);
        let need = if need > DRIVER_FLOOR / 2 { need } else { 0 };
        let last = self.free_at_pass_end.map_or(usize::MAX, |(_, last)| last);
        let unused = self
            .backend
            .vram_budget_bytes()
            .saturating_sub(self.backend.allocated_vram_bytes())
            .min(self.backend.free_hardware_vram_bytes().min(last).saturating_sub(need));
        if unused < keep_free + 2 * self.page {
            return None;
        }
        // Worth a refit, which drops captured graphs, only when more weights end up resident.
        let target = self.held_bytes() + unused - keep_free;
        let plan = self.plan(target).ok()?;
        let resident: usize = (0..self.dev.len())
            .map(|i| self.prefix_for(i, plan.tail_pages[i]))
            .sum();
        (resident > self.prefix.iter().sum()).then_some(target)
    }

    /// Takes `target_bytes` of device memory in all. No device work may be queued against the
    /// arena.
    pub(crate) fn grow_to(&mut self, target_bytes: usize) -> Result<()> {
        self.refit(target_bytes)?;
        self.backend.sync_dma()
    }

    /// Frees about `bytes` for another user of the device. Refuses during a pass, and, unless
    /// the backend is idle, for a fully resident model, whose block addresses running code may
    /// hold.
    fn reclaim(&mut self, bytes: usize, idle: bool) -> usize {
        if self.parked
            || self.busy
            || self.backend.is_capturing_graph()
            || (!idle && self.streamed.is_empty())
            || self.backend.sync_all().is_err()
        {
            return 0;
        }
        self.shrink(bytes).unwrap_or(0)
    }

    fn release_all(&mut self) {
        self.range.unmap_ring_pages();
        self.ring = None;
        self.range.unmap_all();
        self.prefix.fill(0);
        for i in 0..self.dev.len() {
            self.tail_pages[i] = self.max_tail_pages(i);
        }
        self.streamed = (0..self.dev.len()).collect();
        self.pass_open = false;
        self.prefetched = false;
        self.parked = true;
        self.epoch = self.epoch.wrapping_add(1);
    }

    /// Gives all device memory back, keeping every block on the host. Returns the bytes freed.
    /// No device work may be queued against the arena.
    pub(crate) fn park(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = self.held_bytes();
        self.save_to_host(|_| 0)?;
        self.backend.sync_dma()?;
        self.release_all();
        Ok(freed)
    }

    /// Maps what fits in `avail_bytes` and loads it from the host copy.
    pub(crate) fn resume(&mut self, avail_bytes: usize) -> Result<()> {
        if !self.parked {
            return Ok(());
        }
        if let Err(e) = self.refit(avail_bytes) {
            self.release_all();
            return Err(e);
        }
        self.backend.sync_dma()
    }

    /// Gives back at least `bytes` of device memory, copying weights off the device only the
    /// first time they leave. Returns the bytes freed. No device work may be queued against
    /// the arena.
    pub(crate) fn shrink(&mut self, bytes: usize) -> Result<usize> {
        if self.parked || bytes == 0 {
            return Ok(0);
        }
        let held = self.held_bytes();
        self.refit(held.saturating_sub(bytes))?;
        self.backend.sync_dma()?;
        Ok(held.saturating_sub(self.held_bytes()))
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
        for (src, pinned) in self.host_bytes(i, self.prefix[i], self.dev[i].1)? {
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
                    ring.copy_from_host(
                        p,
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
        }
        self.wait_cursor = j;
        self.dma_done[i].record(dma_stream)?;
        if k < count {
            self.next_copy = k + 1;
        } else {
            self.prefetched = true;
        }
        Ok(())
    }

    /// Starts a pass over the blocks and starts loading the first tail.
    pub(crate) fn begin_pass(&mut self) -> Result<()> {
        self.busy = true;
        let Some(&last) = self.streamed.last() else {
            return Ok(());
        };
        self.backend.reset_vmm_high_water();
        let dma_stream = self.backend.dma_stream();
        if self.pass_open {
            // The last pass stopped part way; its queued work is not covered by an event.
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
        } else {
            self.queue_streamed(0)
        }
    }

    /// Ends the pass `begin_pass` started, however it went.
    pub(crate) fn end_pass(&mut self) {
        self.busy = false;
    }

    /// Makes block `i` readable by work queued on `compute_stream` from now until `done(i)`,
    /// and returns its address.
    pub(crate) fn acquire(&mut self, i: usize, compute_stream: *mut c_void) -> Result<*const c_void> {
        if self.tail_pages[i] > 0 {
            let k = self.stream_idx[i];
            if self.next_copy <= k {
                self.queue_streamed(k)?;
            }
            self.dma_done[i].wait_on(compute_stream)?;
        }
        Ok(self.block_ptr(i))
    }

    /// Marks block `i`'s work as queued on `compute_stream` and, after a streamed block,
    /// starts loading the next tail.
    pub(crate) fn done(&mut self, i: usize, compute_stream: *mut c_void) -> Result<()> {
        if self.tail_pages[i] > 0 {
            self.compute_done[i].record(compute_stream)?;
            let k = self.stream_idx[i];
            // After the last tail this queues the first one for the next pass.
            self.queue_streamed(k + 1)?;
        }
        if i + 1 == self.dev.len() && self.pass_open {
            self.pass_open = false;
            let needed = self.backend.vmm_transient_bytes();
            self.transient = Some(self.transient.map_or(needed, |t| t.max(needed)));
            let free = self.backend.free_hardware_vram_bytes();
            let first = self.free_at_pass_end.map_or(free, |(first, _)| first);
            self.fall_since_change = self
                .fall_since_change
                .max(first.saturating_sub(free))
                .min(DRIVER_NEED_CAP);
            self.passes_since_change += 1;
            self.free_at_pass_end = Some((first, free));
            self.passes += 1;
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
                    "weight arena pass: budget leaves {} MiB, device reports {} MiB free; {} MiB resident, ring {} MiB, held {} MiB, transient {} MiB; {} MiB streamed, pass {:.0} ms, link alone would take {:.0} ms at {:.1} GiB/s",
                    self.backend
                        .vram_budget_bytes()
                        .saturating_sub(self.backend.allocated_vram_bytes())
                        >> 20,
                    self.backend.free_hardware_vram_bytes() >> 20,
                    self.prefix.iter().sum::<usize>() >> 20,
                    self.ring.as_ref().map_or(0, |r| r.len_bytes()) >> 20,
                    self.held_bytes() >> 20,
                    needed >> 20,
                    streamed >> 20,
                    ms,
                    if rate > 0.0 { streamed as f64 / 1073741824.0 / rate * 1e3 } else { 0.0 },
                    rate
                );
            }
        }
        Ok(())
    }
}
