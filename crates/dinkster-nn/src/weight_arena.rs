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

/// The start of every block as packed, in a file mapped into the process.
///
/// What is resident of a block has to be on the host as well by the time the device memory
/// is given back. Read back into host buffers it stays in memory for good; in a file the
/// kernel writes it out and gives the memory to whoever needs it.
///
/// The file is kept in the directory `DK_WEIGHT_FILE_DIR` names and found again by what the
/// model's first packed block holds, so a later load of the same weights writes nothing.
/// Each block is checked against a hash of it as packed, so a file that holds other weights
/// under the same name is overwritten, never read.
struct HostFile {
    map: memmap2::MmapMut,
    /// Held for its lock: one process writes a file at a time.
    _file: std::fs::File,
    /// Offset of each block in the file.
    off: Vec<usize>,
    /// Bytes of each block, from its start, that the file holds and this load has checked
    /// against the block as packed.
    have: Vec<usize>,
    /// The same as the file's table has it, from whichever load wrote it.
    stored: Vec<usize>,
    wrote: bool,
}

const HOST_FILE_MAGIC: u64 = 0x314b_5754_4853_4b44;
/// Header words before the table: magic, block count, whether a writer is still at work.
const HOST_FILE_HEAD: usize = 3;
/// Table words a block: bytes held, packed length, hash of the block as packed.
const HOST_FILE_ROW: usize = 3;
const DEFAULT_HOST_FILE_LIMIT_GIB: usize = 100;

/// A hash of `bytes` for telling one packing of a block from another; not for adversaries.
fn hash_packed(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(K).rotate_left(29);
    bytes
        .par_chunks(1 << 20)
        .map(|chunk| {
            let mut h = chunk.len() as u64;
            let mut words = chunk.chunks_exact(8);
            for w in &mut words {
                h = mix(h, u64::from_le_bytes(w.try_into().unwrap()));
            }
            for &b in words.remainder() {
                h = mix(h, b as u64);
            }
            h
        })
        .collect::<Vec<u64>>()
        .into_iter()
        .fold(bytes.len() as u64, mix)
}

impl HostFile {
    fn word(&self, w: usize) -> u64 {
        u64::from_le_bytes(self.map[w * 8..w * 8 + 8].try_into().unwrap())
    }

    fn set_word(&mut self, w: usize, v: u64) {
        self.map[w * 8..w * 8 + 8].copy_from_slice(&v.to_le_bytes());
    }

    fn row(i: usize) -> usize {
        HOST_FILE_HEAD + i * HOST_FILE_ROW
    }

    /// Removes the oldest files in `dir` while the others and `adding` bytes pass the limit
    /// `DK_WEIGHT_FILE_MAX_GIB` sets.
    fn make_room(dir: &std::path::Path, keep: &std::path::Path, adding: u64) {
        let limit = (env_usize("DK_WEIGHT_FILE_MAX_GIB", DEFAULT_HOST_FILE_LIMIT_GIB) as u64) << 30;
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = entries
            .flatten()
            .filter(|e| e.path() != keep && e.path().extension().is_some_and(|x| x == "dkw"))
            .filter_map(|e| {
                let meta = e.metadata().ok()?;
                Some((meta.modified().ok()?, meta.len(), e.path()))
            })
            .collect();
        files.sort();
        let mut total: u64 = adding + files.iter().map(|f| f.1).sum::<u64>();
        for (_, len, path) in files {
            if total <= limit {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                total -= len;
            }
        }
    }

    /// The file for a model of blocks of at most `raw_caps` bytes whose block `first` packs
    /// to `packed`, made when there is none. `None` without a directory, or when another
    /// process has the file.
    fn open(raw_caps: &[usize], first: usize, packed: &[u8]) -> Option<Self> {
        let dir = std::path::PathBuf::from(std::env::var_os("DK_WEIGHT_FILE_DIR")?);
        let n = raw_caps.len();
        let table = ((HOST_FILE_HEAD + n * HOST_FILE_ROW) * 8).div_ceil(4096) * 4096;
        let mut off = Vec::with_capacity(n);
        let mut total = table;
        let mut key = hash_packed(packed) ^ (first as u64).wrapping_mul(0x100_0000_01b3);
        for &cap in raw_caps {
            off.push(total);
            total += cap.div_ceil(4096) * 4096;
            key = (key ^ cap as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(31);
        }
        let path = dir.join(format!("weights-{key:016x}.dkw"));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .ok()?;
        file.try_lock().ok()?;
        let fresh = file.metadata().ok()?.len() != total as u64;
        if fresh {
            Self::make_room(&dir, &path, total as u64);
            file.set_len(0).ok()?;
            file.set_len(total as u64).ok()?;
        }
        let _ = file.set_modified(std::time::SystemTime::now());
        // SAFETY: the lock keeps other processes of this program from changing the file.
        let map = unsafe { memmap2::MmapMut::map_mut(&file) }.ok()?;
        let mut this = Self {
            map,
            _file: file,
            off,
            have: vec![0; n],
            stored: vec![0; n],
            wrote: false,
        };
        // A file a writer did not finish may hold a table ahead of its blocks.
        if !fresh && this.word(0) == HOST_FILE_MAGIC && this.word(1) == n as u64 && this.word(2) == 0 {
            for i in 0..n {
                this.stored[i] = (this.word(Self::row(i)) as usize).min(raw_caps[i]);
            }
        } else {
            for w in 0..HOST_FILE_HEAD + n * HOST_FILE_ROW {
                this.set_word(w, 0);
            }
            this.set_word(0, HOST_FILE_MAGIC);
            this.set_word(1, n as u64);
        }
        Some(this)
    }

    /// Makes the file hold the first `resident` bytes of block `i`, which packs to `packed`.
    fn put(&mut self, i: usize, packed: &[u8], resident: usize) -> Result<()> {
        let hash = hash_packed(packed);
        let row = Self::row(i);
        let same = self.stored[i] > 0
            && self.word(row + 1) == packed.len() as u64
            && self.word(row + 2) == hash;
        let from = if same { self.stored[i].min(resident) } else { 0 };
        if same && from == resident {
            self.have[i] = self.stored[i].min(packed.len());
            return Ok(());
        }
        if !self.wrote {
            self.wrote = true;
            self.set_word(2, 1);
            self.map.flush_range(0, 4096)?;
        }
        let at = self.off[i];
        par_copy_bytes(&mut self.map[at + from..at + resident], &packed[from..resident]);
        self.have[i] = resident;
        self.stored[i] = resident;
        self.set_word(row, resident as u64);
        self.set_word(row + 1, packed.len() as u64);
        self.set_word(row + 2, hash);
        Ok(())
    }

    fn bytes(&self, i: usize, from: usize, to: usize) -> &[u8] {
        &self.map[self.off[i] + from..self.off[i] + to]
    }
}

impl Drop for HostFile {
    fn drop(&mut self) {
        // The table says the blocks are whole only once they are on the disk.
        if self.wrote && self.map.flush().is_ok() {
            self.set_word(2, 0);
            let _ = self.map.flush_range(0, 4096);
        }
    }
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
    /// The start of each block as it was packed, when a directory for it is set.
    file: Option<HostFile>,
    /// The file has been looked for; a model has one from its first resident block on or
    /// not at all.
    file_tried: bool,
    /// The most bytes each block packs to.
    raw_caps: Vec<usize>,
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

/// While alive, the arena it was taken from gives no memory back.
pub struct AddressLease(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for AddressLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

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
            file: None,
            file_tried: false,
            raw_caps: raw_caps.to_vec(),
            ring: None,
            next_copy: 0,
            wait_cursor: 0,
            pass_open: false,
            prefetched: false,
            dma_done,
            compute_done,
            parked: true,
            busy: false,
            leases: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            epoch: 0,
            transient: None,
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
        if !self.file_tried {
            self.file_tried = true;
            self.file = HostFile::open(&self.raw_caps, i, src);
        }
        if let Some(file) = &mut self.file {
            if resident > 0 && file.put(i, src, resident).is_err() {
                self.file = None;
            }
        }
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
        // Another user of the device is waiting for the memory these buffers free.
        buf.use_ordinary_pages();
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
        let mut out = Vec::new();
        let buffered_from = self.host_start(i);
        if buffered_from > from {
            let upto = to.min(buffered_from);
            match &self.file {
                Some(file) if file.have[i] >= upto => out.push((file.bytes(i, from, upto), false)),
                _ => bail!("weight block {i} has no host copy of byte {from} to load from"),
            }
        }
        out.extend(
            self.host[i]
                .iter()
                .filter(|p| p.start < to && from < p.start + p.len)
                .map(|p| {
                    let a = from.max(p.start) - p.start;
                    let b = to.min(p.start + p.len) - p.start;
                    (&p.buf.as_slice()[a..b], p.buf.is_registered())
                }),
        );
        Ok(out)
    }

    /// Bytes of block `i`, from its start, that the file holds.
    fn filed(&self, i: usize) -> usize {
        self.file.as_ref().map_or(0, |f| f.have[i])
    }

    /// Copies from the file to page-locked buffers what the blocks stream and the host has
    /// only in the file, which the link reads slowly. Weights that left the device while
    /// nothing ran, and are back before the next pass, never take such a buffer.
    fn buffer_filed_tails(&mut self) -> Result<()> {
        let wanted: Vec<(usize, usize, usize)> = (0..self.dev.len())
            .filter_map(|i| {
                let from = self.prefix[i];
                let to = self.host_start(i).min(self.filed(i)).min(self.dev[i].1);
                (from < to).then_some((i, from, to))
            })
            .collect();
        let bufs: Vec<Result<PinnedHostBuffer>> = wanted
            .par_iter()
            .map(|&(_, from, to)| Self::host_buffer(to - from))
            .collect();
        for ((i, from, to), buf) in wanted.into_iter().zip(bufs) {
            let mut buf = buf?;
            if let Some(file) = &self.file {
                par_copy_bytes(&mut buf.as_mut_slice()[..to - from], file.bytes(i, from, to));
            }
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

    /// Frees the host buffers of weights that are resident and in the file. No device work
    /// may be queued against the arena.
    fn drop_buffers_of_filed_resident(&mut self) {
        for i in 0..self.dev.len() {
            let covered = self.prefix[i].min(self.filed(i));
            self.host[i].retain(|p| p.start + p.len > covered);
        }
    }

    /// Queues copies to new host buffers of what the host lacks of each block from
    /// `keep(i)` bytes on. The copies have run once `dma_stream` is synchronized.
    fn save_to_host(&mut self, keep: impl Fn(usize) -> usize) -> Result<()> {
        let unsaved: Vec<(usize, usize, usize)> = (0..self.dev.len())
            .filter_map(|i| {
                let from = keep(i).max(self.filed(i).min(self.host_start(i)));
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

    /// Starts a load that leaves the arena parked, for a device with no room to run the
    /// model now. The caller gives every block to `set_host_block`; `resume` places them.
    pub(crate) fn begin_load_parked(&mut self) -> Vec<(usize, bool)> {
        self.release_all();
        vec![(0, true); self.dev.len()]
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
        if !pinned && self.file.is_some() {
            // The first pass copies this tail to a page-locked buffer; the link is timed then.
            return Ok(());
        }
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
        self.drop_buffers_of_filed_resident();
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

    /// Device memory nothing holds, as the smaller of what the budget and the device allow.
    fn unused_device_bytes(&self) -> usize {
        self.backend
            .vram_budget_bytes()
            .saturating_sub(self.backend.allocated_vram_bytes())
            .min(self.backend.free_hardware_vram_bytes())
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
        let unused = self.unused_device_bytes();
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

    /// Keeps the arena from giving memory back until the lease is dropped, for code that
    /// holds block addresses outside a pass.
    pub(crate) fn lease_addresses(&self) -> AddressLease {
        self.leases.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        AddressLease(Arc::clone(&self.leases))
    }

    /// Frees about `bytes` for another user of the device. Refuses during a pass and while
    /// block addresses are leased. A fully resident model starts streaming when it gives
    /// memory back: its blocks keep their addresses and what it holds is told by `epoch`.
    fn reclaim(&mut self, bytes: usize, _idle: bool) -> usize {
        if self.parked
            || self.busy
            || self.leases.load(std::sync::atomic::Ordering::Acquire) > 0
            || self.backend.is_capturing_graph()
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

    /// The least device memory the model runs in: a ring for the longest tail, with no
    /// lookahead, and what each block keeps resident beside it.
    fn min_bytes(&self) -> usize {
        let n = self.dev.len();
        let top = (0..n).map(|i| self.max_tail_pages(i)).max().unwrap_or(0);
        let resident: usize = (0..n)
            .map(|i| self.prefix_for(i, self.tail_under(i, top)))
            .sum();
        resident + top * self.page
    }

    /// Gives back `bytes` of device memory or more, or as much as leaves the model able to
    /// run, copying weights off the device only the first time they leave. Returns the bytes
    /// freed. No device work may be queued against the arena.
    pub(crate) fn shrink(&mut self, bytes: usize) -> Result<usize> {
        if self.parked || bytes == 0 {
            return Ok(0);
        }
        let held = self.held_bytes();
        let target = held.saturating_sub(bytes).max(self.min_bytes());
        if target >= held {
            return Ok(0);
        }
        self.refit(target)?;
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
        if self.file.is_some() {
            self.buffer_filed_tails()?;
        }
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
