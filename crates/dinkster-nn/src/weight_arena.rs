//! One model's weight blocks on the device (`WeightArena`).
//!
//! Under memory pressure a step costs at least the bytes that are not on the device divided
//! by the link rate, and exactly that when the link never idles. The arena is built for both:
//!
//! - Every block has a fixed address in one reserved range. A resident block is mapped
//!   there; making a block resident or not maps or unmaps that block alone.
//! - The other blocks are copied each pass, in order, through one ring of device memory that
//!   stays mapped. The ring is as long as the largest streamed block plus a lookahead, where
//!   one staging slot per block in flight needs two or three times the largest block. It is
//!   mapped twice back to back so a block that wraps is still contiguous.
//! - Resident blocks are spread evenly through the model, not gathered at its start, so the
//!   link copies the next streamed block while resident blocks compute. With a resident
//!   prefix the link idles for as long as that prefix runs.
//!
//! Nothing in a pass waits on the host: a copy that would overwrite a block still in use is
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

pub(crate) struct WeightArena {
    backend: Arc<CudaBackend>,
    range: VmmSpanRange,
    /// Ring lengths are multiples of this.
    page: usize,
    /// Ring bytes beyond the largest streamed block: what the link copies of the next block
    /// while the current one computes.
    lookahead: usize,
    /// `lookahead` is chosen from what passes measure unless the environment set it.
    tune_lookahead: bool,
    /// Bytes a second the link copied into the ring when last measured.
    link_rate: Option<f64>,
    /// When the last pass began, and the shortest time from one pass's start to the next
    /// since the resident set last changed, with how many such times were seen.
    pass_began: Option<std::time::Instant>,
    pass_period: Option<(f64, u32)>,
    /// Device byte offset in `range` and length of each block.
    dev: Vec<(usize, usize)>,
    /// Bytes of address space each block has, a multiple of the mapping granularity.
    caps: Vec<usize>,
    /// Host copy of each block that has ever been off the device. A block that has stayed on
    /// the device since it was packed has none, so host memory follows what is streamed.
    host: Vec<Option<PinnedHostBuffer>>,
    /// Whether each block is mapped in `range`.
    on_device: Vec<bool>,
    /// The blocks that are not, in order.
    streamed: Vec<usize>,
    /// Each streamed block's index in `streamed`.
    stream_idx: Vec<usize>,
    /// Present while `streamed` is not empty and the arena is not parked.
    ring: Option<VmmRing>,
    /// Start of each streamed block in the ring, counted from `0` at the start of a pass and
    /// not wrapped; a block's address is its start modulo the ring length.
    ring_pos: Vec<usize>,
    /// Index in `streamed` of the first block whose copy the current pass has not queued.
    next_copy: usize,
    /// Index in `streamed` of the first block of the current pass whose completion the copy
    /// stream does not wait on yet.
    wait_cursor: usize,
    /// A pass started and its last block has not been queued.
    pass_open: bool,
    /// The first streamed block's copy for the next pass is already queued.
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
    /// Device memory left unused after growing, on top of `transient`.
    slack: usize,
    /// Under `DK_ARENA_TRACE=1`: when the pass began. Tracing waits for the device at both
    /// ends of a pass, which slows it slightly.
    trace: Option<std::time::Instant>,
}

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
        let mut dev = Vec::with_capacity(aligned_caps.len());
        let mut total = 0usize;
        for (&cap, &raw) in aligned_caps.iter().zip(raw_caps) {
            dev.push((total, raw));
            total += cap;
        }
        let range = VmmSpanRange::reserve(backend, total)?;
        let mut dma_done = Vec::with_capacity(dev.len());
        let mut compute_done = Vec::with_capacity(dev.len());
        for _ in 0..dev.len() {
            dma_done.push(GpuEvent::new()?);
            compute_done.push(GpuEvent::new()?);
        }
        Ok(Self {
            backend: Arc::clone(backend),
            range,
            page,
            lookahead: env_usize("DK_ARENA_LOOKAHEAD_MIB", DEFAULT_LOOKAHEAD_MIB) << 20,
            tune_lookahead: std::env::var_os("DK_ARENA_LOOKAHEAD_MIB").is_none(),
            link_rate: None,
            pass_began: None,
            pass_period: None,
            ring_pos: vec![0; dev.len()],
            on_device: vec![false; dev.len()],
            streamed: Vec::new(),
            stream_idx: vec![0; dev.len()],
            caps: aligned_caps.to_vec(),
            dev,
            host: (0..aligned_caps.len()).map(|_| None).collect(),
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

    /// How many blocks stay on the device.
    #[inline]
    pub(crate) fn num_resident(&self) -> usize {
        self.dev.len() - self.streamed.len()
    }

    /// How many blocks from the first on are all resident.
    #[inline]
    pub(crate) fn resident_prefix(&self) -> usize {
        self.streamed.first().copied().unwrap_or(self.dev.len())
    }

    #[inline]
    pub(crate) fn is_resident(&self, i: usize) -> bool {
        self.on_device[i]
    }

    /// The address block `i` is read at; a streamed block's is valid for work queued between
    /// its `acquire` and `done`.
    #[inline]
    pub(crate) fn block_ptr(&self, i: usize) -> *const c_void {
        if self.on_device[i] {
            return self.range.ptr_offset(self.dev[i].0) as *const c_void;
        }
        match &self.ring {
            Some(ring) => ring.ptr_at(self.ring_pos[i]) as *const c_void,
            None => std::ptr::null(),
        }
    }

    pub(crate) fn block_lens(&self) -> Vec<usize> {
        self.dev.iter().map(|&(_, len)| len).collect()
    }

    /// Picks resident blocks worth up to `budget` bytes, spread evenly through the model by
    /// size: each block earns its share of the budget and is resident once the running sum
    /// covers it.
    fn spread(&self, budget: usize) -> Vec<bool> {
        let total = self.total_bytes().max(1) as f64;
        let share = (budget as f64 / total).min(1.0);
        let mut credit = 0.0f64;
        self.caps
            .iter()
            .map(|&cap| {
                credit += cap as f64 * share;
                let resident = credit >= cap as f64;
                if resident {
                    credit -= cap as f64;
                }
                resident
            })
            .collect()
    }

    /// Which blocks stay resident and how long the ring is for `avail_bytes` of memory.
    ///
    /// From nothing on the device this is `fresh_plan`. Otherwise the resident set is changed
    /// as little as the memory allows, toward that plan: a block that leaves the device for
    /// the first time has to be copied to the host, and one that returns has to be loaded.
    fn plan(&self, avail_bytes: usize) -> Result<(Vec<bool>, usize)> {
        let (ideal, ideal_ring) = self.fresh_plan(avail_bytes)?;
        if self.parked || !self.on_device.contains(&true) || !ideal.contains(&false) {
            return Ok((ideal, ideal_ring));
        }
        let n = self.dev.len();
        let round = |b: usize| b.div_ceil(self.page) * self.page;
        let ring_for = |set: &[bool]| {
            let largest = (0..n)
                .filter(|&i| !set[i])
                .map(|i| self.dev[i].1)
                .max()
                .unwrap_or(0);
            round(largest + self.lookahead)
        };
        let mut set = self.on_device.clone();
        let mut bytes: usize = (0..n).filter(|&i| set[i]).map(|i| self.caps[i]).sum();
        // Too much: blocks the fresh plan would not keep go first, and among those the ones
        // that already have a host copy, then the largest.
        while bytes + ring_for(&set) > avail_bytes {
            let Some(drop) = (0..n)
                .filter(|&i| set[i])
                .max_by_key(|&i| (!ideal[i], self.host[i].is_some(), self.caps[i]))
            else {
                return Ok((ideal, ideal_ring));
            };
            set[drop] = false;
            bytes -= self.caps[drop];
        }
        // Room: blocks the fresh plan keeps come first, then the largest that fit.
        loop {
            let ring = ring_for(&set);
            let Some(add) = (0..n)
                .filter(|&i| !set[i] && bytes + self.caps[i] + ring <= avail_bytes)
                .max_by_key(|&i| (ideal[i], self.caps[i]))
            else {
                break;
            };
            set[add] = true;
            bytes += self.caps[add];
        }
        if !set.contains(&false) {
            return Ok((ideal, ideal_ring));
        }
        let ring = ring_for(&set);
        Ok((set, ring))
    }

    /// The plan for a model with nothing on the device.
    fn fresh_plan(&self, avail_bytes: usize) -> Result<(Vec<bool>, usize)> {
        let n = self.dev.len();
        if self.total_bytes() <= avail_bytes {
            return Ok((vec![true; n], 0));
        }
        let round = |b: usize| b.div_ceil(self.page) * self.page;
        let largest_of = |set: &[bool]| {
            (0..n)
                .filter(|&i| !set[i])
                .map(|i| self.dev[i].1)
                .max()
                .unwrap_or(0)
        };
        let largest = largest_of(&vec![false; n]);
        if round(largest) > avail_bytes {
            bail!(
                "device memory too tight for the largest block: {:.0} MiB available, {:.0} MiB needed",
                avail_bytes as f64 / 1048576.0,
                round(largest) as f64 / 1048576.0
            );
        }
        // The ring is sized for the largest block, then again for the largest block actually
        // streamed, which frees room for more resident blocks.
        let mut ring = round(largest + self.lookahead).min(avail_bytes / self.page * self.page);
        let mut set = self.spread(avail_bytes - ring);
        let tighter = round(largest_of(&set) + self.lookahead);
        if tighter < ring {
            let again = self.spread(avail_bytes - tighter);
            if round(largest_of(&again) + self.lookahead) <= tighter {
                ring = tighter;
                set = again;
            }
        }
        let mut resident_bytes: usize = (0..n).filter(|&i| set[i]).map(|i| self.caps[i]).sum();
        // What the even spread left over goes to the largest blocks that still fit.
        while let Some(i) = (0..n)
            .filter(|&i| !set[i] && resident_bytes + self.caps[i] + ring <= avail_bytes)
            .max_by_key(|&i| self.caps[i])
        {
            set[i] = true;
            resident_bytes += self.caps[i];
        }
        if !set.contains(&false) {
            // Unreachable while the whole model does not fit; kept so a ring always has a
            // block to carry.
            return Ok((set, 0));
        }
        // Blocks come in a few sizes, so trading one resident block for one or two streamed
        // ones can fill most of what is still left over. Only blocks no larger than the
        // largest streamed one are traded out, which leaves the ring as it is.
        let ring_block = largest_of(&set);
        let room = avail_bytes - ring;
        while n <= 256 {
            let mut best: Option<(usize, usize, Option<usize>, usize)> = None;
            for x in (0..n).filter(|&x| set[x] && self.dev[x].1 <= ring_block) {
                let base = resident_bytes - self.caps[x];
                for y in (0..n).filter(|&y| !set[y]) {
                    let one = base + self.caps[y];
                    if one > room {
                        continue;
                    }
                    if one > best.map_or(resident_bytes, |b| b.3) {
                        best = Some((x, y, None, one));
                    }
                    for z in (y + 1..n).filter(|&z| !set[z]) {
                        let two = one + self.caps[z];
                        if two <= room && two > best.map_or(resident_bytes, |b| b.3) {
                            best = Some((x, y, Some(z), two));
                        }
                    }
                }
            }
            let Some((x, y, z, bytes)) = best else { break };
            set[x] = false;
            set[y] = true;
            if let Some(z) = z {
                set[z] = true;
            }
            resident_bytes = bytes;
        }
        Ok((set, ring))
    }

    /// Whether `avail_bytes` can run this model at all.
    pub(crate) fn can_run_in(&self, avail_bytes: usize) -> bool {
        self.plan(avail_bytes).is_ok()
    }

    /// Maps every block; used when the whole model fits and blocks are then copied in one
    /// by one.
    pub(crate) fn map_all(&mut self) -> Result<()> {
        for i in 0..self.dev.len() {
            self.range.map(self.dev[i].0, self.caps[i])?;
            self.on_device[i] = true;
        }
        self.streamed.clear();
        self.parked = false;
        self.epoch = self.epoch.wrapping_add(1);
        Ok(())
    }

    /// Copies block `i` to its fixed address; it must be mapped.
    pub(crate) fn copy_block_in(&mut self, i: usize, src: &[u8], stream: *mut c_void) -> Result<()> {
        self.dev[i].1 = src.len();
        self.range.copy_from_host(self.dev[i].0, src, stream, true)
    }

    /// A host buffer for a block of `len` bytes, page-locked for the device when the quota
    /// allows.
    fn host_buffer(len: usize) -> Result<PinnedHostBuffer> {
        let mut buf = PinnedHostBuffer::alloc_huge_unpinned(len.max(4096))?;
        // Touched on every core first: page-locking untouched memory faults it in on one.
        let base = buf.as_mut_ptr() as usize;
        (0..len.div_ceil(4096)).into_par_iter().for_each(|pi| {
            unsafe { std::ptr::write_volatile((base + pi * 4096) as *mut u8, 0) };
        });
        buf.try_register_cuda();
        Ok(buf)
    }

    /// Adopts `buf`, whose first `len` bytes are block `i` as packed, as its host copy.
    pub(crate) fn set_host_block(&mut self, i: usize, buf: PinnedHostBuffer, len: usize) {
        self.dev[i].1 = len;
        self.host[i] = Some(buf);
    }

    fn host_block(&self, i: usize) -> Result<(&[u8], bool)> {
        let buf = self.host[i]
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("weight block {i} has no host copy to load from"))?;
        Ok((&buf.as_slice()[..self.dev[i].1], buf.is_registered()))
    }

    /// Queues a copy to a new host buffer of each resident block that `leaves` and has no
    /// host copy. The copies have run once `dma_stream` is synchronized.
    fn save_to_host(&mut self, leaves: impl Fn(usize) -> bool) -> Result<()> {
        let unsaved: Vec<usize> = (0..self.dev.len())
            .filter(|&i| self.on_device[i] && self.host[i].is_none() && leaves(i))
            .collect();
        // Host buffers are made side by side: page-locking one takes from tens of
        // milliseconds to over a second.
        let bufs: Vec<Result<PinnedHostBuffer>> = unsaved
            .par_iter()
            .map(|&i| Self::host_buffer(self.dev[i].1))
            .collect();
        for (i, buf) in unsaved.into_iter().zip(bufs) {
            self.save_block(i, buf?)?;
        }
        Ok(())
    }

    fn save_block(&mut self, i: usize, mut buf: PinnedHostBuffer) -> Result<()> {
        let (d0, len) = self.dev[i];
        let pinned = buf.is_registered();
        self.range.copy_to_host(
            d0,
            &mut buf.as_mut_slice()[..len],
            self.backend.dma_stream(),
            pinned,
        )?;
        self.host[i] = Some(buf);
        Ok(())
    }

    /// Decides what stays resident in `avail_bytes`, maps those blocks, and sets up the ring,
    /// before any block is packed. Returns which blocks are resident: the caller copies those
    /// in with `copy_block_in`, gives the others to `set_host_block`, then calls
    /// `finish_load`.
    pub(crate) fn begin_load(&mut self, avail_bytes: usize) -> Result<Vec<bool>> {
        let (set, ring_bytes) = self.plan(avail_bytes)?;
        for i in 0..self.dev.len() {
            if set[i] {
                self.range.map(self.dev[i].0, self.caps[i])?;
                self.on_device[i] = true;
            }
        }
        self.streamed = (0..self.dev.len()).filter(|&i| !set[i]).collect();
        if !self.streamed.is_empty() {
            self.ring = Some(VmmRing::alloc(&self.backend, ring_bytes, self.page)?);
        }
        Ok(set)
    }

    /// Places the streamed blocks in the ring now that their packed lengths are known.
    pub(crate) fn finish_load(&mut self) {
        self.place_streamed();
        self.pass_open = false;
        self.prefetched = false;
        self.parked = false;
        self.pass_began = None;
        self.pass_period = None;
        self.epoch = self.epoch.wrapping_add(1);
        let _ = self.measure_link();
    }

    /// Times a copy into the empty ring once, for `wanted_lookahead`.
    fn measure_link(&mut self) -> Result<()> {
        let (Some(ring), Some(&first), None) = (&self.ring, self.streamed.first(), self.link_rate)
        else {
            return Ok(());
        };
        let (src, pinned) = self.host_block(first)?;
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

    /// The lookahead that suits how passes have run, when it differs from the current one.
    ///
    /// A pass that takes at least twice as long as the link needs for the streamed blocks is
    /// bound by compute: weights kept resident save it nothing, but each streamed block waits
    /// for the part of it the ring could not take while the block before was in use. Such a
    /// model gets a whole block of lookahead. A pass close to what the link needs is bound by
    /// the link, and gets the short lookahead so more weights stay resident.
    fn wanted_lookahead(&self) -> Option<usize> {
        if !self.tune_lookahead || self.streamed.is_empty() {
            return None;
        }
        let (period, seen) = self.pass_period?;
        if seen < 2 {
            return None;
        }
        let streamed: usize = self.streamed.iter().map(|&b| self.dev[b].1).sum();
        let link = streamed as f64 / self.link_rate?;
        let short = DEFAULT_LOOKAHEAD_MIB << 20;
        let whole = self
            .streamed
            .iter()
            .map(|&b| self.dev[b].1)
            .max()
            .unwrap_or(0)
            .max(short);
        let want = if period >= 2.0 * link {
            whole
        } else if period <= 1.25 * link {
            short
        } else {
            return None;
        };
        // A whole block of a smaller size than before is still a whole block.
        let settled = if want == short {
            self.lookahead == short
        } else {
            self.lookahead >= want
        };
        (!settled).then_some(want)
    }

    pub(crate) fn wanted_lookahead_pending(&self) -> bool {
        !self.parked && !self.busy && self.wanted_lookahead().is_some()
    }

    /// Applies `wanted_lookahead` within the memory held now. Returns whether the resident
    /// set changed. No device work may be queued against the arena.
    pub(crate) fn retune(&mut self) -> Result<bool> {
        if self.parked || self.busy {
            return Ok(false);
        }
        let Some(want) = self.wanted_lookahead() else {
            return Ok(false);
        };
        let before = self.lookahead;
        self.lookahead = want;
        if let Err(e) = self.refit(self.held_bytes()) {
            self.lookahead = before;
            return Err(e);
        }
        self.backend.sync_dma()?;
        if self.trace.is_some() {
            eprintln!(
                "weight arena lookahead {} MiB -> {} MiB",
                before >> 20,
                want >> 20
            );
        }
        Ok(true)
    }

    fn place_streamed(&mut self) {
        let mut pos = 0usize;
        for (k, &i) in self.streamed.iter().enumerate() {
            self.stream_idx[i] = k;
            self.ring_pos[i] = pos;
            pos += (self.dev[i].1 + 255) & !255;
        }
    }

    /// Changes the memory held to fit `avail_bytes`: unmaps blocks that stop being resident,
    /// maps and loads those that become resident, and sizes the ring. No device work may be
    /// queued against the arena.
    fn refit(&mut self, avail_bytes: usize) -> Result<()> {
        let n = self.dev.len();
        let (set, ring_bytes) = self.plan(avail_bytes)?;
        // A block leaving the device for the first time is copied to the host before its
        // memory goes.
        self.save_to_host(|i| !set[i])?;
        self.backend.sync_dma()?;
        self.ring = None;
        for i in 0..n {
            if self.on_device[i] && !set[i] {
                self.range.unmap(self.dev[i].0);
                self.on_device[i] = false;
            }
        }
        let dma_stream = self.backend.dma_stream();
        for i in 0..n {
            if set[i] && !self.on_device[i] {
                self.range.map(self.dev[i].0, self.caps[i])?;
                self.on_device[i] = true;
                let (src, pinned) = self.host_block(i)?;
                self.range
                    .copy_from_host(self.dev[i].0, src, dma_stream, pinned)?;
            }
        }
        self.streamed = (0..n).filter(|&i| !set[i]).collect();
        if self.trace.is_some() {
            let map: String = set.iter().map(|&r| if r { 'R' } else { '.' }).collect();
            eprintln!("weight arena residency for {} MiB: {map}", avail_bytes >> 20);
        }
        if !self.streamed.is_empty() {
            self.ring = Some(VmmRing::alloc(&self.backend, ring_bytes, self.page)?);
            self.place_streamed();
        }
        self.pass_open = false;
        self.prefetched = false;
        self.parked = false;
        self.pass_began = None;
        self.pass_period = None;
        self.epoch = self.epoch.wrapping_add(1);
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

    /// Bytes to give back so the driver has its floor again, once the device has less than
    /// half of it free.
    pub(crate) fn driver_deficit(&self) -> usize {
        let free = self.backend.free_hardware_vram_bytes();
        if self.parked || free >= DRIVER_FLOOR / 2 {
            0
        } else {
            DRIVER_FLOOR - free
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
        let (set, _) = self.plan(target).ok()?;
        let resident = |on: &[bool]| -> usize {
            (0..on.len()).filter(|&i| on[i]).map(|i| self.caps[i]).sum()
        };
        (resident(&set) > resident(&self.on_device)).then_some(target)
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
        self.ring = None;
        self.range.unmap_all();
        self.on_device.fill(false);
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
        self.save_to_host(|_| true)?;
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

    /// Gives back at least `bytes` of device memory by moving the resident boundary down,
    /// copying a block off the device only the first time it leaves. Returns the bytes
    /// freed. No device work may be queued against the arena.
    pub(crate) fn shrink(&mut self, bytes: usize) -> Result<usize> {
        if self.parked || bytes == 0 {
            return Ok(0);
        }
        let held = self.held_bytes();
        self.refit(held.saturating_sub(bytes))?;
        self.backend.sync_dma()?;
        Ok(held.saturating_sub(self.held_bytes()))
    }

    /// Queues the copy of the `k`th streamed block into the ring. Ring bytes still read by an
    /// earlier streamed block of this pass are written only after that block's completion
    /// event.
    ///
    /// `k == streamed.len()` queues the first streamed block again, for the next pass, at the
    /// next whole lap of the ring: the link then works through the end of this pass and the
    /// time between passes, where it would otherwise idle.
    fn queue_streamed(&mut self, k: usize) -> Result<()> {
        let ring = self
            .ring
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("weight arena has no ring for a streamed block"))?;
        let ring_len = ring.len_bytes();
        let dma_stream = self.backend.dma_stream();
        let count = self.streamed.len();
        let i = self.streamed[k % count];
        let (src, pinned) = self.host_block(i)?;
        let start = if k < count {
            self.ring_pos[i]
        } else {
            let last = self.streamed[count - 1];
            (self.ring_pos[last] + self.dev[last].1).div_ceil(ring_len) * ring_len
        };
        let end = start + src.len();
        let mut p = start;
        let mut j = self.wait_cursor;
        while p < end {
            // Writing position x overwrites what was at x - ring_len, so an earlier block's
            // bytes are safe below its start plus the ring length.
            let limit = if j < k.min(count) {
                self.ring_pos[self.streamed[j]] + ring_len
            } else {
                usize::MAX
            };
            if limit > p {
                let q = end.min(limit);
                ring.copy_from_host(p, &src[p - start..q - start], dma_stream, pinned)?;
                p = q;
            }
            if p < end {
                self.compute_done[self.streamed[j]].wait_on(dma_stream)?;
                j += 1;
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

    /// Starts a pass over the blocks and starts loading the first streamed block.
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
            // Nothing later in this pass may overwrite a block the last pass still reads.
            self.compute_done[last].wait_on(dma_stream)?;
        }
        self.wait_cursor = 0;
        self.pass_open = true;
        let now = std::time::Instant::now();
        if let Some(began) = self.pass_began.replace(now) {
            let period = (now - began).as_secs_f64();
            self.pass_period = Some(match self.pass_period {
                Some((least, seen)) => (least.min(period), seen + 1),
                None => (period, 1),
            });
        }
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

    /// Makes block `i` readable by work queued on `compute_stream` after this call and
    /// returns its address. Blocks are taken in order within a pass.
    pub(crate) fn acquire(&mut self, i: usize, compute_stream: *mut c_void) -> Result<*const c_void> {
        if !self.on_device[i] {
            let k = self.stream_idx[i];
            if self.next_copy <= k {
                self.queue_streamed(k)?;
            }
            self.dma_done[i].wait_on(compute_stream)?;
        }
        Ok(self.block_ptr(i))
    }

    /// Marks block `i`'s work as queued on `compute_stream` and, after a streamed block,
    /// starts loading the next one.
    pub(crate) fn done(&mut self, i: usize, compute_stream: *mut c_void) -> Result<()> {
        if !self.on_device[i] {
            self.compute_done[i].record(compute_stream)?;
            let k = self.stream_idx[i];
            // After the last streamed block this queues the first one for the next pass.
            self.queue_streamed(k + 1)?;
        }
        if i + 1 == self.dev.len() && self.pass_open {
            self.pass_open = false;
            let needed = self.backend.vmm_transient_bytes();
            self.transient = Some(self.transient.map_or(needed, |t| t.max(needed)));
            if let Some(t) = self.trace {
                self.backend.sync_all()?;
                let streamed: usize = self.streamed.iter().map(|&b| self.dev[b].1).sum();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "weight arena pass: budget leaves {} MiB, device reports {} MiB free; {} of {} blocks resident, ring {} MiB, held {} MiB, transient {} MiB; {} MiB streamed, pass {:.0} ms, link alone would take {:.0} ms at 26.5 GiB/s",
                    self.backend
                        .vram_budget_bytes()
                        .saturating_sub(self.backend.allocated_vram_bytes())
                        >> 20,
                    self.backend.free_hardware_vram_bytes() >> 20,
                    self.num_resident(),
                    self.dev.len(),
                    self.ring.as_ref().map_or(0, |r| r.len_bytes()) >> 20,
                    self.held_bytes() >> 20,
                    needed >> 20,
                    streamed >> 20,
                    ms,
                    streamed as f64 / 1073741824.0 / 26.5 * 1e3
                );
            }
        }
        Ok(())
    }
}
