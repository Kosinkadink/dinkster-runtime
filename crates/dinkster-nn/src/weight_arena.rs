//! One model's weight blocks at fixed device addresses (`WeightArena`).
//!
//! Every block has an address in one reserved range for the life of the model. Pages below the
//! watermark stay mapped. Blocks above it are streamed each pass through a window of physical
//! pages that slides up the range: a page is mapped and filled from the host copy ahead of the
//! block that reads it, and unmapped once that block has run. The window is one block plus a
//! short lookahead, so every other byte the device can spare holds resident weights.

use super::*;
use dinkster_hal::PagedVmmRange;

const DEFAULT_PAGE_MIB: usize = 32;
const DEFAULT_LOOKAHEAD_PAGES: usize = 4;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

/// `DK_WEIGHT_ARENA=0` keeps the staging-slot streamer, for comparing the two.
pub(crate) fn weight_arena_enabled() -> bool {
    std::env::var("DK_WEIGHT_ARENA").as_deref() != Ok("0")
}

pub(crate) struct WeightArena {
    backend: Arc<CudaBackend>,
    range: PagedVmmRange,
    page: usize,
    /// Pages mapped ahead of a streamed block beyond the block itself, so copies continue while
    /// the block before it computes.
    lookahead: usize,
    /// Device byte offset and length of each block.
    dev: Vec<(usize, usize)>,
    /// Host copy of every block and each block's offset in it. `None` only while every block
    /// has stayed on the device since it was packed.
    host: Option<(PinnedHostBuffer, Vec<usize>)>,
    /// Pages `0..watermark` stay mapped.
    watermark: usize,
    /// Pages the streamed part holds at once.
    window: usize,
    /// Streamed pages `lo..hi` are mapped in the current pass.
    lo: usize,
    hi: usize,
    /// Device byte offset up to which the current pass has queued copies.
    copied: usize,
    /// First block whose copy the current pass has not finished queueing.
    copy_block: usize,
    /// First streamed block whose pages the current pass has not released.
    released: usize,
    /// First block the current pass has not queued for compute.
    queued: usize,
    /// A pass started and its last block has not been queued.
    pass_open: bool,
    dma_done: Vec<GpuEvent>,
    compute_done: Vec<GpuEvent>,
    parked: bool,
}

impl WeightArena {
    /// Reserves addresses for blocks of `aligned_caps` bytes, in order. Maps nothing.
    pub(crate) fn reserve(backend: &Arc<CudaBackend>, aligned_caps: &[usize]) -> Result<Self> {
        let gran = backend.vmm_granularity().max(1);
        let page = (env_usize("DK_ARENA_PAGE_MIB", DEFAULT_PAGE_MIB) << 20).div_ceil(gran) * gran;
        let mut dev = Vec::with_capacity(aligned_caps.len());
        let mut total = 0usize;
        for &cap in aligned_caps {
            dev.push((total, 0usize));
            total += cap;
        }
        let range = PagedVmmRange::reserve(backend, total, page)?;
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
            lookahead: env_usize("DK_ARENA_LOOKAHEAD_PAGES", DEFAULT_LOOKAHEAD_PAGES),
            dev,
            host: None,
            watermark: 0,
            window: 0,
            lo: 0,
            hi: 0,
            copied: 0,
            copy_block: 0,
            released: 0,
            queued: 0,
            pass_open: false,
            dma_done,
            compute_done,
            parked: true,
        })
    }

    #[inline]
    pub(crate) fn total_bytes(&self) -> usize {
        self.range.len_bytes()
    }

    #[inline]
    pub(crate) fn is_parked(&self) -> bool {
        self.parked
    }

    /// Physical device memory this arena holds, mapped or pooled.
    #[inline]
    pub(crate) fn held_bytes(&self) -> usize {
        self.range.mapped_bytes() + self.range.pooled_bytes()
    }

    #[inline]
    pub(crate) fn block_ptr(&self, i: usize) -> *const c_void {
        self.range.ptr_offset(self.dev[i].0) as *const c_void
    }

    pub(crate) fn block_lens(&self) -> Vec<usize> {
        self.dev.iter().map(|&(_, len)| len).collect()
    }

    #[inline]
    fn block_end(&self, i: usize) -> usize {
        self.dev[i].0 + self.dev[i].1
    }

    /// Blocks `0..num_resident()` lie wholly below the watermark.
    pub(crate) fn num_resident(&self) -> usize {
        let limit = self.watermark * self.page;
        self.dev
            .iter()
            .position(|&(off, len)| off + len > limit)
            .unwrap_or(self.dev.len())
    }

    /// The most pages any block spans above page `w`, counting only its pages at or above `w`.
    fn max_streamed_span(&self, w: usize) -> usize {
        self.dev
            .iter()
            .filter(|&&(off, len)| len > 0 && off + len > w * self.page)
            .map(|&(off, len)| (off + len).div_ceil(self.page) - (off / self.page).max(w))
            .max()
            .unwrap_or(0)
    }

    /// The watermark and window for `avail_bytes` of physical memory.
    fn plan(&self, avail_bytes: usize) -> Result<(usize, usize)> {
        let total = self.range.num_pages();
        let a = avail_bytes / self.page;
        if a >= total {
            return Ok((total, 0));
        }
        let w0 = a.saturating_sub(self.max_streamed_span(0) + self.lookahead);
        let need = self.max_streamed_span(w0);
        if a < need {
            bail!(
                "device memory too tight for the largest streamed block: {:.0} MiB available, {:.0} MiB needed",
                (a * self.page) as f64 / 1048576.0,
                (need * self.page) as f64 / 1048576.0
            );
        }
        let window = (need + self.lookahead).min(a);
        Ok((a - window, window))
    }

    /// Whether `avail_bytes` can run this model at all.
    pub(crate) fn can_run_in(&self, avail_bytes: usize) -> bool {
        self.plan(avail_bytes).is_ok()
    }

    /// Maps every page; used when the whole model fits and blocks are then copied in one by one.
    pub(crate) fn map_all(&mut self) -> Result<()> {
        let total = self.range.num_pages();
        self.range.map_pages(0..total)?;
        self.watermark = total;
        self.window = 0;
        self.lo = total;
        self.hi = total;
        self.parked = false;
        Ok(())
    }

    /// Copies block `i` to its address; its pages must be mapped.
    pub(crate) fn copy_block_in(&mut self, i: usize, src: &[u8], stream: *mut c_void) -> Result<()> {
        self.dev[i].1 = src.len();
        self.range.copy_from_host(self.dev[i].0, src, stream, true)
    }

    /// Adopts `pbuf` as the host copy; block `i` is `lens[i]` bytes at `offsets[i]`.
    pub(crate) fn attach_host(&mut self, pbuf: PinnedHostBuffer, offsets: Vec<usize>, lens: &[usize]) {
        for (d, &len) in self.dev.iter_mut().zip(lens) {
            d.1 = len;
        }
        self.host = Some((pbuf, offsets));
    }

    /// Queues host-to-device copies of device bytes `from..to`, recording each block's event
    /// once its last byte is queued.
    fn queue_copies(&mut self, from: usize, to: usize, mut block: usize, record: bool) -> Result<usize> {
        let (pbuf, offsets) = self
            .host
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("weight arena has no host copy to load from"))?;
        let pinned = pbuf.is_registered();
        let dma_stream = self.backend.dma_stream();
        let host = pbuf.as_slice();
        while block < self.dev.len() {
            let (d0, len) = self.dev[block];
            if d0 >= to {
                break;
            }
            let s = from.max(d0);
            let e = (d0 + len).min(to);
            if s < e {
                let h0 = offsets[block] + (s - d0);
                self.range
                    .copy_from_host(s, &host[h0..h0 + (e - s)], dma_stream, pinned)?;
            }
            if d0 + len > to {
                break;
            }
            if record {
                self.dma_done[block].record(dma_stream)?;
            }
            block += 1;
        }
        Ok(block)
    }

    /// Changes the physical memory held to fit `avail_bytes`: moves the watermark, loads pages
    /// that become resident, and sizes the pool to the window. No device work may be queued
    /// against the arena.
    fn refit(&mut self, avail_bytes: usize) -> Result<()> {
        let (w, window) = self.plan(avail_bytes)?;
        if w < self.range.num_pages() && self.host.is_none() {
            self.build_host_copy()?;
        }
        self.range.unmap_pages(self.lo..self.hi, true);
        let old_w = if self.parked { 0 } else { self.watermark };
        if w < old_w {
            self.range.unmap_pages(w..old_w, true);
        } else if w > old_w {
            self.range.map_pages(old_w..w)?;
            if self.host.is_some() {
                let end = (w * self.page).min(self.total_bytes());
                self.queue_copies(old_w * self.page, end, 0, false)?;
            }
        }
        // The pool holds exactly the window, created now so a pass never asks the driver for
        // memory.
        if self.range.pooled_bytes() > window * self.page {
            self.range
                .release_pool(self.range.pooled_bytes() - window * self.page);
        } else {
            self.range.map_pages(w..w + window)?;
            self.range.unmap_pages(w..w + window, true);
        }
        self.watermark = w;
        self.window = window;
        self.lo = w;
        self.hi = w;
        self.pass_open = false;
        self.parked = false;
        Ok(())
    }

    /// Copies every block to a new host buffer. Every page must be mapped.
    fn build_host_copy(&mut self) -> Result<()> {
        let mut offsets = Vec::with_capacity(self.dev.len());
        let mut total = 0usize;
        for &(_, len) in &self.dev {
            offsets.push(total);
            total += (len + 255) & !255;
        }
        let mut pbuf = PinnedHostBuffer::alloc_huge_unpinned(total.max(4096))?;
        let base_addr = pbuf.as_mut_ptr() as usize;
        (0..total.div_ceil(4096)).into_par_iter().for_each(|pi| {
            unsafe { std::ptr::write_volatile((base_addr + pi * 4096) as *mut u8, 0) };
        });
        let pinned = pbuf.try_register_cuda();
        let dma_stream = self.backend.dma_stream();
        for (i, &(d0, len)) in self.dev.iter().enumerate() {
            let dst = &mut pbuf.as_mut_slice()[offsets[i]..offsets[i] + len];
            self.range.copy_to_host(d0, dst, dma_stream, pinned)?;
        }
        self.backend.sync_dma()?;
        self.host = Some((pbuf, offsets));
        Ok(())
    }

    /// Gives all device memory back, keeping every block on the host. Returns the bytes freed.
    /// No device work may be queued against the arena.
    pub(crate) fn park(&mut self) -> Result<usize> {
        if self.parked {
            return Ok(0);
        }
        let freed = self.held_bytes();
        if self.host.is_none() {
            self.build_host_copy()?;
        }
        let total = self.range.num_pages();
        self.range.unmap_pages(0..total, false);
        self.range.release_pool(usize::MAX);
        self.watermark = 0;
        self.window = 0;
        self.lo = 0;
        self.hi = 0;
        self.pass_open = false;
        self.parked = true;
        Ok(freed)
    }

    /// Maps what fits in `avail_bytes` and loads it from the host copy.
    pub(crate) fn resume(&mut self, avail_bytes: usize) -> Result<()> {
        if !self.parked {
            return Ok(());
        }
        if let Err(e) = self.refit(avail_bytes) {
            let total = self.range.num_pages();
            self.range.unmap_pages(0..total, false);
            self.range.release_pool(usize::MAX);
            return Err(e);
        }
        self.backend.sync_dma()
    }

    /// Gives back at least `bytes` of device memory by lowering the watermark, without copying
    /// anything off the device once a host copy exists. Returns the bytes freed. No device work
    /// may be queued against the arena.
    pub(crate) fn shrink(&mut self, bytes: usize) -> Result<usize> {
        if self.parked || bytes == 0 {
            return Ok(0);
        }
        let held = self.held_bytes();
        let give = bytes.div_ceil(self.page) * self.page;
        self.refit(held.saturating_sub(give))?;
        self.backend.sync_dma()?;
        Ok(held.saturating_sub(self.held_bytes()))
    }

    /// Starts a pass over the blocks: releases the window the last pass left mapped and starts
    /// loading the first streamed blocks.
    pub(crate) fn begin_pass(&mut self) -> Result<()> {
        if self.watermark >= self.range.num_pages() {
            return Ok(());
        }
        if self.pass_open {
            self.backend.sync_all()?;
        } else if self.hi > self.lo {
            if let Some(last) = self.compute_done.last() {
                last.synchronize()?;
            }
        }
        self.range.unmap_pages(self.lo..self.hi, true);
        self.lo = self.watermark;
        self.hi = self.watermark;
        self.copied = self.watermark * self.page;
        self.copy_block = self.num_resident();
        self.released = self.copy_block;
        self.queued = self.copy_block;
        self.pass_open = true;
        self.pump(usize::MAX)
    }

    /// Maps pages and queues their copies until device bytes below `target` are queued or no
    /// more can be done without a block that is not queued yet. Pages are freed for reuse by
    /// waiting on the host for the oldest queued block to finish.
    fn pump(&mut self, target: usize) -> Result<()> {
        let total_pages = self.range.num_pages();
        let total_bytes = self.total_bytes();
        loop {
            if self.copied >= target.min(total_bytes) {
                return Ok(());
            }
            if self.hi < total_pages && self.hi - self.lo < self.window {
                // Every page the window allows toward the target is mapped before one copy is
                // queued for the run: a copy per page costs the link about 100 us each.
                let want = target.min(total_bytes).div_ceil(self.page);
                let new_hi = want.min(self.lo + self.window).min(total_pages);
                self.range.map_pages(self.hi..new_hi)?;
                self.hi = new_hi;
                let to = (self.hi * self.page).min(total_bytes);
                self.copy_block = self.queue_copies(self.copied, to, self.copy_block, true)?;
                self.copied = to;
            } else if self.released < self.queued {
                let j = self.released;
                self.compute_done[j].synchronize()?;
                let next_first = match self.dev.get(j + 1) {
                    Some(&(off, _)) => off / self.page,
                    None => total_pages,
                };
                let new_lo = next_first.clamp(self.lo, self.hi);
                self.range.unmap_pages(self.lo..new_lo, true);
                self.lo = new_lo;
                self.released += 1;
            } else {
                return Ok(());
            }
        }
    }

    /// Makes block `i` readable by work queued on `compute_stream` after this call and returns
    /// its address. Blocks are taken in order within a pass.
    pub(crate) fn acquire(&mut self, i: usize, compute_stream: *mut c_void) -> Result<*const c_void> {
        let end = self.block_end(i);
        self.pump(end)?;
        if self.copied < end.min(self.total_bytes()) {
            bail!(
                "weight arena window of {} pages cannot hold block {i} ({} bytes)",
                self.window,
                self.dev[i].1
            );
        }
        self.dma_done[i].wait_on(compute_stream)?;
        Ok(self.block_ptr(i))
    }

    /// Marks block `i`'s work as queued on `compute_stream`; its pages may be reused once that
    /// work has run.
    pub(crate) fn done(&mut self, i: usize, compute_stream: *mut c_void) -> Result<()> {
        self.compute_done[i].record(compute_stream)?;
        self.queued = i + 1;
        if i + 1 == self.dev.len() {
            self.pass_open = false;
        }
        Ok(())
    }
}
