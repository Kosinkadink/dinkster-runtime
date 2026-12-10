//! Streams groups of PyTorch weights from one pinned host buffer through a few device slots.
//!
//! A PyTorch model that does not fit on the card keeps some of its blocks in host memory. The
//! caller packs each such block's tensors into one group of the host buffer, and around each
//! block's forward calls `dk_ring_acquire` and `dk_ring_release`. A group's copy to the device
//! is queued on this library's DMA stream before the block that needs it runs, in the order
//! the first pass recorded, and the caller's stream waits only on that copy's event.

use crate::{set_err, DkBackendHandle};
use anyhow::{bail, Result};
use dinkster_hal::{CudaBackend, GpuEvent, PinnedHostBuffer, VmmAllocation};
use std::ffi::c_void;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq)]
enum SlotState {
    Empty,
    /// The group's copy is queued and no forward has used it yet.
    Prefetching,
    /// In use by `depth` nested forwards.
    InUse { depth: u32 },
    /// The group is on the device and no forward uses it.
    Released,
}

struct RingSlot {
    vmm: VmmAllocation,
    loaded_group: Option<usize>,
    state: SlotState,
    last_use_tick: u64,
    dma_done: GpuEvent,
    compute_done: GpuEvent,
    /// `compute_done` marks work on the caller's stream that read this slot.
    compute_armed: bool,
}

pub struct DkRingHandle {
    backend: Arc<CudaBackend>,
    host: PinnedHostBuffer,
    spans: Vec<(usize, usize)>,
    slots: Vec<RingSlot>,
    tick: u64,
    /// The groups in the order the first pass acquired them.
    trace: Vec<usize>,
    recording: bool,
    /// Index in `trace` of the latest acquire.
    pos: usize,
    /// Groups acquired while every slot was in use, each in an allocation of its own.
    overflow: Vec<(usize, VmmAllocation)>,
    overflow_acquires: u64,
}

impl DkRingHandle {
    fn new(backend: &Arc<CudaBackend>, group_bytes: &[usize], num_slots: usize) -> Result<Self> {
        if group_bytes.is_empty() || num_slots == 0 {
            bail!("a ring needs at least one group and one slot");
        }
        let mut spans = Vec::with_capacity(group_bytes.len());
        let mut total = 0usize;
        for &len in group_bytes {
            spans.push((total, len));
            total += (len + 255) & !255;
        }
        let largest = group_bytes.iter().copied().max().unwrap_or(0).max(4096);
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(RingSlot {
                vmm: VmmAllocation::alloc(backend, largest)?,
                loaded_group: None,
                state: SlotState::Empty,
                last_use_tick: 0,
                dma_done: GpuEvent::new()?,
                compute_done: GpuEvent::new()?,
                compute_armed: false,
            });
        }
        Ok(Self {
            backend: Arc::clone(backend),
            host: PinnedHostBuffer::alloc_huge_unpinned(total.max(4096))?,
            spans,
            slots,
            tick: 0,
            trace: Vec::new(),
            recording: true,
            pos: 0,
            overflow: Vec::new(),
            overflow_acquires: 0,
        })
    }

    fn slot_of(&self, group: usize) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.loaded_group == Some(group) && s.state != SlotState::Empty)
    }

    /// How many acquires ahead of the latest one `group` comes next, by the recorded order.
    fn distance_ahead(&self, group: usize) -> usize {
        let n = self.trace.len();
        (1..=n)
            .find(|d| self.trace[(self.pos + d) % n] == group)
            .unwrap_or(usize::MAX)
    }

    /// Queues `group`'s copy into a free slot. Does nothing when the group is already in a
    /// slot or no slot can be given up. `may_evict_prefetched` lets a group that is needed now
    /// replace the queued group that is needed last.
    fn prefetch(&mut self, group: usize, may_evict_prefetched: bool) -> Result<()> {
        if group >= self.spans.len() || self.slot_of(group).is_some() {
            return Ok(());
        }
        let mut victim = self.slots.iter().position(|s| s.state == SlotState::Empty);
        if victim.is_none() {
            victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.state == SlotState::Released)
                .min_by_key(|(_, s)| s.last_use_tick)
                .map(|(i, _)| i);
        }
        if victim.is_none() && may_evict_prefetched {
            victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.state == SlotState::Prefetching)
                .max_by_key(|(_, s)| s.loaded_group.map_or(usize::MAX, |g| self.distance_ahead(g)))
                .map(|(i, _)| i);
        }
        let Some(victim) = victim else { return Ok(()) };
        let dma_stream = self.backend.dma_stream();
        let (off, len) = self.spans[group];
        let slot = &mut self.slots[victim];
        if slot.compute_armed {
            // The copy must not overwrite a group that queued work on the caller's stream
            // still reads; the wait happens on the device, not in this thread.
            slot.compute_done.wait_on(dma_stream)?;
        }
        slot.vmm
            .copy_from_host_async(0, &self.host.as_slice()[off..off + len], dma_stream)?;
        slot.dma_done.record(dma_stream)?;
        slot.loaded_group = Some(group);
        slot.state = SlotState::Prefetching;
        Ok(())
    }

    fn acquire(&mut self, group: usize, caller_stream: *mut c_void) -> Result<*mut c_void> {
        if group >= self.spans.len() {
            bail!("ring group {group} out of range");
        }
        self.tick += 1;
        if self.recording {
            self.trace.push(group);
            self.pos = self.trace.len() - 1;
        } else if !self.trace.is_empty() {
            let n = self.trace.len();
            // The usual case is the next entry; a skipped or repeated block is found by search.
            self.pos = (1..=n)
                .map(|d| (self.pos + d) % n)
                .find(|&i| self.trace[i] == group)
                .unwrap_or(self.pos);
        }
        if self.slot_of(group).is_none() {
            self.prefetch(group, true)?;
        }
        let ptr = match self.slot_of(group) {
            Some(i) => {
                let tick = self.tick;
                let slot = &mut self.slots[i];
                slot.state = match slot.state {
                    SlotState::Prefetching => {
                        slot.dma_done.wait_on(caller_stream)?;
                        SlotState::InUse { depth: 1 }
                    }
                    SlotState::InUse { depth } => SlotState::InUse { depth: depth + 1 },
                    _ => SlotState::InUse { depth: 1 },
                };
                slot.last_use_tick = tick;
                slot.vmm.as_mut_ptr()
            }
            None => {
                // Every slot is in use by an enclosing forward.
                let (off, len) = self.spans[group];
                let vmm = VmmAllocation::alloc(&self.backend, len.max(4096))?;
                vmm.copy_from_host_async(0, &self.host.as_slice()[off..off + len], self.backend.dma_stream())?;
                self.backend.sync_dma()?;
                self.overflow_acquires += 1;
                let ptr = vmm.as_mut_ptr();
                self.overflow.push((group, vmm));
                ptr
            }
        };
        self.prefetch_ahead(group)?;
        Ok(ptr)
    }

    /// Queues the next two groups that are in no slot: by the recorded order once a pass has
    /// been recorded, by group number during the first pass.
    fn prefetch_ahead(&mut self, group: usize) -> Result<()> {
        let n_groups = self.spans.len();
        let mut wanted: Vec<usize> = Vec::with_capacity(2);
        if self.recording || self.trace.is_empty() {
            for d in 1..n_groups {
                let g = (group + d) % n_groups;
                if self.slot_of(g).is_none() {
                    wanted.push(g);
                    if wanted.len() == 2 {
                        break;
                    }
                }
            }
        } else {
            let n = self.trace.len();
            for d in 1..n {
                let g = self.trace[(self.pos + d) % n];
                if g != group && self.slot_of(g).is_none() && !wanted.contains(&g) {
                    wanted.push(g);
                    if wanted.len() == 2 {
                        break;
                    }
                }
            }
        }
        for g in wanted {
            self.prefetch(g, false)?;
        }
        Ok(())
    }

    fn release(&mut self, group: usize, caller_stream: *mut c_void) -> Result<()> {
        if let Some(i) = self.overflow.iter().rposition(|(g, _)| *g == group) {
            // The allocation goes away now, so the work that reads it has to finish first.
            let done = GpuEvent::new()?;
            done.record(caller_stream)?;
            done.synchronize()?;
            self.overflow.remove(i);
            return Ok(());
        }
        let Some(i) = self.slot_of(group) else {
            bail!("ring group {group} released without being acquired");
        };
        let slot = &mut self.slots[i];
        match slot.state {
            SlotState::InUse { depth } if depth > 1 => slot.state = SlotState::InUse { depth: depth - 1 },
            SlotState::InUse { .. } => {
                slot.compute_done.record(caller_stream)?;
                slot.compute_armed = true;
                slot.state = SlotState::Released;
            }
            _ => bail!("ring group {group} released without being acquired"),
        }
        Ok(())
    }
}

fn status(res: Result<()>) -> i32 {
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Creates a ring of `num_slots` device slots for groups of the given sizes.
///
/// # Safety
/// `backend` is a live backend handle and `group_bytes` points at `num_groups` values.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_create(
    backend: *const DkBackendHandle,
    group_bytes: *const usize,
    num_groups: usize,
    num_slots: usize,
) -> *mut DkRingHandle {
    let res = (|| -> Result<DkRingHandle> {
        if backend.is_null() || group_bytes.is_null() {
            bail!("Null pointer passed to dk_ring_create");
        }
        let sizes = std::slice::from_raw_parts(group_bytes, num_groups);
        DkRingHandle::new(&(*backend).backend, sizes, num_slots)
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `h` came from `dk_ring_create`, and no device work still reads its slots.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_destroy(h: *mut DkRingHandle) {
    if !h.is_null() {
        let ring = Box::from_raw(h);
        let _ = ring.backend.sync_dma();
        drop(ring);
    }
}

/// Host address the caller writes group `group`'s bytes to before `dk_ring_seal`.
///
/// # Safety
/// `h` is a live ring.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_group_host_ptr(h: *mut DkRingHandle, group: usize) -> *mut u8 {
    match h.as_mut() {
        Some(ring) if group < ring.spans.len() => ring.host.as_mut_ptr().add(ring.spans[group].0),
        _ => std::ptr::null_mut(),
    }
}

/// Page-locks the filled host buffer for direct device copies. Returns 1 when it is locked and
/// 0 when the pinned quota refused it; copies then go through pageable memory.
///
/// # Safety
/// `h` is a live ring.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_seal(h: *mut DkRingHandle) -> i32 {
    match h.as_mut() {
        Some(ring) => i32::from(ring.host.try_register_cuda()),
        None => -1,
    }
}

/// Marks the start of a model forward. The first pass records the order of acquires; later
/// passes prefetch by it.
///
/// # Safety
/// `h` is a live ring.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_begin_pass(h: *mut DkRingHandle) {
    if let Some(ring) = h.as_mut() {
        if !ring.trace.is_empty() {
            ring.recording = false;
            // The next acquire is expected to be the first recorded one.
            ring.pos = ring.trace.len() - 1;
        }
    }
}

/// Queues group `group`'s copy to the device if it is in no slot.
///
/// # Safety
/// `h` is a live ring.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_prefetch(h: *mut DkRingHandle, group: usize) -> i32 {
    match h.as_mut() {
        Some(ring) => status(ring.prefetch(group, false)),
        None => -1,
    }
}

/// Makes group `group` readable by work queued on `caller_stream` from now on and writes its
/// device address to `out_ptr`. Every acquire is matched by one `dk_ring_release`.
///
/// # Safety
/// `h` is a live ring, `caller_stream` a CUDA stream of the same context, `out_ptr` writable.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_acquire(
    h: *mut DkRingHandle,
    group: usize,
    caller_stream: *mut c_void,
    out_ptr: *mut *mut c_void,
) -> i32 {
    let Some(ring) = h.as_mut() else { return -1 };
    match ring.acquire(group, caller_stream) {
        Ok(ptr) => {
            if !out_ptr.is_null() {
                *out_ptr = ptr;
            }
            0
        }
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Declares that no work queued on `caller_stream` after this call reads group `group`.
///
/// # Safety
/// `h` is a live ring and `caller_stream` the stream the group was used on.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_release(h: *mut DkRingHandle, group: usize, caller_stream: *mut c_void) -> i32 {
    match h.as_mut() {
        Some(ring) => status(ring.release(group, caller_stream)),
        None => -1,
    }
}

/// Acquires that found every slot in use and took an allocation of their own.
///
/// # Safety
/// `h` is a live ring.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_overflow_acquires(h: *const DkRingHandle) -> u64 {
    h.as_ref().map_or(0, |ring| ring.overflow_acquires)
}

/// Device bytes the ring's slots map.
///
/// # Safety
/// `h` is a live ring.
#[no_mangle]
pub unsafe extern "C" fn dk_ring_mapped_bytes(h: *const DkRingHandle) -> usize {
    h.as_ref()
        .map_or(0, |ring| ring.slots.iter().map(|s| s.vmm.mapped_bytes()).sum())
}
