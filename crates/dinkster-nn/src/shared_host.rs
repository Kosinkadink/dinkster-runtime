//! Shared `1x` Portable Host Backing & Disk-Evictable Weight Cache (`dinkster-nn::shared_host`).
//!
//! Eliminates `Nx` host-RAM duplication across multi-GPU ranks and concurrent same-checkpoint
//! handles while enabling safe Two-Tier host-RAM pressure management via `dinkster_hal::HostRamPool`:
//! - **1x Portable Host RAM**: All `WeightArena`s loaded from the same checkpoint share a single
//!   `Arc<SharedHostWeights>` whose `PinnedHostBuffer`s are registered with
//!   `cudaHostRegisterPortable` (readable via async DMA by every GPU context in the process).
//! - **Tier 1 (Unregister to Ordinary RAM, 0 Disk I/O)**: Unregisters CUDA pinning on idle LRU
//!   blocks when OS/WDDM pinned-page quota fills.
//! - **Tier 2 (`EvictedToDisk` + Fast `stat()` Reload)**: Evicts idle unmutated host blocks back
//!   to `.safetensors` under host-RAM pressure and deterministically repacks them in parallel on
//!   demand after verifying `(file_size, mtime_sec, mtime_nsec)` via `stat()`.

use crate::{PackTrace, SliceBlobWriter};
use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, HostPageLock, HostRamPool, HostRamReclaimer, PinnedHostBuffer};
use dinkster_safetensors::{FileCachePages, SafetensorsFile};
use rayon::prelude::*;
use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use std::time::UNIX_EPOCH;

/// The next `HostRamReclaimer::host_holder_id` of this crate's holders of host memory.
pub(crate) static NEXT_SHARED_HOST_ID: AtomicUsize = AtomicUsize::new(1);

/// Fast (`< 5 us`) file identity stamp checked before reloading any `EvictedToDisk` block.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DiskSourceStamp {
    pub canonical_path: PathBuf,
    pub size_bytes: u64,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
}

impl DiskSourceStamp {
    pub fn capture(path: &Path) -> Result<Self> {
        let canonical_path = std::fs::canonicalize(path)
            .with_context(|| format!("failed to canonicalize checkpoint '{}'", path.display()))?;
        let meta = std::fs::metadata(&canonical_path)
            .with_context(|| format!("failed to stat checkpoint '{}'", canonical_path.display()))?;
        let (mtime_sec, mtime_nsec) = extract_mtime(&meta);
        Ok(Self {
            canonical_path,
            size_bytes: meta.len(),
            mtime_sec,
            mtime_nsec,
        })
    }

    pub fn verify(&self) -> Result<()> {
        let meta = std::fs::metadata(&self.canonical_path).with_context(|| {
            format!(
                "checkpoint file '{}' is missing while reloading evicted host weights",
                self.canonical_path.display()
            )
        })?;
        let cur_size = meta.len();
        let (cur_sec, cur_nsec) = extract_mtime(&meta);
        if cur_size != self.size_bytes || cur_sec != self.mtime_sec || cur_nsec != self.mtime_nsec {
            bail!(
                "checkpoint file '{}' changed on disk while weights were evicted from host RAM \
                 (expected size={} mtime={}.{:09}, found size={} mtime={}.{:09}); reload the model",
                self.canonical_path.display(),
                self.size_bytes,
                self.mtime_sec,
                self.mtime_nsec,
                cur_size,
                cur_sec,
                cur_nsec,
            );
        }
        Ok(())
    }
}

fn extract_mtime(meta: &std::fs::Metadata) -> (i64, u32) {
    match meta.modified() {
        Ok(st) => match st.duration_since(UNIX_EPOCH) {
            Ok(d) => (d.as_secs() as i64, d.subsec_nanos()),
            Err(e) => {
                let d = e.duration();
                (-(d.as_secs() as i64) - 1, 1_000_000_000 - d.subsec_nanos())
            }
        },
        Err(_) => (0, 0),
    }
}

/// RAII host buffer wrapper that keeps `HostRamPool::held_host_bytes` byte-exact across `Arc` clones.
pub struct AccountedHostBuffer {
    buf: PinnedHostBuffer,
    accounted_bytes: usize,
}

impl AccountedHostBuffer {
    pub fn new(buf: PinnedHostBuffer) -> Arc<Self> {
        Arc::new(Self::owned(buf))
    }

    pub fn pinned(bytes: usize) -> Result<Self> {
        PinnedHostBuffer::alloc(bytes).map(Self::owned)
    }

    /// The staging buffer in `slot`, made anew when it is missing or shorter than `bytes`.
    /// Such a buffer is made while a transfer waits for it, by some callers on every call,
    /// so a large one is on ordinary pages (`PinnedHostBuffer::alloc_staging`).
    pub fn ensure_pinned(slot: &mut Option<Self>, bytes: usize) -> Result<&mut PinnedHostBuffer> {
        let need = bytes.max(4096);
        if slot.as_ref().is_none_or(|buf| buf.as_slice().len() < need) {
            *slot = Some(Self::owned(PinnedHostBuffer::alloc_staging(need)?));
        }
        Ok(slot.as_mut().unwrap().inner_mut())
    }

    pub fn inner_mut(&mut self) -> &mut PinnedHostBuffer {
        &mut self.buf
    }

    pub(crate) fn for_repack(bytes: usize) -> Result<Self> {
        #[cfg(test)]
        if tests::REPACK_BUFFERS_FAIL.with(|fail| fail.get()) {
            bail!("no memory for a buffer of {bytes} bytes");
        }
        let mut buf = PinnedHostBuffer::alloc_huge_unpinned(bytes.max(4096))?;
        buf.use_ordinary_pages();
        Ok(Self::owned(buf))
    }

    /// Counts `buf` in the pool from here until it is dropped, whoever holds it meanwhile.
    pub(crate) fn owned(buf: PinnedHostBuffer) -> Self {
        let accounted_bytes = buf.host_mapped_bytes();
        HostRamPool::global().note_alloc(accounted_bytes);
        Self {
            buf,
            accounted_bytes,
        }
    }

    #[inline]
    pub fn inner(&self) -> &PinnedHostBuffer {
        &self.buf
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf.as_mut_slice()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_slice()
    }

    #[inline]
    pub fn is_registered(&self) -> bool {
        self.buf.is_registered()
    }

    #[inline]
    pub fn accounted_bytes(&self) -> usize {
        self.accounted_bytes
    }
}

impl Drop for AccountedHostBuffer {
    fn drop(&mut self) {
        HostRamPool::global().note_free(self.accounted_bytes);
    }
}

impl std::ops::Deref for AccountedHostBuffer {
    type Target = PinnedHostBuffer;

    fn deref(&self) -> &PinnedHostBuffer {
        &self.buf
    }
}

impl std::ops::DerefMut for AccountedHostBuffer {
    fn deref_mut(&mut self) -> &mut PinnedHostBuffer {
        &mut self.buf
    }
}

#[derive(Clone)]
pub struct SharedHostPiece {
    pub start: usize,
    pub len: usize,
    pub buf: Arc<AccountedHostBuffer>,
}

/// Owned `'static` view over a byte sub-range of a `SharedHostPiece`.
#[derive(Clone)]
pub struct HostSliceHandle {
    buf: Arc<AccountedHostBuffer>,
    range: Range<usize>,
}

impl HostSliceHandle {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf.as_slice()[self.range.clone()]
    }

    #[inline]
    pub fn is_registered(&self) -> bool {
        self.buf.is_registered()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.as_slice().as_ptr()
    }
}

/// The pageable mapping one arena reads a block from its checkpoint into, and the ranges
/// of the block read into it so far.
pub(crate) struct StagedBlock {
    block: usize,
    buf: Arc<AccountedHostBuffer>,
    held: Vec<Range<usize>>,
    source: StagedSource,
}

/// What staged blocks are packed from, kept open from one request to the next so that a
/// block read in several parts opens its checkpoint once.
struct StagedSource {
    repacker: Arc<HostRepacker>,
    /// The checkpoint; an adapter opens its own files.
    file: Option<SafetensorsFile>,
}

impl StagedSource {
    fn open(repacker: Arc<HostRepacker>) -> Result<Self> {
        let file = match repacker.as_ref() {
            HostRepacker::Checkpoint(rep) => {
                rep.verify_source()?;
                Some(SafetensorsFile::open(&rep.stamp.canonical_path)?)
            }
            HostRepacker::Adapter(_) => None,
        };
        Ok(Self { repacker, file })
    }

    /// Fails when the checkpoint changed on disk since it was opened.
    fn verify(&self) -> Result<()> {
        match self.repacker.as_ref() {
            HostRepacker::Checkpoint(rep) => rep.verify_source(),
            HostRepacker::Adapter(_) => Ok(()),
        }
    }

    /// The addresses of the open checkpoint's mapping; empty for an adapter.
    fn mapped(&self) -> Range<usize> {
        self.file.as_ref().map_or(0..0, SafetensorsFile::mapped_addresses)
    }

    /// Packs block `i`: from what its pack left (`packed`) and the checkpoint when there
    /// is that, and by its pack function otherwise. With `resident`, the device holds the
    /// block from here on: when its checkpoint is one that is read again, no host copy
    /// of it stays, and what the pack pushes from the file is read through the system's
    /// file cache, which holds it for the next time the device lacks the block.
    fn pack(
        &self,
        i: usize,
        packed: Option<&PackedBlock>,
        resident: bool,
        sw: &mut SliceBlobWriter<'_>,
    ) -> Result<()> {
        let read_again = self.file.as_ref().is_some_and(is_read_again);
        sw.reads_from(self.mapped(), read_again);
        sw.stays_in_file(resident && read_again && file_keeps_blocks());
        match (self.repacker.as_ref(), &self.file, packed) {
            (HostRepacker::Checkpoint(_), Some(file), Some(packed)) => packed.pack(file, sw),
            (HostRepacker::Checkpoint(rep), Some(file), None) => (rep.repack_fn)(file, i, sw),
            (HostRepacker::Adapter(pack), ..) => pack(i, sw),
            (HostRepacker::Checkpoint(_), None, _) => bail!("staged checkpoint is not open"),
        }
    }
}

/// Whether a block the device holds whole stays in a checkpoint that is read again, with
/// no host copy. A pool told that memory is to spare keeps the copy.
fn file_keeps_blocks() -> bool {
    !HostRamPool::global().high_ram()
}

/// Whether what a pack pushes straight from `file` is read from the file again instead of
/// being copied to stay on the host: the file is on storage confirmed fast
/// (`SafetensorsFile::fast_storage`). On slow storage, and where the storage cannot
/// be told, a block keeps its host copy whatever it was packed from.
pub(crate) fn is_read_again(file: &SafetensorsFile) -> bool {
    // A test says what its checkpoint is on: the machine's disks decide nothing there.
    #[cfg(test)]
    {
        let _ = file;
        tests::FAST_STORAGE.load(Ordering::Relaxed)
    }
    #[cfg(not(test))]
    {
        file.fast_storage() == Some(true)
    }
}

/// The system gave no memory for a page-locked staging buffer
/// (`SharedHostWeights::staged_slices_page_locked`). Nothing of the block was read. Reading
/// through such a buffer is the caller's choice, so a caller with an ordinary staging
/// buffer reads the block through that instead; any other failure of the read is not this.
#[derive(Debug)]
pub(crate) struct NoPageLockedStaging {
    bytes: usize,
    cause: String,
}

impl std::fmt::Display for NoPageLockedStaging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "no memory for a page-locked staging buffer of {} bytes: {}", self.bytes, self.cause)
    }
}

impl std::error::Error for NoPageLockedStaging {}

/// What may stay on the host of bytes an arena reads through its staging buffer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Keep {
    /// Nothing: the arena is giving memory back.
    Nothing,
    /// The device holds the bytes from here on. A block that its checkpoint holds is read
    /// from there when the device next lacks it, and no copy of it stays.
    Resident,
    /// The bytes are read again for every pass. The block's host copy stays when the pool
    /// has room, whatever the block was packed from.
    Streamed,
}

/// Bytes on the heap that the pool counts for as long as they are held.
struct CountedBytes(Vec<u8>);

impl CountedBytes {
    fn new(bytes: Vec<u8>) -> Self {
        HostRamPool::global().note_alloc(bytes.capacity());
        Self(bytes)
    }
}

impl Drop for CountedBytes {
    fn drop(&mut self) {
        HostRamPool::global().note_free(self.0.capacity());
    }
}

/// What the pack of a block left that its checkpoint does not hold: where each of the
/// block's reservations lies, and the bytes the pack produced. The bytes it pushed
/// straight from the checkpoint are in the file as they are in the block. The two pack
/// the block again without its pack function: nothing is produced a second time, and the
/// host holds no copy of what the file holds.
pub(crate) struct PackedBlock {
    /// Each reservation of the pack, in order, as the parts that fill it.
    reserved: Vec<Vec<PackedPart>>,
    /// The produced parts, end to end.
    produced: CountedBytes,
}

enum PackedPart {
    /// Bytes of the checkpoint from this file offset on.
    InFile { file_off: usize, len: usize },
    /// The next bytes of `produced`.
    Produced { len: usize },
}

impl PackedBlock {
    /// What `trace` says of a pack whose blob is in `blob`, or at least what it produced
    /// of the blob. None when the pack pushed nothing straight from its file: all of such
    /// a block is produced, and the buffer it was packed in is its host copy. None too
    /// when `admit` refuses the bytes the pack produced, or the memory for them is not to
    /// be had: nothing is kept then, and the block is packed by its pack function again.
    fn new(trace: &PackTrace, blob: &[u8], admit: impl FnOnce(usize) -> bool) -> Option<Self> {
        if trace.in_file.is_empty() {
            return None;
        }
        let parts = trace.parts();
        let bytes = parts.iter().flatten().filter(|(_, in_file)| in_file.is_none()).map(|(r, _)| r.len()).sum();
        if !admit(bytes) {
            return None;
        }
        let mut produced = Vec::new();
        produced.try_reserve_exact(bytes).ok()?;
        let reserved = parts
            .into_iter()
            .map(|parts| {
                let part = |(r, file_off): (Range<usize>, Option<usize>)| match file_off {
                    Some(file_off) => PackedPart::InFile { file_off, len: r.len() },
                    None => {
                        produced.extend_from_slice(&blob[r.clone()]);
                        PackedPart::Produced { len: r.len() }
                    }
                };
                parts.into_iter().map(part).collect()
            })
            .collect();
        Some(Self { reserved, produced: CountedBytes::new(produced) })
    }

    /// Packs the block as its pack function did. `file` is the checkpoint the pack read.
    fn pack(&self, file: &SafetensorsFile, sw: &mut SliceBlobWriter<'_>) -> Result<()> {
        use crate::BlobSink;
        let mut produced = self.produced.0.as_slice();
        for parts in &self.reserved {
            let mut slices = Vec::with_capacity(parts.len());
            for part in parts {
                slices.push(match *part {
                    PackedPart::InFile { file_off, len } => file
                        .mapped_range(file_off..file_off + len)
                        .context("checkpoint is shorter than when its block was packed")?,
                    PackedPart::Produced { len } => {
                        let (bytes, rest) = produced.split_at(len);
                        produced = rest;
                        bytes
                    }
                });
            }
            match slices.as_slice() {
                [] => sw.push_aligned(&[]),
                [bytes] => sw.push_aligned(bytes),
                parts => sw.push_joined(parts.iter().map(|p| p.len()).sum(), parts),
            };
        }
        Ok(())
    }

    fn held_bytes(&self) -> usize {
        self.produced.0.capacity()
    }
}

/// Unasked bytes in one partial pack from which a pack function counts as unable to pack
/// by parts. Small tables that a pack produces unasked cost less to read again than a
/// whole block does.
pub(crate) const RANGE_BLIND_BYTES: usize = 1 << 20;

/// The one block an arena has staged, if any. Emptied when the arena has no more use for
/// the block's bytes.
pub(crate) type StagingCache = Mutex<Option<StagedBlock>>;

pub struct DiskBlockRepacker {
    pub stamp: DiskSourceStamp,
    pub repack_fn:
        Box<dyn Fn(&SafetensorsFile, usize, &mut SliceBlobWriter<'_>) -> Result<()> + Send + Sync>,
}

impl DiskBlockRepacker {
    pub fn verify_source(&self) -> Result<()> {
        self.stamp.verify()
    }
}

type PackBlocks = dyn Fn(usize, &mut SliceBlobWriter<'_>) -> Result<()> + Send + Sync;

enum HostRepacker {
    Checkpoint(Arc<DiskBlockRepacker>),
    // A packed adapter can combine byte ranges from several files.
    Adapter(Box<PackBlocks>),
}

struct SharedBlockSlot {
    cap_bytes: usize,
    packed_len: usize,
    gpu_resident_bytes: usize,
    pieces: Vec<SharedHostPiece>,
    evicted_to_disk: bool,
    dirty_host_mutation: bool,
    /// The block holds bytes a merge wrote and has been given back: what the checkpoint
    /// repacks lacks the merge until the arena's owner has merged again.
    merge_lost: bool,
    /// The block's pack pushes bytes straight from a checkpoint that is read again
    /// (`is_read_again`). While the device holds such a block whole, the host makes no
    /// copy of it to stay: the file holds those bytes, and they are read from it when the
    /// device next lacks them.
    in_file: bool,
    /// What the pack of such a block produced, kept while the pool has room, so that the
    /// block comes back from this and the checkpoint. Not kept beside a host copy of the
    /// whole block, which holds it.
    packed: Option<Arc<PackedBlock>>,
    /// Where the bytes the block's last pack pushed straight from such a checkpoint lie
    /// in it, until a host copy of the block that stays has been made of that pack.
    packed_from: Option<PackedFrom>,
}

/// The bytes a pack pushed straight from its checkpoint.
struct PackedFrom {
    file: FileCachePages,
    /// Ranges of the block, each with the file offset of its first byte.
    in_file: Vec<(Range<usize>, usize)>,
}

/// Bytes of a checkpoint that a host copy holds to stay from now on. Its block is read
/// from that copy and no longer from the file, so the system's file cache need not hold
/// the bytes a second time. A copy the pool refused, a block read through a staging
/// buffer and a block that stays in its checkpoint have none of these: they are read from
/// the file again, and the cache serves that.
#[must_use]
struct KeptFileBytes {
    file: FileCachePages,
    ranges: Vec<Range<usize>>,
}

impl KeptFileBytes {
    /// Has the system drop the bytes from its file cache. Call with no block locked: the
    /// system is asked once per run of bytes.
    fn leave_file_cache(self) {
        if !self.ranges.is_empty() {
            #[cfg(test)]
            tests::note_file_bytes_given_up(&self.ranges);
            self.file.release(&self.ranges);
        }
    }
}

impl SharedBlockSlot {
    #[inline]
    fn host_start(&self) -> usize {
        if self.evicted_to_disk {
            self.packed_len
        } else {
            self.pieces.first().map_or(self.packed_len, |p| p.start)
        }
    }

    /// True when `!self.evicted_to_disk` and `self.pieces` contiguously cover `from..to`
    /// without any gap or missing tail.
    #[inline]
    fn covers(&self, from: usize, to: usize) -> bool {
        if from >= to {
            return true;
        }
        if self.evicted_to_disk {
            return false;
        }
        let mut cursor = from;
        for p in &self.pieces {
            if cursor >= to {
                return true;
            }
            let p_end = p.start + p.len;
            if p_end <= cursor {
                continue;
            }
            if p.start > cursor {
                return false;
            }
            cursor = p_end;
        }
        cursor >= to
    }

    /// Adds to `out`, once each, the buffers that hold bytes `from..to` and are not
    /// page-locked.
    fn unregistered_pieces(&self, from: usize, to: usize, out: &mut Vec<Arc<AccountedHostBuffer>>) {
        for piece in &self.pieces {
            let overlaps = piece.start < to && piece.start + piece.len > from;
            if overlaps
                && !piece.buf.is_registered()
                && !out.iter().any(|seen| Arc::ptr_eq(seen, &piece.buf))
            {
                out.push(Arc::clone(&piece.buf));
            }
        }
    }

    #[inline]
    fn held_bytes(&self) -> usize {
        self.pieces.iter().map(|p| p.buf.accounted_bytes()).sum::<usize>()
            + self.packed.as_ref().map_or(0, |packed| packed.held_bytes())
    }

    /// Records what a pack of the block showed of where its bytes come from.
    fn note_pack(&mut self, trace: &PackTrace) {
        self.in_file |= !trace.in_file.is_empty();
        self.packed_from = (!trace.in_file.is_empty())
            .then(|| PackedFrom { file: trace.file.clone(), in_file: trace.in_file.clone() });
    }

    /// For the caller that has just put the buffer the block's last pack filled into
    /// `pieces` to stay, holding `held` of the block. A copy that holds the block whole
    /// holds what its pack produced too, so that is no longer kept beside it. Returns the
    /// bytes of the checkpoint that `held` was packed from as they are: none without such
    /// a pack; a later copy is made of a later pack.
    fn copy_stays(&mut self, held: Range<usize>) -> KeptFileBytes {
        if self.covers(0, self.packed_len) {
            self.packed = None;
        }
        let Some(from) = self.packed_from.take() else {
            return KeptFileBytes { file: FileCachePages::default(), ranges: Vec::new() };
        };
        let within = |(r, file_off): &(Range<usize>, usize)| {
            let (start, end) = (r.start.max(held.start), r.end.min(held.end));
            (start < end).then(|| file_off + (start - r.start)..file_off + (end - r.start))
        };
        KeptFileBytes { file: from.file, ranges: from.in_file.iter().filter_map(within).collect() }
    }

    /// Whether the block stays in its checkpoint while the device holds it whole, with
    /// no host copy.
    fn stays_in_file(&self) -> bool {
        self.in_file && file_keeps_blocks()
    }

    #[inline]
    fn registered_bytes(&self) -> usize {
        self.pieces
            .iter()
            .filter(|p| p.buf.is_registered())
            .map(|p| p.buf.accounted_bytes())
            .sum()
    }
}

/// The buffers copies were queued from on one stream and that the stream may not have
/// run yet. See `SharedHostWeights::sources`.
///
/// The backend is held, not watched: a backend waits for its streams only once nothing
/// holds it any more, so one that could go while buffers are kept for its stream would
/// leave a time in which the stream can no longer be waited for and has not yet run. A
/// held backend's stream is also the only one at its address for as long as this is kept.
struct StreamSources {
    backend: Arc<CudaBackend>,
    stream: usize,
    buffers: Vec<Arc<AccountedHostBuffer>>,
}

impl StreamSources {
    /// Whether this is kept for `stream` of `backend`. A stream is told by its backend
    /// too: two backends' streams need not differ by their addresses alone.
    fn is_stream(&self, backend: &Arc<CudaBackend>, stream: usize) -> bool {
        self.stream == stream && Arc::ptr_eq(&self.backend, backend)
    }

    /// Waits for the stream. False when it could not be waited for: what was queued on it
    /// may then still be to run.
    fn wait(&self) -> bool {
        #[cfg(test)]
        if let Some(waited) = tests::during_source_wait(self) {
            return waited;
        }
        if self.stream == self.backend.dma_stream() as usize {
            self.backend.sync_dma().is_ok()
        } else if self.stream == self.backend.compute_stream() as usize {
            self.backend.sync_compute().is_ok()
        } else {
            false
        }
    }
}

/// A page-locked piece while copies from it are queued on `stream`. Dropping this hands
/// the piece's buffer to the weights it is of, which keep it until `stream` has run
/// (`SharedHostWeights::sources`). It borrows the handle the copies were queued through,
/// so the buffer is handed over before that handle lets go of it, however the queueing
/// went.
pub(crate) struct QueuedFrom<'a> {
    host: &'a SharedHostWeights,
    backend: &'a Arc<CudaBackend>,
    stream: *mut c_void,
    piece: &'a HostSliceHandle,
}

impl Drop for QueuedFrom<'_> {
    fn drop(&mut self) {
        self.host.keep_source(self.backend, self.stream, &self.piece.buf);
    }
}

/// RAII guard marking a `SharedHostWeights` as actively read by an open `WeightArena` pass or DMA.
pub struct SharedHostActiveGuard {
    active: Arc<AtomicUsize>,
}

impl Drop for SharedHostActiveGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct SharedHostWeights {
    id: usize,
    last_tick: AtomicU64,
    active_users: Arc<AtomicUsize>,
    /// Page-locked buffers that copies were queued from, by the stream the copies are on.
    ///
    /// Such a copy reads its buffer when the stream runs it, after the call that queued it
    /// has returned and the handle it went through is gone. So the buffer is owned here
    /// from before that handle is dropped until the stream has been waited for: whoever
    /// waits takes the stream's buffers out first and drops them after. A buffer is put
    /// here only once its copies are queued, so no wait is ever counted for a copy that
    /// was not yet on the stream.
    ///
    /// While a buffer is here it has another holder than its block, and the paths that
    /// unregister or drop a block's pieces leave such a buffer alone. A piece that is
    /// replaced or cleared meanwhile lives on here until its stream has run.
    ///
    /// Locked for a few instructions and with no other lock taken inside.
    sources: Mutex<Vec<StreamSources>>,
    admission_holds: AtomicUsize,
    attached_arenas: AtomicUsize,
    attached_backends: Mutex<Vec<Weak<CudaBackend>>>,
    save_mu: Mutex<()>,
    blocks: Vec<Mutex<SharedBlockSlot>>,
    repack_bytes: usize,
    repacker: RwLock<Option<Arc<HostRepacker>>>,
    merges_can_be_made_again: std::sync::atomic::AtomicBool,
    /// Set when a block is given back with a merge in it, so a pass that lost none does not
    /// look at every block.
    any_merge_lost: std::sync::atomic::AtomicBool,
    /// Set once the pack function is seen to produce bytes a partial request did not ask
    /// for. Staged blocks are then read whole, as reading them by parts would produce
    /// those bytes once for each part.
    packs_whole_blocks: std::sync::atomic::AtomicBool,
}

impl SharedHostWeights {
    /// Host bytes of blocks that pack to `block_bytes` while all of them are on the host:
    /// each block is in a mapping of its own, counted as
    /// `PinnedHostBuffer::huge_unpinned_bytes` counts it before it exists. A load never
    /// holds more than this, and holds exactly this wherever that figure is what the
    /// driver maps.
    pub fn host_bytes_of(block_bytes: &[usize]) -> usize {
        block_bytes.iter().map(|&bytes| PinnedHostBuffer::huge_unpinned_bytes(bytes)).sum()
    }

    pub fn new(block_caps_bytes: &[usize]) -> Arc<Self> {
        let id = NEXT_SHARED_HOST_ID.fetch_add(1, Ordering::Relaxed);
        let tick = HostRamPool::global().next_tick();
        let blocks = block_caps_bytes
            .iter()
            .map(|&cap| {
                Mutex::new(SharedBlockSlot {
                    cap_bytes: cap,
                    packed_len: 0,
                    gpu_resident_bytes: 0,
                    pieces: Vec::new(),
                    evicted_to_disk: false,
                    dirty_host_mutation: false,
                    merge_lost: false,
                    in_file: false,
                    packed: None,
                    packed_from: None,
                })
            })
            .collect();
        let arc = Arc::new(Self {
            id,
            last_tick: AtomicU64::new(tick),
            active_users: Arc::new(AtomicUsize::new(0)),
            sources: Mutex::new(Vec::new()),
            admission_holds: AtomicUsize::new(0),
            attached_arenas: AtomicUsize::new(0),
            attached_backends: Mutex::new(Vec::new()),
            save_mu: Mutex::new(()),
            blocks,
            repack_bytes: block_caps_bytes.iter().copied().max().unwrap_or(0).next_multiple_of(2 << 20),
            repacker: RwLock::new(None),
            merges_can_be_made_again: std::sync::atomic::AtomicBool::new(false),
            any_merge_lost: std::sync::atomic::AtomicBool::new(false),
            packs_whole_blocks: std::sync::atomic::AtomicBool::new(false),
        });
        let as_reclaimer: Arc<dyn HostRamReclaimer> = arc.clone();
        HostRamPool::global().register_holder(Arc::downgrade(&as_reclaimer));
        arc
    }

    #[inline]
    pub fn id(&self) -> usize {
        self.id
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn touch(&self) {
        self.last_tick
            .store(HostRamPool::global().next_tick(), Ordering::Relaxed);
    }

    pub fn enter_active(&self) -> SharedHostActiveGuard {
        self.touch();
        self.active_users.fetch_add(1, Ordering::AcqRel);
        SharedHostActiveGuard {
            active: Arc::clone(&self.active_users),
        }
    }

    /// Starts queueing copies from `piece`, which is page-locked, on `stream` of `backend`.
    /// Held until the last of them is queued, or could not be.
    pub(crate) fn queueing_from<'a>(
        &'a self,
        backend: &'a Arc<CudaBackend>,
        stream: *mut c_void,
        piece: &'a HostSliceHandle,
    ) -> QueuedFrom<'a> {
        QueuedFrom {
            host: self,
            backend,
            stream,
            piece,
        }
    }

    /// Keeps `buffer` until `stream` of `backend` has run. For a buffer that transfers
    /// already queued on that stream read or write, called while the caller still holds it.
    pub(crate) fn keep_source(
        &self,
        backend: &Arc<CudaBackend>,
        stream: *mut c_void,
        buffer: &Arc<AccountedHostBuffer>,
    ) {
        let stream = stream as usize;
        let mut sources = self.sources.lock().unwrap();
        let on_stream = match sources.iter().position(|s| s.is_stream(backend, stream)) {
            Some(at) => &mut sources[at],
            None => {
                sources.push(StreamSources {
                    backend: Arc::clone(backend),
                    stream,
                    buffers: Vec::new(),
                });
                sources.last_mut().unwrap()
            }
        };
        // One reference for a stream, however many copies read the buffer.
        if !on_stream.buffers.iter().any(|kept| Arc::ptr_eq(kept, buffer)) {
            on_stream.buffers.push(Arc::clone(buffer));
        }
    }

    /// Waits for the streams that copies from these weights' buffers were queued on, and
    /// lets go of those buffers. Returns whether every stream was waited for: the buffers
    /// of one that could not be are kept.
    pub(crate) fn release_sources_run(&self) -> bool {
        self.retire_sources(None, false).0
    }

    /// `release_sources_run` for the streams of `backend` alone.
    pub(crate) fn release_sources_run_on(&self, backend: &CudaBackend) -> bool {
        self.retire_sources(Some(backend), false).0
    }

    /// Lets go of the buffers that are kept for a stream alone, no block or reader holding
    /// them any more, once their streams have run. A path that takes pieces from a block
    /// without waiting for whoever reads them calls this first, so what it leaves behind
    /// is all that is ever kept beyond the blocks' own pieces.
    pub(crate) fn release_unheld_sources(&self) -> bool {
        self.retire_sources(None, true).0
    }

    /// Whether nothing holds `buffer` but the streams it is kept for.
    fn held_for_streams_alone(sources: &[StreamSources], buffer: &Arc<AccountedHostBuffer>) -> bool {
        let kept = sources
            .iter()
            .filter(|s| s.buffers.iter().any(|kept| Arc::ptr_eq(kept, buffer)))
            .count();
        Arc::strong_count(buffer) == kept
    }

    /// Takes the buffers kept for each stream (of `backend`, when given; only those nothing
    /// else holds, when `unheld_only`), waits for the stream and drops them. The buffers
    /// are taken before the wait, so a copy queued during it is in what the stream keeps
    /// next. Returns whether every wait succeeded, and the bytes freed.
    ///
    /// A wait binds the calling thread to the stream's backend, and a backend that goes
    /// here, these weights having been the last to hold it, binds the thread once more as
    /// it goes. The caller may be anyone who lets go of these weights or whom the pool
    /// asks for host memory, in the middle of work on a backend of another kind, on
    /// another device, or on none: its thread is handed back bound as it came.
    fn retire_sources(&self, backend: Option<&CudaBackend>, unheld_only: bool) -> (bool, usize) {
        let taken: Vec<StreamSources> = {
            let mut sources = self.sources.lock().unwrap();
            let unheld: Vec<*const AccountedHostBuffer> = if unheld_only {
                sources
                    .iter()
                    .flat_map(|s| &s.buffers)
                    .filter(|buffer| Self::held_for_streams_alone(&sources, buffer))
                    .map(Arc::as_ptr)
                    .collect()
            } else {
                Vec::new()
            };
            let mut taken = Vec::new();
            for on_stream in sources.iter_mut() {
                if backend.is_some_and(|be| !std::ptr::eq(Arc::as_ptr(&on_stream.backend), be)) {
                    continue;
                }
                let (buffers, stay): (Vec<_>, Vec<_>) = std::mem::take(&mut on_stream.buffers)
                    .into_iter()
                    .partition(|buffer| !unheld_only || unheld.contains(&Arc::as_ptr(buffer)));
                on_stream.buffers = stay;
                if !buffers.is_empty() {
                    taken.push(StreamSources {
                        backend: on_stream.backend.clone(),
                        stream: on_stream.stream,
                        buffers,
                    });
                }
            }
            // A stream nothing is kept for is not kept track of, nor its backend held.
            sources.retain(|s| !s.buffers.is_empty());
            taken
        };
        if taken.is_empty() {
            return (true, 0);
        }
        let _as_it_came = dinkster_hal::ThreadBinding::keep();
        let (mut all_run, mut freed) = (true, 0usize);
        for on_stream in taken {
            if on_stream.wait() {
                for buffer in on_stream.buffers {
                    if Arc::strong_count(&buffer) == 1 {
                        freed += buffer.accounted_bytes();
                    }
                }
            } else {
                all_run = false;
                self.keep_sources(on_stream);
            }
        }
        (all_run, freed)
    }

    /// Puts back the buffers of a stream that could not be waited for.
    fn keep_sources(&self, unrun: StreamSources) {
        let mut sources = self.sources.lock().unwrap();
        match sources.iter().position(|s| s.is_stream(&unrun.backend, unrun.stream)) {
            Some(at) => {
                for buffer in unrun.buffers {
                    if !sources[at].buffers.iter().any(|kept| Arc::ptr_eq(kept, &buffer)) {
                        sources[at].buffers.push(buffer);
                    }
                }
            }
            None => sources.push(unrun),
        }
    }

    /// Serializes device-to-host weight saves across concurrent GPU arenas sharing `self` so
    /// the second GPU sees pieces already saved by the first GPU (`0` duplicate host RAM or
    /// duplicate PCIe DtoH copies) and no piece is ever published or dropped before its DMA
    /// stream finishes writing it.
    pub fn lock_save(&self) -> std::sync::MutexGuard<'_, ()> {
        self.save_mu.lock().unwrap()
    }

    pub fn note_arena_attach(&self) {
        let now = self.attached_arenas.fetch_add(1, Ordering::AcqRel) + 1;
        if now > 1 {
            self.clear_gpu_resident_prefixes();
        }
    }

    pub fn note_arena_detach(&self) {
        self.clear_gpu_resident_prefixes();
        let mut cur = self.attached_arenas.load(Ordering::Acquire);
        while cur > 0 {
            match self.attached_arenas.compare_exchange_weak(
                cur,
                cur - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(next) => cur = next,
            }
        }
    }

    /// Drops every host copy when no arena reads these weights any more, leaving each block
    /// to be read from the checkpoint by the next arena that attaches. Returns whether the
    /// copies were dropped. A buffer that another `SharedHostWeights` holds too lives on
    /// there, and one a stream has yet to read until that stream has run (`sources`).
    /// Blocks with a merge written into them are kept.
    pub fn drop_copies_when_unread(&self) -> bool {
        if self.attached_arenas.load(Ordering::Acquire) != 0
            || !self.has_disk_repacker()
            || self.active_users.load(Ordering::Acquire) > 0
        {
            return false;
        }
        let _save_guard = self.lock_save();
        for blk in &self.blocks {
            let mut slot = blk.lock().unwrap();
            if self.admission_holds.load(Ordering::Acquire) != 0 {
                return false;
            }
            slot.packed = None;
            if slot.packed_len == 0 || slot.dirty_host_mutation {
                continue;
            }
            slot.pieces.clear();
            slot.evicted_to_disk = true;
        }
        true
    }

    /// Whether more than one arena reads these host copies, each for a device of its own.
    pub fn is_shared_between_arenas(&self) -> bool {
        self.attached_arenas.load(Ordering::Acquire) > 1
    }

    pub fn set_gpu_resident_prefixes(&self, prefixes: &[usize]) {
        if self.attached_arenas.load(Ordering::Acquire) != 1 {
            self.clear_gpu_resident_prefixes();
            return;
        }
        for (i, blk_mu) in self.blocks.iter().enumerate() {
            let mut slot = blk_mu.lock().unwrap();
            let pfx = prefixes.get(i).copied().unwrap_or(0);
            slot.gpu_resident_bytes = if slot.packed_len > 0 {
                pfx.min(slot.packed_len)
            } else {
                pfx
            };
        }
    }

    pub fn clamp_gpu_resident_prefixes(&self, keep: impl Fn(usize) -> usize) {
        for (i, blk_mu) in self.blocks.iter().enumerate() {
            let mut slot = blk_mu.lock().unwrap();
            slot.gpu_resident_bytes = slot.gpu_resident_bytes.min(keep(i));
        }
    }

    pub fn clear_gpu_resident_prefixes(&self) {
        for blk_mu in &self.blocks {
            blk_mu.lock().unwrap().gpu_resident_bytes = 0;
        }
    }

    pub fn attach_backend(&self, backend: &Arc<CudaBackend>) {
        let mut list = self.attached_backends.lock().unwrap();
        list.retain(|w| w.strong_count() > 0);
        let ptr = Arc::as_ptr(backend);
        if !list.iter().any(|w| w.as_ptr() == ptr) {
            list.push(Arc::downgrade(backend));
        }
    }

    /// The load that packed the blocks before this read the same checkpoint: what it
    /// left of their packs stays.
    pub fn set_disk_repacker(&self, repacker: Arc<DiskBlockRepacker>) {
        let replaced = self
            .repacker
            .write()
            .unwrap()
            .replace(Arc::new(HostRepacker::Checkpoint(repacker)));
        self.packs_whole_blocks.store(false, Ordering::Release);
        if replaced.is_some() {
            self.forget_packs();
        }
    }

    pub(crate) fn set_adapter_repacker(&self, pack: Box<PackBlocks>) {
        *self.repacker.write().unwrap() = Some(Arc::new(HostRepacker::Adapter(pack)));
        self.packs_whole_blocks.store(false, Ordering::Release);
        self.forget_packs();
    }

    /// Forgets what packs showed and left: the blocks are packed from another source.
    fn forget_packs(&self) {
        for block in &self.blocks {
            let mut slot = block.lock().unwrap();
            slot.in_file = false;
            slot.packed = None;
            slot.packed_from = None;
        }
    }

    /// Records what a pack of block `i` from this host's checkpoint reserved. Returns
    /// whether the block stays in the checkpoint while the device holds it whole: the
    /// host then makes no copy of it to stay, and the caller that packed it for the
    /// device offers what the pack produced to `keep_produced` instead.
    pub(crate) fn note_pack(&self, i: usize, trace: &PackTrace) -> bool {
        let mut slot = self.blocks[i].lock().unwrap();
        slot.note_pack(trace);
        slot.stays_in_file()
    }

    /// Whether block `i` stays in its checkpoint while the device holds it whole, no host
    /// copy of it being made.
    pub(crate) fn stays_in_file(&self, i: usize) -> bool {
        self.blocks[i].lock().unwrap().stays_in_file()
    }

    /// Keeps what the pack of block `i` produced, out of `blob`, which holds the packed
    /// block, when the pool has room for it (`admits_produced`). With the checkpoint it
    /// packs the block again. The pool counts it as it counts a host copy.
    pub(crate) fn keep_produced(&self, i: usize, blob: &[u8], trace: &PackTrace) {
        // A host copy of the whole block holds what the pack produced already.
        if self.blocks[i].lock().unwrap().covers(0, blob.len()) {
            return;
        }
        let Some(packed) = PackedBlock::new(trace, blob, |bytes| self.admits_produced(bytes)) else {
            return;
        };
        let mut slot = self.blocks[i].lock().unwrap();
        slot.packed_len = blob.len();
        slot.note_pack(trace);
        // Another holder of these weights may have made a host copy of the block while
        // the produced bytes were copied out, with no block locked.
        if slot.packed.is_none() && !slot.covers(0, blob.len()) {
            slot.packed = Some(Arc::new(packed));
        }
    }

    pub fn has_disk_repacker(&self) -> bool {
        self.repacker.read().unwrap().is_some()
    }

    /// A partial host tail can stay in place: the next pass requests missing
    /// ranges from the checkpoint. Never discard the only copy of a mutation.
    pub(crate) fn can_park_without_copy(&self) -> bool {
        let reloadable = self.has_disk_repacker();
        self.blocks.iter().all(|block| {
            let slot = block.lock().unwrap();
            slot.covers(0, slot.packed_len)
                || (reloadable && (!slot.dirty_host_mutation || slot.merge_lost))
        })
    }

    pub fn set_packed_len(&self, i: usize, len: usize) {
        let mut slot = self.blocks[i].lock().unwrap();
        slot.packed_len = len;
    }

    pub fn packed_len(&self, i: usize) -> usize {
        self.blocks[i].lock().unwrap().packed_len
    }

    /// Has `buf` page-locked for the device, and says whether it is. When the quota of
    /// page-locked memory has no room for it, the weights that are idle give up theirs
    /// and it is asked for once more. Nothing is taken from them for any other reason: a
    /// buffer another caller is having locked, or one the driver refuses, stays as it is.
    pub fn try_register_with_tier1(&self, buf: &PinnedHostBuffer) -> bool {
        match self.try_register(buf) {
            HostPageLock::Locked => true,
            HostPageLock::OverQuota => {
                self.reclaim_page_locks(buf.host_mapped_bytes()) > 0
                    && self.try_register(buf) == HostPageLock::Locked
            }
            HostPageLock::Contended | HostPageLock::Refused(_) => false,
        }
    }

    /// Has `buf` page-locked for the device, without waiting for anyone: of the callers
    /// that ask for one buffer at once, whichever weights they ask through, one asks the
    /// driver and the buffer reads as pageable until the driver has locked it.
    fn try_register(&self, buf: &PinnedHostBuffer) -> HostPageLock {
        let claim = match buf.begin_page_lock() {
            Ok(claim) => claim,
            Err(as_it_is) => return as_it_is,
        };
        #[cfg(test)]
        if let Some(instead) = tests::before_registering(self, buf) {
            return instead;
        }
        claim.finish()
    }

    /// Has the weights that are idle give up page locks for `need_bytes` more.
    fn reclaim_page_locks(&self, need_bytes: usize) -> usize {
        #[cfg(test)]
        tests::note_reclaim(self);
        HostRamPool::global().reclaim_pinned_quota(need_bytes, self.id)
    }

    pub fn set_host_tail(&self, i: usize, start: usize, len: usize, buf: PinnedHostBuffer) {
        self.set_accounted_tail(i, start, len, AccountedHostBuffer::owned(buf));
    }

    pub(crate) fn set_accounted_tail(
        &self,
        i: usize,
        start: usize,
        len: usize,
        buf: AccountedHostBuffer,
    ) {
        let mut slot = self.blocks[i].lock().unwrap();
        if slot.packed_len < start + len {
            slot.packed_len = start + len;
        }
        if !slot.evicted_to_disk && !slot.pieces.is_empty() && slot.host_start() <= start {
            return;
        }
        slot.pieces = vec![SharedHostPiece {
            start,
            len,
            buf: Arc::new(buf),
        }];
        slot.evicted_to_disk = false;
        let kept = slot.copy_stays(start..start + len);
        drop(slot);
        kept.leave_file_cache();
    }

    pub fn set_host_block(&self, i: usize, len: usize, buf: PinnedHostBuffer) {
        self.set_accounted_block(i, len, AccountedHostBuffer::owned(buf));
    }

    pub(crate) fn set_accounted_block(&self, i: usize, len: usize, buf: AccountedHostBuffer) {
        let mut slot = self.blocks[i].lock().unwrap();
        slot.packed_len = len;
        if !slot.evicted_to_disk && !slot.pieces.is_empty() && slot.host_start() == 0 {
            return;
        }
        slot.pieces = vec![SharedHostPiece {
            start: 0,
            len,
            buf: Arc::new(buf),
        }];
        slot.evicted_to_disk = false;
        let kept = slot.copy_stays(0..len);
        drop(slot);
        kept.leave_file_cache();
    }

    /// Marks block `i` as clean on disk without allocating a host copy (used when `HostRamPool`
    /// budget is already full while parking/shrinking a disk-backed block).
    ///
    /// Nobody who reads the block's copy is waited for: a buffer a stream has yet to read
    /// lives until that stream has run (`sources`).
    pub fn try_evict_on_park(&self, i: usize) -> bool {
        let mut slot = self.blocks[i].lock().unwrap();
        if self.admission_holds.load(Ordering::Acquire) != 0 {
            return false;
        }
        slot.pieces.clear();
        slot.evicted_to_disk = true;
        slot.merge_lost = slot.dirty_host_mutation;
        if slot.merge_lost {
            self.any_merge_lost.store(true, Ordering::Release);
        }
        true
    }

    /// Whether block `i` can be given back without a host copy: its bytes come from the
    /// checkpoint again, and a merge written into them can be made again.
    #[inline]
    pub fn can_block_evict_directly_on_park(&self, i: usize) -> bool {
        self.has_disk_repacker()
            && (!self.blocks[i].lock().unwrap().dirty_host_mutation
                || self.merges_can_be_made_again.load(Ordering::Acquire))
    }

    /// Says whether the owner of the arena can merge again into a block that was given back
    /// while it held merged bytes. Without that such a block is never given back.
    pub fn set_merges_can_be_made_again(&self, yes: bool) {
        self.merges_can_be_made_again.store(yes, Ordering::Release);
    }

    /// The blocks that held merged bytes when they were given back and have not had the
    /// merge made again.
    pub fn merge_lost_blocks(&self) -> Vec<usize> {
        if !self.any_merge_lost.load(Ordering::Acquire) {
            return Vec::new();
        }
        // Cleared before the blocks are looked at, so one given back meanwhile is not missed.
        self.any_merge_lost.store(false, Ordering::Release);
        let lost: Vec<usize> = (0..self.blocks.len())
            .filter(|&i| self.blocks[i].lock().unwrap().merge_lost)
            .collect();
        if !lost.is_empty() {
            self.any_merge_lost.store(true, Ordering::Release);
        }
        lost
    }

    /// Records that the merge was made again into `blocks`.
    pub fn clear_merge_lost(&self, blocks: &[usize]) {
        for &i in blocks {
            self.blocks[i].lock().unwrap().merge_lost = false;
        }
    }

    #[inline]
    pub fn is_evicted_to_disk(&self, i: usize) -> bool {
        self.blocks[i].lock().unwrap().evicted_to_disk
    }

    pub fn host_start(&self, i: usize) -> usize {
        self.blocks[i].lock().unwrap().host_start()
    }

    pub(crate) fn holds_range(&self, i: usize, from: usize, to: usize) -> bool {
        let slot = self.blocks[i].lock().unwrap();
        slot.covers(from, to.min(slot.packed_len))
    }

    /// Whether bytes `from..to` of block `i` are on the host in page-locked memory alone:
    /// the device then copies them without the thread that queues the copy.
    pub(crate) fn holds_range_registered(&self, i: usize, from: usize, to: usize) -> bool {
        let slot = self.blocks[i].lock().unwrap();
        let to = to.min(slot.packed_len);
        slot.covers(from, to)
            && slot
                .pieces
                .iter()
                .filter(|p| p.start < to && from < p.start + p.len)
                .all(|p| p.buf.is_registered())
    }

    /// Adopts `buf` as bytes `start..start + len` of block `i` saved from the device, and
    /// counts it in the pool from here on.
    pub fn prepend_saved_piece(&self, i: usize, start: usize, len: usize, buf: PinnedHostBuffer) {
        self.prepend_accounted_piece(i, start, len, AccountedHostBuffer::owned(buf));
    }

    /// `prepend_saved_piece` for a buffer the pool already counts. A buffer that is not
    /// needed is dropped here.
    pub(crate) fn prepend_accounted_piece(
        &self,
        i: usize,
        start: usize,
        len: usize,
        buf: AccountedHostBuffer,
    ) {
        let merges_come_back = self.merges_can_be_made_again.load(Ordering::Acquire);
        let mut slot = self.blocks[i].lock().unwrap();
        let comes_back =
            self.has_disk_repacker() && (!slot.dirty_host_mutation || merges_come_back);
        if slot.evicted_to_disk {
            if slot.packed_len > 0 && start + len < slot.packed_len && comes_back {
                // Tail `start + len .. packed_len` is already evicted to disk; keep the block
                // marked `EvictedToDisk` rather than publishing an incomplete middle slice.
                return;
            }
            // The device held the rest of the block as it was before it was given back, a
            // merge included.
            slot.pieces.clear();
            slot.evicted_to_disk = false;
            slot.merge_lost = false;
        }
        let cur_start = slot.host_start();
        if !slot.pieces.is_empty() && start >= cur_start {
            // Another concurrent GPU arena already populated `start..cur_start`; drop duplicate.
            return;
        }
        if slot.pieces.is_empty() && slot.packed_len > 0 && start + len < slot.packed_len && comes_back {
            slot.evicted_to_disk = true;
            slot.merge_lost = slot.dirty_host_mutation;
            if slot.merge_lost {
                self.any_merge_lost.store(true, Ordering::Release);
            }
            return;
        }
        let eff_len = if !slot.pieces.is_empty() {
            len.min(cur_start - start)
        } else {
            len
        };
        if eff_len == 0 {
            return;
        }
        slot.pieces.insert(
            0,
            SharedHostPiece {
                start,
                len: eff_len,
                buf: Arc::new(buf),
            },
        );
    }

    /// Page-locks `bufs` for the device, as far as the quota of page-locked memory allows:
    /// when it has no room for the first, the weights that are idle give up theirs, and
    /// when they have none to give nothing more is asked for. Nor is it once the driver
    /// has refused the first for another reason. A buffer that stays as it was is copied
    /// from as pageable memory.
    fn register_pieces(&self, bufs: &[Arc<AccountedHostBuffer>]) {
        let Some(first) = bufs.first() else {
            return;
        };
        // The driver locks pages for the device of the thread that asks. A thread that
        // is on none, as one of the pool, is put on a device of these weights for the
        // call, and every thread is handed back as it came.
        let backend = self.attached_backends.lock().unwrap().iter().find_map(Weak::upgrade);
        let on_a_device = || {
            let as_it_came = dinkster_hal::ThreadBinding::keep();
            if let Some(be) = &backend {
                be.bind_thread();
            }
            as_it_came
        };
        let can_pin_more = {
            let _as_it_came = on_a_device();
            match self.try_register(first.inner()) {
                HostPageLock::Locked | HostPageLock::Contended => true,
                HostPageLock::OverQuota => {
                    let total_need: usize = bufs.iter().map(|b| b.accounted_bytes()).sum();
                    self.reclaim_page_locks(total_need) > 0
                }
                HostPageLock::Refused(_) => false,
            }
        };
        if can_pin_more {
            bufs.par_iter().for_each(|abuf| {
                if !abuf.is_registered() {
                    let _as_it_came = on_a_device();
                    self.try_register_with_tier1(abuf.inner());
                }
            });
        }
    }

    /// Page-locks what the host holds of each `(block, from, to)` in `reqs`, so that the
    /// device copies those bytes without the thread that queues the copy. Nothing is read
    /// from a checkpoint and no memory is mapped: a range the host holds only part of, or
    /// none of, is left as it is, and so is a buffer the quota of page-locked memory has
    /// no room for. Those are copied from as before.
    ///
    /// A reader may hold a slice of a buffer that is locked here. Whether a slice is
    /// copied as page-locked memory is decided from `is_registered` once its holder has
    /// it, and a buffer reads as pageable until the driver has locked it: a copy from
    /// what read as pageable has read its bytes when it returns, and a copy from what
    /// reads as page-locked is kept for its stream (`queueing_from`). The buffers are
    /// held here while they are locked, so nothing that gives up or unlocks a block's
    /// pieces takes one meanwhile.
    ///
    /// Other weights may hold the same buffers, as a fork does, and other arenas of these
    /// weights may begin a pass meanwhile. A buffer one of them is having locked is left
    /// to that caller, without waiting for it.
    pub(crate) fn register_held_ranges(&self, reqs: &[(usize, usize, usize)]) {
        let mut held: Vec<Arc<AccountedHostBuffer>> = Vec::new();
        for &(i, from, to) in reqs {
            let slot = self.blocks[i].lock().unwrap();
            let to = to.min(slot.packed_len);
            if from < to && slot.covers(from, to) {
                slot.unregistered_pieces(from, to, &mut held);
            }
        }
        self.register_pieces(&held);
    }

    /// Ensures every `(block_idx, from, to)` in `reqs` is resident in host RAM, repacking any
    /// `EvictedToDisk` (or previously device-only) blocks in parallel from `.safetensors` and
    /// re-pinning any already-resident blocks that were Tier-1 unregistered while idle so the
    /// active streaming stage runs at full direct PCIe DMA bandwidth.
    pub fn ensure_ranges_in_ram(&self, reqs: &[(usize, usize, usize)]) -> Result<()> {
        self.ensure_ranges_in_ram_for(reqs, false)
    }

    /// `ensure_ranges_in_ram`, which refuses a block that was given back with a merge in it
    /// unless `merging_again`: what the checkpoint repacks lacks the merge.
    fn ensure_ranges_in_ram_for(
        &self,
        reqs: &[(usize, usize, usize)],
        merging_again: bool,
    ) -> Result<()> {
        self.touch();
        let mut missing: Vec<(usize, usize, usize)> = Vec::new();
        let mut to_repin: Vec<Arc<AccountedHostBuffer>> = Vec::new();
        for &(i, from, to) in reqs {
            if from >= to {
                continue;
            }
            let slot = self.blocks[i].lock().unwrap();
            let req_to = if slot.packed_len > 0 {
                to.min(slot.packed_len)
            } else {
                to
            };
            if from < req_to && !slot.covers(from, req_to) {
                if slot.merge_lost && !merging_again {
                    bail!(
                        "weight block {i} was given back with a merge in it and is read before the merge was made again"
                    );
                }
                // A grant covers a packed block once. Keeping the full mapping
                // avoids a second tail allocation while the pack is still live.
                let need_from = if self.admission_holds.load(Ordering::Acquire) != 0 {
                    0
                } else if slot.evicted_to_disk || slot.pieces.is_empty() {
                    from
                } else {
                    from.min(slot.host_start())
                };
                // A tail is mapped at its known length; a whole block keeps its mapping's.
                let end = if need_from > 0 && slot.packed_len > 0 {
                    slot.packed_len
                } else {
                    slot.cap_bytes
                };
                missing.push((i, need_from, end));
            } else if from < req_to {
                slot.unregistered_pieces(from, req_to, &mut to_repin);
            }
        }
        self.register_pieces(&to_repin);
        if missing.is_empty() {
            return Ok(());
        }

        let repacker = self
            .repacker
            .read()
            .unwrap()
            .clone()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "weight block {} has no host copy and no checkpoint repacker",
                    missing[0].0
                )
            })?;
        let est_need: usize = missing
            .iter()
            .map(|&(_, from, end)| end.saturating_sub(from).max(4096))
            .sum();
        HostRamPool::global().ensure_host_ram_budget(est_need, self.id);

        let source = StagedSource::open(repacker)?;
        let backend = self.attached_backends.lock().unwrap().iter().find_map(Weak::upgrade);
        // Charge each mapping before packing: parallel readers can hold a whole
        // checkpoint here before any of the finished blocks enter their slots.
        let repacked: Vec<Result<(usize, usize, usize, AccountedHostBuffer, PackTrace)>> = missing
            .par_iter()
            .map(|&(i, need_from, end)| {
                if let Some(be) = &backend {
                    be.bind_thread();
                }
                // Only the bytes from `need_from` on are read and held: the pack lays out
                // the block's start without producing it.
                let window = end.saturating_sub(need_from);
                let mut tail = AccountedHostBuffer::for_repack(window)?;
                let mut sw = SliceBlobWriter::for_part(
                    &mut tail.buf.as_mut_slice()[..window],
                    need_from,
                    need_from..end,
                    Vec::new(),
                );
                let packed = self.blocks[i].lock().unwrap().packed.clone();
                source.pack(i, packed.as_deref(), false, &mut sw)?;
                let part = sw.finish_part();
                if part.len > end {
                    bail!("repacked block {i} is {} bytes and was mapped as {end}", part.len);
                }
                self.try_register_with_tier1(tail.inner());
                Ok((i, need_from, part.len, tail, part.trace))
            })
            .collect();
        dinkster_safetensors::release_open_file_pages();

        // A piece that is replaced below may be one a stream has yet to read; it then
        // lives until that stream has run. What earlier replacements left goes first.
        self.release_unheld_sources();
        let mut total_reloaded = 0usize;
        for item in repacked {
            let (i, need_from, written_len, buf, trace) = item?;
            let piece_len = written_len.saturating_sub(need_from);
            let mut slot = self.blocks[i].lock().unwrap();
            slot.packed_len = written_len;
            slot.note_pack(&trace);
            if slot.covers(need_from, written_len) {
                continue;
            }
            slot.pieces = vec![SharedHostPiece {
                start: need_from,
                len: piece_len,
                buf: Arc::new(buf),
            }];
            slot.evicted_to_disk = false;
            total_reloaded += piece_len;
            let kept = slot.copy_stays(need_from..written_len);
            drop(slot);
            kept.leave_file_cache();
        }
        // The checkpoint stayed open so far: its file cache is told of through it.
        drop(source);
        HostRamPool::global().note_reload(total_reloaded);
        Ok(())
    }

    /// Returns `'static` `HostSliceHandle`s covering bytes `from..to` of block `i`, reloading
    /// from disk transparently if block `i` was `EvictedToDisk`.
    pub fn host_slices(&self, i: usize, from: usize, to: usize) -> Result<Vec<HostSliceHandle>> {
        if from >= to {
            return Ok(Vec::new());
        }
        self.touch();
        {
            let slot = self.blocks[i].lock().unwrap();
            let req_to = if slot.packed_len > 0 {
                to.min(slot.packed_len)
            } else {
                to
            };
            if from >= req_to {
                return Ok(Vec::new());
            }
            if slot.covers(from, req_to) {
                return Ok(extract_slices(&slot, from, req_to));
            }
        }
        self.ensure_ranges_in_ram(&[(i, from, to)])?;
        let slot = self.blocks[i].lock().unwrap();
        let req_to = if slot.packed_len > 0 {
            to.min(slot.packed_len)
        } else {
            to
        };
        if from < req_to && !slot.covers(from, req_to) {
            bail!(
                "weight block {i} host copy fails to cover bytes {from}..{req_to} (host_start={}, evicted={})",
                slot.host_start(),
                slot.evicted_to_disk
            );
        }
        Ok(extract_slices(&slot, from, req_to))
    }

    /// Whether a block that was just packed may stay as this checkpoint's host copy: the
    /// pool still has room for the next pack beside it. The buffer it was packed in is
    /// already counted. Every packed buffer asks this, whatever the device holds of its
    /// block.
    pub(crate) fn try_charge_retention(&self) -> bool {
        HostRamPool::global().admit_optional(self.repack_bytes, self.id)
    }

    /// Whether `bytes` that a pack produced may be copied out of the buffer it packed in
    /// to stay. Unlike that buffer they are not counted yet, so the pool must have room
    /// for them and for the next pack together.
    fn admits_produced(&self, bytes: usize) -> bool {
        HostRamPool::global().admit_optional(self.repack_bytes.saturating_add(bytes), self.id)
    }

    /// Of the blocks in `reqs` (`(block, from, to)`) whose bytes the host lacks and the
    /// checkpoint can supply as they were packed, those of which no host copy is made:
    /// the blocks that stay in the checkpoint (`stays_in_file`), and of the others those
    /// the pool has no room to keep a copy of. When there is room for some of the others,
    /// the first that fit keep theirs. The blocks asked about are ones the device is
    /// about to hold whole. The caller reads the blocks returned through a staging buffer
    /// (`staged_slices`).
    pub(crate) fn blocks_without_room_for_copies(&self, reqs: &[(usize, usize, usize)]) -> Vec<usize> {
        if !self.has_disk_repacker() {
            return Vec::new();
        }
        let mut in_file = Vec::new();
        // What `ensure_ranges_in_ram` would map for each.
        let missing: Vec<(usize, usize)> = reqs
            .iter()
            .filter_map(|&(i, from, to)| {
                let slot = self.blocks[i].lock().unwrap();
                let to = to.min(slot.packed_len);
                let comes_back = !slot.dirty_host_mutation && !slot.merge_lost;
                if !(from < to && comes_back && !slot.covers(from, to)) {
                    return None;
                }
                if slot.stays_in_file() {
                    in_file.push(i);
                    return None;
                }
                Some((i, (slot.cap_bytes - from).next_multiple_of(2 << 20)))
            })
            .collect();
        let pool = HostRamPool::global();
        if missing.is_empty() || pool.admit_optional(missing.iter().map(|m| m.1).sum(), self.id) {
            return in_file;
        }
        let mut room = pool.optional_room_bytes();
        in_file.extend(missing.into_iter().filter_map(|(i, bytes)| match room.checked_sub(bytes) {
            Some(left) => {
                room = left;
                None
            }
            None => Some(i),
        }));
        in_file
    }

    /// A pageable staging block can be replaced as soon as the HAL has
    /// copied its bytes. Never expose it as a pinned asynchronous DMA source.
    /// When a whole block is uploaded during packing, no slices remain to copy.
    ///
    /// A request for part of a block reads that part from the checkpoint and no more.
    /// Later requests for the same block add what they need to the same mapping.
    ///
    /// Once all of a block has been read, the buffer it was read into stays as the
    /// block's host copy when `keep` allows and the pool has room, so the block is not
    /// read from its checkpoint again. The next block is packed whether or not this one
    /// is kept, so the buffer is handed over only once another stands in for it.
    ///
    /// A block that stays in its checkpoint (`stays_in_file`) is not kept so when it is
    /// read for the device to hold (`Keep::Resident`): the file holds those bytes. What
    /// its pack produced is kept instead, once the buffer holds it, and later requests
    /// read the checkpoint for the rest. Read for streaming, it is kept like any other.
    pub(crate) fn staged_slices(
        &self, i: usize, from: usize, to: usize,
        staging: &StagingCache,
        keep: Keep,
        upload: Option<&mut dyn FnMut(&[u8]) -> Result<()>>,
    ) -> Result<Vec<HostSliceHandle>> {
        self.staged_slices_in(i, from, to, staging, keep, None, upload)
    }

    /// `staged_slices` through a staging buffer that is page-locked for the device, as far
    /// as the quota of page-locked memory allows, so that the device copies the bytes while
    /// the caller reads the next block into another buffer. The caller hands each slice to
    /// `queueing_from` as any page-locked piece, and has the device read a buffer
    /// (`release_sources_run_on`) before it asks for a block through the same `staging`
    /// again.
    ///
    /// A buffer made here is locked before the block is read into it. Pages that already
    /// hold bytes when they are locked are moved by the system when they lie in memory it
    /// keeps movable, and it reclaims file cache to move them to: 2 to 4 GiB of 11 GiB
    /// moved and 6 to 12 GiB of file cache went when a model's host copies were locked
    /// after they were read, on Linux 7.0 with 47 GiB.
    ///
    /// With `room`, a buffer made here has at least that many bytes and is read into for
    /// every block that fits it, where a buffer is otherwise made again for a block of
    /// another size. A caller that reads blocks while the device computes gives the size
    /// of its largest block: letting go of a page-locked buffer waits for all the device
    /// has queued.
    pub(crate) fn staged_slices_page_locked(
        &self, i: usize, from: usize, to: usize,
        staging: &StagingCache,
        keep: Keep,
        room: usize,
    ) -> Result<Vec<HostSliceHandle>> {
        self.staged_slices_in(i, from, to, staging, keep, Some(room), None)
    }

    #[allow(clippy::too_many_arguments)]
    fn staged_slices_in(
        &self, i: usize, from: usize, to: usize,
        staging: &StagingCache,
        keep: Keep,
        page_locked: Option<usize>,
        upload: Option<&mut dyn FnMut(&[u8]) -> Result<()>>,
    ) -> Result<Vec<HostSliceHandle>> {
        let slot = self.blocks[i].lock().unwrap();
        let to = to.min(slot.packed_len);
        if from >= to {
            return Ok(Vec::new());
        }
        if slot.covers(from, to) {
            return Ok(extract_slices(&slot, from, to));
        }
        if slot.dirty_host_mutation || slot.merge_lost {
            bail!("cannot stage modified block {i} from its base checkpoint");
        }
        let cap = slot.cap_bytes;
        let len = slot.packed_len;
        let unheld = slot.pieces.is_empty();
        let packed = slot.packed.clone();
        drop(slot);
        let mut cache = staging.lock().unwrap();
        let repacker = self.repacker.read().unwrap().clone().context("missing checkpoint backing")?;
        if let Some(staged) = cache.as_ref() {
            if !Arc::ptr_eq(&staged.source.repacker, &repacker) {
                // An adapter can replace the source without changing the block layout.
                *cache = None;
            } else if staged.block == i && crate::range_is_covered(&staged.held, &(from..to)) {
                return Ok(vec![HostSliceHandle { buf: staged.buf.clone(), range: from..to }]);
            }
        }
        // Write into the previous mapping only after all readers let it go. What it
        // holds of this block stays; what it holds of another is overwritten as needed.
        let (previous, have, source) = match cache.take() {
            Some(staged) => {
                let have = if staged.block == i { staged.held } else { Vec::new() };
                (Arc::into_inner(staged.buf), have, Some(staged.source))
            }
            None => (None, Vec::new(), None),
        };
        let room = page_locked.unwrap_or(0);
        let fits = |buf: &AccountedHostBuffer| {
            let len = buf.as_slice().len();
            len == cap.max(4096) || (room > 0 && len >= cap)
        };
        let (mut tmp, have) = match previous {
            Some(buf) if fits(&buf) => (buf, have),
            _ => {
                let bytes = cap.max(room);
                #[cfg(test)]
                let refused = page_locked.is_some() && !tests::gives_page_locked_staging();
                #[cfg(not(test))]
                let refused = false;
                let made = if refused {
                    Err(anyhow::anyhow!("refused by a test"))
                } else {
                    AccountedHostBuffer::for_repack(bytes)
                };
                match made {
                    Ok(buf) => (buf, Vec::new()),
                    // The caller chose this buffer over an ordinary one and is told so.
                    Err(error) if page_locked.is_some() => {
                        return Err(NoPageLockedStaging { bytes, cause: format!("{error:#}") }.into());
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        if page_locked.is_some() && !tmp.is_registered() {
            self.try_register_with_tier1(tmp.inner());
        }
        #[cfg(test)]
        if page_locked.is_some() && tests::PAGE_LOCKED_READ_FAILS.swap(false, Ordering::Relaxed) {
            bail!("the read into a page-locked staging buffer failed for a test");
        }
        let source = match source {
            Some(open) => {
                open.verify()?;
                open
            }
            None => StagedSource::open(repacker)?,
        };
        let pack = |i: usize, sw: &mut SliceBlobWriter<'_>| {
            source.pack(i, packed.as_deref(), keep == Keep::Resident, sw)
        };
        let whole = from == 0 && to == len;
        let mut upload = upload.filter(|_| whole);
        let buf = &mut tmp.buf.as_mut_slice()[..cap];
        let (written, held, reloaded, trace) = if let Some(upload) = &mut upload {
            let mut remaining = len;
            let (written, trace) = crate::pack_and_upload(
                buf,
                |sw| pack(i, sw),
                |bytes| {
                    if bytes.len() > remaining {
                        bail!("repacked block {i} exceeded its mapped size");
                    }
                    remaining -= bytes.len();
                    upload(bytes)
                },
            )?;
            (written, vec![0..written], written, trace)
        } else {
            // What a pack left is laid out again without being produced: any part of
            // its block is read alone.
            let all = whole
                || (packed.is_none() && self.packs_whole_blocks.load(Ordering::Acquire));
            let want = if all { 0..len } else { from..to };
            let mut held = have.clone();
            let mut sw = SliceBlobWriter::for_part(buf, 0, want, have);
            pack(i, &mut sw)?;
            let part = sw.finish_part();
            // A pack that produces what was not asked of it does so again for every
            // part of a block: its blocks are read whole from here on.
            if packed.is_none() && part.unasked >= RANGE_BLIND_BYTES {
                self.packs_whole_blocks.store(true, Ordering::Release);
            }
            let reloaded = part.wrote.iter().map(|r| r.len()).sum();
            for r in part.wrote {
                crate::add_range(&mut held, r);
            }
            (part.len, held, reloaded, part.trace)
        };
        if written != len {
            bail!("repacked block {i} changed size");
        }
        if !crate::range_is_covered(&held, &(from..to)) {
            bail!("repacked block {i} lacks bytes {from}..{to} that were asked of it");
        }
        // Only a pack that produced what was asked of it counts as a reload.
        HostRamPool::global().note_reload(reloaded);
        // A block the device holds from here on and its checkpoint holds as packed is not
        // copied to stay. What its pack produced is, once this buffer holds all of it.
        let stays_in_file = {
            let mut slot = self.blocks[i].lock().unwrap();
            slot.note_pack(&trace);
            keep == Keep::Resident && slot.stays_in_file() && !trace.in_file.is_empty()
        };
        if stays_in_file && packed.is_none() {
            let produced = trace
                .produced()
                .iter()
                .all(|r| crate::range_is_covered(&held, r))
                .then(|| {
                    let admit = |bytes| self.admits_produced(bytes);
                    PackedBlock::new(&trace, &tmp.as_slice()[..len], admit)
                })
                .flatten();
            let mut slot = self.blocks[i].lock().unwrap();
            let unchanged = !slot.dirty_host_mutation && !slot.merge_lost && slot.packed_len == len;
            // Another holder may have made a host copy of the block while this one read it.
            let lacks_copy = !slot.covers(0, len);
            if let (Some(produced), true, true, None) = (produced, unchanged, lacks_copy, &slot.packed) {
                slot.packed = Some(Arc::new(produced));
            }
        }
        // Transfer the staging allocation itself. A competing rank may
        // already have populated this slot while the checkpoint was open.
        let complete = crate::range_is_covered(&held, &(0..len));
        let kept = !stays_in_file
            && keep != Keep::Nothing
            && complete
            && unheld
            && self.try_charge_retention();
        // Packing the next block is required work and this copy is not. With no memory
        // for a second buffer this one stays the staging buffer, and nothing is kept.
        if let Some(spare) = kept.then(|| AccountedHostBuffer::for_repack(cap).ok()).flatten() {
            let mut slot = self.blocks[i].lock().unwrap();
            if slot.dirty_host_mutation || slot.merge_lost || slot.packed_len != len {
                bail!("weight block {i} changed while staging");
            }
            let remaining = |slot: &SharedBlockSlot| {
                if upload.is_some() { Vec::new() } else { extract_slices(slot, from, to) }
            };
            if slot.covers(from, to) {
                return Ok(remaining(&slot));
            }
            if slot.pieces.is_empty() {
                slot.pieces.push(SharedHostPiece { start: 0, len, buf: Arc::new(tmp) });
                slot.evicted_to_disk = false;
                let rest = remaining(&slot);
                let kept = slot.copy_stays(0..len);
                drop(slot);
                kept.leave_file_cache();
                // The checkpoint stays open for the block that is staged next.
                *cache = Some(StagedBlock {
                    block: i,
                    buf: Arc::new(spare),
                    held: Vec::new(),
                    source,
                });
                return Ok(rest);
            }
        }
        let staged = cache.insert(StagedBlock { block: i, buf: Arc::new(tmp), held, source });
        if upload.is_some() {
            return Ok(Vec::new());
        }
        Ok(vec![HostSliceHandle { buf: staged.buf.clone(), range: from..to }])
    }

    /// Fork the block metadata. Only pieces changed by the merge need private buffers.
    pub fn fork_independent(&self) -> Result<Arc<Self>> {
        let caps: Vec<usize> = self
            .blocks
            .iter()
            .map(|m| m.lock().unwrap().cap_bytes)
            .collect();
        let forked = Self::new(&caps);
        *forked.repacker.write().unwrap() = self.repacker.read().unwrap().clone();
        forked
            .packs_whole_blocks
            .store(self.packs_whole_blocks.load(Ordering::Acquire), Ordering::Release);
        for (i, blk_mu) in self.blocks.iter().enumerate() {
            let src_slot = blk_mu.lock().unwrap();
            let mut dst_slot = forked.blocks[i].lock().unwrap();
            dst_slot.packed_len = src_slot.packed_len;
            dst_slot.evicted_to_disk = src_slot.evicted_to_disk;
            dst_slot.dirty_host_mutation = src_slot.dirty_host_mutation;
            dst_slot.merge_lost = src_slot.merge_lost;
            dst_slot.pieces = src_slot.pieces.clone();
            dst_slot.in_file = src_slot.in_file;
            dst_slot.packed = src_slot.packed.clone();
        }
        forked.set_merges_can_be_made_again(self.merges_can_be_made_again.load(Ordering::Acquire));
        forked
            .any_merge_lost
            .store(self.any_merge_lost.load(Ordering::Acquire), Ordering::Release);
        Ok(forked)
    }

    /// Applies `MergedHost` byte updates `(block_idx, offset_in_block, bytes)` with per-piece
    /// Copy-on-Write if an `Arc<AccountedHostBuffer>` is still shared with a parent snapshot.
    pub fn apply_host_byte_updates(
        &self,
        updates: &[(usize, usize, &[u8])],
        mark_dirty: bool,
    ) -> Result<()> {
        for (i, off, data) in updates {
            let (i, off) = (*i, *off);
            let mut slot = self.blocks[i].lock().unwrap();
            let end = (off + data.len()).min(slot.packed_len);
            if off >= end {
                continue;
            }
            if slot.evicted_to_disk && !mark_dirty {
                // What the checkpoint repacks is the block without a merge already.
                slot.dirty_host_mutation = false;
                slot.merge_lost = false;
                continue;
            }
            if slot.evicted_to_disk {
                drop(slot);
                self.ensure_ranges_in_ram_for(&[(i, 0, end)], true)?;
                slot = self.blocks[i].lock().unwrap();
            }
            let slice = &data[..end - off];
            for p in &mut slot.pieces {
                if p.start < end && off < p.start + p.len {
                    let a = off.max(p.start) - p.start;
                    let b = end.min(p.start + p.len) - p.start;
                    let sa = off.max(p.start) - off;
                    if Arc::strong_count(&p.buf) > 1 {
                        let mut cloned = AccountedHostBuffer::for_repack(p.len)?;
                        crate::par_copy_bytes(
                            &mut cloned.as_mut_slice()[..p.len],
                            &p.buf.as_slice()[..p.len],
                        );
                        crate::par_copy_bytes(
                            &mut cloned.as_mut_slice()[a..b],
                            &slice[sa..sa + (b - a)],
                        );
                        self.try_register_with_tier1(cloned.inner());
                        p.buf = Arc::new(cloned);
                    } else {
                        let buf_ptr = p.buf.as_slice().as_ptr() as *mut u8;
                        let dst =
                            unsafe { std::slice::from_raw_parts_mut(buf_ptr.add(a), b - a) };
                        crate::par_copy_bytes(dst, &slice[sa..sa + (b - a)]);
                    }
                }
            }
            slot.dirty_host_mutation = mark_dirty;
        }
        Ok(())
    }

    pub fn clear_dirty_host_mutations(&self) {
        for blk in &self.blocks {
            let mut slot = blk.lock().unwrap();
            slot.dirty_host_mutation = false;
            slot.merge_lost = false;
        }
    }
}

fn extract_slices(slot: &SharedBlockSlot, from: usize, to: usize) -> Vec<HostSliceHandle> {
    let mut cursor = from;
    let mut out = Vec::new();
    for p in &slot.pieces {
        if cursor >= to {
            break;
        }
        let p_end = p.start + p.len;
        if p_end <= cursor || p.start > cursor {
            continue;
        }
        let a = cursor - p.start;
        let b = to.min(p_end) - p.start;
        out.push(HostSliceHandle {
            buf: Arc::clone(&p.buf),
            range: a..b,
        });
        cursor += b - a;
    }
    out
}

impl Drop for SharedHostWeights {
    fn drop(&mut self) {
        // The blocks' pieces go with these weights. A buffer whose stream cannot be
        // waited for is never freed, nor its backend let go of: a transfer may still read
        // or write the buffer.
        if !self.release_sources_run() {
            std::mem::forget(std::mem::take(self.sources.get_mut().unwrap()));
        }
    }
}

impl dinkster_hal::HostWeightOwner for SharedHostWeights {
    fn admission_holds(&self) -> &AtomicUsize {
        &self.admission_holds
    }
}

impl HostRamReclaimer for SharedHostWeights {
    fn host_holder_id(&self) -> usize {
        self.id
    }

    fn last_used_tick(&self) -> u64 {
        self.last_tick.load(Ordering::Relaxed)
    }

    fn is_active_in_dma(&self) -> bool {
        self.active_users.load(Ordering::Acquire) > 0
    }

    fn can_evict_to_disk(&self) -> bool {
        self.has_disk_repacker()
    }

    fn held_host_bytes(&self) -> usize {
        let in_blocks: usize = self.blocks.iter().map(|b| b.lock().unwrap().held_bytes()).sum();
        // What no block holds any more and a stream has yet to be waited for.
        let sources = self.sources.lock().unwrap();
        let mut seen: Vec<*const AccountedHostBuffer> = Vec::new();
        let for_streams_alone: usize = sources
            .iter()
            .flat_map(|s| &s.buffers)
            .filter(|buffer| Self::held_for_streams_alone(&sources, buffer))
            .filter(|buffer| {
                let new = !seen.contains(&Arc::as_ptr(buffer));
                seen.push(Arc::as_ptr(buffer));
                new
            })
            .map(|buffer| buffer.accounted_bytes())
            .sum();
        in_blocks + for_streams_alone
    }

    fn registered_pinned_bytes(&self) -> usize {
        self.blocks
            .iter()
            .map(|b| b.lock().unwrap().registered_bytes())
            .sum()
    }

    fn unregister_pinned_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 || self.is_active_in_dma() {
            return 0;
        }
        self.retire_sources(None, false);
        if self.is_active_in_dma() {
            return 0;
        }
        let mut freed = 0usize;
        for blk in self.blocks.iter().rev() {
            if freed >= target_bytes {
                break;
            }
            let slot = blk.lock().unwrap();
            for p in &slot.pieces {
                if freed >= target_bytes {
                    break;
                }
                // The block alone holds the buffer: no reader has a handle to it, no
                // stream has yet to read it, and no fork of these weights, whose readers
                // are not seen from here, holds it. None can come to hold it while the
                // block is locked.
                if p.buf.is_registered() && Arc::strong_count(&p.buf) == 1 {
                    freed += p.buf.inner().unregister_shared();
                }
            }
        }
        freed
    }

    fn trim_gpu_redundant_host_bytes(&self, target_bytes: usize) -> usize {
        if target_bytes == 0
            || self.is_active_in_dma()
            || self.attached_arenas.load(Ordering::Acquire) != 1
        {
            return 0;
        }
        let Ok(_save_guard) = self.save_mu.try_lock() else {
            return 0;
        };
        let mut freed = self.retire_sources(None, false).1;
        if self.is_active_in_dma() || self.attached_arenas.load(Ordering::Acquire) != 1 {
            return freed;
        }
        // A partial copy cannot be credited toward a whole-block reload.
        let whole_only = self.attached_backends.lock().unwrap().iter()
            .filter_map(Weak::upgrade).any(|be| be.requires_host_grants());
        for blk in &self.blocks {
            if freed >= target_bytes {
                break;
            }
            let mut slot = blk.lock().unwrap();
            if self.admission_holds.load(Ordering::Acquire) != 0 {
                break;
            }
            if slot.dirty_host_mutation || slot.pieces.is_empty() {
                continue;
            }
            if slot.pieces.iter().any(|p| Arc::strong_count(&p.buf) > 1) {
                continue;
            }
            let res = if slot.packed_len > 0 {
                slot.gpu_resident_bytes.min(slot.packed_len)
            } else {
                0
            };
            if res == 0 {
                continue;
            }
            while let Some(first) = slot.pieces.first() {
                if first.start + first.len <= res {
                    let dropped = slot.pieces.remove(0);
                    freed += dropped.buf.accounted_bytes();
                } else {
                    break;
                }
            }
            if !whole_only && freed < target_bytes {
                if let Some(first) = slot.pieces.first() {
                    if first.start < res
                        && res < first.start + first.len
                        && (res - first.start) >= (16 << 20)
                    {
                        let cut = res - first.start;
                        let tail_len = first.len - cut;
                        if let Ok(mut tail_buf) = AccountedHostBuffer::for_repack(tail_len) {
                            crate::par_copy_bytes(
                                &mut tail_buf.as_mut_slice()[..tail_len],
                                &first.buf.as_slice()[cut..first.len],
                            );
                            if first.buf.is_registered() {
                                self.try_register_with_tier1(tail_buf.inner());
                            }
                            let old_acc = first.buf.accounted_bytes();
                            let new_piece = SharedHostPiece {
                                start: res,
                                len: tail_len,
                                buf: Arc::new(tail_buf),
                            };
                            let new_acc = new_piece.buf.accounted_bytes();
                            slot.pieces[0] = new_piece;
                            freed += old_acc.saturating_sub(new_acc);
                        }
                    }
                }
            }
        }
        freed
    }

    fn evict_host_to_disk(&self, target_bytes: usize) -> usize {
        self.give_up_blocks(target_bytes, |_| true)
    }

    fn drop_paged_out_host_bytes(&self) -> usize {
        let paged_out = |slot: &SharedBlockSlot| {
            // Probe what give_up_blocks would release. A cold pack beside a partial
            // host copy is no reason to give up the copy.
            if slot.pieces.is_empty() {
                return slot.packed.as_ref().is_some_and(|packed| {
                    dinkster_hal::any_page_out_of_memory(&packed.produced.0)
                });
            }
            // A page-locked piece is in memory; only what was written is asked about.
            slot.pieces.iter().any(|p| {
                !p.buf.inner().is_page_locked()
                    && dinkster_hal::any_page_out_of_memory(&p.buf.as_slice()[..p.len])
            })
        };
        // A host that gives no block up is not looked at, and none of its blocks locked.
        if self.is_active_in_dma() || !self.has_disk_repacker() {
            return 0;
        }
        // Giving a block up waits for the transfers that read from this host. Most looks
        // find nothing paged out, and wait for nothing.
        if !self.blocks.iter().any(|blk| paged_out(&blk.lock().unwrap())) {
            return 0;
        }
        self.give_up_blocks(usize::MAX, paged_out)
    }
}

impl SharedHostWeights {
    /// Drops the host copies of idle blocks that `gives_way` picks, last block first,
    /// until `target_bytes` are freed. The blocks are packed again from the checkpoint
    /// when they are next read.
    fn give_up_blocks(
        &self,
        target_bytes: usize,
        gives_way: impl Fn(&SharedBlockSlot) -> bool,
    ) -> usize {
        if target_bytes == 0 || self.is_active_in_dma() || !self.has_disk_repacker() {
            return 0;
        }
        let mut freed = self.retire_sources(None, false).1;
        if self.is_active_in_dma() {
            return freed;
        }
        let merges_come_back = self.merges_can_be_made_again.load(Ordering::Acquire);
        for blk in self.blocks.iter().rev() {
            if freed >= target_bytes {
                break;
            }
            let mut slot = blk.lock().unwrap();
            if self.admission_holds.load(Ordering::Acquire) != 0 {
                break;
            }
            if slot.pieces.is_empty() {
                // What a pack left is packed again like the rest of its block. A pack
                // that is reading it holds it meanwhile.
                if slot.packed.as_ref().is_some_and(|packed| Arc::strong_count(packed) == 1)
                    && gives_way(&slot)
                {
                    freed += slot.held_bytes();
                    slot.packed = None;
                }
                continue;
            }
            if slot.dirty_host_mutation && !merges_come_back {
                continue;
            }
            // A buffer held elsewhere may still be read: through a handle, by a stream
            // that has yet to run (`sources`), or by a fork of these weights.
            if slot.pieces.iter().any(|p| Arc::strong_count(&p.buf) > 1) {
                continue;
            }
            if !gives_way(&slot) {
                continue;
            }
            let blk_bytes = slot.pieces.iter().map(|p| p.buf.accounted_bytes()).sum::<usize>();
            slot.pieces.clear();
            slot.evicted_to_disk = true;
            slot.merge_lost = slot.dirty_host_mutation;
            if slot.merge_lost {
                self.any_merge_lost.store(true, Ordering::Release);
            }
            freed += blk_bytes;
        }
        freed
    }
}

// ============================================================================
// Process-Wide Deduplicating Registry for Checkpoint-Backed `SharedHostWeights`
// ============================================================================

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SharedCheckpointKey {
    // In-place readers need contiguous blocks. A paged arena may retain only their tails.
    pub host_in_place: bool,
    pub stamp: DiskSourceStamp,
    pub role_tag: String,
    pub block_caps: Vec<usize>,
}

pub struct CachedCheckpointEntry {
    pub host: Arc<SharedHostWeights>,
    pub block_ops: Vec<Vec<(usize, usize, bool)>>,
    pub linear_scratch_shapes: Vec<(u32, u32, u8)>,
    pub specs_any: Arc<dyn Any + Send + Sync>,
}

impl CachedCheckpointEntry {
    fn checkpoint(&self) -> Result<Arc<DiskBlockRepacker>> {
        match self.host.repacker.read().unwrap().as_deref() {
            Some(HostRepacker::Checkpoint(rep)) => Ok(Arc::clone(rep)),
            _ => bail!("cached checkpoint entry missing disk repacker"),
        }
    }

    pub fn stamp_verify(&self) -> Result<()> {
        self.checkpoint()?.verify_source()
    }

    pub fn stamp_path(&self) -> Result<PathBuf> {
        Ok(self.checkpoint()?.stamp.canonical_path.clone())
    }
}

type CheckpointSlot = Arc<Mutex<Weak<CachedCheckpointEntry>>>;

fn registry() -> &'static Mutex<HashMap<SharedCheckpointKey, CheckpointSlot>> {
    static REGISTRY: OnceLock<Mutex<HashMap<SharedCheckpointKey, CheckpointSlot>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

// Concurrent ranks must agree on a slot before packing. Never wait for a
// loader under the registry lock: unrelated checkpoints can load in parallel.
pub(crate) fn checkpoint_slot(key: SharedCheckpointKey) -> CheckpointSlot {
    let mut map = registry().lock().unwrap();
    map.retain(|_, slot| match Arc::get_mut(slot) {
        Some(idle) => idle.get_mut().unwrap_or_else(|e| e.into_inner()).strong_count() > 0,
        None => true,
    });
    Arc::clone(map.entry(key).or_default())
}

pub fn clear_shared_checkpoint_registry() {
    registry().lock().unwrap().clear();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BlobSink, BlockStreamer};
    use dinkster_hal::{ComputeBackend, ManagedWorkspace};

    thread_local! {
        /// Has the system refuse memory for the buffers this thread packs blocks in.
        pub(super) static REPACK_BUFFERS_FAIL: std::cell::Cell<bool> =
            const { std::cell::Cell::new(false) };

        /// Run when this thread waits for a stream that host buffers are kept for, once
        /// the buffers are taken and before the stream is waited for, with the stream and
        /// its backend. Returns how the wait went, or `None` for the stream to be waited
        /// for as it would be.
        static SOURCE_WAIT: std::cell::RefCell<Option<Box<SourceWait>>> =
            const { std::cell::RefCell::new(None) };

        /// The bytes of checkpoints this thread has had the system's file cache asked to
        /// give up, as it was asked: what is asked is this code's to decide, what the
        /// cache then gives up is the system's.
        static FILE_BYTES_GIVEN_UP: std::cell::RefCell<Vec<Range<usize>>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    pub(super) fn note_file_bytes_given_up(ranges: &[Range<usize>]) {
        FILE_BYTES_GIVEN_UP.with(|asked| asked.borrow_mut().extend_from_slice(ranges));
    }

    /// What this thread had the file cache asked to give up since this was last called.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn file_bytes_given_up() -> Vec<Range<usize>> {
        FILE_BYTES_GIVEN_UP.with(|asked| std::mem::take(&mut *asked.borrow_mut()))
    }

    type SourceWait = dyn FnMut(&Arc<CudaBackend>, usize) -> Option<bool>;

    pub(super) fn during_source_wait(on_stream: &StreamSources) -> Option<bool> {
        // Taken out while it runs: what it calls may wait for streams itself.
        let mut run = SOURCE_WAIT.with(|slot| slot.borrow_mut().take())?;
        let waited = run(&on_stream.backend, on_stream.stream);
        SOURCE_WAIT.with(|slot| *slot.borrow_mut() = Some(run));
        waited
    }

    /// Has `run` happen at every wait this thread makes for a stream that host buffers
    /// are kept for, until dropped.
    struct DuringSourceWait;

    impl DuringSourceWait {
        fn run(run: impl FnMut(&Arc<CudaBackend>, usize) -> Option<bool> + 'static) -> Self {
            SOURCE_WAIT.with(|slot| *slot.borrow_mut() = Some(Box::new(run)));
            Self
        }
    }

    impl Drop for DuringSourceWait {
        fn drop(&mut self) {
            SOURCE_WAIT.with(|slot| *slot.borrow_mut() = None);
        }
    }

    /// What the tests watch of some weights' requests to have buffers page-locked.
    struct PageLockWatch {
        of: Vec<usize>,
        before: Arc<BeforePageLock>,
        reclaims: Arc<AtomicUsize>,
    }

    type BeforePageLock = dyn Fn(&PinnedHostBuffer) -> Option<HostPageLock> + Send + Sync;

    static PAGE_LOCK_WATCH: Mutex<Option<PageLockWatch>> = Mutex::new(None);

    /// Run when watched weights have claimed a buffer to page-lock, on the thread that
    /// asks, before the driver is asked. `None` has the driver asked. An answer is given
    /// in the driver's place, and the buffer is left pageable.
    pub(super) fn before_registering(
        host: &SharedHostWeights,
        buf: &PinnedHostBuffer,
    ) -> Option<HostPageLock> {
        // Let go of before it runs: what it calls may ask for buffers to be locked itself.
        let before = {
            let watch = PAGE_LOCK_WATCH.lock().unwrap();
            let watch = watch.as_ref().filter(|watch| watch.of.contains(&host.id))?;
            Arc::clone(&watch.before)
        };
        before(buf)
    }

    /// Counts that watched weights had the idle ones give up page locks.
    pub(super) fn note_reclaim(host: &SharedHostWeights) {
        if let Some(watch) = PAGE_LOCK_WATCH.lock().unwrap().as_ref() {
            if watch.of.contains(&host.id) {
                watch.reclaims.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// Watches the requests of `hosts` to have buffers page-locked until dropped. A test
    /// that watches holds the device guard.
    struct WatchingPageLocks(Arc<AtomicUsize>);

    impl WatchingPageLocks {
        fn of(
            hosts: &[&SharedHostWeights],
            before: impl Fn(&PinnedHostBuffer) -> Option<HostPageLock> + Send + Sync + 'static,
        ) -> Self {
            let reclaims = Arc::new(AtomicUsize::new(0));
            *PAGE_LOCK_WATCH.lock().unwrap() = Some(PageLockWatch {
                of: hosts.iter().map(|host| host.id).collect(),
                before: Arc::new(before),
                reclaims: Arc::clone(&reclaims),
            });
            Self(reclaims)
        }

        /// How often the watched weights had the idle ones give up page locks.
        fn reclaims(&self) -> usize {
            self.0.load(Ordering::Relaxed)
        }
    }

    impl Drop for WatchingPageLocks {
        fn drop(&mut self) {
            *PAGE_LOCK_WATCH.lock().unwrap() = None;
        }
    }

    /// The address of the function called `name`, which ends in a zero byte, in the driver
    /// library a device backend runs on. `None` where that library is not to be found.
    /// The tests call the driver themselves for what no backend has a use for.
    #[cfg(unix)]
    fn driver_function(name: &[u8]) -> Option<*mut c_void> {
        use std::os::raw::c_char;
        extern "C" {
            fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        const RTLD_NOW: i32 = 2;
        let lib = unsafe { dlopen(b"libcuda.so.1\0".as_ptr() as *const c_char, RTLD_NOW) };
        if lib.is_null() {
            return None;
        }
        let at = unsafe { dlsym(lib, name.as_ptr() as *const c_char) };
        (!at.is_null()).then_some(at)
    }

    #[cfg(windows)]
    fn driver_function(name: &[u8]) -> Option<*mut c_void> {
        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryA(name: *const u8) -> *mut c_void;
            fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
        }
        let lib = unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr()) };
        if lib.is_null() {
            return None;
        }
        let at = unsafe { GetProcAddress(lib, name.as_ptr()) };
        (!at.is_null()).then_some(at)
    }

    #[cfg(not(any(unix, windows)))]
    fn driver_function(_name: &[u8]) -> Option<*mut c_void> {
        None
    }

    /// A test's hold on a device stream: a host function queued on the stream that does
    /// not return until the test lets it, so that what is queued behind it stays queued.
    /// Owned by the stream's queue and by the test, whichever lets go last. Dropping it
    /// lets the stream run on.
    struct StreamHold(Arc<StreamHoldState>);

    #[derive(Default)]
    struct StreamHoldState {
        at: Mutex<StreamHoldAt>,
        moved: std::sync::Condvar,
    }

    #[derive(Default)]
    struct StreamHoldAt {
        reached: bool,
        released: bool,
        returned: bool,
    }

    /// A hold that nothing releases ends by itself, so a test that goes wrong under one
    /// fails where it would hang. A test that passes never waits this long for anything.
    const STREAM_HOLD_ENDS_AFTER: std::time::Duration = std::time::Duration::from_secs(120);

    extern "system" fn stream_hold_run(queued: *mut c_void) {
        let hold = unsafe { Arc::from_raw(queued as *const StreamHoldState) };
        let mut at = hold.at.lock().unwrap();
        at.reached = true;
        hold.moved.notify_all();
        let (mut at, _) = hold
            .moved
            .wait_timeout_while(at, STREAM_HOLD_ENDS_AFTER, |at| !at.released)
            .unwrap();
        at.returned = true;
    }

    impl StreamHold {
        /// Holds `stream`, one of `be`'s, a backend on a device of the driver's. Returns
        /// once the stream has run everything queued on it before and stands in the hold.
        /// `None` when the hold could not be queued or was not reached.
        fn on(be: &CudaBackend, stream: *mut c_void) -> Option<Self> {
            type Launch = unsafe extern "system" fn(
                *mut c_void,
                extern "system" fn(*mut c_void),
                *mut c_void,
            ) -> i32;
            let launch: Launch =
                unsafe { std::mem::transmute(driver_function(b"cuLaunchHostFunc\0")?) };
            // The driver takes the stream to be one of the context this thread is in.
            be.bind_thread();
            let state = Arc::new(StreamHoldState::default());
            let queued = Arc::into_raw(Arc::clone(&state)) as *mut c_void;
            if unsafe { launch(stream, stream_hold_run, queued) } != 0 {
                drop(unsafe { Arc::from_raw(queued as *const StreamHoldState) });
                return None;
            }
            let reached = {
                let at = state.at.lock().unwrap();
                let (mut at, _) = state
                    .moved
                    .wait_timeout_while(at, STREAM_HOLD_ENDS_AFTER, |at| !at.reached)
                    .unwrap();
                at.released = !at.reached;
                at.reached
            };
            reached.then_some(Self(state))
        }

        /// Whether the stream still stands in the hold: nothing queued on it since the
        /// hold was made has started.
        fn holds(&self) -> bool {
            let at = self.0.at.lock().unwrap();
            at.reached && !at.returned
        }
    }

    impl Drop for StreamHold {
        fn drop(&mut self) {
            self.0.at.lock().unwrap().released = true;
            self.0.moved.notify_all();
        }
    }

    /// The driver context this thread is in, as an address, and whether work in it can be
    /// waited for. `None` where there is no driver to ask.
    fn driver_context_of_this_thread() -> Option<(usize, bool)> {
        type Current = unsafe extern "system" fn(*mut *mut c_void) -> i32;
        type Synchronize = unsafe extern "system" fn() -> i32;
        let current: Current =
            unsafe { std::mem::transmute(driver_function(b"cuCtxGetCurrent\0")?) };
        let synchronize: Synchronize =
            unsafe { std::mem::transmute(driver_function(b"cuCtxSynchronize\0")?) };
        let mut context = std::ptr::null_mut();
        (unsafe { current(&mut context) } == 0)
            .then(|| (context as usize, unsafe { synchronize() } == 0))
    }

    /// What `is_read_again` answers for every checkpoint: whether the tests' checkpoints
    /// count as being on storage confirmed fast. A test that sets it holds the device
    /// guard, as every test that packs checkpoint blocks does.
    pub(crate) static FAST_STORAGE: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// The page-locked staging buffers the system still has memory for, on whatever thread
    /// they are made; `usize::MAX` for all that are asked for. A test that sets it holds
    /// the device guard.
    static PAGE_LOCKED_STAGING_LEFT: AtomicUsize = AtomicUsize::new(usize::MAX);

    /// Has the next read into a page-locked staging buffer fail once the buffer is made.
    pub(super) static PAGE_LOCKED_READ_FAILS: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    /// Whether the system has memory for one more page-locked staging buffer.
    pub(super) fn gives_page_locked_staging() -> bool {
        match PAGE_LOCKED_STAGING_LEFT.load(Ordering::Relaxed) {
            usize::MAX => true,
            0 => false,
            left => {
                PAGE_LOCKED_STAGING_LEFT.store(left - 1, Ordering::Relaxed);
                true
            }
        }
    }

    /// Has the tests' checkpoints count as being on fast storage until dropped.
    pub(crate) struct OnFastStorage;

    impl OnFastStorage {
        pub(crate) fn new() -> Self {
            FAST_STORAGE.store(true, Ordering::Relaxed);
            Self
        }
    }

    impl Drop for OnFastStorage {
        fn drop(&mut self) {
            FAST_STORAGE.store(false, Ordering::Relaxed);
        }
    }

    #[test]
    fn pinned_staging_counts_only_the_current_mapping() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        let base = pool.held_bytes();
        let mut slot = None;
        for (requested, expected) in [(4096, 4096), (200, 4096), (8192, 8192)] {
            let buf = AccountedHostBuffer::ensure_pinned(&mut slot, requested).unwrap();
            assert_eq!(buf.as_slice().len(), expected);
            assert_eq!(pool.held_bytes(), base + buf.host_mapped_bytes());
        }
        drop(slot);
        assert_eq!(pool.held_bytes(), base);
    }

    /// What the system says of the mappings that hold `len` bytes at `ptr`: whether all of
    /// them are advised against huge pages and none for them, and the bytes they hold in
    /// huge pages and in memory. A mapping the system has joined to a neighbour is counted
    /// whole.
    #[cfg(target_os = "linux")]
    fn pages_of(ptr: *const u8, len: usize) -> (bool, usize, usize) {
        let (from, to) = (ptr as usize, ptr as usize + len);
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let kib = |line: &str| -> usize {
            line.split_whitespace().nth(1).unwrap().parse::<usize>().unwrap() << 10
        };
        let (mut within, mut found) = (false, 0);
        let (mut ordinary, mut huge, mut resident) = (true, 0, 0);
        for line in smaps.lines() {
            let first = line.split_whitespace().next().unwrap_or("");
            if let Some((start, end)) = first.split_once('-').and_then(|(s, e)| {
                Some((usize::from_str_radix(s, 16).ok()?, usize::from_str_radix(e, 16).ok()?))
            }) {
                within = start < to && end > from;
                found += if within { end.min(to) - start.max(from) } else { 0 };
            } else if within && first == "AnonHugePages:" {
                huge += kib(line);
            } else if within && first == "Rss:" {
                resident += kib(line);
            } else if within && first == "VmFlags:" {
                let advised = |flag: &str| line.split_whitespace().any(|f| f == flag);
                ordinary &= advised("nh") && !advised("hg");
            }
        }
        assert_eq!(found, len, "the buffer's mappings as the system lists them");
        (ordinary, huge, resident)
    }

    /// Staging for a large transfer is on ordinary pages by the time it is first written,
    /// with all of it in memory and none of it in huge pages. A large buffer made any other
    /// way, as for weights, is still advised for huge pages. Both are counted alike.
    #[test]
    #[cfg(target_os = "linux")]
    fn large_staging_is_on_ordinary_pages_and_other_large_buffers_are_not() {
        let _device = dinkster_hal::device_test_guard();
        // The pages are the same on every backend; this one needs no device.
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();
        be.bind_thread();
        let pool = HostRamPool::global();
        let base = pool.held_bytes();
        let (bytes, mapped) = ((64 << 20) + 4096, 66 << 20);

        let mut slot = None;
        let staging = AccountedHostBuffer::ensure_pinned(&mut slot, bytes).unwrap();
        assert_eq!((staging.as_slice().len(), staging.host_mapped_bytes()), (bytes, mapped));
        assert_eq!(pool.held_bytes(), base + mapped);
        let (ordinary, huge, resident) = pages_of(staging.as_slice().as_ptr(), mapped);
        assert!(ordinary, "staging is not advised against huge pages");
        assert_eq!(huge, 0);
        assert!(resident >= bytes, "{resident} bytes of staging are in memory");
        drop(slot);
        assert_eq!(pool.held_bytes(), base);

        let other = AccountedHostBuffer::pinned(bytes).unwrap();
        assert_eq!((other.host_mapped_bytes(), pool.held_bytes()), (mapped, base + mapped));
        assert!(!pages_of(other.as_slice().as_ptr(), mapped).0, "a buffer that is no staging");
        drop(other);
        assert_eq!(pool.held_bytes(), base);
    }

    /// One decoded clip, 56 frames of 768 x 1344 x 3 floats, leaves the device through
    /// staging made for it. The staging is on ordinary pages, page-locked and counted by
    /// the pool and the driver while it lives and by neither afterwards, and holds every
    /// byte the device held.
    #[test]
    fn a_clip_leaves_the_device_exact_through_staging_made_for_it() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        const BYTES: usize = 56 * 768 * 1344 * 3 * 4;
        const PIECE: usize = 32 << 20;
        assert_eq!(BYTES, 693_633_024);
        let mapped = BYTES.next_multiple_of(2 << 20);
        // The clip's bytes from `at` on: each eight say where in the clip they are.
        let clip = |piece: &mut [u64], at: usize| {
            for (k, word) in piece.iter_mut().enumerate() {
                *word = ((at / 8 + k) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
        };
        let pieces = || (0..BYTES).step_by(PIECE).map(|at| (at, PIECE.min(BYTES - at)));
        let device = dinkster_hal::VmmAllocation::alloc(&be, BYTES).unwrap();
        let mut piece = vec![0u64; PIECE / 8];
        for (at, len) in pieces() {
            clip(&mut piece[..len / 8], at);
            let bytes: &[u8] = bytemuck::cast_slice(&piece[..len / 8]);
            device.copy_from_host_async(at, bytes, be.dma_stream()).unwrap();
            be.sync_dma().unwrap();
        }

        let pool = HostRamPool::global();
        dinkster_hal::flush_async_host_decommits();
        let (held, locked) = (pool.held_bytes(), be.memory_telemetry().pinned_host_bytes);
        let mut slot = None;
        let staging = AccountedHostBuffer::ensure_pinned(&mut slot, BYTES).unwrap();
        assert_eq!((staging.as_slice().len(), staging.host_mapped_bytes()), (BYTES, mapped));
        assert!(staging.is_page_locked());
        assert_eq!(pool.held_bytes(), held + mapped);
        assert_eq!(be.memory_telemetry().pinned_host_bytes, locked + mapped);
        #[cfg(target_os = "linux")]
        {
            let (ordinary, huge, resident) = pages_of(staging.as_slice().as_ptr(), mapped);
            assert!(ordinary && huge == 0, "staging holds {huge} bytes in huge pages");
            assert!(resident >= mapped, "{resident} bytes of staging are in memory");
        }

        device.copy_to_host_async(0, staging.as_mut_slice(), be.dma_stream()).unwrap();
        be.sync_dma().unwrap();
        for (at, len) in pieces() {
            clip(&mut piece[..len / 8], at);
            let want: &[u8] = bytemuck::cast_slice(&piece[..len / 8]);
            assert!(staging.as_slice()[at..at + len] == *want, "the clip's bytes from {at}");
        }

        drop(slot);
        dinkster_hal::flush_async_host_decommits();
        assert_eq!(pool.held_bytes(), held);
        assert_eq!(be.memory_telemetry().pinned_host_bytes, locked);
    }

    fn write_test_safetensors(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = String::from("{");
        let mut off = 0usize;
        for (idx, (name, dt, shape, raw)) in entries.iter().enumerate() {
            if idx > 0 {
                hdr.push(',');
            }
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            let end = off + raw.len();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                shape_s.join(",")
            ));
            off = end;
        }
        hdr.push('}');
        let mut hdr_bytes = hdr.into_bytes();
        while hdr_bytes.len() % 8 != 0 {
            hdr_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + off);
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        for (_, _, _, raw) in entries {
            file_bytes.extend_from_slice(raw);
        }
        std::fs::write(path, file_bytes).unwrap();
    }

    /// Packs `raw`, bytes of a checkpoint, as a pack that converts them does: into a
    /// reservation it fills itself. The host keeps copies of blocks packed so. Bytes a
    /// pack pushes straight from its checkpoint are read from there again instead.
    fn push_produced(sw: &mut SliceBlobWriter<'_>, raw: &[u8]) -> Result<usize> {
        sw.push_made(raw.len(), || {
            let mut made = vec![0u8; raw.len()];
            crate::par_copy_bytes(&mut made, raw);
            Ok(made)
        })
    }

    /// Writes a checkpoint of `num_blocks` blocks into a directory of its own, made new: a
    /// directory that is already there is someone else's, whatever its name says, and is
    /// left as it is. `remove_ckpt` removes the two again.
    fn make_temp_ckpt(tag: &str, num_blocks: usize, block_bytes: usize, salt: u8) -> PathBuf {
        let pid = std::process::id();
        let dir = (0u32..)
            .map(|n| std::env::temp_dir().join(format!("dk_shared_host_test_{pid}_{tag}_{n}")))
            .find(|dir| match std::fs::create_dir(dir) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => false,
                Err(e) => panic!("{}: {e}", dir.display()),
            })
            .unwrap();
        let path = dir.join("weights.safetensors");
        let names: Vec<String> = (0..num_blocks).map(|i| format!("blk.{i}.raw")).collect();
        let blobs: Vec<Vec<u8>> = (0..num_blocks)
            .map(|i| {
                (0..block_bytes)
                    .map(|j| {
                        ((i as u8)
                            .wrapping_mul(37)
                            .wrapping_add((j % 251) as u8))
                            ^ salt
                    })
                    .collect()
            })
            .collect();
        let shapes: Vec<[usize; 1]> = (0..num_blocks).map(|_| [block_bytes]).collect();
        let entries: Vec<(&str, &str, &[usize], &[u8])> = (0..num_blocks)
            .map(|i| {
                (
                    names[i].as_str(),
                    "U8",
                    shapes[i].as_slice(),
                    blobs[i].as_slice(),
                )
            })
            .collect();
        write_test_safetensors(&path, &entries);
        path
    }

    /// Has the system write the file at `path` to its disk. The handle is one that may
    /// write: Windows flushes a file through no other.
    fn write_to_disk(path: &std::path::Path) {
        std::fs::OpenOptions::new().write(true).open(path).unwrap().sync_all().unwrap();
    }

    /// Places a model that a managed load laid out, as its first pass does.
    fn place(model: &mut BlockStreamer) {
        model.resume_from_pinned_host(0).unwrap();
    }

    fn read_back_all_blocks(
        backend: &Arc<CudaBackend>,
        streamer: &mut BlockStreamer,
        block_len: usize,
    ) -> Result<Vec<Vec<u8>>> {
        let mut ws = ManagedWorkspace::with_bytes(backend, block_len.max(4096))?;
        let mut out = Vec::new();
        let mut host_tmp = vec![0u8; block_len];
        let mut pass = streamer.begin_pass()?;
        for bi in 0..streamer.num_blocks() {
            let ptr = pass.block(bi)?;
            unsafe {
                dinkster_hal::d2d_copy_async(
                    ws.ptr_offset(0),
                    ptr,
                    block_len,
                    backend.compute_stream(),
                )?;
            }
            backend.sync_compute()?;
            ws.copy_to_host_async(0, &mut host_tmp, backend.compute_stream())?;
            backend.sync_compute()?;
            out.push(host_tmp.clone());
        }
        pass.finish()?;
        backend.sync_all()?;
        ws.release()?;
        Ok(out)
    }

    /// A request for part of a block that host memory does not hold reads that part of
    /// the checkpoint and no more, and gives the bytes a whole pack of the block has
    /// there: at the block's first and last bytes, across the edge between a tensor copied
    /// from the file and one computed from it, and from the middle of a tensor to the
    /// block's end. Asking for the rest of a staged block reads no byte a second time.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_request_for_part_of_a_block_reads_only_that_part_of_the_checkpoint() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        // Four tensors a block, with padding after each. The second is packed inverted.
        const TENSOR: usize = (512 << 10) + 100;
        const KIB: usize = 1 << 10;
        let dir = std::env::temp_dir().join(format!("dk_shared_host_test_{}_ranges", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        let names: Vec<String> =
            (0..2).flat_map(|i| (0..4).map(move |k| format!("blk.{i}.t{k}"))).collect();
        let tensors: Vec<Vec<u8>> = (0..names.len())
            .map(|n| (0..TENSOR).map(|j| (j % 251) as u8 ^ (n as u8 * 29 + 3)).collect())
            .collect();
        let entries: Vec<(&str, &str, &[usize], &[u8])> = names
            .iter()
            .zip(&tensors)
            .map(|(name, raw)| (name.as_str(), "U8", [TENSOR].as_slice(), raw.as_slice()))
            .collect();
        write_test_safetensors(&path, &entries);
        let at: Vec<usize> = (0..4).map(|k| k * TENSOR.next_multiple_of(256)).collect();
        let len = 4 * TENSOR.next_multiple_of(256);
        let blocks: Vec<Vec<u8>> = (0..2)
            .map(|i| {
                let mut block = vec![0u8; len];
                for k in 0..4 {
                    let raw = tensors[i * 4 + k].iter().map(|&b| if k == 1 { !b } else { b });
                    block[at[k]..at[k] + TENSOR].iter_mut().zip(raw).for_each(|(d, b)| *d = b);
                }
                block
            })
            .collect();
        // The pack function fails when it reaches the tensor `fails_at` names.
        let fails_at = Arc::new(AtomicUsize::new(usize::MAX));
        // With `eager`, the pack function produces the first two tensors whether they are
        // asked for or not: one it reads before it pushes it, one into bytes it reserves.
        let new_host = |eager: bool| {
            let host = SharedHostWeights::new(&[len; 2]);
            let fails_at = Arc::clone(&fails_at);
            host.set_disk_repacker(Arc::new(DiskBlockRepacker {
                stamp: DiskSourceStamp::capture(&path).unwrap(),
                repack_fn: Box::new(move |st, i, sw| {
                    for k in 0..4 {
                        if k == fails_at.load(Ordering::Relaxed) {
                            bail!("tensor {k} of block {i} cannot be read");
                        }
                        let raw = st.bytes(&format!("blk.{i}.t{k}"))?;
                        if eager && k == 0 {
                            let mut read = vec![0u8; raw.len()];
                            crate::par_copy_bytes(&mut read, raw);
                            sw.push_aligned(&read);
                        } else if eager && k == 1 {
                            let dst = sw.alloc_aligned_slice(raw.len()).1;
                            crate::par_copy_bytes(dst, raw);
                            dst.iter_mut().for_each(|b| *b = !*b);
                        } else if k == 1 {
                            sw.push_made(raw.len(), || {
                                let mut inverted = vec![0u8; raw.len()];
                                crate::par_copy_bytes(&mut inverted, raw);
                                inverted.iter_mut().for_each(|b| *b = !*b);
                                Ok(inverted)
                            })?;
                        } else {
                            sw.push_aligned(raw);
                        }
                    }
                    Ok(())
                }),
            }));
            host.set_packed_len(0, len);
            host.set_packed_len(1, len);
            host
        };
        // The record of what readers copy out of a file lives while a mapping of it is open.
        let watch = SafetensorsFile::open(&path).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let bytes = |slices: Vec<HostSliceHandle>| -> Vec<u8> {
            slices.iter().flat_map(|s| s.as_slice().iter().copied()).collect()
        };

        let host = new_host(false);
        let staging = StagingCache::default();
        let staged = |i, from, to| bytes(host.staged_slices(i, from, to, &staging, Keep::Nothing, None).unwrap());
        let start = copied();
        assert_eq!(staged(1, at[3], len), blocks[1][at[3]..]);
        assert_eq!(copied() - start, TENSOR, "the block's last tensor alone");
        let (from, to) = (at[1] - 70 * KIB, at[1] + 70 * KIB);
        assert_eq!(staged(1, from, to), blocks[1][from..to]);
        assert_eq!(
            copied() - start,
            TENSOR + (TENSOR - from) + TENSOR,
            "the end of the first tensor and the computed tensor whole"
        );
        assert_eq!(staged(1, 0, len), blocks[1]);
        assert_eq!(copied() - start, 4 * TENSOR, "the rest of the block, each byte once");

        // A reader of staged bytes keeps them as they are while the arena stages others.
        let kept = host.staged_slices(0, 0, 80 * KIB, &staging, Keep::Nothing, None).unwrap();
        assert_eq!(staged(0, at[2], at[3]), blocks[0][at[2]..at[3]]);
        assert_eq!(staged(1, 0, 80 * KIB), blocks[1][..80 * KIB]);
        assert_eq!(bytes(kept), blocks[0][..80 * KIB]);
        host.set_adapter_repacker(Box::new(move |_, sw| {
            sw.push_aligned(&vec![0xa7; len]);
            Ok(())
        }));
        assert_eq!(staged(1, 0, 80 * KIB), vec![0xa7; 80 * KIB]);
        drop(staging);

        // A pack that fails part way leaves nothing staged: what it read before it failed
        // is not served as part of the block, and the next request reads it again.
        let host = new_host(false);
        let staging = StagingCache::default();
        fails_at.store(3, Ordering::Relaxed);
        let start = copied();
        assert!(host.staged_slices(0, at[2], len, &staging, Keep::Nothing, None).is_err());
        assert_eq!(copied() - start, TENSOR);
        fails_at.store(usize::MAX, Ordering::Relaxed);
        let read = bytes(host.staged_slices(0, at[2], at[3], &staging, Keep::Nothing, None).unwrap());
        assert_eq!(read, blocks[0][at[2]..at[3]]);
        assert_eq!(copied() - start, 2 * TENSOR);
        drop(staging);

        // A pack function that produces bytes nobody asked for would read them again for
        // each part of a block. Once that shows, its blocks are read whole, once each.
        let host = new_host(true);
        let staging = StagingCache::default();
        let staged = |i, from, to| bytes(host.staged_slices(i, from, to, &staging, Keep::Nothing, None).unwrap());
        assert_eq!(staged(1, at[3], len), blocks[1][at[3]..]);
        assert_eq!(staged(1, at[2], at[3]), blocks[1][at[2]..at[3]]);
        let start = copied();
        assert_eq!(staged(0, at[3], len), blocks[0][at[3]..]);
        assert_eq!(staged(0, at[2], at[3]), blocks[0][at[2]..at[3]]);
        assert_eq!(staged(0, 0, at[1]), blocks[0][..at[1]]);
        assert_eq!(copied() - start, 4 * TENSOR);
        drop(staging);

        // Host memory that holds a block from some byte on reads the checkpoint from there.
        let host = new_host(false);
        let from = at[2] + 100 * KIB;
        let start = copied();
        assert_eq!(bytes(host.host_slices(0, from, len).unwrap()), blocks[0][from..]);
        assert_eq!(copied() - start, (TENSOR - 100 * KIB) + TENSOR);
        assert_eq!(host.host_start(0), from);
        assert_eq!(bytes(host.host_slices(0, 0, len).unwrap()), blocks[0]);

        drop((host, watch));
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// A staged block that its pack produced keeps the buffer it was read into as its
    /// host copy once all of it has been read, and is served from there afterwards. A
    /// request for part of it still reads that part alone. Nothing is kept for an arena
    /// that is giving memory back, nothing is kept without room in the pool, and nothing
    /// is kept when the system has no second buffer: the next block is then packed
    /// through the one there is.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_block_read_whole_stays_on_the_host_without_costing_other_work() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let len = 2 << 20;
        let ckpt = make_temp_ckpt("kept_when_whole", 3, len, 0x1b);
        let new_host = || {
            let host = SharedHostWeights::new(&[len; 3]);
            host.set_disk_repacker(Arc::new(DiskBlockRepacker {
                stamp: DiskSourceStamp::capture(&ckpt).unwrap(),
                repack_fn: Box::new(move |st, i, sw| {
                    for half in st.bytes(&format!("blk.{i}.raw"))?.chunks(len / 2) {
                        push_produced(sw, half)?;
                    }
                    Ok(())
                }),
            }));
            (0..3).for_each(|i| host.set_packed_len(i, len));
            host
        };
        let block = |i: usize| -> Vec<u8> {
            (0..len).map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x1b).collect()
        };
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let host = new_host();
        let staging = StagingCache::default();
        let staged = |i, from, to, keep| -> Vec<u8> {
            let slices = host.staged_slices(i, from, to, &staging, keep, None).unwrap();
            slices.iter().flat_map(|s| s.as_slice().iter().copied()).collect()
        };
        let whole = Keep::Streamed;

        // Part of a block is read alone and kept nowhere but the staging buffer. The rest
        // completes it: each byte was read once, and the host serves it from then on.
        let (start, half) = (copied(), len / 2);
        assert_eq!(staged(0, half, len, whole), block(0)[half..]);
        assert_eq!((copied() - start, host.held_host_bytes()), (len - half, 0));
        assert_eq!(staged(0, 0, half, whole), block(0)[..half]);
        assert_eq!((copied() - start, host.held_host_bytes()), (len, len));
        assert_eq!(host.registered_pinned_bytes(), 0);
        assert_eq!(staged(0, 0, len, Keep::Nothing), block(0));
        assert_eq!(copied() - start, len);

        // An arena that is giving memory back keeps nothing.
        assert_eq!(staged(1, 0, len, Keep::Nothing), block(1));
        assert_eq!(host.held_host_bytes(), len);

        // The pool has no room: the block is read and not kept.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));
        assert_eq!(staged(2, 0, len, whole), block(2));
        assert_eq!(host.held_host_bytes(), len);
        pool.set_explicit_cap_bytes(None);

        // With no memory for a second buffer the block is not kept, and the blocks after
        // it are packed through the buffer there is.
        REPACK_BUFFERS_FAIL.with(|fail| fail.set(true));
        assert_eq!(staged(1, 0, len, whole), block(1));
        assert_eq!(staged(2, 0, len, whole), block(2));
        assert_eq!(host.held_host_bytes(), len);
        REPACK_BUFFERS_FAIL.with(|fail| fail.set(false));
        assert_eq!(staged(1, 0, len, whole), block(1));
        assert_eq!(staged(2, 0, len, whole), block(2));
        assert_eq!(host.held_host_bytes(), 3 * len);

        drop((staging, host, watch));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// Weights over the checkpoint `tag` names, of `blocks` blocks of `len` bytes that are
    /// read through a staging buffer a half at a time, and the checkpoint.
    fn staged_weights(tag: &str, blocks: usize, len: usize) -> (PathBuf, Arc<SharedHostWeights>) {
        let ckpt = make_temp_ckpt(tag, blocks, len, 0x3c);
        let host = SharedHostWeights::new(&vec![len; blocks]);
        host.set_disk_repacker(Arc::new(DiskBlockRepacker {
            stamp: DiskSourceStamp::capture(&ckpt).unwrap(),
            repack_fn: Box::new(move |st, i, sw| {
                for half in st.bytes(&format!("blk.{i}.raw"))?.chunks(len / 2) {
                    push_produced(sw, half)?;
                }
                Ok(())
            }),
        }));
        (0..blocks).for_each(|i| host.set_packed_len(i, len));
        (ckpt, host)
    }

    /// A pass under host grants page-locks the copies the host already holds of what it
    /// streams, where they are: a copy a reader holds a slice of reads as page-locked from
    /// then on. Nothing is read from the checkpoint and no memory is mapped for a block
    /// the host holds only part of or none of, and the buffer blocks are staged in is not
    /// locked, whatever it holds.
    #[test]
    fn a_pass_page_locks_the_copies_the_host_holds_and_reads_nothing_for_the_rest() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let (len, half) = (2 << 20, 1 << 20);
        let (ckpt, host) = staged_weights("locked_where_held", 4, len);
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let staging = StagingCache::default();

        // Block 0 is held whole and block 1 from its middle on. Half of block 2 is in the
        // staging buffer, and nothing of block 3 is anywhere.
        let whole = host.staged_slices(0, 0, len, &staging, Keep::Streamed, None).unwrap();
        let tail = PinnedHostBuffer::alloc_huge_unpinned(len - half).unwrap();
        host.set_host_tail(1, half, len - half, tail);
        drop(host.staged_slices(2, half, len, &staging, Keep::Streamed, None).unwrap());
        assert!(host.holds_range(0, 0, len) && !whole[0].is_registered());
        let before = (copied(), pool.held_bytes(), host.held_host_bytes());

        let every_block: Vec<_> = (0..4).map(|i| (i, 0, len)).collect();
        host.register_held_ranges(&every_block);
        assert!(host.holds_range_registered(0, 0, len) && whole[0].is_registered());
        assert_eq!(host.registered_pinned_bytes(), len);
        assert_eq!((copied(), pool.held_bytes(), host.held_host_bytes()), before);
        assert!(!host.holds_range(2, 0, len) && !host.holds_range(3, 0, len));
        let staged = host.staged_slices(2, half, len, &staging, Keep::Nothing, None).unwrap();
        assert!(!staged[0].is_registered());
        assert_eq!(copied(), before.0);
        drop(staged);

        // Asked for from where its copy starts, block 1 is locked too.
        host.register_held_ranges(&[(1, half, len)]);
        assert!(host.holds_range_registered(1, half, len));

        drop((whole, staging, host, watch));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A backend on the first device, for a test that also runs where there is none: with
    /// it buffers are page-locked and unlocked by the driver, and without it by a layer
    /// that locks nothing and unlocks nothing.
    fn a_device_that_page_locks() -> Option<Arc<CudaBackend>> {
        if CudaBackend::device_count() == 0 {
            return None;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        (be.kind() == dinkster_hal::BackendKind::Cuda).then_some(be)
    }

    /// `staged_weights` with a host copy of every block, each in a buffer of its own that
    /// is not page-locked.
    fn weights_with_copies(tag: &str, blocks: usize, len: usize) -> (PathBuf, Arc<SharedHostWeights>) {
        let (ckpt, host) = staged_weights(tag, blocks, len);
        let staging = StagingCache::default();
        for i in 0..blocks {
            drop(host.staged_slices(i, 0, len, &staging, Keep::Streamed, None).unwrap());
        }
        assert_eq!((host.held_host_bytes(), host.registered_pinned_bytes()), (blocks * len, 0));
        (ckpt, host)
    }

    fn remove_ckpt(ckpt: &Path) {
        std::fs::remove_file(ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// Idle weights give up their page locks for a copy the quota of page-locked memory
    /// has no room for, and for nothing else. A copy the driver refuses for another reason
    /// stays pageable, is copied from as pageable memory, and costs the idle weights
    /// nothing; when it is the first asked for, the others are not asked for.
    ///
    /// On a device the driver's own answers are checked as well: a buffer whose pages
    /// were locked behind its back is refused by the driver, and a quota with room for
    /// less than one buffer more is the quota's refusal.
    #[test]
    fn only_a_copy_the_quota_has_no_room_for_has_idle_weights_give_up_their_page_locks() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let device = a_device_that_page_locks();
        let len = 2 << 20;
        let both = [(0, 0, len), (1, 0, len)];
        let (idle_ckpt, idle) = weights_with_copies("lock_quota_idle", 2, len);
        let (ckpt, host) = weights_with_copies("lock_quota", 2, len);
        idle.register_held_ranges(&both);
        let locked = |host: &SharedHostWeights| host.registered_pinned_bytes();
        assert_eq!(locked(&idle), 2 * len);
        let asked = Arc::new(AtomicUsize::new(0));
        let answering = |answer: fn(usize) -> Option<HostPageLock>| {
            asked.store(0, Ordering::Relaxed);
            let asked = Arc::clone(&asked);
            WatchingPageLocks::of(&[&host], move |_| answer(asked.fetch_add(1, Ordering::Relaxed)))
        };

        // The driver refuses the first copy: the second is not asked for.
        let watch = answering(|_| Some(HostPageLock::Refused(-1)));
        host.register_held_ranges(&both);
        assert_eq!((asked.load(Ordering::Relaxed), watch.reclaims()), (1, 0));
        assert_eq!((locked(&host), locked(&idle)), (0, 2 * len));
        let staging = StagingCache::default();
        let read = host.staged_slices(0, 0, len, &staging, Keep::Streamed, None).unwrap();
        assert!(!read[0].is_registered());
        drop((read, watch));

        // It locks the first and refuses the second.
        let watch = answering(|nth| (nth > 0).then_some(HostPageLock::Refused(-1)));
        host.register_held_ranges(&both);
        assert_eq!((asked.load(Ordering::Relaxed), watch.reclaims()), (2, 0));
        assert_eq!((locked(&host), locked(&idle)), (len, 2 * len));
        drop(watch);

        // The quota has no room for the second: the idle weights are asked. Where the
        // driver unlocks pages they give theirs up and the copy is locked.
        let watch = answering(|nth| (nth == 0).then_some(HostPageLock::OverQuota));
        host.register_held_ranges(&both);
        assert_eq!(watch.reclaims(), 1);
        if device.is_some() {
            assert_eq!((locked(&host), locked(&idle)), (2 * len, 0));
        } else {
            assert_eq!((locked(&host), locked(&idle)), (len, 2 * len));
        }
        drop(watch);

        if let Some(be) = &device {
            type Lock = unsafe extern "system" fn(*mut c_void, usize, u32) -> i32;
            type Unlock = unsafe extern "system" fn(*mut c_void) -> i32;
            let lock: Lock =
                unsafe { std::mem::transmute(driver_function(b"cuMemHostRegister_v2\0").unwrap()) };
            let unlock: Unlock =
                unsafe { std::mem::transmute(driver_function(b"cuMemHostUnregister\0").unwrap()) };
            // The idle weights lock their copies again, and the others give theirs up.
            idle.register_held_ranges(&both);
            host.unregister_pinned_bytes(usize::MAX);
            assert_eq!((locked(&host), locked(&idle)), (0, 2 * len));
            let watch = WatchingPageLocks::of(&[&host], |_| None);

            // The pages of the first copy are locked without its buffer knowing: the
            // driver refuses to lock them again, and that is not the quota's answer.
            let first = host.staged_slices(0, 0, len, &staging, Keep::Streamed, None).unwrap();
            let (pages, mapped) = (first[0].as_ptr() as *mut c_void, first[0].buf.host_mapped_bytes());
            drop(first);
            be.bind_thread();
            assert_eq!(unsafe { lock(pages, mapped, 1) }, 0);
            host.register_held_ranges(&both);
            assert_eq!((watch.reclaims(), locked(&host), locked(&idle)), (0, 0, 2 * len));
            be.bind_thread();
            assert_eq!(unsafe { unlock(pages) }, 0);

            // A quota with room for less than one copy more: the idle weights give up
            // theirs, and both copies are locked in the room that makes.
            let used_mib = dinkster_hal::query_host_ram_info().pinned_used_bytes >> 20;
            let quota = crate::weight_arena::PageLockQuota::of_mib(used_mib + 1);
            host.register_held_ranges(&both);
            assert_eq!((watch.reclaims(), locked(&host), locked(&idle)), (1, 2 * len, 0));
            drop((quota, watch));
        }

        drop((staging, host, idle));
        remove_ckpt(&ckpt);
        remove_ckpt(&idle_ckpt);
    }

    /// Two forks of the same weights share their host copies. When both begin a pass at
    /// once, each copy is asked of the driver once, by whichever fork claimed it. The other
    /// fork leaves a copy that is being locked alone without waiting for it, and until the
    /// driver has locked it the copy reads as pageable to both. Idle weights are asked to
    /// give up nothing.
    #[test]
    fn two_forks_that_page_lock_a_copy_they_share_at_once_ask_the_driver_for_it_once() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let device = a_device_that_page_locks();
        let len = 2 << 20;
        let both = [(0, 0, len), (1, 0, len)];
        let (idle_ckpt, idle) = weights_with_copies("lock_forks_idle", 2, len);
        let (ckpt, host) = weights_with_copies("lock_forks", 2, len);
        let fork = host.fork_independent().unwrap();
        idle.register_held_ranges(&both);
        assert_eq!(idle.registered_pinned_bytes(), 2 * len);
        let page_locked = |host: &SharedHostWeights, i: usize| {
            let staging = StagingCache::default();
            let copy = host.staged_slices(i, 0, len, &staging, Keep::Streamed, None).unwrap();
            copy[0].buf.is_page_locked()
        };
        assert_eq!(page_locked(&idle, 0), device.is_some());

        let asked = Arc::new(AtomicUsize::new(0));
        let watch = WatchingPageLocks::of(&[&host, &fork], {
            let (asked, host, fork) = (Arc::clone(&asked), Arc::clone(&host), Arc::clone(&fork));
            move |_| {
                if asked.fetch_add(1, Ordering::Relaxed) == 0 {
                    // The first copy is claimed for `host` when the fork's pass begins on
                    // another thread. It returns having locked the second copy alone.
                    std::thread::scope(|other| {
                        other.spawn(|| fork.register_held_ranges(&both));
                    });
                    for weights in [&host, &fork] {
                        assert!(!weights.holds_range_registered(0, 0, len));
                        assert!(weights.holds_range_registered(1, 0, len));
                    }
                }
                None
            }
        });
        host.register_held_ranges(&both);
        assert_eq!((asked.load(Ordering::Relaxed), watch.reclaims()), (2, 0));
        drop(watch);
        for weights in [&host, &fork] {
            assert_eq!(weights.registered_pinned_bytes(), 2 * len);
            assert_eq!(page_locked(weights, 0), device.is_some());
        }
        assert_eq!(idle.registered_pinned_bytes(), 2 * len);
        assert_eq!(page_locked(&idle, 1), device.is_some());

        drop((fork, host, idle));
        remove_ckpt(&ckpt);
        remove_ckpt(&idle_ckpt);
    }

    /// A block packed with bytes straight from a checkpoint on fast storage is not copied
    /// to stay on the host while the device holds it: the file holds those bytes. Once
    /// such a block has been read, the host keeps what its pack produced and no more, and
    /// every later use reads the checkpoint for the rest alone, without the pack
    /// function: whole, through an upload, inside and across reservations, for a second
    /// holder of the same weights, and after a load that packed the block for the device.
    /// The bytes are those a whole pack leaves.
    /// What is kept needs room in the pool and is given up like a host copy; the block is
    /// then packed by its pack function again.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_block_its_checkpoint_holds_is_read_from_there_and_only_what_was_produced_is_kept() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        const TENSOR: usize = (1152 << 10) + 100;
        const TABLES: [usize; 2] = [300, 77];
        const KIB: usize = 1 << 10;
        // A tensor pushed from the file, one computed when it is asked for, a file tensor
        // joined in one reservation with one computed before the push, a file tensor, and
        // two short tables the pack writes in place.
        fn pack_block(st: &SafetensorsFile, i: usize, sw: &mut SliceBlobWriter<'_>) -> Result<()> {
            let inverted = |raw: &[u8]| {
                let mut made = vec![0u8; raw.len()];
                crate::par_copy_bytes(&mut made, raw);
                made.iter_mut().for_each(|b| *b = !*b);
                made
            };
            let raw = |k: usize| st.bytes(&format!("blk.{i}.t{k}"));
            sw.push_aligned(raw(0)?);
            let second = raw(1)?;
            sw.push_made(second.len(), || Ok(inverted(second)))?;
            sw.push_joined(2 * TENSOR, &[raw(2)?, &inverted(raw(3)?)]);
            sw.push_aligned(raw(4)?);
            sw.push_filled(TABLES[0], |table| {
                table.fill(0x5c);
                Ok(())
            })?;
            sw.alloc_aligned_slice(TABLES[1]).1.fill(0x3d);
            Ok(())
        }
        let dir = std::env::temp_dir().join(format!("dk_shared_host_test_{}_in_file", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        let names: Vec<String> =
            (0..2).flat_map(|i| (0..5).map(move |k| format!("blk.{i}.t{k}"))).collect();
        let tensors: Vec<Vec<u8>> = (0..names.len())
            .map(|n| (0..TENSOR).map(|j| (j % 241) as u8 ^ (n as u8).wrapping_mul(31).wrapping_add(5)).collect())
            .collect();
        let entries: Vec<(&str, &str, &[usize], &[u8])> = names
            .iter()
            .zip(&tensors)
            .map(|(name, raw)| (name.as_str(), "U8", [TENSOR].as_slice(), raw.as_slice()))
            .collect();
        write_test_safetensors(&path, &entries);
        let padded = TENSOR.next_multiple_of(256);
        let at = [0, padded, 2 * padded, 2 * padded + TENSOR, (2 * padded + 2 * TENSOR).next_multiple_of(256)];
        let tables = (at[4] + TENSOR).next_multiple_of(256);
        let tables = [tables, (tables + TABLES[0]).next_multiple_of(256)];
        let len = (tables[1] + TABLES[1]).next_multiple_of(256);
        let blocks: Vec<Vec<u8>> = (0..2)
            .map(|i| {
                let mut block = vec![0u8; len];
                for k in 0..5 {
                    let raw = tensors[i * 5 + k].iter().map(|&b| if k == 1 || k == 3 { !b } else { b });
                    block[at[k]..at[k] + TENSOR].iter_mut().zip(raw).for_each(|(d, b)| *d = b);
                }
                block[tables[0]..tables[0] + TABLES[0]].fill(0x5c);
                block[tables[1]..tables[1] + TABLES[1]].fill(0x3d);
                block
            })
            .collect();
        let (in_file, produced) = (3 * TENSOR, 2 * TENSOR + TABLES[0] + TABLES[1]);

        let packs = Arc::new(AtomicUsize::new(0));
        let packs_run = || packs.load(Ordering::Relaxed);
        let new_host = || {
            let host = SharedHostWeights::new(&[len; 2]);
            let packs = Arc::clone(&packs);
            host.set_disk_repacker(Arc::new(DiskBlockRepacker {
                stamp: DiskSourceStamp::capture(&path).unwrap(),
                repack_fn: Box::new(move |st, i, sw| {
                    packs.fetch_add(1, Ordering::Relaxed);
                    pack_block(st, i, sw)
                }),
            }));
            host.set_packed_len(0, len);
            host.set_packed_len(1, len);
            host
        };
        let watch = SafetensorsFile::open(&path).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let bytes = |slices: Vec<HostSliceHandle>| -> Vec<u8> {
            slices.iter().flat_map(|s| s.as_slice().iter().copied()).collect()
        };
        // The device holds the block after each read here.
        let whole = Keep::Resident;

        // The first read runs the pack function, which reads every tensor. What it
        // produced stays; the rest of the block is nowhere but the staging buffer.
        let base = pool.held_bytes();
        let host = new_host();
        let staging = StagingCache::default();
        let staged = |i, from, to| bytes(host.staged_slices(i, from, to, &staging, whole, None).unwrap());
        // The arena's staging buffer goes to other work between uses of a block.
        let reuse_staging = || drop(staging.lock().unwrap().take());
        let start = copied();
        assert_eq!(staged(1, 0, len), blocks[1]);
        assert_eq!((copied() - start, packs_run()), (5 * TENSOR, 1));
        assert_eq!(host.held_host_bytes(), produced);
        assert!(pool.held_bytes() - base <= produced + len.next_multiple_of(2 << 20));
        // No host copy is made of the block, whatever room the pool has.
        assert_eq!(host.blocks_without_room_for_copies(&[(0, 0, len), (1, 0, len)]), vec![1]);

        // Each further use reads the three file tensors and nothing else, and uploads the
        // same block.
        for round in 0..3 {
            reuse_staging();
            let start = copied();
            let mut uploaded = Vec::new();
            let rest = host
                .staged_slices(1, 0, len, &staging, whole, Some(&mut |bytes: &[u8]| {
                    uploaded.extend_from_slice(bytes);
                    Ok(())
                }))
                .unwrap();
            assert!(rest.is_empty() && uploaded == blocks[1], "use {round}");
            assert_eq!((copied() - start, packs_run()), (in_file, 1), "use {round}");
            assert_eq!(host.held_host_bytes(), produced, "use {round}");
        }

        // Parts of the block read the file for what they hold of it: the start of a file
        // tensor, the edge from a computed tensor into a joined file tensor, and from the
        // computed half of that reservation to the block's end. The rest of the block
        // completes it, each file byte read once.
        reuse_staging();
        let start = copied();
        assert_eq!(staged(1, 0, 100 * KIB), blocks[1][..100 * KIB]);
        assert_eq!(copied() - start, 100 * KIB);
        let (from, to) = (at[2] - 70 * KIB, at[2] + 70 * KIB);
        assert_eq!(staged(1, from, to), blocks[1][from..to]);
        assert_eq!(copied() - start, 170 * KIB);
        let from = at[3] + 10 * KIB;
        assert_eq!(staged(1, from, len), blocks[1][from..]);
        assert_eq!(copied() - start, 170 * KIB + TENSOR);
        assert_eq!(staged(1, 0, len), blocks[1]);
        assert_eq!((copied() - start, packs_run()), (in_file, 1));

        // Another holder of the same weights reads the block the same way.
        let fork = host.fork_independent().unwrap();
        let other = StagingCache::default();
        let start = copied();
        assert_eq!(bytes(fork.staged_slices(1, 0, len, &other, whole, None).unwrap()), blocks[1]);
        assert_eq!((copied() - start, packs_run()), (in_file, 1));
        drop((other, fork));

        // What is kept is given up like a host copy. The pack function then packs the
        // block again, and what it produced is kept again.
        reuse_staging();
        assert_eq!(host.evict_host_to_disk(usize::MAX), produced);
        assert_eq!((host.held_host_bytes(), pool.held_bytes()), (0, base));
        let start = copied();
        assert_eq!(staged(1, 0, len), blocks[1]);
        assert_eq!((copied() - start, packs_run()), (5 * TENSOR, 2));
        assert_eq!(host.held_host_bytes(), produced);

        // Host memory asked to hold the block's end reads the file for it.
        let start = copied();
        assert_eq!(bytes(host.host_slices(1, at[4], len).unwrap()), blocks[1][at[4]..]);
        assert_eq!((copied() - start, packs_run()), (TENSOR, 2));

        // What a pack produced is kept only with room for it beside the next pack: one
        // byte short of that, nothing is kept. The block is still not copied to stay,
        // and once there is room a read of it keeps what its pack produced.
        let held = host.held_host_bytes();
        let next_pack = len.next_multiple_of(2 << 20);
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + next_pack + produced - 1));
        assert_eq!(staged(0, 0, len), blocks[0]);
        assert_eq!((packs_run(), host.held_host_bytes()), (3, held));
        pool.set_explicit_cap_bytes(None);
        assert_eq!(host.blocks_without_room_for_copies(&[(0, 0, len)]), vec![0]);
        reuse_staging();
        assert_eq!(staged(0, at[4], len), blocks[0][at[4]..]);
        assert_eq!(packs_run(), 4);
        assert_eq!(staged(0, 0, at[4]), blocks[0][..at[4]]);
        assert_eq!(packs_run(), 5);
        reuse_staging();
        let start = copied();
        assert_eq!(staged(0, 0, len), blocks[0]);
        assert_eq!((copied() - start, packs_run()), (in_file, 5));
        drop(staging);

        // A load that packed a block for the device leaves what the pack produced in the
        // same way, and the block comes back from that and the checkpoint.
        let loaded = new_host();
        let mut blob = vec![0u8; len];
        let mut sw = SliceBlobWriter::new(&mut blob);
        sw.reads_from(watch.mapped_addresses(), is_read_again(&watch));
        pack_block(&watch, 0, &mut sw).unwrap();
        let trace = sw.take_trace();
        drop(sw);
        assert!(blob == blocks[0]);
        assert!(loaded.note_pack(0, &trace));
        loaded.keep_produced(0, &blob, &trace);
        assert_eq!(loaded.held_host_bytes(), produced);
        let staging = StagingCache::default();
        let start = copied();
        assert_eq!(bytes(loaded.staged_slices(0, 0, len, &staging, whole, None).unwrap()), blocks[0]);
        assert_eq!((copied() - start, packs_run()), (in_file, 5));
        // Blocks packed from another source owe nothing to what this one left.
        loaded.set_adapter_repacker(Box::new(move |_, sw| {
            sw.push_aligned(&vec![0xa7; len]);
            Ok(())
        }));
        assert_eq!(loaded.held_host_bytes(), 0);
        assert_eq!(bytes(loaded.staged_slices(0, 0, 80 * KIB, &staging, whole, None).unwrap()), vec![0xa7; 80 * KIB]);

        // A block that is then read again for every pass keeps a host copy like any
        // other. The copy holds what the pack produced, so that no longer stays beside
        // it, and a load that packs the block for a device adds nothing to the copy.
        let streamed = new_host();
        let passes = StagingCache::default();
        let read = |keep| bytes(streamed.staged_slices(0, 0, len, &passes, keep, None).unwrap());
        assert!(read(Keep::Resident) == blocks[0]);
        assert_eq!(streamed.held_host_bytes(), produced);
        drop(passes.lock().unwrap().take());
        // A host copy counts as what the system maps for it, which is whole huge pages
        // where the driver maps those.
        let copy = AccountedHostBuffer::for_repack(len).unwrap().accounted_bytes();
        assert!(read(Keep::Streamed) == blocks[0]);
        assert_eq!(streamed.held_host_bytes(), copy);
        streamed.keep_produced(0, &blob, &trace);
        assert_eq!(streamed.held_host_bytes(), copy);

        drop((staging, loaded, passes, streamed, host, watch));
        assert_eq!(pool.held_bytes(), base);

        // A reader keeps even a paged-out pack alive. Once idle, it gives up only
        // the produced bytes and the next read rebuilds the full block from disk.
        let host = new_host();
        let read = || {
            bytes(host.staged_slices(0, 0, len, &StagingCache::default(), whole, None).unwrap())
        };
        assert_eq!(read(), blocks[0]);
        let reader = host.blocks[0].lock().unwrap().packed.clone().unwrap();
        assert_eq!(pool.give_up_paged_out(), 0);
        let middle = &reader.produced.0[128 * KIB..128 * KIB + (2 << 20)];
        // No read of the discarded pages follows, even through the retained handle.
        unsafe {
            dinkster_hal::host_ram_pool::page_out_for_test(middle.as_ptr().cast_mut(), middle.len());
        }
        assert_eq!(pool.give_up_paged_out(), 0);
        drop(reader);
        assert_eq!(pool.give_up_paged_out(), produced);
        assert_eq!(pool.held_bytes(), base);
        assert_eq!(read(), blocks[0]);
        assert_eq!(host.held_host_bytes(), produced);
        drop(host);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// The size of a page of memory, and which pages of `file` the system's file cache
    /// holds, found without bringing any in.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn pages_in_file_cache(file: &Path) -> (usize, Vec<bool>) {
        use std::os::fd::AsRawFd;
        extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn munmap(addr: *mut c_void, len: usize) -> i32;
            fn mincore(addr: *mut c_void, len: usize, vec: *mut u8) -> i32;
            fn sysconf(name: i32) -> std::ffi::c_long;
        }
        const PROT_READ: i32 = 1;
        const MAP_SHARED: i32 = 1;
        const SC_PAGESIZE: i32 = 30;
        let page = usize::try_from(unsafe { sysconf(SC_PAGESIZE) }).unwrap();
        let file = std::fs::File::open(file).unwrap();
        let len = file.metadata().unwrap().len() as usize;
        let mut pages = vec![0u8; len.div_ceil(page)];
        unsafe {
            let addr = mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0);
            assert_ne!(addr as isize, -1, "the checkpoint could not be mapped");
            assert_eq!(mincore(addr, len, pages.as_mut_ptr()), 0);
            munmap(addr, len);
        }
        (page, pages.iter().map(|p| p & 1 == 1).collect())
    }

    /// The most bytes the file cache holds as one unit where a page of memory has `page`
    /// bytes. It keeps a unit that reaches past either end of what it is asked to give
    /// up, so only pages this far inside can be told to have gone. A unit is at most what
    /// the system maps as one huge page, and at most 2048 pages; 256 pages on a system
    /// that maps no huge pages.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn largest_file_cache_unit(page: usize) -> usize {
        std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/hpage_pmd_size")
            .ok()
            .and_then(|size| size.trim().parse::<usize>().ok())
            .map_or(256 * page, |huge| huge.min(2048 * page))
    }

    /// Once a host copy of a block stays, the system's file cache gives up the pages that
    /// hold bytes of that copy alone, and nothing else of the checkpoint: not a block the
    /// device holds, which comes back from the file; not a block whose copy the pool
    /// refused, which is read from the file for every pass; not the part of a block the
    /// host holds no copy of; and not the pages a block shares with the blocks beside it.
    /// A block whose copy was dropped is read from the file again as it is there. A copy
    /// stays the same way whether a load made it or a later read. A block the device holds
    /// is in the file cache after it was read, whether or not the cache held it before.
    ///
    /// What the system is asked to give up is checked to the byte, and on every system:
    /// a file cache that holds a block as one unit, or gives nothing up when asked, shows
    /// none of it in the pages it holds.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn the_file_cache_gives_up_only_what_a_host_copy_that_stays_holds() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        let len = 12 << 20;
        let ckpt = make_temp_ckpt("file_cache", 4, len, 0x51);
        // Pages that are not on the disk yet are never given up.
        write_to_disk(&ckpt);
        let host = SharedHostWeights::new(&[len; 4]);
        host.set_disk_repacker(Arc::new(DiskBlockRepacker {
            stamp: DiskSourceStamp::capture(&ckpt).unwrap(),
            repack_fn: Box::new(move |st, i, sw| {
                sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                Ok(())
            }),
        }));
        (0..4).for_each(|i| host.set_packed_len(i, len));
        let block = |i: usize| -> Vec<u8> {
            (0..len).map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x51).collect()
        };
        let file_len = std::fs::metadata(&ckpt).unwrap().len() as usize;
        // Where each block lies in the file: the header before the blocks is not a whole
        // number of pages, so every block starts and ends inside a page. And whether the
        // file cache gives pages up at all: not every file system does when asked, and
        // not every system says which pages are on the disk. The checkpoint is closed
        // again, as it is between the reads of a model.
        let (at, gives_up) = {
            let watch = SafetensorsFile::open(&ckpt).unwrap();
            let at = |i: usize| {
                let raw = watch.bytes(&format!("blk.{i}.raw")).unwrap();
                let start = raw.as_ptr() as usize - watch.mapped_addresses().start;
                start..start + len
            };
            let at: Vec<Range<usize>> = (0..4).map(at).collect();
            std::fs::read(&ckpt).unwrap();
            FileCachePages::at(watch.mapped_addresses().start).release(&[0..file_len]);
            (at, pages_in_file_cache(&ckpt).1.iter().all(|&cached| !cached))
        };
        let read = |i: usize, keep: Keep| {
            let staging = StagingCache::default();
            let slices = host.staged_slices(i, 0, len, &staging, keep, None).unwrap();
            let bytes: Vec<u8> = slices.iter().flat_map(|s| s.as_slice().iter().copied()).collect();
            assert!(bytes == block(i), "block {i} read with {keep:?}");
        };
        // Checks that the system was asked to give up the bytes `asked` of the checkpoint
        // since the last such check, and no others.
        let asked_for = |asked: &[Range<usize>], what: &str| {
            assert_eq!(file_bytes_given_up(), asked, "{what}: what the file cache was asked to give up");
        };
        // Checks that the cache holds every page but those that lie whole within one of
        // `given_up`, and that it holds none of the pages a unit or more inside of one.
        let check = |given_up: &[Range<usize>], what: &str| {
            let (page, cached) = pages_in_file_cache(&ckpt);
            let unit = largest_file_cache_unit(page);
            assert!(given_up.iter().all(|r| r.start % page != 0 && r.end % page != 0));
            for (p, &cached) in cached.iter().enumerate() {
                // The last page of the file ends where the file does.
                let (from, to) = (p * page, ((p + 1) * page).min(file_len));
                let whole_within = given_up.iter().any(|r| r.start <= from && to <= r.end);
                let deep_within = given_up.iter().any(|r| r.start + unit <= from && to + unit <= r.end);
                assert!(cached || whole_within, "{what}: page {p}, which holds other bytes, left the file cache");
                assert!(!(cached && deep_within), "{what}: page {p} is still in the file cache");
            }
        };

        // A block the device holds stays in the file, with no host copy, and is read from
        // it again each time the device lacks it. The read that finds none of it in the
        // file cache leaves all of it there for the next.
        if gives_up {
            read(0, Keep::Resident);
            assert_eq!(host.held_host_bytes(), 0);
            asked_for(&[], "a block read while the file cache holds none of it");
            let (page, cached) = pages_in_file_cache(&ckpt);
            let pages = at[0].start.div_ceil(page)..at[0].end / page;
            let missing = pages.clone().filter(|&p| !cached[p]).count();
            assert_eq!(missing, 0, "of the {} pages of a block that stays in its checkpoint", pages.len());
        }
        std::fs::read(&ckpt).unwrap();
        // Such a block stays in a file cache that holds it.
        read(0, Keep::Resident);
        assert_eq!(host.held_host_bytes(), 0);
        asked_for(&[], "a block that stays in its checkpoint");
        check(&[], "a block that stays in its checkpoint");
        // A copy the pool has no room for does not stay.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes().max(1)));
        read(1, Keep::Streamed);
        pool.set_explicit_cap_bytes(None);
        assert_eq!(host.held_host_bytes(), 0);
        asked_for(&[], "a block whose copy was refused");
        check(&[], "a block whose copy was refused");

        read(2, Keep::Streamed);
        assert_eq!(host.held_host_bytes(), len);
        asked_for(&at[2..3], "a block whose copy stays");
        if !gives_up {
            check(&[], "a file cache that gives nothing up");
        }
        // From here on the pages the cache holds are looked at only where it gives pages
        // up; what it is asked to give up is looked at everywhere.
        let check = |given_up: &[Range<usize>], what: &str| {
            if gives_up {
                check(given_up, what);
            }
        };
        check(&[at[2].clone()], "a block whose copy stays");

        // Of a block the host holds the end of, only that end.
        let from = len / 2 + 1000;
        drop(host.host_slices(3, from, len).unwrap());
        let tail = at[3].start + from..at[3].end;
        asked_for(std::slice::from_ref(&tail), "the end of a block");
        check(&[at[2].clone(), tail.clone()], "the end of a block");

        // A block whose copy is gone is read from the file again, and keeps its copy.
        assert!(host.try_evict_on_park(2));
        read(2, Keep::Streamed);
        assert!(host.holds_range(2, 0, len));
        asked_for(&at[2..3], "a block read again");
        check(&[at[2].clone(), tail.clone()], "a block read again");

        // A load hands the buffer it packed a block in over as the block's copy.
        let loading = SafetensorsFile::open(&ckpt).unwrap();
        let mut buf = AccountedHostBuffer::for_repack(len).unwrap();
        let mut sw = SliceBlobWriter::new(&mut buf.as_mut_slice()[..len]);
        sw.reads_from(loading.mapped_addresses(), is_read_again(&loading));
        sw.push_aligned(loading.bytes("blk.1.raw").unwrap());
        let trace = sw.take_trace();
        drop(sw);
        host.note_pack(1, &trace);
        asked_for(&[], "a block that was only packed");
        check(&[at[2].clone(), tail.clone()], "a block that was only packed");
        host.set_accounted_block(1, len, buf);
        assert!(host.holds_range(1, 0, len));
        asked_for(&at[1..2], "a block a load packed");
        check(&[at[1].clone(), at[2].clone(), tail], "a block a load packed");

        drop((host, loading));
        remove_ckpt(&ckpt);
    }

    /// A block its checkpoint holds still keeps an ordinary host copy where reading it
    /// again is not the course to take: when it is read for streaming, which reads it
    /// for every pass; when its checkpoint is not on storage confirmed fast; and when the
    /// pool was told memory is to spare. A block the device held, read for streaming
    /// afterwards, is read from its checkpoint once more and from the host from then on.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_block_its_checkpoint_holds_keeps_a_host_copy_when_streamed_or_not_on_fast_storage() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let len = 2 << 20;
        let ckpt = make_temp_ckpt("in_file_kept", 3, len, 0x2d);
        let packs = Arc::new(AtomicUsize::new(0));
        let new_host = || {
            let host = SharedHostWeights::new(&[len; 3]);
            let packs = Arc::clone(&packs);
            host.set_disk_repacker(Arc::new(DiskBlockRepacker {
                stamp: DiskSourceStamp::capture(&ckpt).unwrap(),
                repack_fn: Box::new(move |st, i, sw| {
                    packs.fetch_add(1, Ordering::Relaxed);
                    sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                    Ok(())
                }),
            }));
            (0..3).for_each(|i| host.set_packed_len(i, len));
            host
        };
        let block = |i: usize| -> Vec<u8> {
            (0..len).map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x2d).collect()
        };
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        // Reads block `i` whole with a staging buffer of its own, as an arena does that
        // comes to the block after other work. Returns the checkpoint bytes read.
        let read = |host: &SharedHostWeights, i: usize, keep: Keep| -> usize {
            let (staging, start) = (StagingCache::default(), copied());
            let slices = host.staged_slices(i, 0, len, &staging, keep, None).unwrap();
            let bytes: Vec<u8> = slices.iter().flat_map(|s| s.as_slice().iter().copied()).collect();
            assert!(bytes == block(i), "block {i} read with {keep:?}");
            copied() - start
        };

        // On fast storage a block the device holds leaves nothing on the host and is read
        // from the checkpoint each time the device lacks it.
        let fast = OnFastStorage::new();
        let host = new_host();
        for _ in 0..2 {
            assert_eq!((read(&host, 0, Keep::Resident), host.held_host_bytes()), (len, 0));
        }
        assert_eq!(host.blocks_without_room_for_copies(&[(0, 0, len)]), vec![0]);
        // Read for streaming it is read once more, without its pack function, and stays.
        assert_eq!((read(&host, 0, Keep::Streamed), host.held_host_bytes()), (len, len));
        assert_eq!((read(&host, 0, Keep::Streamed), read(&host, 0, Keep::Resident)), (0, 0));
        assert_eq!((packs.load(Ordering::Relaxed), host.held_host_bytes()), (1, len));
        // A block that is streamed from its first read stays too, once the parts it is
        // read in have made it whole.
        let (staging, start) = (StagingCache::default(), copied());
        for (from, to) in [(len / 2, len), (0, len / 2)] {
            assert_eq!(host.held_host_bytes(), len);
            let slices = host.staged_slices(1, from, to, &staging, Keep::Streamed, None).unwrap();
            let bytes: Vec<u8> = slices.iter().flat_map(|s| s.as_slice().iter().copied()).collect();
            assert!(bytes == block(1)[from..to], "bytes {from}..{to} of a streamed block");
        }
        assert_eq!((copied() - start, host.held_host_bytes()), (len, 2 * len));
        drop(staging);
        assert_eq!(read(&host, 1, Keep::Streamed), 0);

        // A pool told that memory is to spare keeps the copy of a block the device holds.
        pool.set_high_ram(true);
        assert_eq!(host.blocks_without_room_for_copies(&[(2, 0, len)]), Vec::<usize>::new());
        assert_eq!((read(&host, 2, Keep::Resident), host.held_host_bytes()), (len, 3 * len));
        assert_eq!(read(&host, 2, Keep::Resident), 0);
        pool.set_high_ram(false);
        drop((host, fast));

        // So does a checkpoint that is not on storage confirmed fast.
        let host = new_host();
        assert_eq!((read(&host, 0, Keep::Resident), host.held_host_bytes()), (len, len));
        assert_eq!(read(&host, 0, Keep::Resident), 0);
        assert_eq!(host.blocks_without_room_for_copies(&[(1, 0, len)]), Vec::<usize>::new());

        drop((host, watch));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A backend that computes in host memory reads a model's blocks where they were
    /// packed: they hold the file's bytes, no device memory is taken, a pass keeps them from
    /// being given back while it reads them, and blocks given back between passes are
    /// packed again from the checkpoint.
    #[test]
    fn blocks_read_in_place_on_the_cpu_are_given_back_between_passes_and_packed_again() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        HostRamPool::global().reset_stats();
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();

        let num_blocks = 5usize;
        // Not a whole number of pages, so a block's last page is part padding.
        let block_bytes = (3 << 20) + 517;
        let salt = 0x3Cu8;
        let caps = vec![block_bytes + 4096; num_blocks];
        let ckpt = make_temp_ckpt("cpu_in_place", num_blocks, block_bytes, salt);
        let expected: Vec<Vec<u8>> = (0..num_blocks)
            .map(|i| {
                (0..block_bytes)
                    .map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ salt)
                    .collect()
            })
            .collect();

        let held_before = HostRamPool::global().stats().held_host_bytes;
        let (lens, mut streamer) = BlockStreamer::build_streaming_from_checkpoint(
            &be,
            &ckpt,
            "test.cpu_in_place",
            &caps,
            0,
            |st, i, sw| {
                let raw = st.bytes(&format!("blk.{i}.raw"))?;
                sw.push_aligned(raw);
                Ok(raw.len())
            },
        )
        .unwrap();
        assert_eq!(lens, vec![block_bytes; num_blocks]);
        assert_eq!(streamer.mapped_vmm_bytes(), 0, "blocks read in place took device memory");
        let held = || HostRamPool::global().stats().held_host_bytes - held_before;
        let one_copy = num_blocks * block_bytes;
        assert!(
            held() >= one_copy && held() < 2 * one_copy,
            "expected one host copy of {one_copy} bytes, the pool holds {}",
            held()
        );

        // `release_during` asks for every idle byte back while the pass is at block 0.
        let read_pass = |streamer: &mut BlockStreamer, release_during: bool| -> Vec<Vec<u8>> {
            let mut out = Vec::new();
            streamer
                .run_all(None, |i, ptr, _be| {
                    if release_during && i == 0 {
                        HostRamPool::global().release(usize::MAX >> 1);
                    }
                    out.push(
                        unsafe { std::slice::from_raw_parts(ptr as *const u8, block_bytes) }
                            .to_vec(),
                    );
                    Ok(())
                })
                .unwrap();
            out
        };
        assert!(read_pass(&mut streamer, false) == expected, "blocks read wrong after the load");

        // Idle between passes, every block can be given back, and the next pass packs them
        // again from the checkpoint.
        let freed = HostRamPool::global().release(usize::MAX >> 1);
        assert!(freed >= one_copy, "idle blocks were not given back: {freed} bytes freed");
        assert_eq!(held(), 0);
        assert!(read_pass(&mut streamer, false) == expected, "blocks packed again read wrong");
        assert!(held() >= one_copy);

        // A pass that is reading keeps its blocks.
        assert!(read_pass(&mut streamer, true) == expected, "blocks were given back under a pass");
        assert!(held() >= one_copy, "a pass's blocks were given back while it read them");

        // Parking frees nothing, as nothing is on a device, and the next pass needs no resume.
        assert_eq!(streamer.park_to_pinned_host().unwrap(), 0);
        assert!(read_pass(&mut streamer, false) == expected, "blocks read wrong after a park");

        drop(streamer);
        assert_eq!(held(), 0, "dropping the model left host memory held");
        let _ = std::fs::remove_file(&ckpt);
    }

    /// Weights of one block of `len` bytes, a multiple of 256, over a checkpoint
    /// `make_temp_ckpt` wrote, with nothing on the host yet, and the block's bytes.
    fn weights_over_a_checkpoint(tag: &str, len: usize) -> (PathBuf, Arc<SharedHostWeights>, Vec<u8>) {
        let salt = 0x4Du8;
        let path = make_temp_ckpt(tag, 1, len, salt);
        let host = SharedHostWeights::new(&[len + 4096]);
        host.set_disk_repacker(Arc::new(DiskBlockRepacker {
            stamp: DiskSourceStamp::capture(&path).unwrap(),
            repack_fn: Box::new(|st, i, sw| {
                sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                Ok(())
            }),
        }));
        host.set_packed_len(0, len);
        let block = (0..len).map(|j| (j % 251) as u8 ^ salt).collect();
        (path, host, block)
    }

    /// The buffers `host` keeps for streams, counted once for each stream.
    fn kept_for_streams(host: &SharedHostWeights) -> usize {
        host.sources.lock().unwrap().iter().map(|s| s.buffers.len()).sum()
    }

    /// As an arena does once it has queued copies from `piece` on `stream`.
    fn queue_from(
        host: &SharedHostWeights,
        be: &Arc<CudaBackend>,
        stream: *mut c_void,
        piece: HostSliceHandle,
    ) {
        drop(host.queueing_from(be, stream, &piece));
    }

    /// A copy from a page-locked buffer reads it when its stream runs. A buffer is not
    /// given up while a reader is still queueing from it, nor once its copies are queued
    /// until their stream has been waited for, nor when more were queued during that
    /// wait. A wait counts only for what was queued before it began.
    #[test]
    fn a_buffer_is_not_given_up_before_the_stream_has_run_the_copies_queued_from_it() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();
        let len = (2 << 20) + 512;
        let (path, host, _) = weights_over_a_checkpoint("source_queue_wait", len);
        host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
        let waits = Arc::new(AtomicUsize::new(0));

        // A reader holds the piece and has queued nothing yet: there is no stream to wait
        // for, and the piece stays.
        let piece = host.host_slices(0, 0, len).unwrap().remove(0);
        {
            let waits = Arc::clone(&waits);
            let _during = DuringSourceWait::run(move |_, _| {
                waits.fetch_add(1, Ordering::Relaxed);
                None
            });
            assert_eq!(host.evict_host_to_disk(usize::MAX), 0);
        }
        assert_eq!(waits.load(Ordering::Relaxed), 0, "a wait was made for a copy not yet queued");
        assert!(host.holds_range(0, 0, len));

        // Its copies are queued. Whoever gives the piece up waits for that stream, and
        // during the wait another copy is queued from it: the piece stays.
        queue_from(&host, &be, be.dma_stream(), piece);
        {
            let (again, be, waits) = (Arc::clone(&host), Arc::clone(&be), Arc::clone(&waits));
            let _during = DuringSourceWait::run(move |_, stream| {
                assert_eq!(stream, be.dma_stream() as usize);
                if waits.fetch_add(1, Ordering::Relaxed) == 0 {
                    let piece = again.host_slices(0, 0, len).unwrap().remove(0);
                    queue_from(&again, &be, be.dma_stream(), piece);
                }
                None
            });
            assert_eq!(host.evict_host_to_disk(usize::MAX), 0, "given up under a copy queued during the wait");
        }
        assert_eq!(waits.load(Ordering::Relaxed), 1);
        assert!(host.holds_range(0, 0, len));
        assert_eq!(kept_for_streams(&host), 1);

        // The next wait covers that copy too.
        assert!(host.evict_host_to_disk(usize::MAX) >= len);
        assert!(!host.holds_range(0, 0, len));
        assert_eq!(kept_for_streams(&host), 0);
        let _ = std::fs::remove_file(&path);
    }

    /// Two handles read one checkpoint's host copy. The second needs more of a block than
    /// the host holds and has the tail replaced while a copy the first queued from that
    /// tail is still to run. The old tail lives until its stream has been waited for: not
    /// when that wait fails, and no longer once it succeeds.
    #[test]
    fn a_tail_replaced_under_a_queued_copy_lives_until_that_copy_s_stream_has_run() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();
        let (len, tail_from) = ((3 << 20) + 512, 1 << 20);
        let (path, host, block) = weights_over_a_checkpoint("source_replaced_tail", len);
        let bytes = |from: usize| -> Vec<u8> {
            let slices = host.host_slices(0, from, len).unwrap();
            slices.iter().flat_map(|s| s.as_slice().iter().copied()).collect()
        };

        // The first handle streams the block from `tail_from` on.
        host.ensure_ranges_in_ram(&[(0, tail_from, len)]).unwrap();
        assert_eq!(host.host_start(0), tail_from);
        let tail = host.host_slices(0, tail_from, len).unwrap().remove(0);
        let old = Arc::downgrade(&tail.buf);
        let old_bytes = tail.buf.accounted_bytes();
        queue_from(&host, &be, be.dma_stream(), tail);

        // The second handle holds none of the block on its device. No stream is waited for
        // on its way: the old tail is the block's own piece until it is replaced.
        let waits = Arc::new(AtomicUsize::new(0));
        {
            let counted = Arc::clone(&waits);
            let _during = DuringSourceWait::run(move |_, _| {
                counted.fetch_add(1, Ordering::Relaxed);
                Some(false)
            });
            host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
            assert_eq!(waits.load(Ordering::Relaxed), 0, "the replacement waited for the first handle's stream");
            assert_eq!(host.host_start(0), 0);
            assert!(bytes(0) == block, "the block read wrong after its tail was replaced");
            let whole = host.held_host_bytes() - old_bytes;
            assert!(
                old.upgrade().is_some_and(|tail| tail.as_slice()[..len - tail_from] == block[tail_from..]),
                "the tail a queued copy reads was dropped or changed"
            );

            // The stream cannot be waited for: the tail stays, and stays counted.
            assert!(!host.release_unheld_sources());
            assert_eq!(waits.load(Ordering::Relaxed), 1);
            assert!(old.upgrade().is_some(), "the tail was dropped after a wait that failed");
            assert_eq!(host.held_host_bytes(), whole + old_bytes);
            assert_eq!(kept_for_streams(&host), 1);
        }

        // It can: the tail goes, and the block's own piece is all that is left.
        assert!(host.release_unheld_sources());
        assert!(old.upgrade().is_none(), "the replaced tail outlived its stream");
        assert_eq!(kept_for_streams(&host), 0);
        assert!(bytes(tail_from) == block[tail_from..]);
        let _ = std::fs::remove_file(&path);
    }

    /// A stream keeps one reference to a buffer however many copies read it, each stream
    /// its own. Pieces replaced and given back again and again, each under queued copies,
    /// leave behind no more than the last round did.
    #[test]
    fn buffers_kept_for_streams_do_not_grow_with_use() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();
        let (len, tail_from) = ((3 << 20) + 512, 1 << 20);
        let (path, host, _) = weights_over_a_checkpoint("source_bounded", len);

        host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
        for _ in 0..50 {
            let piece = host.host_slices(0, 0, len).unwrap().remove(0);
            queue_from(&host, &be, be.dma_stream(), piece);
        }
        assert_eq!(kept_for_streams(&host), 1);
        let piece = host.host_slices(0, 0, len).unwrap().remove(0);
        queue_from(&host, &be, be.compute_stream(), piece);
        assert_eq!(kept_for_streams(&host), 2);
        assert!(host.release_sources_run());
        assert_eq!(kept_for_streams(&host), 0);

        // Each round: the block leaves with no copy while a stream has yet to read its
        // piece, comes back as a tail, a copy is queued from the tail, and the tail is
        // replaced by the whole block, from which a copy is queued in turn.
        let mut after_a_round = None;
        for round in 0..6 {
            assert!(host.try_evict_on_park(0));
            host.ensure_ranges_in_ram(&[(0, tail_from, len)]).unwrap();
            let tail = host.host_slices(0, tail_from, len).unwrap().remove(0);
            queue_from(&host, &be, be.dma_stream(), tail);
            host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
            let whole = host.host_slices(0, 0, len).unwrap().remove(0);
            queue_from(&host, &be, be.dma_stream(), whole);
            let now = (kept_for_streams(&host), host.held_host_bytes());
            assert_eq!(*after_a_round.get_or_insert(now), now, "round {round} left more behind");
        }
        assert_eq!(after_a_round.unwrap().0, 2, "the tail and the whole block of the last round");
        let _ = std::fs::remove_file(&path);
    }

    /// A backend waits for its streams only once nothing holds it, and from then on its
    /// streams cannot be waited for by anyone else. So the host holds the backend of every
    /// stream it keeps a buffer for. Whoever else lets go of the backend, and whenever, a
    /// waiter still finds the stream and waits for it before the buffer goes, and keeps
    /// buffer and backend when that wait fails. Once the stream has run the host holds
    /// neither.
    #[test]
    fn a_backend_stays_until_the_copies_queued_on_its_stream_have_been_waited_for() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();
        let len = (2 << 20) + 512;
        let (path, host, _) = weights_over_a_checkpoint("source_backend_gone", len);
        host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
        let piece = host.host_slices(0, 0, len).unwrap().remove(0);
        let stream = be.dma_stream() as usize;
        queue_from(&host, &be, be.dma_stream(), piece);

        // The backend's owner lets go of it with the copy still queued.
        let backend = Arc::downgrade(&be);
        drop(be);
        assert!(
            backend.strong_count() > 0,
            "a backend went with copies queued on its stream that nobody had waited for"
        );

        // Its stream is not taken to have run for that. It is waited for, and cannot be.
        let waits = Arc::new(AtomicUsize::new(0));
        {
            let (waits, backend) = (Arc::clone(&waits), backend.clone());
            let _during = DuringSourceWait::run(move |of, on| {
                assert!(std::ptr::eq(Arc::as_ptr(of), backend.as_ptr()) && on == stream);
                waits.fetch_add(1, Ordering::Relaxed);
                Some(false)
            });
            assert_eq!(host.evict_host_to_disk(usize::MAX), 0, "given up without its stream's wait");
        }
        assert_eq!(waits.load(Ordering::Relaxed), 1, "the stream was not waited for");
        assert!(host.holds_range(0, 0, len));
        assert!(backend.strong_count() > 0, "the backend went after a wait that failed");

        // It can: the stream itself is waited for, and buffer and backend go.
        assert!(host.evict_host_to_disk(usize::MAX) >= len);
        assert!(!host.holds_range(0, 0, len));
        assert!(host.sources.lock().unwrap().is_empty());
        assert_eq!(backend.strong_count(), 0, "the host holds a backend it keeps nothing for");
        let _ = std::fs::remove_file(&path);
    }

    /// A stream is told by its backend as well as by its address. Buffers kept for two
    /// backends' streams at one address are kept apart and each waited for on its own
    /// backend, also once a wait that failed has put them back: the wait for one stream
    /// lets go of nothing the other has yet to read. And a stream nothing is kept for is
    /// forgotten, so a backend that later has a stream at an address a backend now gone
    /// had is waited for itself.
    #[test]
    fn streams_of_two_backends_at_one_address_are_waited_for_apart() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let open = || CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();
        let (a, b) = (open(), open());
        let (of_a, of_b) = (Arc::as_ptr(&a) as usize, Arc::as_ptr(&b) as usize);
        let len = (2 << 20) + 512;
        let (path, host, _) = weights_over_a_checkpoint("source_one_address", len);
        host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
        let piece = || host.host_slices(0, 0, len).unwrap().remove(0);
        // Has the waits for the streams of the backends in `run` succeed and the others
        // fail, tries to give the block up, and returns the backends waited for and
        // whether the block was given up.
        let give_up = |run: &[usize]| -> (Vec<usize>, bool) {
            let asked = Arc::new(Mutex::new(Vec::new()));
            let (seen, run) = (Arc::clone(&asked), run.to_vec());
            let _during = DuringSourceWait::run(move |of, _| {
                let of = Arc::as_ptr(of) as usize;
                seen.lock().unwrap().push(of);
                Some(run.contains(&of))
            });
            let freed = host.evict_host_to_disk(usize::MAX);
            let mut asked = asked.lock().unwrap().clone();
            asked.sort();
            assert!(freed == 0 || freed >= len);
            (asked, freed > 0)
        };
        let mut both = vec![of_a, of_b];
        both.sort();

        // The address of a stream of `a`, taken to be that of a stream of `b` too.
        let at = a.dma_stream();
        queue_from(&host, &a, at, piece());
        queue_from(&host, &b, at, piece());
        assert_eq!(kept_for_streams(&host), 2, "two backends' streams were taken for one");

        // Neither can be waited for. Both are put back, apart.
        assert_eq!(give_up(&[]), (both.clone(), false));
        assert_eq!(kept_for_streams(&host), 2, "streams put back after a failed wait became one");

        // The stream of `a` has run and that of `b` has not: the buffer stays, for `b`.
        assert_eq!(give_up(&[of_a]), (both.clone(), false));
        assert!(host.holds_range(0, 0, len), "given up after the wait for another backend's stream");
        {
            let sources = host.sources.lock().unwrap();
            assert!(sources.len() == 1 && Arc::ptr_eq(&sources[0].backend, &b));
        }
        assert_eq!(give_up(&[of_b]), (vec![of_b], true));
        assert!(host.sources.lock().unwrap().is_empty());

        // `a` goes. Nothing is remembered of its stream, so a copy queued on a stream of
        // `b` at that address is waited for on `b`.
        let gone = Arc::downgrade(&a);
        drop(a);
        assert_eq!(gone.strong_count(), 0);
        host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
        queue_from(&host, &b, at, piece());
        assert_eq!(
            give_up(&[]),
            (vec![of_b], false),
            "a stream was taken to have run with a backend that is gone"
        );
        assert!(host.holds_range(0, 0, len));
        assert_eq!(give_up(&[of_b]), (vec![of_b], true));
        let _ = std::fs::remove_file(&path);
    }

    /// Two handles to one checkpoint on one device. The first streams the second half of
    /// each block from the host and, as its pass ends, queues the copy of the first
    /// block's half for the next pass. The device has yet to run that copy when the second
    /// handle, which holds nothing of the block on the device, has the host's half
    /// replaced by the whole block: where the copy is to write, the device still holds
    /// what it held before. The copy then runs and the device holds the block's own bytes,
    /// so the half it was queued from outlived its replacement. That half goes with the
    /// first handle, whose stream has run by then.
    ///
    /// No host buffer is freed while the test holds the stream: the Linux driver was seen
    /// to wait for the held stream before it unlocked a page-locked buffer, one that no
    /// queued copy read included.
    ///
    /// A device under Windows video memory management (WDDM) may keep every stream waiting
    /// while one stands in the hold, as its driver does without hardware-accelerated
    /// scheduling. What it holds cannot be read then before the copy has run. There the
    /// stream standing in the hold, with the copy queued behind it, is what shows that the
    /// copy was still to run; everything else is checked as on any device.
    #[test]
    fn a_device_copy_still_to_run_reads_the_tail_another_handle_replaced_meanwhile() {
        const MIB: usize = 1 << 20;
        fn pack(st: &SafetensorsFile, i: usize, sw: &mut SliceBlobWriter<'_>) -> Result<usize> {
            let raw = st.bytes(&format!("blk.{i}.raw"))?;
            push_produced(sw, raw)?;
            Ok(raw.len())
        }
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        // A backend for each handle, so each has streams of its own: the second handle
        // waits for its own transfers as it loads, and those are none of the first one's.
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let other = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        let (blocks, cap, salt) = (3usize, 64 * MIB, 0x3Cu8);
        let (len, last) = (cap - 4096, blocks - 1);
        let ckpt = make_temp_ckpt("pending_copy", blocks, len, salt);
        let expected: Vec<Vec<u8>> = (0..blocks)
            .map(|i| {
                (0..len)
                    .map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ salt)
                    .collect()
            })
            .collect();

        // The first handle's device has room for the first half of every block and a ring
        // of two halves, the second one's for nothing. What the process's device context
        // takes is counted before either is told so.
        let _ = (be.free_device_bytes(), other.free_device_bytes());
        be.set_budget_bytes(be.allocated_vram_bytes() + 176 * MIB);
        other.set_budget_bytes(other.allocated_vram_bytes() + 2 * MIB);
        // With no host memory to spare the load keeps no copy of what the device holds:
        // the host copy of each block is the half that is streamed.
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(Some(pool.held_bytes().max(1)));
        let (_, mut first) = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.pending_copy", &vec![cap; blocks], 0, pack,
        )
        .unwrap();
        pool.set_explicit_cap_bytes(None);
        let host = first.shared_host_weights().unwrap();

        // Reads every block in a pass that is left open, and returns where the first is.
        let mut back = vec![0u8; len];
        let mut read_all = |pass: &mut crate::streamer::BlockPass| {
            let mut first_at = std::ptr::null();
            for (i, block) in expected.iter().enumerate() {
                let at = pass.block(i).unwrap();
                unsafe { be.d2h_copy_sync(&mut back, at).unwrap() };
                assert!(back == *block, "block {i} read wrong before any of it was replaced");
                if i == 0 {
                    first_at = at;
                }
            }
            first_at
        };
        let mut pass = first.begin_pass().unwrap();
        read_all(&mut pass);
        pass.finish().unwrap();
        // Nothing is kept for a stream from here on but what the next pass queues from.
        assert!(host.release_sources_run());
        assert_eq!(kept_for_streams(&host), 0);
        let mut pass = first.begin_pass().unwrap();
        let at = read_all(&mut pass);

        let tail_from = host.host_start(0);
        assert!(
            tail_from > 0 && (0..blocks).all(|i| host.holds_range_registered(i, tail_from, len)),
            "every block was to be streamed from a page-locked host copy of its second half alone; the host holds the first from byte {tail_from}"
        );
        let old = Arc::downgrade(&host.host_slices(0, tail_from, len).unwrap()[0].buf);
        let queued_from_old = || {
            let sources = host.sources.lock().unwrap();
            sources.iter().any(|on_stream| {
                on_stream.stream == be.dma_stream() as usize
                    && on_stream.buffers.iter().any(|kept| std::ptr::eq(Arc::as_ptr(kept), old.as_ptr()))
            })
        };
        // The first block's half and the last one's go through the same page of the ring:
        // where the first block's is read, the device now holds the last block's.
        let mut on_device = vec![0u8; len];
        let before_the_copy = [&expected[0][..tail_from], &expected[last][tail_from..]].concat();
        unsafe { be.d2h_copy_sync(&mut on_device, at).unwrap() };
        assert!(on_device == before_the_copy);

        // The stream that copies weights to the device stands still from here on. Declared
        // after everything that waits for that stream when it is dropped, so that the
        // stream runs on first however the test ends.
        let second: BlockStreamer;
        let hold = StreamHold::on(&be, be.dma_stream())
            .expect("the stream that copies weights to the device could not be held");
        assert!(!queued_from_old());
        // The pass ends by queueing the copy of the first block's half for the next one.
        pass.finish().unwrap();
        assert!(queued_from_old(), "no copy of the first block's half was queued as the pass ended");

        second = BlockStreamer::build_streaming_from_checkpoint(
            &other, &ckpt, "test.pending_copy", &vec![cap; blocks], 0, pack,
        )
        .unwrap()
        .1;
        assert!(Arc::ptr_eq(&second.shared_host_weights().unwrap(), &host));
        assert_eq!(host.host_start(0), 0, "the second handle did not have the half replaced");
        assert!(
            hold.holds(),
            "the copy was not still to run when the half it reads had been replaced"
        );
        // Read on another stream, which only a WDDM device may keep waiting for the one
        // that stands still, and so on a thread of its own. A read that has not returned
        // in this time, many times what it takes, waits for the hold. The thread reads
        // device memory of the first handle: it has returned before these checks end,
        // however they end, with the hold let go of first so that it can.
        std::thread::scope(|scope| {
            use std::sync::mpsc::RecvTimeoutError;
            let hold = hold;
            let (read, bytes) = std::sync::mpsc::channel();
            scope.spawn({
                let (be, at) = (&be, at as usize);
                move || {
                    let mut on_device = vec![0u8; len];
                    unsafe { be.d2h_copy_sync(&mut on_device, at as *const c_void).unwrap() };
                    let _ = read.send(on_device);
                }
            });
            match bytes.recv_timeout(std::time::Duration::from_secs(10)) {
                Ok(on_device) => assert!(
                    on_device == before_the_copy,
                    "the device no longer holds what it held before the copy, which was still to run \
                     (it holds the first block as the checkpoint has it: {}; the stream stands in the hold: {})",
                    on_device == expected[0],
                    hold.holds()
                ),
                Err(RecvTimeoutError::Timeout) => assert!(
                    be.pool().is_wddm(&be),
                    "the device could not be read on one stream while another stood in a hold"
                ),
                Err(RecvTimeoutError::Disconnected) => panic!("the device could not be read"),
            }
            assert!(hold.holds(), "the copy was not still to run when the device had been read");
            assert!(old.upgrade().is_some(), "the half a copy still to run reads was freed");
        });
        be.sync_dma().unwrap();
        unsafe { be.d2h_copy_sync(&mut on_device, at).unwrap() };
        assert!(
            on_device == expected[0],
            "the device does not hold the first block as the checkpoint has it after the copy ran"
        );
        drop(first);
        assert!(old.upgrade().is_none(), "the replaced half outlived the handle whose copy read it");
        drop(second);
        let _ = std::fs::remove_file(&ckpt);
    }

    /// A lane's owner lets go of it while the host still keeps a buffer for a copy queued
    /// on the lane's stream: the host alone holds the lane from then on, and with it the
    /// device memory of the lane's workspaces. The pool then takes host memory back, on a
    /// thread that is in the middle of work on the lane's base backend, and on one that
    /// works on a backend of another kind and is in no driver context. That call returns.
    /// The lane has gone by then and its workspaces are the device's again, the copy has
    /// run from the bytes the buffer held, and the base backend's own workspace is as it
    /// was. The same when a thread in no driver context has the weights let go of the
    /// buffer without the pool, as when it drops them.
    ///
    /// Every time the thread is bound as before: to the kind of backend it was working
    /// on, and in the driver context it was in, where work can still be waited for, or in
    /// none.
    #[test]
    fn a_lane_only_the_host_still_holds_goes_and_leaves_the_thread_bound_as_it_was() {
        use dinkster_hal::{BackendKind, PoolUse, VmmAllocation};
        use std::time::Duration;
        const MIB: usize = 1 << 20;
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != BackendKind::Cuda {
            return;
        }
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let len = 4 * MIB + 512;
        let (path, host, block) = weights_over_a_checkpoint("source_last_lane", len);
        // The threads that pack the block are bound to the device: its copy is page-locked.
        host.attach_backend(&be);
        let dst = VmmAllocation::alloc(&be, len).unwrap();
        let (own_at, _) = be.kernel_workspace(2 * MIB).unwrap();
        let own = (be.workspace_ptr_and_cap(), be.kernel_workspace_mapped_bytes());
        let in_workspaces = || be.pool().stats().held_for(PoolUse::Library);
        let mut back = vec![0u8; len];

        for (on_the_device, by_the_pool) in [(true, true), (false, true), (false, false)] {
            host.ensure_ranges_in_ram(&[(0, 0, len)]).unwrap();
            assert!(host.holds_range_registered(0, 0, len), "the block's host copy is not page-locked");
            let without_lane = in_workspaces();
            let lane = be.create_lane().unwrap();
            lane.kernel_workspace(16 * MIB).unwrap();
            let with_lane = in_workspaces();
            assert!(with_lane >= without_lane + 16 * MIB);

            // As an arena does for a copy on the stream of the pass it is in.
            unsafe { be.h2d_copy_sync(dst.as_mut_ptr(), &vec![0u8; len]).unwrap() };
            let piece = host.host_slices(0, 0, len).unwrap().remove(0);
            {
                let _queued = host.queueing_from(&lane, lane.compute_stream(), &piece);
                dst.copy_from_host_async(0, piece.as_slice(), lane.compute_stream()).unwrap();
            }
            drop(piece);
            let gone = Arc::downgrade(&lane);
            drop(lane);
            assert_eq!(gone.strong_count(), 1, "the host does not hold the lane it keeps a buffer for");
            assert_eq!(in_workspaces(), with_lane);

            let (done, returned) = std::sync::mpsc::channel();
            let (base, weights) = (Arc::clone(&be), Arc::clone(&host));
            let reclaiming = std::thread::spawn(move || {
                // In the middle of work on the base backend, or on one of another kind.
                let working_on = if on_the_device {
                    base
                } else {
                    CudaBackend::open_kind(BackendKind::Cpu, 0, 0).unwrap()
                };
                working_on.bind_thread();
                let bound = || (dinkster_hal::active_thread_backend_kind(), driver_context_of_this_thread());
                let before = bound();
                let freed = if by_the_pool {
                    HostRamPool::global().release(usize::MAX >> 1)
                } else {
                    usize::from(weights.release_sources_run())
                };
                let _ = done.send((freed, before, bound()));
            });
            let (freed, before, after) = returned
                .recv_timeout(Duration::from_secs(60))
                .expect("the thread did not come back from letting go of the buffer when the host alone held a lane");
            reclaiming.join().unwrap();

            if by_the_pool {
                assert!(freed >= len && !host.holds_range(0, 0, len), "the host gave up {freed} bytes");
            } else {
                assert!(freed == 1 && host.holds_range(0, 0, len), "the lane's stream was not waited for");
            }
            assert!(host.sources.lock().unwrap().is_empty());
            assert_eq!(gone.strong_count(), 0, "the lane outlived the wait for its stream");
            assert_eq!(in_workspaces(), without_lane, "the lane's workspaces are still held on the device");
            assert_eq!((be.workspace_ptr_and_cap(), be.kernel_workspace_mapped_bytes()), own);
            assert_eq!(after.0, before.0, "the thread came back bound to another kind of backend");
            assert_eq!(after.1, before.1, "the thread came back in another driver context");
            let (in_context, waited) = before.1.expect("the driver could not be asked");
            if on_the_device {
                assert!(in_context != 0 && waited, "the thread was to be in a driver context it can wait in");
            } else {
                assert_eq!((before.0, in_context), (BackendKind::Cpu, 0), "the thread was to be in no driver context");
            }

            // The copy read what the buffer held, and the base backend's workspace is
            // still its own to write and read.
            unsafe { be.d2h_copy_sync(&mut back, dst.as_ptr()).unwrap() };
            assert!(back == block, "the copy queued on the lane's stream did not read the block");
            unsafe { be.h2d_copy_sync(own_at, &block[..2 * MIB]).unwrap() };
            unsafe { be.d2h_copy_sync(&mut back[..2 * MIB], own_at).unwrap() };
            assert!(back[..2 * MIB] == block[..2 * MIB]);
        }
        drop((dst, host));
        let _ = std::fs::remove_file(&path);
    }

    /// A block's host copy that the system has paged out is given up when the pool looks
    /// for such copies, the copies still in memory stay, and the block is packed again from
    /// its checkpoint when it is next read.
    #[test]
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    fn a_host_copy_the_system_paged_out_is_given_up_and_packed_again() {
        let _device = dinkster_hal::device_test_guard();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        pool.reset_stats();
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();

        let num_blocks = 3usize;
        let block_bytes = (5 << 20) + 517;
        let salt = 0x5Au8;
        let ckpt = make_temp_ckpt("paged_out", num_blocks, block_bytes, salt);
        let expected: Vec<Vec<u8>> = (0..num_blocks)
            .map(|i| {
                (0..block_bytes)
                    .map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ salt)
                    .collect()
            })
            .collect();
        let held_before = pool.held_bytes();
        let (_, mut streamer) = BlockStreamer::build_streaming_from_checkpoint(
            &be,
            &ckpt,
            "test.paged_out",
            &vec![block_bytes + 4096; num_blocks],
            0,
            |st, i, sw| {
                let raw = st.bytes(&format!("blk.{i}.raw"))?;
                sw.push_aligned(raw);
                Ok(raw.len())
            },
        )
        .unwrap();
        // Reads every block and returns where each was read from.
        let read_pass = |streamer: &mut BlockStreamer| -> (Vec<Vec<u8>>, Vec<usize>) {
            let (mut blocks, mut at) = (Vec::new(), Vec::new());
            streamer
                .run_all(None, |_, ptr, _be| {
                    at.push(ptr as usize);
                    blocks.push(
                        unsafe { std::slice::from_raw_parts(ptr as *const u8, block_bytes) }
                            .to_vec(),
                    );
                    Ok(())
                })
                .unwrap();
            (blocks, at)
        };
        let (blocks, at) = read_pass(&mut streamer);
        assert!(blocks == expected, "blocks read wrong after the load");
        let held_loaded = pool.held_bytes() - held_before;
        assert_eq!(pool.give_up_paged_out(), 0, "copies in memory were given up");

        // The middle of the second block goes: neither its first page nor its last.
        unsafe {
            dinkster_hal::host_ram_pool::page_out_for_test((at[1] + (1 << 20)) as *mut u8, 5 << 19)
        };
        let given_up = pool.give_up_paged_out();
        assert!(
            (block_bytes..2 * block_bytes).contains(&given_up),
            "expected one block of {block_bytes} bytes to be given up, not {given_up}"
        );
        assert_eq!(pool.held_bytes() - held_before, held_loaded - given_up);
        let stats = pool.stats();
        assert_eq!(stats.paged_out_host_bytes, given_up);
        assert_eq!(stats.tier2_evicted_bytes, 0, "a paged-out copy counted as an eviction");

        assert!(read_pass(&mut streamer).0 == expected, "the block packed again reads wrong");
        assert_eq!(pool.held_bytes() - held_before, held_loaded);
        assert_eq!(pool.give_up_paged_out(), 0);

        drop(streamer);
        let _ = std::fs::remove_file(&ckpt);
    }

    #[test]
    fn holding_a_cpu_checkpoint_block_reports_a_changed_source_after_eviction() {
        let _device = dinkster_hal::device_test_guard();
        let be = CudaBackend::open_kind(dinkster_hal::BackendKind::Cpu, 0, 0).unwrap();
        let path = make_temp_ckpt("cpu_changed", 1, 4097, 0x35);
        let st = SafetensorsFile::open(&path).unwrap();
        let mut layout = crate::WindowBlobSink::measure();
        layout.push_aligned(st.bytes("blk.0.raw").unwrap());
        let baseline = HostRamPool::global().stats().held_host_bytes;
        let packs = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&packs);
        let (_, weights, bytes) = BlockStreamer::build_checkpoint_block(
            &be, &st, "test.cpu_changed", layout, move |st, writer| {
                if count.fetch_add(1, Ordering::Relaxed) != 0 {
                    assert!(HostRamPool::global().stats().held_host_bytes >= baseline + 4352);
                }
                Ok(writer.push_aligned(st.bytes("blk.0.raw")?))
            },
        )
        .unwrap();
        assert_eq!(bytes, 4352);
        let host = weights.shared_host_weights().unwrap();
        let (_, second) = BlockStreamer::build_streaming_from_checkpoint(
            &be, st.path(), "test.cpu_changed", &[bytes], 0,
            |_, _, _| -> Result<usize> { panic!("repacked a shared CPU checkpoint") },
        )
        .unwrap();
        drop(st);
        let held = second.hold_all().unwrap();
        assert_eq!(held[0], weights.hold_all().unwrap()[0]);
        assert_eq!(host.evict_host_to_disk(usize::MAX), 0);
        drop(held);
        let owner: Arc<dyn dinkster_hal::HostWeightOwner> = host.clone();
        let mut first = dinkster_hal::HostWeightHold::default();
        let mut second_hold = dinkster_hal::HostWeightHold::default();
        let credited = first.protect(&owner);
        assert!(credited > 0);
        assert_eq!(first.protect(&owner), 0);
        assert_eq!(second_hold.protect(&owner), credited);
        drop(first);
        assert!(!host.try_evict_on_park(0));
        assert_eq!(host.evict_host_to_disk(usize::MAX), 0);
        assert_eq!(host.held_host_bytes(), credited);
        drop(second_hold);
        drop(owner);
        assert!(host.evict_host_to_disk(usize::MAX) > 0);
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let start = &start;
            let reader = scope.spawn(move || {
                start.wait();
                weights.hold_all().unwrap()
            });
            start.wait();
            let held = second.hold_all().unwrap();
            assert_eq!(reader.join().unwrap()[0], held[0]);
        });
        assert_eq!(packs.load(Ordering::Relaxed), 2);
        assert!(host.evict_host_to_disk(usize::MAX) > 0);
        assert_eq!(HostRamPool::global().stats().held_host_bytes, baseline);
        std::fs::write(&path, b"replaced").unwrap();
        let err = second.hold_all().err().expect("accepted a changed checkpoint");
        assert!(format!("{err:#}").contains("changed on disk while weights were evicted"));
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn cold_checkpoints_keep_host_copies_while_the_pool_has_room_for_the_next_pack() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let block = 2 << 20;
        let ckpt = make_temp_ckpt("retention", 3, block, 0x37);
        be.require_host_grants();
        // Room for `copies` kept blocks and the buffer the next block is packed in.
        let pool = HostRamPool::global();
        let room_for = |copies: usize| {
            pool.set_explicit_cap_bytes(Some(pool.held_bytes() + (copies + 1) * block));
        };
        room_for(2);
        let load = |key, headroom| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, &ckpt, key, &[block; 3], headroom, |st, i, sw| {
                    push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                    Ok(())
                },
            ).unwrap().1
        };
        // The two blocks that kept their buffers come back from the host, and the third
        // from the checkpoint.
        let (copies, reloads) = (2, 1);
        let mut resident = load("test.resident", 0);
        // The load reads nothing; the copies are of what the first placement read.
        assert_eq!(resident.shared_host_weights().unwrap().held_host_bytes(), 0);
        place(&mut resident);
        assert_eq!(resident.num_resident(), 3);
        assert_eq!(resident.shared_host_weights().unwrap().held_host_bytes(), copies * block);
        let reference = read_back_all_blocks(&be, &mut resident, block).unwrap();
        resident.park_to_pinned_host().unwrap();
        HostRamPool::global().reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut resident, block).unwrap());
        assert_eq!(HostRamPool::global().stats().tier2_reload_events, reloads);
        drop(resident);

        // With room for the pack alone, nothing is kept.
        room_for(0);
        let mut pressured = load("test.pressure", 0);
        place(&mut pressured);
        assert_eq!(pressured.shared_host_weights().unwrap().held_host_bytes(), 0);
        drop(pressured);

        // The second checkpoint displaces no copy of the first, while the first is read
        // or once it is idle: it keeps none of its own.
        room_for(2);
        let cap = pool.explicit_cap_bytes().unwrap();
        let mut base = load("test.base", 0);
        place(&mut base);
        let base_host = base.shared_host_weights().unwrap();
        let reading = base_host.enter_active();
        let control = load("test.control", usize::MAX);
        let host = control.shared_host_weights().unwrap();
        assert_eq!((base_host.held_host_bytes(), host.held_host_bytes()), (2 * block, 0));
        let staging = Mutex::new(None);
        let read_through = |i: usize| {
            let mut uploaded = Vec::new();
            let rest = host.staged_slices(i, 0, block, &staging, Keep::Streamed, Some(&mut |bytes| {
                uploaded.extend_from_slice(bytes);
                Ok(())
            })).unwrap();
            assert!(rest.is_empty());
            assert_eq!(uploaded, reference[i]);
            assert_eq!((base_host.held_host_bytes(), host.held_host_bytes()), (2 * block, 0));
        };
        read_through(2);
        drop(reading);
        read_through(0);
        // The block is still in the buffer it was read into, and is served from there.
        let staged = host.staged_slices(0, 0, block, &staging, Keep::Streamed, None).unwrap();
        assert_eq!(staged[0].as_slice(), reference[0]);
        drop(staged);

        // Room for one more copy opens: the next block read stays, in the buffer it was
        // read into, and is served from the host with nothing read.
        pool.set_explicit_cap_bytes(Some(cap + block));
        pool.reset_stats();
        let read = host.staged_slices(1, 0, block, &staging, Keep::Streamed, None).unwrap();
        assert_eq!(read[0].as_slice(), reference[1]);
        drop(read);
        assert_eq!((base_host.held_host_bytes(), host.held_host_bytes()), (2 * block, block));
        // The buffer the next block is packed in took the place of the one handed over.
        assert!(staging.lock().unwrap().as_ref().is_some_and(|next| next.held.is_empty()));
        let kept = host.staged_slices(1, 0, block, &staging, Keep::Streamed, None).unwrap();
        assert_eq!(kept[0].as_slice(), reference[1]);
        assert_eq!(pool.stats().tier2_reloaded_bytes, block);
        drop(kept);
        pool.set_explicit_cap_bytes(None);
        drop((base, control));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A checkpoint held as one block asks the pool for its host copy like any other: the
    /// copy is kept while there is room, gives way to required work when the model is
    /// idle, and the model reads the same bytes from its checkpoint afterwards.
    #[test]
    fn a_one_block_checkpoint_keeps_its_host_copy_only_while_the_pool_has_room() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let block = 2 << 20;
        let ckpt = make_temp_ckpt("one_block", 1, block, 0x29);
        be.require_host_grants();
        let pool = HostRamPool::global();
        // Room for `copies` kept blocks and the buffer the block is packed in.
        let room_for = |copies: usize| {
            pool.set_explicit_cap_bytes(Some(pool.held_bytes() + (copies + 1) * block));
        };
        let load = |key| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, &ckpt, key, &[block], 0, |st, _, sw| {
                    push_produced(sw, st.bytes("blk.0.raw")?)?;
                    Ok(())
                },
            ).unwrap().1
        };
        let kept = |streamer: &BlockStreamer| streamer.shared_host_weights().unwrap().held_host_bytes();

        let copy = block;
        room_for(1);
        let mut model = load("test.one_block");
        assert_eq!((model.num_resident(), kept(&model)), (0, 0));
        place(&mut model);
        assert_eq!((model.num_resident(), kept(&model)), (1, copy));
        let reference = read_back_all_blocks(&be, &mut model, block).unwrap();
        assert_eq!(reference[0][251], 0x29);

        // Idle, its copy gives way to what running work must allocate, and the model
        // comes back from its checkpoint.
        model.park_to_pinned_host().unwrap();
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));
        let required = pool.admit_required(block);
        assert_eq!(kept(&model), 0);
        drop(required);
        room_for(1);
        pool.reset_stats();
        drop(model.hold_all().unwrap());
        assert_eq!(pool.stats().tier2_reload_events, 1);
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        drop(model);

        // With room for the pack alone, no copy is kept, and the block is held all the same.
        room_for(0);
        let mut pressured = load("test.one_block.pressure");
        place(&mut pressured);
        assert_eq!((pressured.num_resident(), kept(&pressured)), (1, 0));
        drop(pressured.hold_all().unwrap());
        assert_eq!(reference, read_back_all_blocks(&be, &mut pressured, block).unwrap());
        // It leaves the device with no copy to keep, and is held again all the same.
        pressured.park_to_pinned_host().unwrap();
        assert_eq!((pressured.num_resident(), kept(&pressured)), (0, 0));
        drop(pressured.hold_all().unwrap());
        assert_eq!(reference, read_back_all_blocks(&be, &mut pressured, block).unwrap());
        pool.set_explicit_cap_bytes(None);
        drop(pressured);
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A model on a backend with a budget keeps the buffers its blocks were packed in while
    /// the pool has room, without page-locking them. It leaves the device with nothing
    /// copied and comes back from those copies with nothing read. Idle, the copies give
    /// way to required work first; the model then comes back from its checkpoint and keeps
    /// what it reads on the way, as far as there is room. Off the device, its copies are
    /// what it comes back from: a model that loads and runs beside it with no room to
    /// spare leaves them, whether the device holds that model whole or streams part of it.
    #[test]
    fn a_model_that_left_the_device_comes_back_from_the_copies_its_load_and_return_kept() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let (blocks, block) = (6usize, 4 << 20);
        let ckpt = make_temp_ckpt("kept_copies", blocks, block, 0x2d);
        be.require_host_grants();
        let pool = HostRamPool::global();
        // Room for `copies` kept blocks and the buffer the next block is packed in.
        let room_for = |copies: usize| {
            pool.set_explicit_cap_bytes(Some(pool.held_bytes() + (copies + 1) * block));
        };
        let load = |key| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, &ckpt, key, &vec![block; blocks], 0, |st, i, sw| {
                    push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                    Ok(())
                },
            ).unwrap().1
        };
        let reads = || {
            let stats = pool.stats();
            (stats.tier2_reload_events, stats.tier2_reloaded_bytes)
        };

        pool.set_explicit_cap_bytes(None);
        let mut model = load("test.kept_copies");
        let host = model.shared_host_weights().unwrap();
        place(&mut model);
        assert_eq!((model.num_resident(), host.held_host_bytes()), (blocks, blocks * block));
        assert_eq!(host.registered_pinned_bytes(), 0);
        let reference = read_back_all_blocks(&be, &mut model, block).unwrap();
        assert_eq!(reference[blocks - 1][251], (5u8.wrapping_mul(37)) ^ 0x2d);

        // Leaving copies nothing and coming back reads nothing.
        pool.reset_stats();
        let held = pool.held_bytes();
        model.park_to_pinned_host().unwrap();
        assert_eq!((model.num_resident(), pool.held_bytes()), (0, held));
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        assert_eq!((model.num_resident(), reads()), (blocks, (0, 0)));

        // Idle on the device, its copies give way to what running work must allocate, and
        // it runs on from the device.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes()));
        let required = pool.admit_required(2 * block);
        assert_eq!(host.held_host_bytes(), 0);
        drop(required);
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        assert_eq!(reads(), (0, 0));

        // It comes back from its checkpoint, and three of the buffers it is read through
        // stay. The next time only the other three blocks are read.
        model.park_to_pinned_host().unwrap();
        room_for(3);
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        assert_eq!(reads(), (blocks, blocks * block));
        assert_eq!((host.held_host_bytes(), host.registered_pinned_bytes()), (3 * block, 0));
        model.park_to_pinned_host().unwrap();
        pool.reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        assert_eq!((reads(), host.held_host_bytes()), ((3, 3 * block), 3 * block));

        // Off the device, with room for one pack alone: a second model loads whole,
        // keeps no copy of its own, and costs the first none.
        model.park_to_pinned_host().unwrap();
        room_for(0);
        let mut whole = load("test.kept_copies.whole");
        let whole_host = whole.shared_host_weights().unwrap();
        assert_eq!(reference, read_back_all_blocks(&be, &mut whole, block).unwrap());
        assert_eq!((whole.num_resident(), whole_host.held_host_bytes()), (blocks, 0));
        assert_eq!(host.held_host_bytes(), 3 * block);
        drop((whole_host, whole));

        // The same for a larger model that the device has room for only part of, which
        // reads the rest from its checkpoint on every pass.
        let big = 16 << 20;
        let big_ckpt = make_temp_ckpt("kept_copies_big", blocks, big, 0x61);
        let budget = be.vram_budget_bytes();
        be.set_budget_bytes(be.allocated_vram_bytes() + 6 * big);
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + big));
        let mut streamed = BlockStreamer::build_streaming_from_checkpoint(
            &be, &big_ckpt, "test.kept_copies.streamed", &vec![big; blocks], 0, |st, i, sw| {
                push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                Ok(())
            },
        ).unwrap().1;
        let streamed_host = streamed.shared_host_weights().unwrap();
        for _ in 0..2 {
            let read = read_back_all_blocks(&be, &mut streamed, big).unwrap();
            for (i, read) in read.iter().enumerate() {
                assert!(
                    (0..big).all(|j| read[j] == ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x61),
                    "block {i} of the streamed model read wrong"
                );
            }
        }
        assert!(streamed.num_resident() > 0 && streamed.num_resident() < blocks);
        assert_eq!((streamed_host.held_host_bytes(), host.held_host_bytes()), (0, 3 * block));
        drop((streamed_host, streamed));
        be.set_budget_bytes(budget);
        std::fs::remove_file(&big_ckpt).unwrap();
        std::fs::remove_dir(big_ckpt.parent().unwrap()).unwrap();

        // The first model comes back from the three copies it kept and reads the rest.
        room_for(0);
        pool.reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        assert_eq!((reads(), host.held_host_bytes()), ((3, 3 * block), 3 * block));

        pool.set_explicit_cap_bytes(None);
        drop((host, model));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A model on a backend with a budget, whose checkpoint is on fast storage and holds
    /// its blocks as they are packed, keeps no host copy of a block the device holds
    /// whole: it loads, leaves the device and comes back with each block read from the
    /// checkpoint once and nothing kept. A block that is streamed is read from the
    /// checkpoint for the first pass that streams it and from its host copy for every
    /// pass after that, whether it was streamed from the load on or the device held it
    /// whole before, and it comes back to the device from that copy. The system's file
    /// cache gives up the blocks that have such a copy and holds the others.
    #[test]
    fn a_model_its_checkpoint_holds_keeps_host_copies_only_of_the_blocks_it_streams() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let (blocks, block) = (6usize, 16 << 20);
        let ckpt = make_temp_ckpt("in_file_managed", blocks, block, 0x4b);
        // The file cache gives up no page that is not on the disk yet.
        write_to_disk(&ckpt);
        be.require_host_grants();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        let load = |key| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, &ckpt, key, &vec![block; blocks], 0, |st, i, sw| {
                    sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                    Ok(())
                },
            ).unwrap().1
        };
        let packed: Vec<Vec<u8>> = (0..blocks)
            .map(|i| (0..block).map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x4b).collect())
            .collect();
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        // Runs a pass that reads every block back. Returns the checkpoint bytes read.
        let pass = |model: &mut BlockStreamer| -> usize {
            let start = copied();
            assert!(read_back_all_blocks(&be, model, block).unwrap() == packed, "a block read back wrong");
            copied() - start
        };
        let budget = be.vram_budget_bytes();

        let start = copied();
        let mut model = load("test.in_file_managed");
        let host = model.shared_host_weights().unwrap();
        // The load reads nothing, and the first pass reads each block once.
        assert_eq!((model.num_resident(), host.held_host_bytes(), copied() - start), (0, 0, 0));
        assert_eq!((pass(&mut model), model.num_resident()), (blocks * block, blocks));
        assert_eq!((pass(&mut model), host.held_host_bytes()), (0, 0));
        // It leaves the device and comes back from its checkpoint, each time.
        for _ in 0..2 {
            model.park_to_pinned_host().unwrap();
            assert_eq!((pass(&mut model), model.num_resident()), (blocks * block, blocks));
            assert_eq!(host.held_host_bytes(), 0);
        }

        // With no device memory to spare, what a pass needs beside the weights has it
        // stream some blocks: those are read once more, and stay on the host for the
        // passes that follow. The blocks that stay on the device are not read.
        be.set_budget_bytes(be.allocated_vram_bytes());
        let read = pass(&mut model);
        let streamed = blocks - model.num_resident();
        assert!(streamed > 0 && streamed < blocks, "{streamed} blocks streamed");
        assert_eq!((read, host.held_host_bytes()), (streamed * block, streamed * block));
        for _ in 0..3 {
            assert_eq!((pass(&mut model), blocks - model.num_resident()), (0, streamed));
        }
        // They come back to the device from those copies, and so does the model once it
        // has left: only the blocks the device held throughout are read again.
        be.set_budget_bytes(budget);
        assert_eq!((pass(&mut model), model.num_resident()), (0, blocks));
        assert_eq!(host.held_host_bytes(), streamed * block);
        model.park_to_pinned_host().unwrap();
        assert_eq!(pass(&mut model), (blocks - streamed) * block);
        assert_eq!(host.held_host_bytes(), streamed * block);
        drop((host, model));

        // First run in less than it needs, it keeps the copies of what it streams from
        // that pass on, and reads nothing for the passes that follow.
        be.set_budget_bytes(be.allocated_vram_bytes() + 4 * block);
        // Whether the file cache gives pages up at all: not every file system does when
        // asked, and not every system says which pages are on the disk.
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let gives_up = {
            let file_len = watch.mapped_addresses().len();
            std::fs::read(&ckpt).unwrap();
            FileCachePages::at(watch.mapped_addresses().start).release(&[0..file_len]);
            let gone = pages_in_file_cache(&ckpt).1.iter().all(|&cached| !cached);
            std::fs::read(&ckpt).unwrap();
            gone
        };
        let mut tight = load("test.in_file_managed.tight");
        let host = tight.shared_host_weights().unwrap();
        assert_eq!(pass(&mut tight), blocks * block);
        let whole = tight.num_resident();
        assert!(whole < blocks, "{whole} blocks held whole");
        assert_eq!(host.held_host_bytes(), (blocks - whole) * block);
        // The file cache has given up the blocks the host keeps copies of, and holds the
        // blocks the device holds whole, which come back from the file. It can hold a run
        // of pages as one unit, and keeps a unit that reaches past the end of a block.
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if gives_up {
            let (page, cached) = pages_in_file_cache(&ckpt);
            let unit = largest_file_cache_unit(page);
            for i in 0..blocks {
                let raw = watch.bytes(&format!("blk.{i}.raw")).unwrap();
                let start = raw.as_ptr() as usize - watch.mapped_addresses().start;
                let on_host = host.holds_range(i, 0, block);
                // The pages `margin` bytes or more inside the block; none when a unit is
                // as large as the block.
                let within = |margin: usize| {
                    let pages = (start + margin).div_ceil(page)..(start + block).saturating_sub(margin) / page;
                    cached.get(pages).unwrap_or(&[])
                };
                if on_host {
                    assert!(within(unit).iter().all(|&c| !c), "block {i}, copied to stay, is in the file cache");
                } else {
                    assert!(within(0).iter().all(|&c| c), "block {i}, which stays in the file, left the file cache");
                }
            }
        }
        assert_eq!((pass(&mut tight), pass(&mut tight)), (0, 0));
        drop((host, tight, watch));
        be.set_budget_bytes(budget);
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// The host copies of the blocks a model streams are page-locked at a pass only when the
    /// model has streamed a pass already since another model last ran on the device. A
    /// model that streams one pass and then waits for another keeps its copies pageable,
    /// however often that repeats and however long the host has held them: in a pass that
    /// asks for each block, when the model left the device meanwhile, in a context pass,
    /// and when its turn began in a context pass that found every block on the device.
    /// The second pass it streams in a row locks them, and they stay locked when the other
    /// model has run again.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn host_copies_are_page_locked_once_a_model_streams_again_before_another_runs() {
        use std::ffi::c_void;
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        be.require_host_grants();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        let (blocks, block) = (6usize, 16 << 20);
        let ckpt = make_temp_ckpt("streams_again", blocks, block, 0x2d);
        let other_ckpt = make_temp_ckpt("streams_again_other", 1, block, 0x2e);
        let load = |ckpt: &Path, key, blocks: usize| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, ckpt, key, &vec![block; blocks], 0, |st, i, sw| {
                    sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                    Ok(())
                },
            ).unwrap().1
        };
        let packed: Vec<Vec<u8>> = (0..blocks)
            .map(|i| (0..block).map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x2d).collect())
            .collect();
        let budget = be.vram_budget_bytes();

        // The other model is on the device whole. The model under test has room for five
        // of its six blocks beside it, less what a pass needs.
        let mut ctx = crate::ExecutionContext::new_lane(&be).unwrap();
        let mut other = load(&other_ckpt, "test.streams_again.other", 1);
        let other_runs = |other: &mut BlockStreamer| {
            read_back_all_blocks(&be, other, block).unwrap();
        };
        other_runs(&mut other);
        be.set_budget_bytes(be.allocated_vram_bytes() + 5 * block);
        let mut model = load(&ckpt, "test.streams_again", blocks);
        let host = model.shared_host_weights().unwrap();
        let pass = |model: &mut BlockStreamer| {
            assert!(read_back_all_blocks(&be, model, block).unwrap() == packed, "a block read back wrong");
        };
        // Whether the host holds a copy of every block the last pass streamed, and whether
        // each of those copies is page-locked.
        let streamed_copies = |model: &BlockStreamer| -> (bool, bool) {
            let streamed = model.num_resident()..blocks;
            assert!(!streamed.is_empty(), "no block is streamed");
            (
                streamed.clone().all(|i| host.holds_range(i, 0, block)),
                streamed.clone().all(|i| host.holds_range_registered(i, 0, block)),
            )
        };

        // One pass a turn, twice: the second finds the copies the first left.
        for _ in 0..2 {
            pass(&mut model);
            assert_eq!(streamed_copies(&model), (true, false));
            assert_eq!(host.registered_pinned_bytes(), 0);
            other_runs(&mut other);
        }
        // The same when the model left the device meanwhile.
        model.park_to_pinned_host().unwrap();
        pass(&mut model);
        assert_eq!(streamed_copies(&model), (true, false));
        assert_eq!(host.registered_pinned_bytes(), 0);
        other_runs(&mut other);

        // And in a context pass, which returns whether it found every block on the device.
        let mut back = PinnedHostBuffer::alloc(blocks * block).unwrap();
        let mut context_pass = |model: &BlockStreamer, ctx: &mut crate::ExecutionContext| -> bool {
            let guard = model.enter_context_pass(ctx, block).unwrap();
            let whole = guard.is_parallel_resident();
            let scratch = ctx.ws.ptr_offset(0);
            let dst = back.as_mut_slice().as_mut_ptr() as usize;
            model
                .run_all_in_context_pass(&guard, ctx, None, |i, ptr, be| {
                    let stream = be.compute_stream();
                    unsafe { dinkster_hal::d2d_copy_async(scratch, ptr, block, stream)? };
                    let copy = unsafe {
                        (be.hal_vtable().memcpy_d2h_async)(
                            (dst + i * block) as *mut c_void,
                            scratch as *const c_void,
                            block,
                            stream,
                        )
                    };
                    assert_eq!(copy, 0);
                    Ok(())
                })
                .unwrap();
            guard.finish_pass(ctx).unwrap();
            ctx.backend().sync_all().unwrap();
            for (i, want) in packed.iter().enumerate() {
                assert!(back.as_slice()[i * block..(i + 1) * block] == want[..], "block {i} read back wrong");
            }
            whole
        };
        assert!(!context_pass(&model, &mut ctx));
        assert_eq!(streamed_copies(&model), (true, false));
        assert_eq!(host.registered_pinned_bytes(), 0);

        // Given the whole device, the model begins its next turn with every block there.
        // With less again it streams, for the first time in that turn.
        model.park_to_pinned_host().unwrap();
        be.set_budget_bytes(budget);
        place(&mut model);
        assert_eq!(model.num_resident(), blocks);
        other_runs(&mut other);
        assert!(context_pass(&model, &mut ctx));
        be.set_budget_bytes(be.allocated_vram_bytes() - 2 * block);
        assert!(!context_pass(&model, &mut ctx));
        assert_eq!(streamed_copies(&model), (true, false));
        assert_eq!(host.registered_pinned_bytes(), 0);

        // The pass after it, with no other model between, locks the copies.
        assert!(!context_pass(&model, &mut ctx));
        assert_eq!(streamed_copies(&model), (true, true));
        let locked = host.registered_pinned_bytes();
        assert!(locked >= (blocks - model.num_resident()) * block);

        // Locked copies stay locked through the other model's turn and the next pass.
        other_runs(&mut other);
        assert_eq!(host.registered_pinned_bytes(), locked);
        pass(&mut model);
        assert!(host.registered_pinned_bytes() >= locked);

        drop(context_pass);
        drop((host, model, other, ctx));
        be.set_budget_bytes(budget);
        remove_ckpt(&ckpt);
        remove_ckpt(&other_ckpt);
    }

    /// A managed load lays its blocks out and reads none of their bytes, so nothing is
    /// read twice when another stage takes the device before the weights are used. The
    /// first pass places the weights and reads each byte of the checkpoint once, and the
    /// blocks are those a whole pack gives. A first pass that is cancelled reads nothing
    /// and leaves the weights unplaced for the next.
    ///
    /// A pack function that produces a block whatever is asked of it has done so by the
    /// time the load can tell. Its blocks go on the device as the load runs, each read
    /// once, as before; only when it also makes bytes on request in the block that shows
    /// this is what it produced unasked in that block produced a second time.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_managed_load_reads_its_checkpoint_when_the_weights_are_first_used() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        be.require_host_grants();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        const TENSOR: usize = (2 << 20) + 100;
        const BLOCKS: usize = 4;
        let dir = std::env::temp_dir().join(format!("dk_shared_host_test_{}_deferred", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        let names: Vec<String> =
            (0..BLOCKS).flat_map(|i| (0..4).map(move |k| format!("blk.{i}.t{k}"))).collect();
        let tensors: Vec<Vec<u8>> = (0..names.len())
            .map(|n| (0..TENSOR).map(|j| (j % 239) as u8 ^ (n as u8).wrapping_mul(29).wrapping_add(3)).collect())
            .collect();
        let entries: Vec<(&str, &str, &[usize], &[u8])> = names
            .iter()
            .zip(&tensors)
            .map(|(name, raw)| (name.as_str(), "U8", [TENSOR].as_slice(), raw.as_slice()))
            .collect();
        write_test_safetensors(&path, &entries);
        // Every block is a file tensor, two inverted ones, and a file tensor.
        let padded = TENSOR.next_multiple_of(256);
        let (len, offsets) = (4 * padded, vec![0, padded, 2 * padded, 3 * padded]);
        let packed: Vec<Vec<u8>> = (0..BLOCKS)
            .map(|i| {
                let mut block = vec![0u8; len];
                for k in 0..4 {
                    let raw = tensors[i * 4 + k].iter().map(|&b| if k == 1 || k == 2 { !b } else { b });
                    block[k * padded..k * padded + TENSOR].iter_mut().zip(raw).for_each(|(d, b)| *d = b);
                }
                block
            })
            .collect();
        fn invert(dst: &mut [u8], raw: &[u8]) {
            crate::par_copy_bytes(dst, raw);
            dst.iter_mut().for_each(|b| *b = !*b);
        }
        // The inverted tensors are made when asked for (`0`), in reservations the pack
        // function fills whatever is asked (`2`), or one of each, the one made on
        // request first (`1`).
        let load = |key: &str, unasked: usize| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, &path, key, &[len; BLOCKS], 0, move |st, i, sw| {
                    let raw = |k: usize| st.bytes(&format!("blk.{i}.t{k}"));
                    let mut at = vec![sw.push_aligned(raw(0)?)];
                    for (k, fills_unasked) in [(1, unasked == 2), (2, unasked >= 1)] {
                        let raw = raw(k)?;
                        at.push(if fills_unasked {
                            let (off, dst) = sw.alloc_aligned_slice(TENSOR);
                            invert(dst, raw);
                            off
                        } else {
                            sw.push_filled(TENSOR, |dst| {
                                invert(dst, raw);
                                Ok(())
                            })?
                        });
                    }
                    at.push(sw.push_aligned(raw(3)?));
                    Ok(at)
                },
            )
            .unwrap()
        };
        let watch = SafetensorsFile::open(&path).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let pass = |model: &mut BlockStreamer| -> usize {
            let start = copied();
            let read = read_back_all_blocks(&be, model, len).unwrap();
            assert!(read == packed, "a block read back wrong");
            copied() - start
        };
        let whole = BLOCKS * 4 * TENSOR;

        // Laid out only: nothing is read, placed or kept.
        let (specs, mut model) = load("test.deferred", 0);
        assert_eq!(specs, vec![offsets.clone(); BLOCKS]);
        assert!(model.is_parked());
        assert_eq!((copied(), model.mapped_vmm_bytes(), model.held_checkpoint_bytes()), (0, 0, 0));
        // A cancelled request does not read the weights it will not use.
        be.trip_cancel();
        assert!(model.begin_pass().is_err());
        be.clear_cancel();
        assert!(model.is_parked());
        assert_eq!((copied(), model.mapped_vmm_bytes()), (0, 0));

        // A pack function that fills its reservations unasked loads as it is built, and
        // takes the device first here. Each of its bytes is read once.
        let (specs, mut unasked) = load("test.deferred.unasked", 2);
        assert_eq!(specs, vec![offsets.clone(); BLOCKS]);
        assert_eq!((copied(), unasked.num_resident()), (whole, BLOCKS));
        assert_eq!(pass(&mut unasked), 0);
        drop(unasked);

        // The first pass of the model that was laid out reads the checkpoint once.
        assert_eq!((pass(&mut model), model.num_resident()), (whole, BLOCKS));
        assert_eq!(pass(&mut model), 0);
        drop(model);

        // One reservation made on request before one filled unasked: the block that shows
        // it is packed a second time for the first of them, and reads its other again.
        let start = copied();
        let (specs, mut mixed) = load("test.deferred.mixed", 1);
        assert_eq!(specs, vec![offsets.clone(); BLOCKS]);
        assert_eq!((copied() - start, mixed.num_resident()), (whole + TENSOR, BLOCKS));
        assert_eq!(pass(&mut mixed), 0);
        drop((mixed, watch));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A managed load that was to leave device memory free for its workspace leaves it
    /// once. Weights placed before a workspace is mapped leave it that room. Weights first
    /// used in a pass on an execution context, which maps its workspace before they are
    /// placed, take everything beside it, then and when they next come back to the
    /// device. That first pass reads the checkpoint once.
    #[test]
    fn a_managed_load_first_used_in_a_context_pass_takes_the_room_beside_its_workspace() {
        use std::ffi::c_void;
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        be.require_host_grants();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        let (mib, blocks) = (1usize << 20, 6usize);
        let (len, workspace) = (32 * mib, 64 * mib);
        let ckpt = make_temp_ckpt("context_pass", blocks, len, 0x5c);
        let mut ctx = crate::ExecutionContext::new_lane(&be).unwrap();
        let (base, budget) = (be.allocated_vram_bytes(), be.vram_budget_bytes());
        // What the driver's context has grown by, which the device's ledger counts with
        // what is mapped. It grows at the first pass a process runs.
        let grown = be.context_growth_bytes();
        let weights = blocks * len;
        let load = |key| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, &ckpt, key, &vec![len; blocks], workspace, |st, i, sw| {
                    sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                    Ok(())
                },
            ).unwrap().1
        };
        // Room for the weights and half of what the load is to leave free. Weights placed
        // before a workspace is mapped leave it all of that.
        be.set_budget_bytes(base + weights + workspace / 2);
        let mut early = load("test.context_pass.early");
        place(&mut early);
        assert!(early.num_resident() < blocks && be.free_device_bytes() >= workspace);
        drop(early);
        // The same and room for the workspace.
        be.set_budget_bytes(base + weights + workspace + workspace / 2);
        let mut model = load("test.context_pass");
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        assert_eq!((copied(), model.mapped_vmm_bytes(), model.is_parked()), (0, 0, true));
        let packed: Vec<u8> = (0..blocks)
            .flat_map(|i| (0..len).map(move |j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x5c))
            .collect();
        let mut back = PinnedHostBuffer::alloc(blocks * len).unwrap();
        // Runs a pass that reads every block back through the workspace. Returns the
        // checkpoint bytes read and whether the pass found every block on the device.
        let mut pass = |model: &BlockStreamer, ctx: &mut crate::ExecutionContext| -> (usize, bool) {
            let start = copied();
            let guard = model.enter_context_pass(ctx, workspace).unwrap();
            let whole = guard.is_parallel_resident();
            let scratch = ctx.ws.ptr_offset(0);
            let dst = back.as_mut_slice().as_mut_ptr() as usize;
            model
                .run_all_in_context_pass(&guard, ctx, None, |i, ptr, be| {
                    let stream = be.compute_stream();
                    unsafe { dinkster_hal::d2d_copy_async(scratch, ptr, len, stream)? };
                    let copy = unsafe {
                        (be.hal_vtable().memcpy_d2h_async)(
                            (dst + i * len) as *mut c_void,
                            scratch as *const c_void,
                            len,
                            stream,
                        )
                    };
                    assert_eq!(copy, 0);
                    Ok(())
                })
                .unwrap();
            guard.finish_pass(ctx).unwrap();
            ctx.backend().sync_all().unwrap();
            assert!(back.as_slice()[..blocks * len] == packed[..], "a block read back wrong");
            (copied() - start, whole)
        };
        // The weights mapped, the workspace mapped, and all the device holds beyond what
        // it held before and what the driver's context has grown by since.
        let held = |model: &BlockStreamer, ctx: &crate::ExecutionContext| {
            let mapped = be.allocated_vram_bytes() + grown - base - be.context_growth_bytes();
            (model.mapped_vmm_bytes(), ctx.ws.mapped_bytes(), mapped)
        };
        assert_eq!(pass(&model, &mut ctx), (weights, false));
        assert_eq!(held(&model, &ctx), (weights, workspace, weights + workspace));
        assert_eq!(pass(&model, &mut ctx), (0, true));
        drop(pass);
        model.park_to_pinned_host().unwrap();
        model.resume_from_pinned_host(0).unwrap();
        assert_eq!(model.num_resident(), blocks);
        assert_eq!(held(&model, &ctx), (weights, workspace, weights + workspace));
        drop((model, watch, ctx));
        be.set_budget_bytes(budget);
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A model placed for a pass on an execution context is read as the pass asks for its
    /// blocks: when a block's work is queued the checkpoint has given that block and the
    /// ones before it, and of the ones after at most the next, which is read into a host
    /// buffer meanwhile where a pass reads one block ahead. No block counts as resident
    /// until the pass has asked for the last. A pass that is cancelled leaves the blocks
    /// it did not reach to the next pass, the one read ahead among them, which reads those
    /// and no others, and a pass that asks for each block itself reads them the same way.
    /// A model taken off the device, or
    /// asked for memory, with blocks still to read leaves whole and is copied nowhere;
    /// the pass after that reads every block again. Every pass finds the bytes of the
    /// checkpoint in every block, also where part of each block is streamed, and in
    /// whatever order it asks for the blocks. A block is read ahead only while the pool
    /// has room for a second staging buffer, and no buffer outlasts the pass, however it
    /// ended. When the system has no memory for a buffer to read ahead into, the pass
    /// reads on through one buffer; a read or a wait for the device that fails stops it.
    /// Blocks of several sizes are read through two buffers made for the largest.
    /// The pass of a rank that others wait for in kernels reads every block before its
    /// first.
    #[cfg(any(target_os = "linux", windows))]
    #[test]
    fn a_pass_reads_the_blocks_of_a_model_placed_for_it_as_it_asks_for_them() {
        use std::ffi::c_void;
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        be.require_host_grants();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        let (mib, blocks) = (1usize << 20, 6usize);
        let (len, workspace) = (32 * mib, 64 * mib);
        let ckpt = make_temp_ckpt("first_pass", blocks, len, 0x3b);
        let mut ctx = crate::ExecutionContext::new_lane(&be).unwrap();
        let (base, budget) = (be.allocated_vram_bytes(), be.vram_budget_bytes());
        let weights = blocks * len;
        let load = |key| {
            BlockStreamer::build_streaming_from_checkpoint(
                &be, &ckpt, key, &vec![len; blocks], workspace, |st, i, sw| {
                    sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                    Ok(())
                },
            ).unwrap().1
        };
        be.set_budget_bytes(base + weights + 2 * workspace);
        let mut model = load("test.first_pass");
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let packed: Vec<u8> = (0..blocks)
            .flat_map(|i| (0..len).map(move |j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x3b))
            .collect();
        let back = std::cell::RefCell::new(PinnedHostBuffer::alloc(blocks * len).unwrap());
        // Runs a pass that reads every block back through the workspace, and calls
        // `queued` as each block's work is queued. Returns whether the pass found every
        // block on the device, once the blocks read back hold the checkpoint's bytes.
        let pass = |model: &BlockStreamer,
                    ctx: &mut crate::ExecutionContext,
                    queued: &mut dyn FnMut(usize)|
         -> Result<bool> {
            let mut back = back.borrow_mut();
            back.as_mut_slice().fill(0);
            let guard = model.enter_context_pass(ctx, workspace)?;
            let whole = guard.is_parallel_resident();
            let scratch = ctx.ws.ptr_offset(0);
            let dst = back.as_mut_slice().as_mut_ptr() as usize;
            model.run_all_in_context_pass(&guard, ctx, None, |i, ptr, be| {
                queued(i);
                let stream = be.compute_stream();
                unsafe { dinkster_hal::d2d_copy_async(scratch, ptr, len, stream)? };
                let copy = unsafe {
                    (be.hal_vtable().memcpy_d2h_async)(
                        (dst + i * len) as *mut c_void,
                        scratch as *const c_void,
                        len,
                        stream,
                    )
                };
                assert_eq!(copy, 0);
                Ok(())
            })?;
            guard.finish_pass(ctx)?;
            ctx.backend().sync_all()?;
            assert!(back.as_slice()[..blocks * len] == packed[..], "a block read back wrong");
            Ok(whole)
        };
        // A pass that is cancelled as the work of block `at` is queued.
        let cancelled_at = |model: &BlockStreamer, ctx: &mut crate::ExecutionContext, at: usize| {
            let stopped = pass(model, ctx, &mut |i| {
                if i == at {
                    be.trip_cancel();
                }
            });
            be.clear_cancel();
            assert!(stopped.is_err());
            ctx.backend().sync_all().unwrap();
        };
        let resident = |model: &BlockStreamer| {
            let ptrs = (0..blocks).filter(|&i| model.resident_block_ptr(i).is_some()).count();
            (model.num_resident(), ptrs, model.is_parked())
        };
        // The blocks read beyond those a pass has asked for: the next one, where a pass
        // reads one block ahead. A pass that stops drops it, and the next reads it again.
        let ahead = usize::from(!cfg!(windows));
        // Whether, as each block's work was queued, the checkpoint had given the blocks
        // of `asked` and at most the one read ahead.
        let given = |seen: &[usize], asked: &[usize]| {
            seen.len() == asked.len()
                && seen.iter().zip(asked).all(|(&bytes, &blocks)| {
                    (blocks * len..=(blocks + ahead) * len).contains(&bytes)
                })
        };

        // Each block is read when it is asked for, and all are resident after the last.
        let pool = HostRamPool::global();
        let host_held = pool.held_bytes();
        pool.reset_stats();
        let mut seen = Vec::new();
        let whole = pass(&model, &mut ctx, &mut |_| seen.push((copied(), resident(&model)))).unwrap();
        let most = pool.stats().peak_held_host_bytes - host_held;
        assert!(
            (1 + ahead) * len <= most && most < (2 + ahead) * len,
            "{most} bytes held for the staging buffers of {len}"
        );
        assert_eq!(pool.held_bytes(), host_held);
        let (read, held): (Vec<_>, Vec<_>) = seen.into_iter().unzip();
        let mut expected = vec![(0, 0, false); blocks - 1];
        expected.push((blocks, blocks, false));
        assert_eq!((whole, held, read[blocks - 1]), (false, expected, weights));
        assert!(given(&read, &[1, 2, 3, 4, 5, 6]), "{read:?}");
        assert_eq!((model.mapped_vmm_bytes(), model.held_checkpoint_bytes()), (weights, 0));
        assert_eq!((pass(&model, &mut ctx, &mut |_| ()).unwrap(), copied()), (true, weights));

        // Cancelled at the third block: three are read, none is resident, and the next
        // pass reads the other three.
        model.park_to_pinned_host().unwrap();
        let start = copied();
        cancelled_at(&model, &mut ctx, 2);
        assert_eq!((copied() - start, resident(&model)), ((3 + ahead) * len, (0, 0, false)));
        assert_eq!(pool.held_bytes(), host_held);
        let mut seen = Vec::new();
        assert!(!pass(&model, &mut ctx, &mut |_| seen.push(copied() - start)).unwrap());
        let before = 3 + ahead;
        assert!(given(&seen[..3], &[before; 3]) && given(&seen[3..], &[before + 1, before + 2, before + 3]), "{seen:?}");
        assert_eq!((seen[2], copied() - start, resident(&model)), (before * len, weights + ahead * len, (blocks, blocks, false)));

        // A rank that others wait for in kernels has read every block, and let go of the
        // buffers it read them through, before it asks for the first: a buffer it let go
        // of later could wait for a peer that waits for the rank.
        model.park_to_pinned_host().unwrap();
        let start = copied();
        {
            use dinkster_hal::multigpu::{MultiGpuCommClique, RankPassGuard, RankRendezvous};
            let clique = MultiGpuCommClique::new(vec![be.clone()], 1 << 10, 1 << 20).unwrap();
            let meet = RankRendezvous::new(1);
            let held = pool.held_bytes();
            let rank = RankPassGuard::new(&clique, &meet, 0);
            let mut seen = Vec::new();
            let whole = pass(&model, &mut ctx, &mut |_| seen.push((copied() - start, pool.held_bytes())));
            rank.finish();
            assert_eq!((whole.unwrap(), seen), (false, vec![(weights, held); blocks]));
        }
        assert_eq!((resident(&model), pool.held_bytes()), ((blocks, blocks, false), host_held));

        // With room in the pool for less than a second staging buffer, no block is read
        // ahead, and one buffer is held at a time.
        model.park_to_pinned_host().unwrap();
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + pool.required_bytes() + len - 1));
        let start = copied();
        pool.reset_stats();
        let mut seen = Vec::new();
        assert!(!pass(&model, &mut ctx, &mut |_| seen.push((copied() - start) / len)).unwrap());
        let most = pool.stats().peak_held_host_bytes - host_held;
        assert!(most < 2 * len, "{most} bytes held where one staging buffer of {len} fits");
        assert_eq!(seen, vec![1, 2, 3, 4, 5, 6]);
        pool.set_explicit_cap_bytes(None);

        // With no memory for a buffer to read ahead into when it is to be made, the first
        // or the second, the pass lets go of the one it has and reads the blocks still to
        // read through one ordinary buffer: one buffer is held at a time, and each block
        // is read once.
        for given in [0, 1] {
            model.park_to_pinned_host().unwrap();
            let start = copied();
            pool.reset_stats();
            PAGE_LOCKED_STAGING_LEFT.store(given, Ordering::Relaxed);
            let whole = pass(&model, &mut ctx, &mut |_| ());
            let left = PAGE_LOCKED_STAGING_LEFT.swap(usize::MAX, Ordering::Relaxed);
            assert!(!whole.unwrap() && (ahead == 0 || left == 0), "{left} of {given} buffers left");
            let most = pool.stats().peak_held_host_bytes - host_held;
            assert!(most < 2 * len, "{most} bytes held with {given} buffers to read ahead into");
            assert_eq!((copied() - start, resident(&model)), (weights, (blocks, blocks, false)));
            assert_eq!(pool.held_bytes(), host_held);
        }
        // Nothing else that fails is passed over so, though the read after it would
        // succeed: not a failed read into a buffer that was made, and not a failed wait
        // for the device to read the buffers the pass lets go of. The next pass reads
        // what the stopped one left.
        if ahead == 1 {
            let failed = |pass: Result<bool>| format!("{:#}", pass.unwrap_err());
            model.park_to_pinned_host().unwrap();
            let start = copied();
            PAGE_LOCKED_READ_FAILS.store(true, Ordering::Relaxed);
            let stopped = failed(pass(&model, &mut ctx, &mut |_| ()));
            assert!(stopped.contains("failed for a test") && !PAGE_LOCKED_READ_FAILS.load(Ordering::Relaxed), "{stopped}");
            ctx.backend().sync_all().unwrap();
            assert!(!pass(&model, &mut ctx, &mut |_| ()).unwrap());
            assert_eq!((copied() - start, resident(&model)), (weights, (blocks, blocks, false)));
            model.park_to_pinned_host().unwrap();
            PAGE_LOCKED_STAGING_LEFT.store(0, Ordering::Relaxed);
            crate::weight_arena::DEVICE_WAIT_FAILS.store(true, Ordering::Relaxed);
            let stopped = failed(pass(&model, &mut ctx, &mut |_| ()));
            PAGE_LOCKED_STAGING_LEFT.store(usize::MAX, Ordering::Relaxed);
            assert!(stopped.contains("wait for the device failed for a test"), "{stopped}");
            ctx.backend().sync_all().unwrap();
            assert!(!pass(&model, &mut ctx, &mut |_| ()).unwrap());
            assert_eq!((resident(&model), pool.held_bytes()), ((blocks, blocks, false), host_held));
        }

        // Cancelled at the first block: a pass that asks for each block itself reads the rest.
        model.park_to_pinned_host().unwrap();
        let start = copied();
        cancelled_at(&model, &mut ctx, 0);
        assert_eq!((copied() - start, resident(&model)), ((1 + ahead) * len, (0, 0, false)));
        let read = read_back_all_blocks(&be, &mut model, len).unwrap();
        assert!(read.concat() == packed, "a block read back wrong");
        assert_eq!((copied() - start, resident(&model)), (weights + ahead * len, (blocks, blocks, false)));

        // Taken off the device with blocks still to read: nothing is copied to the host.
        model.park_to_pinned_host().unwrap();
        cancelled_at(&model, &mut ctx, 1);
        model.park_to_pinned_host().unwrap();
        assert_eq!((model.mapped_vmm_bytes(), model.held_checkpoint_bytes(), resident(&model)), (0, 0, (0, 0, true)));
        let start = copied();
        assert!(!pass(&model, &mut ctx, &mut |_| ()).unwrap());
        assert_eq!((copied() - start, resident(&model)), (weights, (blocks, blocks, false)));

        // Asked for memory with blocks still to read: the model leaves whole.
        model.park_to_pinned_host().unwrap();
        cancelled_at(&model, &mut ctx, 3);
        assert_eq!(model.mapped_vmm_bytes(), weights);
        be.reclaim_vram_to_run(weights + workspace);
        assert_eq!((model.mapped_vmm_bytes(), model.held_checkpoint_bytes(), resident(&model)), (0, 0, (0, 0, true)));
        let start = copied();
        assert!(!pass(&model, &mut ctx, &mut |_| ()).unwrap());
        assert_eq!((copied() - start, resident(&model)), (weights, (blocks, blocks, false)));

        // It leaves whole also when none of its blocks was read and one block's memory
        // more than is free is asked for, as a model does whose blocks the device alone
        // holds.
        model.park_to_pinned_host().unwrap();
        let start = copied();
        drop(model.begin_pass().unwrap());
        assert_eq!((copied() - start, model.mapped_vmm_bytes(), resident(&model)), (0, weights, (0, 0, false)));
        be.reclaim_vram_to_run(be.free_device_bytes() + len);
        assert_eq!((model.mapped_vmm_bytes(), model.held_checkpoint_bytes(), resident(&model)), (0, 0, (0, 0, true)));

        // Held whole for code that reads the blocks where they are: the blocks still to
        // read are read first.
        cancelled_at(&model, &mut ctx, 1);
        let start = copied();
        let held = model.hold_resident().unwrap();
        assert_eq!((copied() - start, resident(&model)), (4 * len, (blocks, blocks, false)));
        for i in 0..blocks {
            let mut bytes = vec![0u8; len];
            unsafe { be.d2h_copy_sync(&mut bytes, model.resident_block_ptr(i).unwrap()).unwrap() };
            assert!(bytes == packed[i * len..(i + 1) * len], "block {i} was held unread");
        }
        drop(held);

        // A pass that is called back for each block, over one window or two, places a
        // model it finds off the device the same way.
        let called_back = |model: &mut BlockStreamer,
                           windows: usize,
                           queued: &mut dyn FnMut(usize)|
         -> Result<()> {
            let mut back = back.borrow_mut();
            back.as_mut_slice().fill(0);
            let dst = back.as_mut_slice().as_mut_ptr() as usize;
            model.run_windows(&vec![None; windows], |window, i, ptr, be| {
                if window == 0 {
                    queued(i);
                }
                let copy = unsafe {
                    (be.hal_vtable().memcpy_d2h_async)(
                        (dst + i * len) as *mut c_void,
                        ptr,
                        len,
                        be.compute_stream(),
                    )
                };
                assert_eq!(copy, 0);
                Ok(())
            })?;
            be.sync_all()?;
            assert!(back.as_slice()[..blocks * len] == packed[..], "a block read back wrong");
            Ok(())
        };
        for windows in [1, 2] {
            model.park_to_pinned_host().unwrap();
            let start = copied();
            let mut seen = Vec::new();
            called_back(&mut model, windows, &mut |_| seen.push(copied() - start)).unwrap();
            assert!(given(&seen, &[1, 2, 3, 4, 5, 6]), "{seen:?}");
            assert_eq!((seen[blocks - 1], resident(&model)), (weights, (blocks, blocks, false)));
            assert!(!model.streams_weights());
            called_back(&mut model, windows, &mut |_| ()).unwrap();
            assert_eq!(copied() - start, weights);

            // Cancelled at the second block: the next pass reads the other four.
            model.park_to_pinned_host().unwrap();
            let start = copied();
            let stopped = called_back(&mut model, windows, &mut |i| {
                if i == 1 {
                    be.trip_cancel();
                }
            });
            be.clear_cancel();
            assert!(stopped.is_err());
            be.sync_all().unwrap();
            assert_eq!((copied() - start, resident(&model)), ((2 + ahead) * len, (0, 0, false)));
            assert!(!model.streams_weights());
            let mut seen = Vec::new();
            called_back(&mut model, windows, &mut |_| seen.push(copied() - start)).unwrap();
            let before = 2 + ahead;
            assert!(given(&seen[..2], &[before; 2]), "{seen:?}");
            assert!(given(&seen[2..], &[before + 1, before + 2, before + 3, before + 4]), "{seen:?}");
            assert_eq!((seen[blocks - 1], resident(&model)), (weights + ahead * len, (blocks, blocks, false)));
        }

        // So does a pass that asks for each block itself.
        model.park_to_pinned_host().unwrap();
        let start = copied();
        let mut asked = model.begin_pass().unwrap();
        let seen: Vec<usize> = (0..blocks)
            .map(|i| {
                asked.block(i).unwrap();
                copied() - start
            })
            .collect();
        asked.finish().unwrap();
        be.sync_all().unwrap();
        assert!(given(&seen, &[1, 2, 3, 4, 5, 6]), "{seen:?}");
        assert_eq!((seen[blocks - 1], resident(&model)), (weights, (blocks, blocks, false)));
        assert!(read_back_all_blocks(&be, &mut model, len).unwrap().concat() == packed);
        assert_eq!(copied() - start, weights);

        // Asked for in another order, each block is read when it is asked for: the block
        // read ahead is dropped whenever another one is asked for first.
        model.park_to_pinned_host().unwrap();
        let start = copied();
        let mut asked = model.begin_pass().unwrap();
        for i in [0, 3, 1, 2, 5, 4] {
            asked.block(i).unwrap();
        }
        asked.finish().unwrap();
        be.sync_all().unwrap();
        assert_eq!((copied() - start, resident(&model)), (weights + 3 * ahead * len, (blocks, blocks, false)));
        assert!(read_back_all_blocks(&be, &mut model, len).unwrap().concat() == packed);
        assert_eq!(pool.held_bytes(), host_held);
        drop(model);

        // With room for four of the six blocks beside the workspace, part of the model is
        // streamed in every pass. The resident parts are read as the first pass asks.
        be.set_budget_bytes(base + 4 * len + workspace);
        let model = load("test.first_pass.streamed");
        let start = copied();
        let mut seen = Vec::new();
        assert!(!pass(&model, &mut ctx, &mut |_| seen.push(copied() - start)).unwrap());
        assert!(seen[0] < 3 * len, "{} MiB were read before the first block ran", seen[0] / mib);
        assert!(model.num_resident() < blocks);
        assert!(!pass(&model, &mut ctx, &mut |_| ()).unwrap());
        drop(model);

        // Blocks of several sizes: where a pass reads ahead, both buffers are made for
        // the largest block, and every block is read through them.
        be.set_budget_bytes(base + weights + 2 * workspace);
        let sizes = [len / 2, len, len / 4, len, len / 2, len];
        let mut model = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.first_pass.sizes", &sizes, workspace, move |st, i, sw| {
                sw.push_aligned(&st.bytes(&format!("blk.{i}.raw"))?[..sizes[i]]);
                Ok(())
            },
        ).unwrap().1;
        let host_held = pool.held_bytes();
        pool.reset_stats();
        let mut asked = model.begin_pass().unwrap();
        for (i, &size) in sizes.iter().enumerate() {
            let mut bytes = vec![0u8; size];
            unsafe { be.d2h_copy_sync(&mut bytes, asked.block(i).unwrap()).unwrap() };
            assert!(bytes == packed[i * len..i * len + size], "block {i} read back wrong");
        }
        asked.finish().unwrap();
        be.sync_all().unwrap();
        let most = pool.stats().peak_held_host_bytes - host_held;
        assert!(
            (1 + ahead) * len <= most && most < (2 + ahead) * len,
            "{most} bytes held for the staging buffers of {len}"
        );
        assert_eq!((pool.held_bytes(), resident(&model).0), (host_held, blocks));
        drop((model, watch, ctx));
        be.set_budget_bytes(budget);
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A model that returns to the device from its checkpoint reads the next block while
    /// the device copies the current one, through a second staging buffer, only while the
    /// pool has room for that buffer. With less room it holds one staging buffer at a time,
    /// as it does from the block on for which the system has no memory for one of the two.
    /// Either way every block is on the device as the checkpoint has it, read once. A read
    /// or a wait for the device that fails stops the return, and the next one succeeds.
    #[cfg(not(windows))]
    #[test]
    fn a_model_returning_from_its_checkpoint_reads_ahead_only_while_the_pool_has_room() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        be.require_host_grants();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        let (blocks, len) = (4usize, 16usize << 20);
        let ckpt = make_temp_ckpt("read_ahead_room", blocks, len, 0x47);
        let mut model = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.read_ahead_room", &vec![len; blocks], 0, |st, i, sw| {
                sw.push_aligned(st.bytes(&format!("blk.{i}.raw"))?);
                Ok(())
            },
        ).unwrap().1;
        let host = model.shared_host_weights().unwrap();
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let packed: Vec<Vec<u8>> = (0..blocks)
            .map(|i| (0..len).map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x47).collect())
            .collect();
        place(&mut model);
        // Takes the model off the device and brings it back. Returns the checkpoint bytes
        // read and the most host memory held at once beyond what was held before.
        let comes_back = |model: &mut BlockStreamer| -> (usize, usize) {
            model.park_to_pinned_host().unwrap();
            let (read, held) = (copied(), pool.held_bytes());
            pool.reset_stats();
            place(model);
            let most = pool.stats().peak_held_host_bytes - held;
            assert_eq!((model.num_resident(), host.held_host_bytes()), (blocks, 0));
            assert!(read_back_all_blocks(&be, model, len).unwrap() == packed, "a block read back wrong");
            (copied() - read, most)
        };
        let (read, most) = comes_back(&mut model);
        assert_eq!(read, blocks * len);
        assert!(most >= 2 * len, "{most} bytes held for two staging buffers of {len}");
        // Room for less than one buffer more.
        model.park_to_pinned_host().unwrap();
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + pool.required_bytes() + len - 1));
        let (read, most) = comes_back(&mut model);
        assert_eq!(read, blocks * len);
        assert!(most < 2 * len, "{most} bytes held where one staging buffer of {len} fits");
        pool.set_explicit_cap_bytes(None);
        // With no memory for the first or the second of the two buffers when it is to be
        // made, the blocks from that one on are read through one ordinary buffer, once
        // the device has read the buffer that was made and it is let go of.
        for given in [0, 1] {
            PAGE_LOCKED_STAGING_LEFT.store(given, Ordering::Relaxed);
            let (read, most) = comes_back(&mut model);
            let left = PAGE_LOCKED_STAGING_LEFT.swap(usize::MAX, Ordering::Relaxed);
            assert_eq!((read, left), (blocks * len, 0), "with {given} buffers");
            assert!(most < 2 * len, "{most} bytes held with {given} of two staging buffers");
        }
        // Nothing else that fails is passed over so, though the read after it would
        // succeed: not a failed read into a buffer that was made, and not a failed wait
        // for the device. The model stays off the device and comes back the next time.
        let fails = |model: &mut BlockStreamer| {
            model.park_to_pinned_host().unwrap();
            let failed = format!("{:#}", model.resume_from_pinned_host(0).unwrap_err());
            assert_eq!((model.is_parked(), model.num_resident()), (true, 0), "{failed}");
            failed
        };
        PAGE_LOCKED_READ_FAILS.store(true, Ordering::Relaxed);
        let failed = fails(&mut model);
        assert!(failed.contains("failed for a test") && !PAGE_LOCKED_READ_FAILS.load(Ordering::Relaxed), "{failed}");
        PAGE_LOCKED_STAGING_LEFT.store(0, Ordering::Relaxed);
        crate::weight_arena::DEVICE_WAIT_FAILS.store(true, Ordering::Relaxed);
        let failed = fails(&mut model);
        PAGE_LOCKED_STAGING_LEFT.store(usize::MAX, Ordering::Relaxed);
        assert!(failed.contains("wait for the device failed for a test"), "{failed}");
        assert_eq!(comes_back(&mut model).0, blocks * len);
        drop((model, host, watch));
        remove_ckpt(&ckpt);
    }

    /// A model that was left in its checkpoint while the device held it whole, and is then
    /// given less device memory than its largest block, is read one operation at a time.
    /// The first pass reads each block from the checkpoint once, and the blocks stay on
    /// the host: the passes that follow read nothing from the checkpoint.
    #[test]
    fn a_model_left_in_its_checkpoint_is_read_once_more_when_it_is_paged_by_operation() {
        use std::ffi::c_void;
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let (mib, head, blocks) = (1usize << 20, 4096usize, 4usize);
        let ops: Vec<(usize, usize)> = [24usize, 10, 40, 16]
            .iter()
            .scan(head, |at, m| {
                let start = *at;
                *at += m * mib;
                Some((start, m * mib))
            })
            .collect();
        let len = head + 90 * mib;
        let ckpt = make_temp_ckpt("in_file_by_op", blocks, len, 0x33);
        be.require_host_grants();
        let pool = HostRamPool::global();
        pool.set_explicit_cap_bytes(None);
        let _fast = OnFastStorage::new();
        let (base, budget) = (be.allocated_vram_bytes(), be.vram_budget_bytes());
        let pack_ops = ops.clone();
        let mut model = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.in_file_by_op", &vec![len; blocks], 0, move |st, i, sw| {
                let bytes = st.bytes(&format!("blk.{i}.raw"))?;
                sw.push_aligned(&bytes[..head]);
                for &(start, n) in &pack_ops {
                    let at = sw.push_aligned(&bytes[start..start + n]);
                    sw.note_op(at, at + n);
                }
                Ok(())
            },
        ).unwrap().1;
        let host = model.shared_host_weights().unwrap();
        place(&mut model);
        assert_eq!((model.num_resident(), host.held_host_bytes()), (blocks, 0));
        let watch = SafetensorsFile::open(&ckpt).unwrap();
        let copied = || watch.reader_copied_bytes() as usize;
        let packed: Vec<Vec<u8>> = (0..blocks)
            .map(|i| (0..len).map(|j| ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x33).collect())
            .collect();
        let mut back: Vec<PinnedHostBuffer> =
            (0..blocks).map(|_| PinnedHostBuffer::alloc(len).unwrap()).collect();
        // Runs a pass that reads the head and each operation of every block once the
        // operation is announced. Returns the checkpoint bytes read.
        let mut pass = |model: &mut BlockStreamer| -> usize {
            let start = copied();
            let dst: Vec<usize> =
                back.iter_mut().map(|b| b.as_mut_slice().as_mut_ptr() as usize).collect();
            model
                .run_all(None, |i, ptr, be| {
                    let stream = be.compute_stream();
                    let copy = |at: usize, n: usize| unsafe {
                        (be.hal_vtable().memcpy_d2h_async)(
                            (dst[i] + at) as *mut c_void,
                            (ptr as *const u8).add(at) as *const c_void,
                            n,
                            stream,
                        )
                    };
                    assert_eq!(copy(0, head), 0);
                    for &(at, n) in &ops {
                        crate::weights_in_use(unsafe { (ptr as *const u8).add(at) } as *const c_void, stream)?;
                        assert_eq!(copy(at, n), 0);
                    }
                    Ok(())
                })
                .unwrap();
            be.sync_all().unwrap();
            for (i, b) in back.iter().enumerate() {
                assert!(b.as_slice()[..len] == packed[i][..], "block {i} read back wrong");
            }
            copied() - start
        };
        assert_eq!(pass(&mut model), 0);

        // Room for the heads and a ring of 60 MiB: less than a block, more than an operation.
        be.set_budget_bytes(base + 60 * mib + blocks * be.vmm_granularity());
        let first = pass(&mut model);
        assert!(first > 0 && first <= blocks * len, "{first} bytes read for the first pass");
        assert!(host.held_host_bytes() >= blocks * len);
        for _ in 0..3 {
            assert_eq!(pass(&mut model), 0);
        }
        drop(pass);
        drop((host, model, watch));
        be.set_budget_bytes(budget);
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A model on a backend with no budget set comes back to the device from its
    /// checkpoint. Without room for host copies its blocks pass through one buffer, one
    /// after another, and none is kept; with room they are all read into copies that stay.
    #[test]
    fn blocks_coming_back_to_the_device_are_copied_to_the_host_only_while_the_pool_has_room() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let (blocks, block) = (8usize, 4 << 20);
        let ckpt = make_temp_ckpt("coming_back", blocks, block, 0x53);
        let pool = HostRamPool::global();
        // A cap of nothing is no cap.
        let no_room = || pool.set_explicit_cap_bytes(Some(pool.held_bytes() + 4096));
        no_room();
        let (_, mut model) = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.coming_back", &vec![block; blocks], 0, |st, i, sw| {
                push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                Ok(())
            },
        ).unwrap();
        let host = model.shared_host_weights().unwrap();
        assert_eq!((model.num_resident(), host.held_host_bytes()), (blocks, 0));
        let reference = read_back_all_blocks(&be, &mut model, block).unwrap();
        assert_eq!(reference[blocks - 1][251], (7u8.wrapping_mul(37)) ^ 0x53);

        // It leaves the device with no copy to keep, and comes back through one buffer.
        model.park_to_pinned_host().unwrap();
        assert_eq!(host.held_host_bytes(), 0);
        no_room();
        pool.reset_stats();
        let held = pool.held_bytes();
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        let peak = pool.stats().peak_held_host_bytes - held;
        assert!(peak <= 2 * block, "{peak} bytes were held on the host for blocks of {block}");
        assert_eq!((model.num_resident(), host.held_host_bytes()), (blocks, 0));

        // With room for them, the copies are made and stay.
        model.park_to_pinned_host().unwrap();
        assert_eq!(host.held_host_bytes(), 0);
        pool.set_explicit_cap_bytes(None);
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        assert_eq!((model.num_resident(), host.held_host_bytes()), (blocks, blocks * block));
        drop((host, model));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A model on a backend with a budget holds its blocks on the device and no copy of
    /// them on the host. Asked for part of its device memory, it gives that much back and
    /// keeps its other blocks where they are, so only the blocks that left are read from
    /// the checkpoint again.
    #[test]
    fn a_model_with_no_host_copies_gives_back_only_the_device_memory_asked_for() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        // Blocks large enough that the ring a streamed block passes through leaves room
        // for others to stay.
        let (blocks, block) = (8usize, 40 << 20);
        let ckpt = make_temp_ckpt("gives_back_part", blocks, block, 0x61);
        be.require_host_grants();
        let pool = HostRamPool::global();
        // Room for the buffer a block is packed in, and for no copy.
        pool.set_explicit_cap_bytes(Some(pool.held_bytes() + block));
        let (_, mut model) = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.gives_back_part", &vec![block; blocks], 0, |st, i, sw| {
                push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                Ok(())
            },
        ).unwrap();
        let host = model.shared_host_weights().unwrap();
        place(&mut model);
        assert_eq!((model.num_resident(), host.held_host_bytes()), (blocks, 0));
        let reference = read_back_all_blocks(&be, &mut model, block).unwrap();

        pool.reset_stats();
        assert!(be.reclaim_vram(2 * block, true) >= 2 * block);
        let stayed = model.num_resident();
        assert!(stayed > 0 && stayed < blocks, "{stayed} of {blocks} blocks stayed on the device");
        assert_eq!((host.held_host_bytes(), pool.stats().tier2_reload_events), (0, 0));
        assert_eq!(reference, read_back_all_blocks(&be, &mut model, block).unwrap());
        assert_eq!(pool.stats().tier2_reload_events, blocks - stayed);
        pool.set_explicit_cap_bytes(None);
        drop((host, model));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    /// A load on a backend with no budget packs its blocks through buffers the pool
    /// counts while they live. One is always made. The others are made while the pool
    /// has room for them and are given up, once the device has read them, when it has
    /// none left; the load then finishes through the one that remains.
    #[test]
    fn a_load_packs_through_the_buffers_the_pool_has_room_for_and_always_through_one() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        // Blocks small enough that two buffers leave no room for the buffers a checkpoint
        // is read through, which the pool counts as well.
        let (blocks, block) = (16usize, 2 << 20);
        let ckpt = make_temp_ckpt("pack_buffers", blocks, block, 0x47);
        let pool = HostRamPool::global();
        let base = pool.held_bytes();
        // Room for two buffers, and not for a copy of every block.
        pool.set_explicit_cap_bytes(Some(base + 2 * block));
        pool.reset_stats();
        let held_at_last_block = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&held_at_last_block);
        let (_, mut model) = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.pack_buffers", &vec![block; blocks], 0, move |st, i, sw| {
                let pool = HostRamPool::global();
                if i == 4 {
                    // The room goes while the load is under way.
                    pool.set_explicit_cap_bytes(Some(base + 4096));
                }
                if i == blocks - 1 {
                    seen.store(pool.held_bytes(), Ordering::Release);
                }
                push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                Ok(())
            },
        ).unwrap();
        assert_eq!(pool.stats().peak_held_host_bytes - base, 2 * block);
        assert_eq!(held_at_last_block.load(Ordering::Acquire) - base, block);
        let host = model.shared_host_weights().unwrap();
        assert_eq!(
            (model.num_resident(), host.held_host_bytes(), pool.held_bytes()),
            (blocks, 0, base)
        );
        let read = read_back_all_blocks(&be, &mut model, block).unwrap();
        assert_eq!(read[blocks - 1][251], (15u8.wrapping_mul(37)) ^ 0x47);

        // A pool with no room at all still gives a load its one buffer, whether the load
        // is the checkpoint's first or joins a model that is already loaded from it.
        let load = |role: &str| {
            pool.reset_stats();
            let (_, mut model) = BlockStreamer::build_streaming_from_checkpoint(
                &be, &ckpt, role, &vec![block; blocks], 0, |st, i, sw| {
                    push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                    Ok(())
                },
            ).unwrap();
            let peak = pool.stats().peak_held_host_bytes - base;
            assert_eq!((model.num_resident(), pool.held_bytes()), (blocks, base));
            assert_eq!(read, read_back_all_blocks(&be, &mut model, block).unwrap());
            peak
        };
        assert_eq!(load("test.pack_buffers.no_room"), block);
        assert_eq!(load("test.pack_buffers"), block);
        pool.set_explicit_cap_bytes(Some(base + 2 * block));
        assert_eq!(load("test.pack_buffers"), 2 * block);
        pool.set_explicit_cap_bytes(None);
        drop((host, model));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    #[test]
    fn two_devices_load_at_once_from_one_pool_and_copies_leave_required_work_its_room() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let first = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if first.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        // A second device when there is one: no device has host memory set aside for it.
        let second = CudaBackend::new_on_device(CudaBackend::device_count().min(2) - 1, 8 << 30).unwrap();
        first.require_host_grants();
        second.require_host_grants();
        let block = 2 << 20;
        let ckpt = make_temp_ckpt("competing", 3, block, 0x5b);
        let pool = HostRamPool::global();
        // Room for `copies` kept blocks and the buffer one block is packed in.
        let room_for = |copies: usize| {
            pool.set_explicit_cap_bytes(Some(pool.held_bytes() + (copies + 1) * block));
        };
        let load = |be: &Arc<CudaBackend>, key: &str, headroom| {
            BlockStreamer::build_streaming_from_checkpoint(
                be, &ckpt, key, &[block; 3], headroom, |st, i, sw| {
                    push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                    Ok(())
                },
            ).unwrap().1
        };
        let kept = |streamer: &BlockStreamer| streamer.shared_host_weights().unwrap().held_host_bytes();

        // Room another call was admitted to allocate is not taken by copies, and is
        // again free for them once that call holds what it was admitted for.
        room_for(4);
        let required = pool.admit_required(2 * block);
        let mut beside = load(&second, "competing.beside", 0);
        place(&mut beside);
        assert_eq!(kept(&beside), 2 * block, "copies took room admitted to required work");
        drop(beside);
        required.note_allocated(2 * block);
        let mut after = load(&second, "competing.after", 0);
        place(&mut after);
        assert_eq!(kept(&after), 3 * block);
        drop((after, required));

        // Two devices that place their weights at once both get them, whichever of them
        // keeps the one copy there is room for.
        room_for(1);
        let cap = pool.explicit_cap_bytes().unwrap();
        let placed = |be: &Arc<CudaBackend>, key: &str| {
            let mut model = load(be, key, 0);
            place(&mut model);
            model
        };
        let (mut one, mut other) = std::thread::scope(|scope| {
            let other = scope.spawn(|| placed(&second, "competing.other"));
            (placed(&first, "competing.one"), other.join().unwrap())
        });
        assert!(pool.held_bytes() <= cap, "two loads kept more than the pool has room for");
        pool.set_explicit_cap_bytes(None);
        let read = read_back_all_blocks(&first, &mut one, block).unwrap();
        assert_eq!(read, read_back_all_blocks(&second, &mut other, block).unwrap());
        assert_eq!((read.len(), read[2][251]), (3, 74 ^ 0x5b));
        drop((one, other));
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }

    #[test]
    fn device_memory_given_back_with_no_host_memory_to_spare_is_not_copied_to_the_host() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        be.set_budget_bytes(be.allocated_vram_bytes() + (384 << 20));
        let num_blocks = 6usize;
        let block_bytes = 40 << 20;
        let caps = vec![block_bytes + 4096; num_blocks];
        let ckpt = make_temp_ckpt("given_back", num_blocks, block_bytes, 0x77);

        // A host limit already reached: the load leaves every block on the device alone.
        let held_before = HostRamPool::global().stats().held_host_bytes;
        HostRamPool::global().set_explicit_cap_bytes(Some(held_before.max(1)));
        let (_, mut s) = BlockStreamer::build_streaming_from_checkpoint(
            &be,
            &ckpt,
            "test.blocks",
            &caps,
            0,
            |st, i, sw| {
                let raw = st.bytes(&format!("blk.{i}.raw"))?;
                push_produced(sw, raw)?;
                Ok(raw.len())
            },
        )
        .unwrap();
        let sh = s.shared_host_weights().unwrap();
        let reference = read_back_all_blocks(&be, &mut s, block_bytes).unwrap();
        assert_eq!(sh.held_host_bytes(), 0, "a load without host memory to spare kept host copies");

        // The idle model gives a third of its device memory to another user. Blocks leave
        // the device whole and in part, and none is copied to the host, not even to be pushed
        // out again.
        let evicted_before = HostRamPool::global().stats().tier2_evicted_bytes;
        assert!(
            be.reclaim_vram(2 * (block_bytes + 4096), true) > 0,
            "the idle model gave no device memory back"
        );
        assert_eq!(sh.held_host_bytes(), 0, "weights that left the device were copied to the host");
        assert_eq!(
            HostRamPool::global().stats().tier2_evicted_bytes,
            evicted_before,
            "weights that left the device were copied to the host and pushed out again"
        );

        // The next pass reads from the checkpoint what it finds missing.
        HostRamPool::global().set_explicit_cap_bytes(None);
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());

        // Physical RAM is available now, but a managed model parks without a host copy.
        be.require_host_grants();
        HostRamPool::global().release(usize::MAX >> 1);
        assert_eq!(sh.held_host_bytes(), 0);
        assert!(be.reclaim_physical_vram(1 << 30) > 0);
        assert_eq!(sh.held_host_bytes(), 0);
        // The buffer a block is packed in is not a kept copy: it is made with no room
        // in the pool for one.
        let staging = caps[0].next_multiple_of(2 << 20);
        let pool = HostRamPool::global();
        let no_room = || pool.set_explicit_cap_bytes(Some(pool.held_bytes().max(1)));
        no_room();
        be.set_budget_bytes(be.allocated_vram_bytes() + (244 << 20));
        HostRamPool::global().reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());
        assert_eq!(HostRamPool::global().stats().tier2_reload_events, num_blocks);
        assert!(HostRamPool::global().stats().peak_held_host_bytes <= held_before + staging);
        let streamed = num_blocks - s.num_resident();
        assert!(streamed > 0 && streamed < num_blocks);
        HostRamPool::global().reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());
        assert_eq!(HostRamPool::global().stats().tier2_reload_events, streamed);
        assert_eq!(sh.held_host_bytes(), 0);

        // A model can advertise adapter support without having any patches applied.
        s.register_static_lora_sites(Vec::new());
        assert!(s.park_to_pinned_host().unwrap() > 0);
        assert_eq!(sh.held_host_bytes(), 0);
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());

        // The first block now has a RAM copy. Keeping it on the device instead
        // of a missing block would force one extra repack on every pass.
        assert!(be.reclaim_physical_vram(1 << 30) > 0);
        sh.ensure_ranges_in_ram(&[(0, 0, block_bytes)]).unwrap();
        no_room();
        HostRamPool::global().reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());
        assert_eq!(HostRamPool::global().stats().tier2_reload_events, num_blocks - 1);
        HostRamPool::global().reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());
        assert_eq!(HostRamPool::global().stats().tier2_reload_events, streamed - 1);
        assert!(sh.evict_host_to_disk(usize::MAX) > 0);
        pool.set_explicit_cap_bytes(None);
        // With room again, every block the pass reads stays where it was read.
        HostRamPool::global().reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());
        let read = HostRamPool::global().stats().tier2_reload_events;
        assert!(read >= streamed, "{read} blocks read for {streamed} streamed");
        assert_eq!(sh.held_host_bytes(), read * staging);
        HostRamPool::global().reset_stats();
        assert_eq!(reference, read_back_all_blocks(&be, &mut s, block_bytes).unwrap());
        assert_eq!(HostRamPool::global().stats().tier2_reload_events, 0);
        drop(s);
        let _ = std::fs::remove_dir_all(ckpt.parent().unwrap());
    }

    #[test]
    fn shared_checkpoint_uses_1x_host_ram_and_tier1_tier2_eviction_roundtrip() {
        let _device = dinkster_hal::device_test_guard();
        HostRamPool::global().set_explicit_cap_bytes(None);
        HostRamPool::global().reset_stats();

        let num_blocks = 6usize;
        let block_bytes = 8 << 20; // 8 MiB per block = 48 MiB total
        let caps = vec![block_bytes + 4096; num_blocks];

        // 256 MiB of device memory beside what the backend itself holds: the models fit, and
        // park-then-resume exercises their host backing.
        if CudaBackend::device_count() == 0 {
            return;
        }
        let small_backend = |device: usize| {
            let be = CudaBackend::new_on_device(device, 8 << 30).unwrap();
            be.set_budget_bytes(be.allocated_vram_bytes() + (256 << 20));
            be
        };
        let be0 = small_backend(0);
        if be0.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let be1 = if CudaBackend::device_count() >= 2 {
            small_backend(1)
        } else {
            Arc::clone(&be0)
        };

        let ckpt_a = make_temp_ckpt("a", num_blocks, block_bytes, 0x5A);
        let ckpt_b = make_temp_ckpt("b", num_blocks, block_bytes, 0xA5);

        if !Arc::ptr_eq(&be0, &be1) {
            let start = std::sync::Barrier::new(2);
            let load = |be: &Arc<CudaBackend>| {
                be.bind_thread();
                start.wait();
                BlockStreamer::build_streaming_from_checkpoint(
                    be, &ckpt_a, "test.concurrent", &caps, 0, |st, i, sw| {
                        push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)
                    },
                ).unwrap().1
            };
            std::thread::scope(|scope| {
                let other = scope.spawn(|| load(&be1));
                let first = load(&be0);
                let second = other.join().unwrap();
                assert!(Arc::ptr_eq(
                    &first.shared_host_weights().unwrap(),
                    &second.shared_host_weights().unwrap(),
                ));
            });
        }

        let (_, mut s_a0) = BlockStreamer::build_streaming_from_checkpoint(
            &be0,
            &ckpt_a,
            "test.blocks",
            &caps,
            0,
            |st, i, sw| {
                let raw = st.bytes(&format!("blk.{i}.raw"))?;
                push_produced(sw, raw)?;
                Ok(raw.len())
            },
        )
        .unwrap();

        let ref_blocks = read_back_all_blocks(&be0, &mut s_a0, block_bytes).unwrap();
        // With host memory to spare the load leaves a host copy of every block, so the park
        // makes none. A device under Windows video memory management (WDDM) keeps no copy
        // from a load of what it holds: there the first park makes them.
        let held_after_load = HostRamPool::global().stats().held_host_bytes;
        if be0.pool().is_wddm(&be0) {
            assert_eq!(
                held_after_load, 0,
                "a load on a WDDM device left host copies of blocks the device holds"
            );
        } else {
            assert!(
                held_after_load >= num_blocks * block_bytes,
                "expected host copies from the load in HostRamPool, got {held_after_load}"
            );
        }
        // Copies of what the device holds are given back first when host memory is asked
        // for, and the next park makes them again.
        HostRamPool::global().release(usize::MAX >> 1);
        assert_eq!(
            HostRamPool::global().stats().held_host_bytes,
            0,
            "host copies a load made of blocks the device holds were not given back"
        );
        assert_eq!(ref_blocks, read_back_all_blocks(&be0, &mut s_a0, block_bytes).unwrap());
        s_a0.park_to_pinned_host().unwrap();
        assert!(HostRamPool::global().stats().held_host_bytes >= num_blocks * block_bytes);
        s_a0.resume_from_pinned_host(0).unwrap();
        let held_after_resume = HostRamPool::global().stats().held_host_bytes;
        s_a0.park_to_pinned_host().unwrap();
        let held_after_one = HostRamPool::global().stats().held_host_bytes;
        assert_eq!(held_after_resume, held_after_one, "the park made host copies that were there");
        s_a0.resume_from_pinned_host(0).unwrap();
        HostRamPool::global().release(usize::MAX >> 1);
        assert_eq!(
            HostRamPool::global().stats().held_host_bytes,
            0,
            "host copies of blocks the device holds were not given back"
        );
        assert_eq!(HostRamPool::global().stats().tier2_evicted_bytes, 0);
        assert_eq!(ref_blocks, read_back_all_blocks(&be0, &mut s_a0, block_bytes).unwrap());
        s_a0.park_to_pinned_host().unwrap();
        let held_after_one = HostRamPool::global().stats().held_host_bytes;
        assert!(
            held_after_one >= num_blocks * block_bytes,
            "expected parked blocks in HostRamPool, got {held_after_one}"
        );

        // Second streamer (on GPU 1 when available, or second handle on GPU 0) shares the SAME 1x host backing!
        let (_, mut s_a1) = BlockStreamer::build_streaming_from_checkpoint(
            &be1,
            &ckpt_a,
            "test.blocks",
            &caps,
            0,
            |st, i, sw| {
                let raw = st.bytes(&format!("blk.{i}.raw"))?;
                push_produced(sw, raw)?;
                Ok(raw.len())
            },
        )
        .unwrap();

        let sh0 = s_a0.shared_host_weights().unwrap();
        let sh1 = s_a1.shared_host_weights().unwrap();
        assert!(
            Arc::ptr_eq(&sh0, &sh1),
            "expected both streamers to share one Arc<SharedHostWeights>"
        );
        let held_after_two = HostRamPool::global().stats().held_host_bytes;
        assert_eq!(
            held_after_one, held_after_two,
            "1x host RAM invariant violated: second handle increased held_host_bytes from {held_after_one} to {held_after_two}"
        );

        let blocks_1 = read_back_all_blocks(&be1, &mut s_a1, block_bytes).unwrap();
        assert_eq!(ref_blocks, blocks_1);
        s_a1.park_to_pinned_host().unwrap();

        // Tier 1 check: unregister pinned pages in place (`0` disk I/O) and read back identically.
        let unreg = sh0.unregister_pinned_bytes(usize::MAX);
        if unreg > 0 {
            assert_eq!(sh0.registered_pinned_bytes(), 0);
        }
        assert_eq!(HostRamPool::global().stats().tier2_reload_events, 0);
        s_a0.resume_from_pinned_host(0).unwrap();
        let after_tier1 = read_back_all_blocks(&be0, &mut s_a0, block_bytes).unwrap();
        assert_eq!(ref_blocks, after_tier1);
        s_a0.park_to_pinned_host().unwrap();

        // Announced load check: with host memory for all of `ckpt_c` but not for it beside a
        // load announced before the park, the park keeps only the blocks that fit beside
        // that load, and the rest read back from the checkpoint.
        let ckpt_c = make_temp_ckpt("c", num_blocks, block_bytes, 0x3C);
        // No host memory to spare while it loads, so the load leaves no host copies.
        let held_before_load = HostRamPool::global().stats().held_host_bytes;
        HostRamPool::global().set_explicit_cap_bytes(Some(held_before_load));
        let (_, mut s_c) = BlockStreamer::build_streaming_from_checkpoint(
            &be0,
            &ckpt_c,
            "test.blocks",
            &caps,
            0,
            |st, i, sw| {
                let raw = st.bytes(&format!("blk.{i}.raw"))?;
                push_produced(sw, raw)?;
                Ok(raw.len())
            },
        )
        .unwrap();
        HostRamPool::global().set_explicit_cap_bytes(None);
        let ref_c = read_back_all_blocks(&be0, &mut s_c, block_bytes).unwrap();
        let sh_c = s_c.shared_host_weights().unwrap();
        assert_eq!(sh_c.held_host_bytes(), 0, "a load without host memory to spare kept host copies");
        let held_before_park = HostRamPool::global().stats().held_host_bytes;
        let all_of_c = num_blocks * (block_bytes + 4096);
        HostRamPool::global().set_explicit_cap_bytes(Some(held_before_park + all_of_c));
        HostRamPool::global().announce_load_bytes(4 * block_bytes);
        s_c.park_to_pinned_host().unwrap();
        HostRamPool::global().announce_load_bytes(0);
        HostRamPool::global().set_explicit_cap_bytes(None);
        let kept = sh_c.held_host_bytes();
        assert!(
            kept >= block_bytes && kept <= 3 * block_bytes,
            "expected 1 to 3 of {num_blocks} blocks kept beside the announced load, kept {kept} bytes"
        );
        s_c.resume_from_pinned_host(0).unwrap();
        assert_eq!(ref_c, read_back_all_blocks(&be0, &mut s_c, block_bytes).unwrap());
        drop(s_c);
        let _ = std::fs::remove_dir_all(ckpt_c.parent().unwrap());

        // Tier 2 check: enforce a 32 MiB host-RAM cap and load + park `ckpt_b` (48 MiB) so idle
        // `ckpt_a` blocks are evicted to `EvictedToDisk`, then resume `s_a0` and verify reload.
        HostRamPool::global().set_explicit_cap_bytes(Some(32 << 20));
        let (_, mut s_b) = BlockStreamer::build_streaming_from_checkpoint(
            &be0,
            &ckpt_b,
            "test.blocks",
            &caps,
            0,
            |st, i, sw| {
                let raw = st.bytes(&format!("blk.{i}.raw"))?;
                push_produced(sw, raw)?;
                Ok(raw.len())
            },
        )
        .unwrap();
        s_b.park_to_pinned_host().unwrap();

        let st_mid = HostRamPool::global().stats();
        assert!(
            st_mid.tier2_evicted_bytes > 0 || sh0.held_host_bytes() < held_after_one,
            "expected Tier 2 disk eviction on idle ckpt_a under 32 MiB cap, stats={st_mid:?}"
        );

        s_a0.resume_from_pinned_host(0).unwrap();
        let after_tier2 = read_back_all_blocks(&be0, &mut s_a0, block_bytes).unwrap();
        assert_eq!(ref_blocks, after_tier2);
        assert!(
            HostRamPool::global().stats().tier2_reloaded_bytes > 0,
            "expected Tier 2 reload bytes > 0"
        );

        // File mutation guard check: evict `s_a0` to disk, replace `ckpt_a` with different size/mtime,
        // and verify `resume_from_pinned_host` fails loudly instead of silently reloading new bytes.
        s_a0.park_to_pinned_host().unwrap();
        sh0.evict_host_to_disk(usize::MAX);
        assert_eq!(sh0.held_host_bytes(), 0);

        let mut mutated = std::fs::read(&ckpt_a).unwrap();
        mutated.extend_from_slice(b"corrupt_tail");
        std::fs::write(&ckpt_a, mutated).unwrap();

        let err = s_a0
            .resume_from_pinned_host(0)
            .expect_err("expected loud failure when checkpoint file changed while evicted");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("changed on disk while weights were evicted"),
            "unexpected error message: {msg}"
        );

        HostRamPool::global().set_explicit_cap_bytes(None);
        let _ = std::fs::remove_dir_all(ckpt_a.parent().unwrap());
        let _ = std::fs::remove_dir_all(ckpt_b.parent().unwrap());
    }

    /// A model limited to a block window holds the window's blocks on the device whole and
    /// none of the others, and a pass runs those blocks alone with the bytes a pass over
    /// the whole model reads. The window moves over the same weights. A device that cannot
    /// hold a window refuses the pass with `BlockWindowDoesNotFit` and runs a window that
    /// fits; with the window lifted the model runs whole again.
    #[test]
    fn a_block_window_runs_its_blocks_whole_or_refuses_and_lifts_to_the_whole_model() {
        let _device = dinkster_hal::device_test_guard();
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new_on_device(0, 8 << 30).unwrap();
        if be.kind() != dinkster_hal::BackendKind::Cuda {
            return;
        }
        let (blocks, block) = (6usize, 4 << 20);
        let ckpt = make_temp_ckpt("block_window", blocks, block, 0x47);
        HostRamPool::global().set_explicit_cap_bytes(None);
        let mut model = BlockStreamer::build_streaming_from_checkpoint(
            &be, &ckpt, "test.block_window", &vec![block; blocks], 0, |st, i, sw| {
                push_produced(sw, st.bytes(&format!("blk.{i}.raw"))?)?;
                Ok(())
            },
        ).unwrap().1;
        place(&mut model);
        let on_device = || crate::pool_stats(&be).held_for(dinkster_hal::PoolUse::Weights);
        let whole = on_device();
        let mut back = PinnedHostBuffer::alloc(block).unwrap();
        // Runs a pass, checks the bytes of every block it runs and returns which it ran.
        let mut pass = |model: &mut BlockStreamer| -> Result<Vec<usize>> {
            let mut ran = Vec::new();
            let dst = back.as_mut_slice().as_mut_ptr() as usize;
            model.run_all(None, |i, ptr, be| {
                let status = unsafe {
                    (be.hal_vtable().memcpy_d2h_async)(dst as *mut c_void, ptr, block, be.compute_stream())
                };
                assert_eq!(status, 0);
                be.sync_compute()?;
                let read = unsafe { std::slice::from_raw_parts(dst as *const u8, block) };
                assert!(
                    (0..block).all(|j| read[j] == ((i as u8).wrapping_mul(37).wrapping_add((j % 251) as u8)) ^ 0x47),
                    "block {i} read wrong"
                );
                ran.push(i);
                Ok(())
            })?;
            Ok(ran)
        };
        assert_eq!(pass(&mut model).unwrap(), (0..blocks).collect::<Vec<_>>());

        model.set_block_window(Some(2..5)).unwrap();
        assert_eq!(pass(&mut model).unwrap(), vec![2, 3, 4]);
        assert_eq!(whole - on_device(), 3 * block);
        model.set_block_window(Some(0..2)).unwrap();
        assert_eq!(pass(&mut model).unwrap(), vec![0, 1]);
        assert_eq!(whole - on_device(), 4 * block);

        // Room for three blocks: a window of four is refused, one of three runs.
        model.park_to_pinned_host().unwrap();
        let budget = be.vram_budget_bytes();
        be.set_budget_bytes(be.allocated_vram_bytes() + 3 * block);
        model.set_block_window(Some(1..5)).unwrap();
        let refused = pass(&mut model).unwrap_err();
        let refusal = refused
            .downcast_ref::<crate::BlockWindowDoesNotFit>()
            .unwrap_or_else(|| panic!("refused with {refused:#}"));
        assert_eq!((refusal.start, refusal.end, refusal.needed_bytes), (1, 5, 4 * block));
        model.set_block_window(Some(1..4)).unwrap();
        assert_eq!(pass(&mut model).unwrap(), vec![1, 2, 3]);

        be.set_budget_bytes(budget);
        model.set_block_window(None).unwrap();
        assert_eq!(pass(&mut model).unwrap(), (0..blocks).collect::<Vec<_>>());
        assert_eq!(on_device(), whole);

        drop(model);
        std::fs::remove_file(&ckpt).unwrap();
        std::fs::remove_dir(ckpt.parent().unwrap()).unwrap();
    }
}
