//! Per-workflow execution context (`ExecutionContext`) for concurrent multi-workflow execution
//! against shared immutable `&self` model weights (`WeightArena` + `SharedHostWeights`).
//!
//! Each `ExecutionContext` owns:
//! - An independent `CudaBackend` lane (`create_lane()`, with its own `compute_stream`,
//!   `dma_stream`, `cublasLt` handle/workspace, graph-capture state, and `cancel_tripped` flag,
//!   sharing the GPU's `PhysicalVmmPool` and unified device budget ledger).
//! - Per-workflow scratch `ManagedWorkspace` (`ws`, marked `leave_idle()` between passes so
//!   interleaved tight-VRAM workflows reuse each other's 32 MiB VMM pages in `0` driver calls).
//! - Reusable pinned host upload/download staging buffers (`pinned_in`, `pinned_out`) preserving
//!   zero-copy DMA without cross-workflow staging collisions.
//! - Per-lane `CudaGraph` bucket caches keyed by `WeightArena` ID and workspace pointer so two
//!   concurrent resident workflows replay independent `CudaGraph`s simultaneously on two streams.

use crate::streamer::GraphBucket;
use anyhow::Result;
use dinkster_hal::multigpu::{MultiGpuCommClique, PeerRankFailedError};
use dinkster_hal::{ComputeBackend, CudaBackend, ManagedWorkspace, PinnedHostBuffer};
use std::collections::HashMap;
use std::sync::Arc;

pub(crate) struct ArenaGraphCache {
    pub(crate) arena_epoch: u64,
    pub(crate) ws_ptr: usize,
    pub(crate) graph_buckets: Vec<GraphBucket>,
    pub(crate) graph_tick: u64,
}

pub struct ExecutionContext {
    graph_caches: HashMap<usize, ArenaGraphCache>,
    pub ws: ManagedWorkspace,
    pinned_in: Option<PinnedHostBuffer>,
    pinned_out: Option<PinnedHostBuffer>,
    prewarmed_keys: Vec<u64>,
    last_ws_arena_id: Option<usize>,
    uploaded_key: Option<(usize, u64)>,
    backend: Arc<CudaBackend>,
}

impl Drop for ExecutionContext {
    fn drop(&mut self) {
        self.backend.bind_thread();
        let _ = self.backend.sync_all();
        self.graph_caches.clear();
        let _ = self.ws.release();
    }
}

impl ExecutionContext {
    /// Creates an execution context wrapping `backend` directly (used for single-lane default
    /// contexts when no separate stream lane is requested).
    pub fn from_backend(backend: &Arc<CudaBackend>) -> Self {
        Self {
            graph_caches: HashMap::new(),
            ws: ManagedWorkspace::new(backend),
            pinned_in: None,
            pinned_out: None,
            prewarmed_keys: Vec::new(),
            last_ws_arena_id: None,
            uploaded_key: None,
            backend: Arc::clone(backend),
        }
    }

    /// Creates a new independent execution lane on the same GPU as `base_backend`, sharing its
    /// `PhysicalVmmPool` and device budget ledger while owning dedicated CUDA streams, `cublasLt`
    /// handle/workspace, `CudaGraph` cache, and cancellation flag.
    pub fn new_lane(base_backend: &Arc<CudaBackend>) -> Result<Self> {
        let lane = base_backend.create_lane()?;
        Ok(Self::from_backend(&lane))
    }

    #[inline]
    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    /// Trips lock-free cancellation on this workflow lane only; sibling `ExecutionContext` lanes
    /// on the same GPU continue undisturbed.
    #[inline]
    pub fn cancel(&self) {
        self.backend.trip_cancel();
    }

    #[inline]
    pub fn clear_cancel(&self) {
        self.backend.clear_cancel();
    }

    #[inline]
    pub fn check_cancelled(&self) -> Result<()> {
        self.backend.check_cancelled()
    }

    /// Fits `self.ws` to at least `bytes`, invalidating cached `CudaGraph`s and uploaded table
    /// tags whenever the workspace pages were reallocated or its base pointer changed.
    pub fn fit_workspace(&mut self, bytes: usize) -> Result<usize> {
        let changed = self.ws.fit(bytes)?;
        let cur_ptr = if self.ws.is_unmapped() {
            0
        } else {
            self.ws.ptr_offset(0) as usize
        };
        if changed
            || self
                .uploaded_key
                .is_some_and(|(prev_ptr, _)| prev_ptr != cur_ptr)
        {
            self.uploaded_key = None;
        }
        for cache in self.graph_caches.values_mut() {
            if changed || cache.ws_ptr != cur_ptr {
                cache.ws_ptr = cur_ptr;
                cache.graph_buckets.clear();
                cache.graph_tick = 0;
            }
        }
        Ok(cur_ptr)
    }

    /// Marks `self.ws` idle so sibling workflows or weight arenas on tight-VRAM budgets can
    /// reclaim its pages cleanly between passes (`0` driver calls; cached state stays valid
    /// unless the pages are reclaimed before the next `fit_workspace`).
    pub fn leave_workspace_idle(&mut self) {
        self.ws.leave_idle();
    }

    /// After joining the workers, drain a failed group before reclaiming scratch. Report
    /// the original failure rather than a peer's notification that it stopped waiting.
    pub fn finish_rank_pass<M, T>(
        ranks: &mut [(&M, &mut Self)],
        clique: &MultiGpuCommClique,
        results: Vec<Result<T>>,
    ) -> Result<T> {
        if results.iter().any(Result::is_err) {
            clique.reset_sequences_sync()?;
            for (_, ctx) in ranks {
                ctx.leave_workspace_idle();
            }
            let cause = results
                .into_iter()
                .filter_map(Result::err)
                .find(|err| !err.is::<PeerRankFailedError>());
            return Err(cause.unwrap_or_else(|| PeerRankFailedError.into()));
        }
        results.into_iter().next().expect("a clique has at least one rank")
    }

    /// Records which `WeightArena` is about to write scratch data into `self.ws`; when a
    /// different model stage reuses `self.ws` without changing its base pointer, cached table
    /// upload tags (`uploaded_key`, e.g. DiT RoPE tables) are invalidated automatically.
    #[inline]
    pub(crate) fn note_arena_workspace_use(&mut self, arena_id: usize) {
        if self.last_ws_arena_id != Some(arena_id) {
            self.last_ws_arena_id = Some(arena_id);
            self.uploaded_key = None;
        }
    }

    /// Releases `self.ws` device pages immediately and clears captured graphs.
    pub fn release_workspace(&mut self) -> Result<usize> {
        self.last_ws_arena_id = None;
        self.uploaded_key = None;
        self.graph_caches.clear();
        self.ws.release()
    }

    pub fn ensure_pinned_in(&mut self, min_bytes: usize) -> Result<&mut PinnedHostBuffer> {
        let need = min_bytes.max(4096);
        if self
            .pinned_in
            .as_ref()
            .map_or(true, |b| b.as_slice().len() < need)
        {
            self.pinned_in = Some(PinnedHostBuffer::alloc(need)?);
        }
        Ok(self.pinned_in.as_mut().unwrap())
    }

    pub fn ensure_pinned_out(&mut self, min_bytes: usize) -> Result<&mut PinnedHostBuffer> {
        let need = min_bytes.max(4096);
        if self
            .pinned_out
            .as_ref()
            .map_or(true, |b| b.as_slice().len() < need)
        {
            self.pinned_out = Some(PinnedHostBuffer::alloc(need)?);
        }
        Ok(self.pinned_out.as_mut().unwrap())
    }

    pub fn pinned_staging_pair(
        &mut self,
        min_in_bytes: usize,
        min_out_bytes: usize,
    ) -> Result<(&mut PinnedHostBuffer, &mut PinnedHostBuffer)> {
        let need_in = min_in_bytes.max(4096);
        if self
            .pinned_in
            .as_ref()
            .map_or(true, |b| b.as_slice().len() < need_in)
        {
            self.pinned_in = Some(PinnedHostBuffer::alloc(need_in)?);
        }
        let need_out = min_out_bytes.max(4096);
        if self
            .pinned_out
            .as_ref()
            .map_or(true, |b| b.as_slice().len() < need_out)
        {
            self.pinned_out = Some(PinnedHostBuffer::alloc(need_out)?);
        }
        Ok((
            self.pinned_in.as_mut().unwrap(),
            self.pinned_out.as_mut().unwrap(),
        ))
    }

    #[inline]
    pub fn mark_prewarmed(&mut self, key: u64) -> bool {
        if self.prewarmed_keys.contains(&key) {
            false
        } else {
            self.prewarmed_keys.push(key);
            true
        }
    }

    #[inline]
    pub fn check_or_set_uploaded_key(&mut self, ws_ptr: usize, key: u64) -> bool {
        if self.uploaded_key == Some((ws_ptr, key)) {
            true
        } else {
            self.uploaded_key = Some((ws_ptr, key));
            false
        }
    }

    /// Serializes an ephemeral helper arena (such as a temporary token refiner) whenever a
    /// sibling workflow is actively streaming on this GPU or device memory is tight.
    pub fn guard_ephemeral_stage(
        backend: &CudaBackend,
        est_bytes: usize,
    ) -> Option<dinkster_hal::StreamingPassGuard<'_>> {
        if backend.pool().active_streaming_passes() > 0
            || backend.free_device_bytes() < est_bytes.saturating_add(256 << 20)
        {
            Some(backend.pool().lock_streaming_pass())
        } else {
            None
        }
    }

    pub(crate) fn graph_cache_mut(
        &mut self,
        arena_id: usize,
        arena_epoch: u64,
        ws_ptr: usize,
    ) -> (&mut Vec<GraphBucket>, &mut u64) {
        let entry = self
            .graph_caches
            .entry(arena_id)
            .or_insert_with(|| ArenaGraphCache {
                arena_epoch,
                ws_ptr,
                graph_buckets: Vec::new(),
                graph_tick: 0,
            });
        if entry.arena_epoch != arena_epoch || entry.ws_ptr != ws_ptr {
            entry.arena_epoch = arena_epoch;
            entry.ws_ptr = ws_ptr;
            entry.graph_buckets.clear();
            entry.graph_tick = 0;
        }
        (&mut entry.graph_buckets, &mut entry.graph_tick)
    }
}
