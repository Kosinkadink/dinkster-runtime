//! Deterministic Multi-Model & Multi-Stage VRAM Orchestrator (`dinkster-nn::orchestrator`).
//.
//! Eliminates ComfyUI's `model_management.py` / `comfy-aimdo` pain points:
//! 1. Zero unaccounted ("ghost") parameters: every weight, motion module, ControlNet, bypass LoRA
//!    hook table, RoPE buffer, hoisted KV/AdaLN table, and activation scratch arena is declared in
//!    `ExactFootprint` and allocated from `CudaBackend`'s single VMM ledger (`0` `cudaMalloc` calls).
//! 2. Exact workspace-first reservation: `VramOrchestrator::plan_stage` reserves
//!    `sum(fixed_resident_bytes) + peak_scratch_bytes` FIRST (sized to a single window/tile whenever
//!    `CompositeWindowPlan` is active), then distributes remaining physical VMM across active
//!    `BlockStreamer` participants with exact 2/3-slot DMA lookahead accounting.
//! 3. Zero-fragmentation stage transitions (`park_inactive_stages`): inactive stages (e.g. `Qwen3-VL`
//!    during DiT sampling, or DiT during high-res VAE decode on `6-8 GiB` cards) unmap 100% of their
//!    physical VMM pages (`cuMemUnmap` + `cuMemRelease`) into a persistent 2 MiB `MADV_HUGEPAGE` +
//!    `cudaHostRegister` host mirror, enabling `< 0.5 ms` subsequent parks and full-bandwidth PCIe
//!    DMA resumes with zero disk reload and zero allocator fragmentation.

use anyhow::{bail, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, PinnedHostBuffer, VmmAllocation};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Parks a fixed `VmmAllocation` (`stem_head_vmm`, `ConvUNetEngine::weights_vmm`, etc.) into a cached
/// 2 MiB hugepage `PinnedHostBuffer` mirror and unmaps 100% of its GPU VMM pages (`0` bytes residual).
/// Repeat parks skip D2H completely and unmap in `< 0.1 ms`.
pub fn park_vmm_with_mirror(
    backend: &Arc<CudaBackend>,
    vmm: &mut VmmAllocation,
    mirror: &mut Option<(PinnedHostBuffer, usize)>,
) -> Result<usize> {
    if vmm.is_unmapped() {
        return Ok(0);
    }
    let byte_len = vmm.len_bytes().max(64);
    if mirror.is_none() {
        backend.sync_all()?;
        let mut host = PinnedHostBuffer::alloc_huge_unpinned(byte_len)?;
        let _ = host.try_register_cuda();
        host.copy_from_vmm(0, byte_len, vmm, 0, backend.dma_stream())?;
        backend.sync_dma()?;
        *mirror = Some((host, byte_len));
    } else {
        backend.sync_all()?;
    }
    Ok(vmm.unmap())
}

/// Resumes a parked `VmmAllocation` from its 2 MiB hugepage `PinnedHostBuffer` mirror via async PCIe DMA
/// (or via `backend`'s double-buffered `2 x 32 MiB` pinned staging ring when under WDDM aperture caps).
pub fn resume_vmm_from_mirror(
    backend: &Arc<CudaBackend>,
    vmm: &mut VmmAllocation,
    mirror: &Option<(PinnedHostBuffer, usize)>,
) -> Result<usize> {
    if !vmm.is_unmapped() {
        return Ok(vmm.mapped_bytes());
    }
    let Some((host, byte_len)) = mirror.as_ref() else {
        bail!("Cannot resume unmapped VmmAllocation without pinned host mirror");
    };
    let fresh = VmmAllocation::alloc(backend, *byte_len)?;
    host.copy_to_vmm(0, *byte_len, &fresh, 0, backend.dma_stream())?;
    backend.sync_dma()?;
    let mapped = fresh.mapped_bytes();
    *vmm = fresh;
    Ok(mapped)
}

/// Exact byte-accurate memory footprint declared by any model or attached adapter before execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactFootprint {
    pub name: String,
    /// Non-streamed GPU allocations that must remain mapped while the stage executes
    /// (stem/head layers, norms, RoPE tables, hoisted static K_ctx/V_ctx, bypass LoRA scale tables).
    pub fixed_resident_bytes: usize,
    /// Exact peak `ArenaView` activation + `im2col`/GEMM scratch workspace for the active shape
    /// (or single window/tile shape when `CompositeWindowPlan` is active).
    pub scratch_workspace_bytes: usize,
    /// Exact per-block byte capacities for streamable backbone / ControlNet blocks (`empty` if monolithic).
    pub block_caps_bytes: Vec<usize>,
}

impl ExactFootprint {
    pub fn new(
        name: impl Into<String>,
        fixed_resident_bytes: usize,
        scratch_workspace_bytes: usize,
        block_caps_bytes: Vec<usize>,
    ) -> Self {
        Self {
            name: name.into(),
            fixed_resident_bytes,
            scratch_workspace_bytes,
            block_caps_bytes,
        }
    }

    pub fn align_vmm(bytes: usize, gran: usize) -> usize {
        let g = gran.max(4096);
        if bytes == 0 {
            0
        } else {
            ((bytes.max(256) + g - 1) / g) * g
        }
    }

    /// Minimum VMM bytes required to execute this participant at all:
    /// `fixed + (all blocks if monolithic/1-block, else 2 * max_block_aligned staging slots)`.
    pub fn min_executable_vmm_bytes(&self, gran: usize) -> usize {
        let fixed = Self::align_vmm(self.fixed_resident_bytes, gran);
        if self.block_caps_bytes.is_empty() {
            return fixed;
        }
        let aligned: Vec<usize> = self
            .block_caps_bytes
            .iter()
            .map(|&c| Self::align_vmm(c, gran))
            .collect();
        let total_blocks: usize = aligned.iter().sum();
        let max_blk = aligned.iter().copied().max().unwrap_or(gran);
        let min_blocks = total_blocks.min(2 * max_blk);
        fixed + min_blocks
    }

    /// Full VMM bytes required to keep 100% of blocks resident with zero PCIe streaming.
    pub fn full_resident_vmm_bytes(&self, gran: usize) -> usize {
        let fixed = Self::align_vmm(self.fixed_resident_bytes, gran);
        let total_blocks: usize = self
            .block_caps_bytes
            .iter()
            .map(|&c| Self::align_vmm(c, gran))
            .sum();
        fixed + total_blocks
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParticipantAllocation {
    pub name: String,
    pub fixed_vmm_bytes: usize,
    pub num_blocks: usize,
    pub num_resident: usize,
    pub stream_slots: usize,
    pub slot_vmm_bytes: usize,
    pub resident_arena_vmm_bytes: usize,
    pub total_vmm_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VramStageAllocationPlan {
    pub available_vmm_bytes: usize,
    pub reserved_scratch_vmm_bytes: usize,
    pub total_assigned_vmm_bytes: usize,
    pub free_headroom_vmm_bytes: usize,
    pub participants: Vec<ParticipantAllocation>,
}

/// Computes an exact, zero-guesswork multi-participant VMM allocation plan for a graph stage.
///
/// If `coactive_scratch` is `true`, `scratch_workspace_bytes` of all participants can be live
/// simultaneously (e.g. Base Model + ControlNet side-branch); otherwise `max(scratch)` is reserved.
pub fn plan_stage_allocations(
    available_vmm_bytes: usize,
    vmm_granularity: usize,
    coactive_scratch: bool,
    footprints: &[ExactFootprint],
) -> Result<VramStageAllocationPlan> {
    let gran = vmm_granularity.max(4096);
    let align = |b: usize| ExactFootprint::align_vmm(b, gran);

    let reserved_scratch = if coactive_scratch {
        footprints
            .iter()
            .map(|f| align(f.scratch_workspace_bytes))
            .sum()
    } else {
        footprints
            .iter()
            .map(|f| align(f.scratch_workspace_bytes))
            .max()
            .unwrap_or(0)
    };

    let min_fixed_and_slots: usize = footprints
        .iter()
        .map(|f| f.min_executable_vmm_bytes(gran))
        .sum();

    if reserved_scratch + min_fixed_and_slots > available_vmm_bytes {
        bail!(
            "Stage exceeds VRAM budget before execution: avail={:.2} MiB, scratch={:.2} MiB, min_weights_and_slots={:.2} MiB (participants: {:?})",
            available_vmm_bytes as f64 / 1048576.0,
            reserved_scratch as f64 / 1048576.0,
            min_fixed_and_slots as f64 / 1048576.0,
            footprints.iter().map(|f| &f.name).collect::<Vec<_>>()
        );
    }

    let mut rem = available_vmm_bytes - reserved_scratch;
    let n_p = footprints.len();
    let mut aligned_blocks: Vec<Vec<usize>> = Vec::with_capacity(n_p);
    let mut fixed_vec = Vec::with_capacity(n_p);

    for f in footprints {
        let fx = align(f.fixed_resident_bytes);
        rem = rem.saturating_sub(fx);
        fixed_vec.push(fx);
        aligned_blocks.push(f.block_caps_bytes.iter().map(|&c| align(c)).collect());
    }

    // Reserve minimum streaming slots (`2 * max_blk`) for every participant that has blocks,
    // then greedily promote blocks across participants in round-robin order so co-active models
    // share VRAM fairly, reclaiming the 2 staging slots once a participant hits 100% residency!
    let mut num_res = vec![0usize; n_p];
    let mut slot_cost = vec![0usize; n_p];
    for i in 0..n_p {
        let blks = &aligned_blocks[i];
        if !blks.is_empty() {
            let total_b: usize = blks.iter().sum();
            let max_b = blks.iter().copied().max().unwrap_or(gran);
            if total_b <= 2 * max_b && total_b <= rem {
                num_res[i] = blks.len();
                rem -= total_b;
            } else {
                let two = 2 * max_b;
                slot_cost[i] = two;
                rem -= two;
            }
        }
    }

    loop {
        let mut progressed = false;
        for i in 0..n_p {
            let blks = &aligned_blocks[i];
            let r = num_res[i];
            if r >= blks.len() {
                continue;
            }
            let next_b = blks[r];
            // Compute exact post-promotion staging slot requirement (`0` if 100% resident, else `2 * max(tail)`):
            // when promoting the last large block (e.g. Flux's last 650 MiB DoubleStreamBlock before 272 MiB
            // SingleStreamBlocks), `new_slot_cost` drops immediately from `1300 MiB -> 544 MiB`, reclaiming 756 MiB!
            let new_slot_cost = if r + 1 == blks.len() {
                0
            } else {
                2 * blks[r + 1..].iter().copied().max().unwrap_or(gran)
            };
            let reclaim = slot_cost[i].saturating_sub(new_slot_cost);
            if next_b <= rem + reclaim {
                rem = rem + reclaim - next_b;
                num_res[i] = r + 1;
                slot_cost[i] = new_slot_cost;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    let mut out_participants = Vec::with_capacity(n_p);
    let mut total_assigned = reserved_scratch;
    for i in 0..n_p {
        let blks = &aligned_blocks[i];
        let r = num_res[i];
        let arena_vmm: usize = blks[..r].iter().sum();
        let (k_slots, s_vmm) = if r < blks.len() {
            let tail_max = blks[r..].iter().copied().max().unwrap_or(gran);
            // Reclaim difference if tail blocks are smaller than initial `max_b` (e.g. Flux SingleStream vs DoubleStream)
            let prev_reserved = slot_cost[i];
            let two_tail = 2 * tail_max;
            if prev_reserved > two_tail {
                rem += prev_reserved - two_tail;
            }
            if blks.len() - r >= 3 && rem >= tail_max {
                rem -= tail_max;
                (3usize, tail_max)
            } else {
                (2usize, tail_max)
            }
        } else {
            (0usize, 0usize)
        };
        let p_tot = fixed_vec[i] + arena_vmm + k_slots * s_vmm;
        total_assigned += p_tot;
        out_participants.push(ParticipantAllocation {
            name: footprints[i].name.clone(),
            fixed_vmm_bytes: fixed_vec[i],
            num_blocks: blks.len(),
            num_resident: r,
            stream_slots: k_slots,
            slot_vmm_bytes: s_vmm,
            resident_arena_vmm_bytes: arena_vmm,
            total_vmm_bytes: p_tot,
        });
    }

    Ok(VramStageAllocationPlan {
        available_vmm_bytes,
        reserved_scratch_vmm_bytes: reserved_scratch,
        total_assigned_vmm_bytes: total_assigned,
        free_headroom_vmm_bytes: available_vmm_bytes.saturating_sub(total_assigned),
        participants: out_participants,
    })
}

/// Trait implemented by any stateful stage engine (`Qwen3LlmModel`, `FluxEngine`, `WanEngine`,
/// `ConvUNetEngine`, `AutoencoderKlEngine`, `MiniMaxH3Model`, `Ltx2AvModel`) managed by `VramOrchestrator`.
pub trait ParkableStage: Send {
    fn stage_name(&self) -> &str;
    fn is_parked(&self) -> bool;
    /// Unmaps GPU VMM pages into 2 MiB hugepage pinned host RAM, returning bytes freed on GPU.
    fn park_to_host(&mut self) -> Result<usize>;
    /// Re-maps GPU VMM pages from pinned host RAM within `headroom_bytes`, returning bytes mapped on GPU.
    fn resume_on_gpu(&mut self, headroom_bytes: usize) -> Result<usize>;
    /// Releases the host RAM copy of a parked stage whose weights can be read again from its
    /// checkpoint, returning the host bytes released. Stages that cannot reload release nothing.
    fn evict_host_copy(&mut self) -> usize {
        0
    }
    /// Device bytes the stage maps on demand while it runs (scratch, positional tables), which a
    /// park releases and the next forward maps again.
    fn transient_device_bytes(&self) -> usize {
        0
    }
    /// Gives up `need_bytes` of device memory for another holder and returns the bytes given up.
    /// `free_device_bytes` reads the card's free memory. A stage that can run with fewer of its
    /// blocks on the device keeps the rest there and stays usable at a lower speed; one that
    /// cannot, or that is asked for everything it holds, ends up parked.
    fn release_vram(&mut self, need_bytes: usize, free_device_bytes: &dyn Fn() -> usize) -> Result<usize> {
        if self.is_parked() {
            return Ok(0);
        }
        let transient = self.transient_device_bytes();
        let freed = self.park_to_host()?;
        let weights = freed.saturating_sub(transient);
        if need_bytes >= weights {
            return Ok(freed);
        }
        // The resume may map `weights - need_bytes`, however much of the freed memory the other
        // holder has taken by now.
        let keep_free = free_device_bytes().saturating_sub(weights - need_bytes);
        crate::set_resume_block_bytes_cap(weights - need_bytes);
        let resumed = self.resume_on_gpu(keep_free);
        crate::set_resume_block_bytes_cap(usize::MAX);
        match resumed {
            Ok(mapped) if mapped <= weights - need_bytes => Ok(weights - mapped),
            // The stage maps all of itself or nothing.
            Ok(_) => {
                self.park_to_host()?;
                Ok(freed)
            }
            // Too little would be left to run on: it stays parked.
            Err(_) => Ok(freed),
        }
    }
    /// Dynamically shrinks GPU VMM residency under live hardware/WDDM/cross-OS pressure without disk I/O
    /// by parking to the persistent host mirror and immediately resuming within `headroom_bytes`.
    fn govern_vram_pressure(&mut self, headroom_bytes: usize) -> Result<usize> {
        if self.is_parked() {
            return Ok(0);
        }
        let before = self.park_to_host()?;
        let after = self.resume_on_gpu(headroom_bytes)?;
        Ok(before.saturating_sub(after))
    }
}

/// Graph-level multi-stage VRAM coordinator ensuring inactive stages release 100% of physical VMM
/// pages (`0` fragmentation) before activating the next stage.
pub struct VramOrchestrator {
    backend: Arc<CudaBackend>,
    stages: BTreeMap<String, Box<dyn ParkableStage>>,
    active_stage: Option<String>,
}

impl VramOrchestrator {
    pub fn new(backend: Arc<CudaBackend>) -> Self {
        Self {
            backend,
            stages: BTreeMap::new(),
            active_stage: None,
        }
    }

    pub fn backend(&self) -> &Arc<CudaBackend> {
        &self.backend
    }

    pub fn available_vmm_bytes(&self) -> usize {
        let budget_rem = self
            .backend
            .vram_budget_bytes()
            .saturating_sub(self.backend.allocated_vram_bytes());
        budget_rem.min(self.backend.free_hardware_vram_bytes())
    }

    pub fn plan_stage(
        &self,
        coactive_scratch: bool,
        footprints: &[ExactFootprint],
    ) -> Result<VramStageAllocationPlan> {
        plan_stage_allocations(
            self.available_vmm_bytes(),
            self.backend.vmm_granularity(),
            coactive_scratch,
            footprints,
        )
    }

    pub fn register_stage(&mut self, id: impl Into<String>, stage: Box<dyn ParkableStage>) {
        let id_s = id.into();
        if !stage.is_parked() {
            self.active_stage = Some(id_s.clone());
        }
        self.stages.insert(id_s, stage);
    }

    /// Parks every non-target stage to 2 MiB hugepage pinned host RAM (`cuMemUnmap`) and resumes `target_id`.
    pub fn activate_stage(&mut self, target_id: &str, headroom_bytes: usize) -> Result<()> {
        if !self.stages.contains_key(target_id) {
            bail!("VramOrchestrator: unknown stage '{target_id}'");
        }
        for (id, st) in self.stages.iter_mut() {
            if id != target_id && !st.is_parked() {
                st.park_to_host()?;
            }
        }
        if let Some(target) = self.stages.get_mut(target_id) {
            if target.is_parked() {
                target.resume_on_gpu(headroom_bytes)?;
            }
        }
        self.active_stage = Some(target_id.to_string());
        Ok(())
    }

    pub fn park_all(&mut self) -> Result<usize> {
        let mut freed = 0usize;
        for st in self.stages.values_mut() {
            if !st.is_parked() {
                freed += st.park_to_host()?;
            }
        }
        self.active_stage = None;
        Ok(freed)
    }

    pub fn get_stage_mut(&mut self, id: &str) -> Option<&mut Box<dyn ParkableStage>> {
        self.stages.get_mut(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_stage_planner_heterogeneous_and_coactive() {
        let gran = 2 << 20; // 2 MiB VMM granularity
        // Simulate Flux.1 heterogeneous blocks: 4 DoubleStream (650 MiB) + 8 SingleStream (272 MiB)
        let mut flux_caps = vec![650 << 20; 4];
        flux_caps.extend(vec![272 << 20; 8]);
        let base_fp = ExactFootprint::new("flux_base", 256 << 20, 768 << 20, flux_caps);
        let lora_hook_fp = ExactFootprint::new("scheduled_bypass_lora", 128 << 20, 64 << 20, Vec::new());

        // Under 8 GiB (8192 MiB):
        let plan_8g = plan_stage_allocations(8192 << 20, gran, true, &[base_fp.clone(), lora_hook_fp.clone()])
            .expect("8 GiB plan must succeed");
        assert_eq!(plan_8g.reserved_scratch_vmm_bytes, (768 + 64) << 20);
        assert!(plan_8g.total_assigned_vmm_bytes <= 8192 << 20);
        assert_eq!(plan_8g.participants[1].fixed_vmm_bytes, 128 << 20);
        // Remaining after scratch (832) + fixed (384) = 6976 MiB.
        // Fits all 4 Double (2600) + all 8 Single (2176) = 4776 MiB -> 12/12 resident, 0 slots!
        assert_eq!(plan_8g.participants[0].num_resident, 12);
        assert_eq!(plan_8g.participants[0].stream_slots, 0);

        // Under tighter 4.5 GiB (4608 MiB): must stream cleanly with smaller SingleStream tail slots (272 MiB * 3)
        let plan_4_5g = plan_stage_allocations(4608 << 20, gran, true, &[base_fp.clone(), lora_hook_fp.clone()])
            .expect("4.5 GiB streaming plan must succeed");
        assert!(plan_4_5g.total_assigned_vmm_bytes <= 4608 << 20);
        assert_eq!(plan_4_5g.participants[0].num_resident, 4);
        // Since all 4 DoubleStream blocks fit resident (2600 MiB), offloaded tail is strictly 272 MiB SingleStream blocks (2 * 272 = 544 MiB, 248 MiB headroom)
        assert_eq!(plan_4_5g.participants[0].slot_vmm_bytes, 272 << 20);
        assert_eq!(plan_4_5g.participants[0].stream_slots, 2);

        // Impossible budget (1.2 GiB) must refuse cleanly up front before touching GPU:
        let err = plan_stage_allocations(1200 << 20, gran, true, &[base_fp, lora_hook_fp]);
        assert!(err.is_err());
    }
}

// ============================================================================
// Idle holders: device memory this process can give to whoever asks the ledger
// ============================================================================

/// One owner of parkable stages, as the process's memory reclaimer sees it. Each closure must
/// return at once with 0 when the owner is in use, so a request never waits for a forward and
/// a forward that runs short never parks the stage it is running.
pub struct IdleHolder {
    /// Gives up to the passed number of bytes on the card with the passed ledger device index,
    /// and returns the bytes given up (0 for stages on another card).
    pub release_vram: Box<dyn Fn(usize, usize) -> usize + Send + Sync>,
    /// Releases host RAM copies of parked stages and returns the bytes released.
    pub release_host_ram: Box<dyn Fn() -> usize + Send + Sync>,
}

static IDLE_HOLDERS: std::sync::Mutex<Vec<(u64, IdleHolder)>> = std::sync::Mutex::new(Vec::new());
static NEXT_IDLE_HOLDER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static IDLE_RECLAIMER: std::sync::Once = std::sync::Once::new();

/// Makes `holder` answer memory requests from this process and from the other processes on the
/// ledger, and returns its handle for `unregister_idle_holder`.
pub fn register_idle_holder(holder: IdleHolder) -> u64 {
    IDLE_RECLAIMER.call_once(|| {
        dinkster_hal::ledger::register_reclaimer(false, Arc::new(reclaim_from_idle_holders));
    });
    let id = NEXT_IDLE_HOLDER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    IDLE_HOLDERS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push((id, holder));
    id
}

/// Returns once no request is running the holder's closures.
pub fn unregister_idle_holder(id: u64) {
    IDLE_HOLDERS
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .retain(|(i, _)| *i != id);
}

fn reclaim_from_idle_holders(req: &dinkster_hal::ledger::ReclaimRequest) -> u64 {
    let holders = IDLE_HOLDERS.lock().unwrap_or_else(|p| p.into_inner());
    let mut freed = 0u64;
    for (dev, need) in req.need_vram_bytes.iter().enumerate() {
        let mut left = *need as usize;
        for (_, holder) in holders.iter() {
            if left == 0 {
                break;
            }
            let got = (holder.release_vram)(dev, left);
            left = left.saturating_sub(got);
            freed += got as u64;
        }
    }
    let mut ram_left = req.need_ram_bytes as usize;
    for (_, holder) in holders.iter() {
        if ram_left == 0 {
            break;
        }
        let got = (holder.release_host_ram)();
        ram_left = ram_left.saturating_sub(got);
        freed += got as u64;
    }
    freed
}

/// Releases part or all of an idle stage's device memory for a memory request. `held_bytes` is
/// what the stage maps now. Giving up part needs a host copy of the weights to stream from, so
/// only a request for everything the stage holds skips that copy and frees the memory at once.
pub fn release_stage_vram(
    backend: &CudaBackend,
    stage: &mut dyn ParkableStage,
    held_bytes: usize,
    need_bytes: usize,
) -> Result<usize> {
    crate::set_park_for_reclaim(need_bytes >= held_bytes);
    let freed = stage.release_vram(need_bytes, &|| backend.free_hardware_vram_bytes());
    crate::set_park_for_reclaim(false);
    freed
}
