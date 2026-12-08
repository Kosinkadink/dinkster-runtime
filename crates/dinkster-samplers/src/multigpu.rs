//! Native Rust Multi-GPU Diffusion Workgroup (`dinkster-samplers::multigpu`).
//!
//! Upgrades Dinkster's archived `single-job-multigpu` architecture (`58b51618`) directly into Rust:
//! - **`MultiGpuDiffusionMode::Guidance` (Split-CFG / Conditioning-Lane Parallelism, `2..=K` GPUs)**:
//!   Evaluates positive, negative, and regional conditioning lanes simultaneously on independent
//!   persistent GPU worker threads (`0` inter-process pickle IPC, `0` per-job model eviction).
//! - **`MultiGpuDiffusionMode::Window` (Joint-Window Scatter + Single Failure-Aware Packed Gather)**:
//!   Partitions `CompositeWindowPlan::windows_for_step(step_idx)` across `P` persistent GPU ranks,
//!   propagates rank failure flags in slot 0 (`PackedRankWindowResponse::status_ok`),
//!   and performs deterministic canonical `0..W` `FP32` accumulate-then-normalize fusion!
//! - **`MultiGpuDiffusionMode::Sequence` (2/4-Rank Ulysses Sequence Parallelism)**:
//!   Shards sequence tokens `S / P` across `P` GPUs and performs P2P `AllToAll` `(S/P, H, D) <-> (S, H/P, D)`
//!   around FlashAttention-2 inside `dinkster-models`.
//! - **`MultiGpuDiffusionMode::Auto`**: Selects `Window` when `CompositeWindowPlan::is_active()` has
//!   `>= P` joint windows, else `Guidance` when `cfg_scale != 1.0` and `neg_cond.is_some()`, else `Sequence` or single-rank.

use crate::{CFGGuider, GuiderSampleResult, LatentGeometry, SamplerKind};
use anyhow::{bail, Context, Result};
use dinkster_nn::window_plan::{CompositeWindowPlan, JointWindow};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiGpuDiffusionMode {
    Auto,
    Guidance,
    Window,
    Sequence,
}

impl MultiGpuDiffusionMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "guidance" | "cfg" | "split_cfg" => Self::Guidance,
            "window" | "windows" | "tile" | "multidiffusion" => Self::Window,
            "sequence" | "ulysses" => Self::Sequence,
            _ => Self::Auto,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Guidance => "guidance",
            Self::Window => "window",
            Self::Sequence => "sequence",
        }
    }
}

/// Per-rank persistent diffusion velocity evaluator owned by a dedicated OS worker thread (`1` per GPU).
pub trait MultiGpuRankEvaluator: Send + 'static {
    type Cond: Clone + Send + Sync + 'static;

    fn num_resident_blocks(&self) -> usize;
    fn load_seconds(&self) -> f64;

    /// Slices conditioning metadata for a specific `JointWindow` (default: clones window-invariant conditioning).
    fn slice_cond_for_window(&self, cond: &Self::Cond, _window: &JointWindow) -> Result<Self::Cond> {
        Ok(cond.clone())
    }

    /// Evaluates `(primary_velocity, secondary_velocity)` for `primary_x` / `secondary_x` on this GPU rank.
    /// When evaluating a sub-window/tile, `window` provides the exact `JointWindow` (for global `(y, x)` RoPE offsets!).
    #[allow(clippy::too_many_arguments)]
    fn eval_rank_velocity(
        &mut self,
        primary_x: &[f32],
        secondary_x: &[f32],
        sigma: f32,
        step_idx: usize,
        cond: &Self::Cond,
        geo: LatentGeometry,
        window: Option<&JointWindow>,
        out_primary: &mut [f32],
        out_secondary: &mut [f32],
    ) -> Result<()>;
}

/// Slot-0 failure-aware packed rank response (direct Rust equivalent of Dinkster `58b51618`).
#[derive(Debug)]
pub struct PackedRankWindowResponse {
    pub rank: usize,
    pub status_ok: bool,
    pub error_message: Option<String>,
    /// Ordered `(joint_idx, primary_velocity_f32, secondary_velocity_f32)` evaluated by this rank.
    pub window_outputs: Vec<(usize, Vec<f32>, Vec<f32>)>,
}

enum WorkerTask<E, C> {
    EvalFullLane {
        primary_x: Arc<Vec<f32>>,
        secondary_x: Arc<Vec<f32>>,
        sigma: f32,
        step_idx: usize,
        cond: C,
        geo: LatentGeometry,
        reply: Sender<Result<(Vec<f32>, Vec<f32>)>>,
    },
    EvalWindowSlice {
        full_primary_x: Arc<Vec<f32>>,
        full_secondary_x: Arc<Vec<f32>>,
        plan: Arc<CompositeWindowPlan>,
        sec_outer: usize,
        assigned_windows: Vec<JointWindow>,
        sigma: f32,
        step_idx: usize,
        pos_cond: C,
        neg_cond: Option<C>,
        cfg_scale: f32,
        base_geo: LatentGeometry,
        reply: Sender<PackedRankWindowResponse>,
    },
    Mutate {
        op: Box<dyn FnOnce(&mut E) -> Result<()> + Send>,
        reply: Sender<Result<()>>,
    },
    Shutdown,
}

/// Persistent Multi-GPU worker pool owning `P` resident model instances across `P` GPUs (`1` OS thread per GPU).
pub struct PersistentDiffusionWorkgroup<E>
where
    E: MultiGpuRankEvaluator,
{
    senders: Vec<Sender<WorkerTask<E, E::Cond>>>,
    handles: Vec<JoinHandle<()>>,
    num_resident_min: usize,
    max_load_s: f64,
}

impl<E> PersistentDiffusionWorkgroup<E>
where
    E: MultiGpuRankEvaluator,
{
    /// Spawns `num_ranks` persistent OS worker threads, constructing each rank's model via `build_rank(rank)`
    /// concurrently across all GPUs so multi-GPU initialization scales in parallel!
    pub fn spawn<F>(num_ranks: usize, build_rank: F) -> Result<Self>
    where
        F: Fn(usize) -> Result<E> + Send + Sync + 'static,
    {
        if num_ranks == 0 {
            bail!("PersistentDiffusionWorkgroup requires >= 1 rank");
        }
        let build_arc = Arc::new(build_rank);
        let mut senders = Vec::with_capacity(num_ranks);
        let mut handles = Vec::with_capacity(num_ranks);
        let (ready_tx, ready_rx) = mpsc::channel::<(usize, Result<(usize, f64)>)>();

        for rank in 0..num_ranks {
            let (tx, rx): (
                Sender<WorkerTask<E, E::Cond>>,
                Receiver<WorkerTask<E, E::Cond>>,
            ) = mpsc::channel();
            let b_fn = Arc::clone(&build_arc);
            let r_tx = ready_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("dk-mgpu-rank-{rank}"))
                .spawn(move || {
                    let mut engine = match b_fn(rank) {
                        Ok(eng) => {
                            let _ = r_tx
                                .send((rank, Ok((eng.num_resident_blocks(), eng.load_seconds()))));
                            eng
                        }
                        Err(e) => {
                            let _ = r_tx.send((rank, Err(e)));
                            return;
                        }
                    };

                    while let Ok(task) = rx.recv() {
                        match task {
                            WorkerTask::EvalFullLane {
                                primary_x,
                                secondary_x,
                                sigma,
                                step_idx,
                                cond,
                                geo,
                                reply,
                            } => {
                                let mut out_p = vec![0.0f32; primary_x.len()];
                                let mut out_s = vec![0.0f32; secondary_x.len()];
                                let res = engine
                                    .eval_rank_velocity(
                                        &primary_x,
                                        &secondary_x,
                                        sigma,
                                        step_idx,
                                        &cond,
                                        geo,
                                        None,
                                        &mut out_p,
                                        &mut out_s,
                                    )
                                    .map(|()| (out_p, out_s));
                                let _ = reply.send(res);
                            }
                            WorkerTask::EvalWindowSlice {
                                full_primary_x,
                                full_secondary_x,
                                plan,
                                sec_outer,
                                assigned_windows,
                                sigma,
                                step_idx,
                                pos_cond,
                                neg_cond,
                                cfg_scale,
                                base_geo,
                                reply,
                            } => {
                                let run = (|| -> Result<Vec<(usize, Vec<f32>, Vec<f32>)>> {
                                    let mut outs = Vec::with_capacity(assigned_windows.len());
                                    for jw in &assigned_windows {
                                        let sub_p = plan.gather_cpu_f32(&full_primary_x, jw)?;
                                        let sub_s = plan.gather_secondary_cpu_f32(
                                            &full_secondary_x,
                                            sec_outer,
                                            jw,
                                        )?;
                                        let mut sub_geo = base_geo;
                                        sub_geo.vid_f = jw.eval_t_indices.len();
                                        sub_geo.vid_h = jw.h_indices.len();
                                        sub_geo.vid_w = jw.w_indices.len();
                                        sub_geo.aud_t = jw.secondary_t_indices.len();

                                        let sub_pos = engine.slice_cond_for_window(&pos_cond, jw)?;
                                        let mut vp = vec![0.0f32; sub_p.len()];
                                        let mut sp = vec![0.0f32; sub_s.len()];
                                        engine.eval_rank_velocity(
                                            &sub_p,
                                            &sub_s,
                                            sigma,
                                            step_idx,
                                            &sub_pos,
                                            sub_geo,
                                            Some(jw),
                                            &mut vp,
                                            &mut sp,
                                        )?;

                                        if let Some(ref nc) = neg_cond {
                                            if (cfg_scale - 1.0).abs() > 1e-6 {
                                                let sub_neg = engine.slice_cond_for_window(nc, jw)?;
                                                let mut vn = vec![0.0f32; sub_p.len()];
                                                let mut sn = vec![0.0f32; sub_s.len()];
                                                engine.eval_rank_velocity(
                                                    &sub_p,
                                                    &sub_s,
                                                    sigma,
                                                    step_idx,
                                                    &sub_neg,
                                                    sub_geo,
                                                    Some(jw),
                                                    &mut vn,
                                                    &mut sn,
                                                )?;
                                                for (p, &u) in vp.iter_mut().zip(vn.iter()) {
                                                    *p = u + cfg_scale * (*p - u);
                                                }
                                                for (p, &u) in sp.iter_mut().zip(sn.iter()) {
                                                    *p = u + cfg_scale * (*p - u);
                                                }
                                            }
                                        }
                                        outs.push((jw.joint_idx, vp, sp));
                                    }
                                    Ok(outs)
                                })();

                                let pkt = match run {
                                    Ok(window_outputs) => PackedRankWindowResponse {
                                        rank,
                                        status_ok: true,
                                        error_message: None,
                                        window_outputs,
                                    },
                                    Err(e) => PackedRankWindowResponse {
                                        rank,
                                        status_ok: false,
                                        error_message: Some(format!("{e:#}")),
                                        window_outputs: Vec::new(),
                                    },
                                };
                                let _ = reply.send(pkt);
                            }
                            WorkerTask::Mutate { op, reply } => {
                                let res = op(&mut engine);
                                let _ = reply.send(res);
                            }
                            WorkerTask::Shutdown => break,
                        }
                    }
                })?;
            senders.push(tx);
            handles.push(handle);
        }
        drop(ready_tx);

        let mut num_resident_min = usize::MAX;
        let mut max_load_s = 0.0f64;
        let mut first_err: Option<anyhow::Error> = None;
        for _ in 0..num_ranks {
            match ready_rx.recv() {
                Ok((_, Ok((res, ls)))) => {
                    num_resident_min = num_resident_min.min(res);
                    max_load_s = max_load_s.max(ls);
                }
                Ok((r, Err(e))) => {
                    if first_err.is_none() {
                        first_err = Some(e.context(format!("Rank {r} initialization failed")));
                    }
                }
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("Worker ready channel closed: {e}"));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            for tx in &senders {
                let _ = tx.send(WorkerTask::Shutdown);
            }
            for h in handles {
                let _ = h.join();
            }
            return Err(err);
        }

        Ok(Self {
            senders,
            handles,
            num_resident_min: if num_resident_min == usize::MAX {
                0
            } else {
                num_resident_min
            },
            max_load_s,
        })
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.senders.len()
    }

    /// Executes `f(rank, &mut engine)` concurrently across all GPU worker threads and joins results!
    pub fn broadcast_mut<F>(&self, f: F) -> Result<()>
    where
        F: Fn(usize, &mut E) -> Result<()> + Send + Sync + 'static,
    {
        let f_arc = Arc::new(f);
        let mut rxs = Vec::with_capacity(self.senders.len());
        for (rank, tx) in self.senders.iter().enumerate() {
            let (r_tx, r_rx) = mpsc::channel();
            let f_cl = Arc::clone(&f_arc);
            tx.send(WorkerTask::Mutate {
                op: Box::new(move |eng| f_cl(rank, eng)),
                reply: r_tx,
            })
            .map_err(|e| anyhow::anyhow!("Failed sending Mutate to rank {rank}: {e}"))?;
            rxs.push((rank, r_rx));
        }
        for (rank, rx) in rxs {
            rx.recv()
                .map_err(|e| anyhow::anyhow!("Rank {rank} Mutate reply dropped: {e}"))?
                .with_context(|| format!("Rank {rank} Mutate failed"))?;
        }
        Ok(())
    }

    #[inline]
    pub fn num_resident_blocks_min(&self) -> usize {
        self.num_resident_min
    }

    #[inline]
    pub fn max_load_seconds(&self) -> f64 {
        self.max_load_s
    }

    /// Evaluates a single step's CFG-combined velocity `(vel_p, vel_s)` using `Guidance` (Split-CFG) across Rank 0 & Rank 1!
    #[allow(clippy::too_many_arguments)]
    pub fn eval_step_guidance(
        &self,
        cfg_scale: f32,
        pos_cond: &E::Cond,
        neg_cond: &E::Cond,
        primary_x: &[f32],
        secondary_x: &[f32],
        sigma: f32,
        step_idx: usize,
        geo: LatentGeometry,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if self.world_size() < 2 {
            bail!("MultiGpuDiffusionMode::Guidance requires >= 2 GPU ranks");
        }
        let px_arc = Arc::new(primary_x.to_vec());
        let sx_arc = Arc::new(secondary_x.to_vec());
        let (tx0, rx0) = mpsc::channel();
        let (tx1, rx1) = mpsc::channel();

        self.senders[0]
            .send(WorkerTask::EvalFullLane {
                primary_x: Arc::clone(&px_arc),
                secondary_x: Arc::clone(&sx_arc),
                sigma,
                step_idx,
                cond: pos_cond.clone(),
                geo,
                reply: tx0,
            })
            .map_err(|_| anyhow::anyhow!("Rank 0 worker disconnected"))?;
        self.senders[1]
            .send(WorkerTask::EvalFullLane {
                primary_x: px_arc,
                secondary_x: sx_arc,
                sigma,
                step_idx,
                cond: neg_cond.clone(),
                geo,
                reply: tx1,
            })
            .map_err(|_| anyhow::anyhow!("Rank 1 worker disconnected"))?;

        let (mut vp_pos, mut vs_pos) = rx0.recv()??;
        let (vp_neg, vs_neg) = rx1.recv()??;
        for (p, &u) in vp_pos.iter_mut().zip(vp_neg.iter()) {
            *p = u + cfg_scale * (*p - u);
        }
        for (p, &u) in vs_pos.iter_mut().zip(vs_neg.iter()) {
            *p = u + cfg_scale * (*p - u);
        }
        Ok((vp_pos, vs_pos))
    }

    /// Evaluates a single step's merged velocity `(vel_p, vel_s)` across all `P` GPUs in `Window` mode!
    #[allow(clippy::too_many_arguments)]
    pub fn eval_step_window_parallel(
        &self,
        plan: &Arc<CompositeWindowPlan>,
        cfg_scale: f32,
        pos_cond: &E::Cond,
        neg_cond: Option<&E::Cond>,
        primary_x: &[f32],
        secondary_x: &[f32],
        sigma: f32,
        step_idx: usize,
        geo: LatentGeometry,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let sec_outer = if plan.secondary_t_extent > 0 {
            secondary_x.len() / plan.secondary_t_extent
        } else {
            0
        };
        let world = self.world_size();
        let windows = plan.windows_for_step(step_idx)?;
        let num_w = windows.len();

        let px_arc = Arc::new(primary_x.to_vec());
        let sx_arc = Arc::new(secondary_x.to_vec());
        let mut rxs = Vec::with_capacity(world);

        for r in 0..world {
            let assigned: Vec<JointWindow> = windows
                .iter()
                .enumerate()
                .filter(|&(wi, _)| wi % world == r)
                .map(|(_, w)| w.clone())
                .collect();
            if assigned.is_empty() {
                continue;
            }
            let (tx, rx) = mpsc::channel();
            self.senders[r]
                .send(WorkerTask::EvalWindowSlice {
                    full_primary_x: Arc::clone(&px_arc),
                    full_secondary_x: Arc::clone(&sx_arc),
                    plan: Arc::clone(plan),
                    sec_outer,
                    assigned_windows: assigned,
                    sigma,
                    step_idx,
                    pos_cond: pos_cond.clone(),
                    neg_cond: neg_cond.cloned(),
                    cfg_scale,
                    base_geo: geo,
                    reply: tx,
                })
                .map_err(|_| anyhow::anyhow!("Rank {r} worker disconnected"))?;
            rxs.push(rx);
        }

        let mut ordered_vp: Vec<Option<Vec<f32>>> = vec![None; num_w];
        let mut ordered_vs: Vec<Option<Vec<f32>>> = vec![None; num_w];
        let mut rank_error: Option<String> = None;

        for rx in rxs {
            let pkt = rx.recv()?;
            if !pkt.status_ok {
                if rank_error.is_none() {
                    rank_error = Some(format!(
                        "Rank {} failed during window evaluation: {}",
                        pkt.rank,
                        pkt.error_message.unwrap_or_else(|| "unknown".to_string())
                    ));
                }
                continue;
            }
            for (j_idx, vp, vs) in pkt.window_outputs {
                ordered_vp[j_idx] = Some(vp);
                ordered_vs[j_idx] = Some(vs);
            }
        }
        if let Some(err_msg) = rank_error {
            bail!("{err_msg}");
        }

        let raw_p_vecs: Vec<Vec<f32>> = ordered_vp
            .into_iter()
            .map(|o| o.expect("totality: every joint window evaluated"))
            .collect();
        let raw_s_vecs: Vec<Vec<f32>> = ordered_vs
            .into_iter()
            .map(|o| o.expect("totality: every joint window evaluated"))
            .collect();
        let p_refs: Vec<&[f32]> = raw_p_vecs.iter().map(|v| v.as_slice()).collect();
        let s_refs: Vec<&[f32]> = raw_s_vecs.iter().map(|v| v.as_slice()).collect();

        let v_comb = plan.fuse_cpu_f32(&windows, &p_refs)?;
        let s_comb = plan.fuse_secondary_cpu_f32(sec_outer, &windows, &s_refs)?;
        Ok((v_comb, s_comb))
    }

    /// Runs Multi-GPU Split-CFG (`Guidance` mode) across Rank 0 (`pos_cond`) and Rank 1 (`neg_cond`) simultaneously!
    #[allow(clippy::too_many_arguments)]
    pub fn sample_guidance(
        &self,
        guider: &CFGGuider,
        pos_cond: &E::Cond,
        neg_cond: &E::Cond,
        init_primary: Vec<f32>,
        init_secondary: Vec<f32>,
        sigmas: &[f32],
        geo: LatentGeometry,
    ) -> Result<GuiderSampleResult> {
        if self.world_size() < 2 {
            bail!("MultiGpuDiffusionMode::Guidance requires >= 2 GPU ranks");
        }
        if sigmas.len() < 2 {
            bail!("sigmas must contain at least 2 entries");
        }
        let steps = sigmas.len() - 1;
        let mut state_p = init_primary;
        let mut state_s = init_secondary;
        let mut step0_p = Vec::new();
        let mut step0_s = Vec::new();
        let mut step_times = Vec::with_capacity(steps);
        let mut prev_dp: Option<Vec<f32>> = None;
        let mut prev_ds: Option<Vec<f32>> = None;
        let mut prev_sigma: Option<f32> = None;

        let t_all = Instant::now();
        for step_idx in 0..steps {
            let t_step = Instant::now();
            let sigma = sigmas[step_idx];
            let sigma_next = sigmas[step_idx + 1];

            let (v_comb, s_comb) = self.eval_step_guidance(
                guider.cfg_scale,
                pos_cond,
                neg_cond,
                &state_p,
                &state_s,
                sigma,
                step_idx,
                geo,
            )?;

            let mut den_p = vec![0.0f32; state_p.len()];
            let mut den_s = vec![0.0f32; state_s.len()];
            for i in 0..state_p.len() {
                den_p[i] = state_p[i] - sigma * v_comb[i];
            }
            for i in 0..state_s.len() {
                den_s[i] = state_s[i] - sigma * s_comb[i];
            }
            if step_idx == 0 {
                step0_p = den_p.clone();
                step0_s = den_s.clone();
            }

            Self::advance_ode_step(
                guider.sampler,
                sigma,
                sigma_next,
                &mut state_p,
                &mut state_s,
                &den_p,
                &den_s,
                &mut prev_dp,
                &mut prev_ds,
                &mut prev_sigma,
            );
            step_times.push(t_step.elapsed().as_secs_f64());
        }

        Ok(GuiderSampleResult {
            sigmas: sigmas.to_vec(),
            step0_denoised_video: step0_p,
            step0_denoised_audio: step0_s,
            final_video_latent: state_p,
            final_audio_latent: state_s,
            load_s: self.max_load_s,
            sample_wall_s: t_all.elapsed().as_secs_f64(),
            step_times_s: step_times,
            num_resident_blocks: self.num_resident_min,
            cache_stats: None,
        })
    }

    /// Runs Multi-GPU Joint-Window Scatter + Single Failure-Aware Packed Gather (`Window` mode, `58b51618` contract)
    /// across all `P` GPUs, merging in canonical `0..W` `FP32` order!
    #[allow(clippy::too_many_arguments)]
    pub fn sample_window_parallel(
        &self,
        guider: &CFGGuider,
        plan: &CompositeWindowPlan,
        pos_cond: &E::Cond,
        neg_cond: Option<&E::Cond>,
        init_primary: Vec<f32>,
        init_secondary: Vec<f32>,
        sigmas: &[f32],
        geo: LatentGeometry,
    ) -> Result<GuiderSampleResult> {
        if sigmas.len() < 2 {
            bail!("sigmas must contain at least 2 entries");
        }
        let plan_arc = Arc::new(plan.clone());
        let steps = sigmas.len() - 1;

        let mut state_p = init_primary;
        let mut state_s = init_secondary;
        let mut step0_p = Vec::new();
        let mut step0_s = Vec::new();
        let mut step_times = Vec::with_capacity(steps);
        let mut prev_dp: Option<Vec<f32>> = None;
        let mut prev_ds: Option<Vec<f32>> = None;
        let mut prev_sigma: Option<f32> = None;

        let t_all = Instant::now();
        for step_idx in 0..steps {
            let t_step = Instant::now();
            let sigma = sigmas[step_idx];
            let sigma_next = sigmas[step_idx + 1];

            let (v_comb, s_comb) = self.eval_step_window_parallel(
                &plan_arc,
                guider.cfg_scale,
                pos_cond,
                neg_cond,
                &state_p,
                &state_s,
                sigma,
                step_idx,
                geo,
            )?;

            let mut den_p = vec![0.0f32; state_p.len()];
            let mut den_s = vec![0.0f32; state_s.len()];
            for i in 0..state_p.len() {
                den_p[i] = state_p[i] - sigma * v_comb[i];
            }
            for i in 0..state_s.len() {
                den_s[i] = state_s[i] - sigma * s_comb[i];
            }
            if step_idx == 0 {
                step0_p = den_p.clone();
                step0_s = den_s.clone();
            }

            Self::advance_ode_step(
                guider.sampler,
                sigma,
                sigma_next,
                &mut state_p,
                &mut state_s,
                &den_p,
                &den_s,
                &mut prev_dp,
                &mut prev_ds,
                &mut prev_sigma,
            );
            step_times.push(t_step.elapsed().as_secs_f64());
        }

        Ok(GuiderSampleResult {
            sigmas: sigmas.to_vec(),
            step0_denoised_video: step0_p,
            step0_denoised_audio: step0_s,
            final_video_latent: state_p,
            final_audio_latent: state_s,
            load_s: self.max_load_s,
            sample_wall_s: t_all.elapsed().as_secs_f64(),
            step_times_s: step_times,
            num_resident_blocks: self.num_resident_min,
            cache_stats: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_ode_step(
        sampler: SamplerKind,
        sigma: f32,
        sigma_next: f32,
        state_p: &mut [f32],
        state_s: &mut [f32],
        den_p: &[f32],
        den_s: &[f32],
        prev_dp: &mut Option<Vec<f32>>,
        prev_ds: &mut Option<Vec<f32>>,
        prev_sigma: &mut Option<f32>,
    ) {
        if sigma_next == 0.0 {
            state_p.copy_from_slice(den_p);
            state_s.copy_from_slice(den_s);
            return;
        }
        let dt = sigma_next - sigma;
        let dp: Vec<f32> = state_p
            .iter()
            .zip(den_p.iter())
            .map(|(&x, &d0)| (x - d0) / sigma.max(1e-8))
            .collect();
        let ds: Vec<f32> = state_s
            .iter()
            .zip(den_s.iter())
            .map(|(&x, &d0)| (x - d0) / sigma.max(1e-8))
            .collect();

        match (sampler, prev_dp.as_ref(), prev_ds.as_ref(), *prev_sigma) {
            (
                SamplerKind::Dpmpp2m | SamplerKind::ResMultistep,
                Some(p_dp),
                Some(p_ds),
                Some(p_sig),
            ) if p_sig > sigma => {
                let h = (sigma.max(1e-8) / sigma_next.max(1e-8)).ln();
                let h_prev = (p_sig.max(1e-8) / sigma.max(1e-8)).ln();
                let r = (h / h_prev.max(1e-8)).clamp(0.0, 4.0);
                let c1 = 1.0 + 0.5 * r;
                let c0 = -0.5 * r;
                for i in 0..state_p.len() {
                    state_p[i] += dt * (c1 * dp[i] + c0 * p_dp[i]);
                }
                for i in 0..state_s.len() {
                    state_s[i] += dt * (c1 * ds[i] + c0 * p_ds[i]);
                }
            }
            _ => {
                for i in 0..state_p.len() {
                    state_p[i] += dt * dp[i];
                }
                for i in 0..state_s.len() {
                    state_s[i] += dt * ds[i];
                }
            }
        }
        *prev_dp = Some(dp);
        *prev_ds = Some(ds);
        *prev_sigma = Some(sigma);
    }
}

impl<E> Drop for PersistentDiffusionWorkgroup<E>
where
    E: MultiGpuRankEvaluator,
{
    fn drop(&mut self) {
        for tx in &self.senders {
            let _ = tx.send(WorkerTask::Shutdown);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dinkster_nn::runtime_ext::ContextFuseKind;
    use dinkster_nn::window_plan::{Canonical5DShape, FamilyMediaDescriptor, WindowPlanLayer};

    struct ToyRankEval {
        fail_on_window: Option<usize>,
    }

    impl MultiGpuRankEvaluator for ToyRankEval {
        type Cond = f32; // target clean x0 value

        fn num_resident_blocks(&self) -> usize {
            16
        }
        fn load_seconds(&self) -> f64 {
            0.01
        }
        fn eval_rank_velocity(
            &mut self,
            primary_x: &[f32],
            secondary_x: &[f32],
            sigma: f32,
            _step_idx: usize,
            cond: &f32,
            _geo: LatentGeometry,
            window: Option<&JointWindow>,
            out_primary: &mut [f32],
            out_secondary: &mut [f32],
        ) -> Result<()> {
            if let (Some(bad_idx), Some(jw)) = (self.fail_on_window, window) {
                if jw.joint_idx == bad_idx {
                    bail!("synthetic worker OOM on window {bad_idx}");
                }
            }
            for (o, &x) in out_primary.iter_mut().zip(primary_x.iter()) {
                *o = (x - *cond) / sigma.max(1e-6);
            }
            for (o, &x) in out_secondary.iter_mut().zip(secondary_x.iter()) {
                *o = x / sigma.max(1e-6);
            }
            Ok(())
        }
    }

    #[test]
    fn test_multigpu_guidance_and_window_scatter_gather_and_failure_slot() {
        let wg = PersistentDiffusionWorkgroup::spawn(2, |_r| {
            Ok(ToyRankEval {
                fail_on_window: None,
            })
        })
        .unwrap();

        let guider = CFGGuider {
            cfg_scale: 2.0,
            sampler: SamplerKind::Euler,
            ..Default::default()
        };
        let sigmas = crate::flow_simple_scheduler_sigmas(4, 1.0);
        let geo = LatentGeometry {
            primary_channels: 2,
            vid_f: 1,
            vid_h: 8,
            vid_w: 8,
            secondary_channels: 0,
            secondary_spatial_per_t: 0,
            aud_t: 0,
        };

        // 1. Guidance (pos target = 3.0, neg target = 1.0, cfg = 2.0 -> 1 + 2*(3 - 1) = 5.0!)
        let res_g = wg
            .sample_guidance(
                &guider,
                &3.0f32,
                &1.0f32,
                vec![0.5f32; 2 * 8 * 8],
                Vec::new(),
                &sigmas,
                geo,
            )
            .unwrap();
        for &v in &res_g.final_video_latent {
            assert!((v - 5.0).abs() < 1e-4, "guidance expected 5.0, got {v}");
        }

        // 2. Window Parallel (4 spatial MultiDiffusion tiles scattered across 2 ranks)
        let plan = CompositeWindowPlan::compile(
            FamilyMediaDescriptor::flux_mmdit(),
            Canonical5DShape::bchw(1, 2, 8, 8),
            0,
            vec![WindowPlanLayer::spatial_multidiffusion(
                5,
                5,
                2,
                2,
                ContextFuseKind::Pyramid,
            )],
        )
        .unwrap();
        let res_w = wg
            .sample_window_parallel(
                &guider,
                &plan,
                &3.0f32,
                Some(&1.0f32),
                vec![0.5f32; 2 * 8 * 8],
                Vec::new(),
                &sigmas,
                geo,
            )
            .unwrap();
        for &v in &res_w.final_video_latent {
            assert!((v - 5.0).abs() < 1e-4, "window parallel expected 5.0, got {v}");
        }

        // 3. Failure-flag slot propagation when rank 1 fails on joint_idx == 3
        let wg_fail = PersistentDiffusionWorkgroup::spawn(2, |_r| {
            Ok(ToyRankEval {
                fail_on_window: Some(3),
            })
        })
        .unwrap();
        let err = wg_fail
            .sample_window_parallel(
                &guider,
                &plan,
                &3.0f32,
                Some(&1.0f32),
                vec![0.5f32; 2 * 8 * 8],
                Vec::new(),
                &sigmas,
                geo,
            )
            .err()
            .expect("expected rank failure propagation");
        assert!(format!("{err:#}").contains("Rank 1 failed during window evaluation"));
    }
}
