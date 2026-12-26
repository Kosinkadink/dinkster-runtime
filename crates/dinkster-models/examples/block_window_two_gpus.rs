//! Measures a forward split by blocks over two GPUs against the same model on one GPU.
//!
//! Each device holds the model as it would alone, over one host copy of the weights, and
//! a block window names the blocks it runs (`dinkster_nn::block_pipeline`). One run is one
//! `--case` under per-device memory limits, so that every strategy is measured in a fresh
//! process under the same limits:
//!
//! ```text
//! CUDA_VISIBLE_DEVICES=<a>,<b> cargo run --release -p dinkster-models \
//!     --example block_window_two_gpus -- --model flux --case pipeline \
//!     --models ~/Models --conditioning <dir> --limits 14,14 --reserve 2.5 --out <dir>
//! ```
//!
//! `--conditioning` holds raw float32 files. MiniMax-H3: `plain.raw`, `[tokens, 5120]`
//! prompt rows. Flux.1: `flux_text.raw` `[tokens, 4096]`, `flux_pooled.raw` `[768]` and the
//! same with `_negative` for the second prompt of a `--cfg` run.
//!
//! Cases: `probe` (what one device holds beside the blocks, for `--reserve`), `one` (one
//! device under `--limits`), `pipeline`, `overlapped` (a pipeline whose second stage runs
//! one prediction of a `--cfg` step while the first stage runs the other; the overlap is
//! this example's, not the shared runner's), `guidance` (one whole model per device, one
//! prediction each), `ring` and `ring_fp8` (MiniMax-H3), `moving` (the cut between the
//! devices moves between samples), `refusal` (windows that cannot be placed, then the
//! same models without windows) and `controls` (what a block window must refuse).
//!
//! The sampler is plain Euler over the model's schedule, the same for every case, so that
//! cases compare with each other; it is not the sampler a workflow uses.

use anyhow::{bail, Context, Result};
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{ComputeBackend, CudaBackend, HostRamPool, PoolUse};
use dinkster_models::flux::{simple_sample_schedule, FluxEngine};
use dinkster_models::minimax_h3::{
    parse_h3_pdd_sigmas, pdd_simple_scheduler_sigmas, pytorch_cpu_randn_f32,
    simple_scheduler_sigmas, H3Conditioning, MiniMaxH3ControlHook, MiniMaxH3Model,
};
use dinkster_nn::adapter_hooks::AdapterHookSpec;
use dinkster_nn::runtime_ext::AttentionConfig;
use dinkster_nn::{
    copy_between_stages, pool_stats, run_block_pipeline, split_blocks_by_room, BlockSpan,
    BlockWindowDoesNotFit, CarriedBuf, ExecutionContext, HandOver, StageLink, Usp2dConfig,
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::SamplerKind;
use serde_json::{json, Value};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const GIB: f64 = (1u64 << 30) as f64;

/// The latents of one sample, one vector per stream of the model.
type Latents = Vec<Vec<f32>>;

/// One device's copy of a model, with what a forward on it needs.
trait Stage: Sized {
    fn backend(&self) -> &Arc<CudaBackend>;
    fn block_bytes(&self) -> Vec<usize>;
    fn set_window(&mut self, window: Option<Range<usize>>) -> Result<()>;
    fn window(&self) -> Option<Range<usize>>;
    fn forward(
        &mut self,
        x: &Latents,
        sigma: f32,
        cond: usize,
        span: BlockSpan<'_>,
    ) -> Result<Option<Latents>>;
    fn idle(&mut self);
    fn begin_step(&mut self, sigma: f32, max_sigma: f32) -> Result<()>;
    /// Attaches the adapter in `lora` as runtime hooks and returns the sites it matched.
    fn attach_hooks(&mut self, lora: &Path) -> Result<usize>;
    /// Attaches a control, which a block window does not carry between devices.
    fn attach_control(&mut self);
    /// The addresses of the host copies of the weights this stage reads.
    fn host_owners(&self) -> Vec<usize>;
    fn resident_blocks(&self) -> usize;
    fn ring(
        _stages: &mut [Self],
        _clique: &MultiGpuCommClique,
        _fp8: bool,
        _x: &Latents,
        _sigma: f32,
        _cond: usize,
    ) -> Result<Latents> {
        bail!("this model has no sequence split")
    }
    fn ring_capacity(_stages: &[Self], _fp8: bool) -> Result<usize> {
        bail!("this model has no sequence split")
    }
}

trait Family {
    type S: Stage;
    fn name(&self) -> String;
    fn load(&self, backend: &Arc<CudaBackend>) -> Result<Self::S>;
    fn noise(&self) -> Latents;
    fn sigmas(&self, steps: usize) -> Result<Vec<f32>>;
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if bytes.len() % 4 != 0 {
        bail!("{} is not a whole number of float32 values", path.display());
    }
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

// ---------------------------------------------------------------------------------------
// MiniMax-H3
// ---------------------------------------------------------------------------------------

struct H3Given {
    refined: Vec<Vec<u8>>,
    tags: Vec<Vec<i64>>,
    dims: [usize; 4],
    cond: H3Conditioning,
    attn: AttentionConfig,
}

struct H3Family {
    checkpoint: PathBuf,
    /// The prompt rows of each conditioning, `[tokens, 5120]`.
    hidden: Vec<Vec<f32>>,
    dims: [usize; 4],
    steps: usize,
    given: OnceLock<Arc<H3Given>>,
}

struct H3Stage {
    model: MiniMaxH3Model,
    ctx: ExecutionContext,
    given: Arc<H3Given>,
    control: Option<Box<NoControl>>,
}

/// A control that changes nothing; only its presence matters.
struct NoControl;

impl MiniMaxH3ControlHook for NoControl {
    unsafe fn on_precompute_step(
        &mut self,
        _backend: &CudaBackend,
        _adaln_curve: Option<(&[f32], usize, usize)>,
        _unique_t: &[f32],
        _h_init_bf16: *const c_void,
        _seg_ids_dev: *const i32,
        _cos_dev: *const f32,
        _sin_dev: *const f32,
        _seq_len: usize,
        _cond_img_spans: &[(usize, usize)],
        _audio_spans: &[(usize, usize)],
        _target_video_start: usize,
        _target_video_rows: usize,
        _vid_t: usize,
        _h_tok: usize,
        _w_tok: usize,
        _seq_layout: &dinkster_nn::runtime_ext::SequenceLayout,
        _attn_cfg: &AttentionConfig,
    ) -> Result<()> {
        Ok(())
    }

    unsafe fn on_inject_after_block(
        &mut self,
        _backend: &CudaBackend,
        _base_block_idx: usize,
        _h_bf16: *mut c_void,
        _seq_len: usize,
        _audio_spans: &[(usize, usize)],
        _target_video_start: usize,
        _vid_t: usize,
        _h_tok: usize,
        _w_tok: usize,
    ) -> Result<()> {
        Ok(())
    }
}

impl H3Family {
    const VIDEO_CHANNELS: usize = 24;
    const AUDIO_CHANNELS: usize = 32;
    const TEXT_WIDTH: usize = 5120;

    fn schedule(&self) -> Result<Vec<f32>> {
        let st = SafetensorsFile::open(&self.checkpoint)?;
        Ok(match parse_h3_pdd_sigmas(&st) {
            Some(pdd) => pdd_simple_scheduler_sigmas(&pdd, self.steps),
            None => simple_scheduler_sigmas(self.steps),
        })
    }
}

impl Family for H3Family {
    type S = H3Stage;

    fn name(&self) -> String {
        let [t, h, w, a] = self.dims;
        format!("minimax_h3 latent {t}x{h}x{w}, audio {a}")
    }

    fn load(&self, backend: &Arc<CudaBackend>) -> Result<H3Stage> {
        let sigmas = self.schedule()?;
        let attn = AttentionConfig::default();
        let mut model = MiniMaxH3Model::load(
            backend,
            &self.checkpoint,
            None,
            1.0,
            16384,
            16384,
            8,
            &attn,
            Some(&sigmas),
            0,
        )?;
        model.prehoist_sigmas(&sigmas)?;
        let ctx = ExecutionContext::from_backend(backend);
        let given = match self.given.get() {
            Some(given) => Arc::clone(given),
            None => {
                let mut refined = Vec::new();
                let mut tags = Vec::new();
                for hidden in &self.hidden {
                    let tokens = hidden.len() / Self::TEXT_WIDTH;
                    refined.push(model.refine_text_embeds_with_context(&ctx, hidden, tokens)?);
                    tags.push(vec![1i64; tokens]);
                }
                let given = Arc::new(H3Given {
                    refined,
                    tags,
                    dims: self.dims,
                    cond: H3Conditioning::default(),
                    attn,
                });
                Arc::clone(self.given.get_or_init(|| given))
            }
        };
        Ok(H3Stage { model, ctx, given, control: None })
    }

    fn noise(&self) -> Latents {
        let [t, h, w, a] = self.dims;
        vec![
            pytorch_cpu_randn_f32(42, Self::VIDEO_CHANNELS * t * h * w),
            pytorch_cpu_randn_f32(4200, Self::AUDIO_CHANNELS * 2 * a),
        ]
    }

    fn sigmas(&self, _steps: usize) -> Result<Vec<f32>> {
        self.schedule()
    }
}

impl Stage for H3Stage {
    fn backend(&self) -> &Arc<CudaBackend> {
        self.ctx.backend()
    }

    fn block_bytes(&self) -> Vec<usize> {
        self.model.block_device_bytes()
    }

    fn set_window(&mut self, window: Option<Range<usize>>) -> Result<()> {
        self.model.set_block_window(window)
    }

    fn window(&self) -> Option<Range<usize>> {
        self.model.block_window()
    }

    fn forward(
        &mut self,
        x: &Latents,
        sigma: f32,
        cond: usize,
        span: BlockSpan<'_>,
    ) -> Result<Option<Latents>> {
        let g = &self.given;
        let [t, h, w, a] = g.dims;
        let ctx = &mut self.ctx;
        Ok(self
            .model
            .with_adapter_hooks_placed(|model| {
                model.forward_span_velocity_with_context(
                    ctx,
                    &g.refined[cond],
                    &g.tags[cond],
                    &x[0],
                    &x[1],
                    t,
                    h,
                    w,
                    a,
                    sigma,
                    &g.cond,
                    &g.attn,
                    span,
                )
            })?
            .map(|(video, audio)| vec![video, audio]))
    }

    fn idle(&mut self) {
        self.ctx.leave_workspace_idle();
    }

    fn begin_step(&mut self, sigma: f32, max_sigma: f32) -> Result<()> {
        self.model.update_hook_step_scales(sigma, max_sigma, 1, None).map(drop)
    }

    fn attach_hooks(&mut self, lora: &Path) -> Result<usize> {
        self.model.attach_adapter_hooks(vec![AdapterHookSpec::new_bypass(lora, 1.0)])
    }

    fn attach_control(&mut self) {
        let control = self.control.insert(Box::new(NoControl));
        let hook: *mut dyn MiniMaxH3ControlHook = &mut **control;
        unsafe { self.model.set_control_hooks(vec![hook]) };
    }

    fn host_owners(&self) -> Vec<usize> {
        self.model
            .host_weight_owners()
            .iter()
            .map(|owner| Arc::as_ptr(owner) as *const () as usize)
            .collect()
    }

    fn resident_blocks(&self) -> usize {
        self.model.num_resident_blocks()
    }

    fn ring(
        stages: &mut [Self],
        clique: &MultiGpuCommClique,
        fp8: bool,
        x: &Latents,
        sigma: f32,
        cond: usize,
    ) -> Result<Latents> {
        let given = Arc::clone(&stages[0].given);
        let [t, h, w, a] = given.dims;
        let config = Usp2dConfig::new(1, stages.len(), fp8)?;
        let mut ranks: Vec<(&MiniMaxH3Model, &mut ExecutionContext)> =
            stages.iter_mut().map(|s| (&s.model, &mut s.ctx)).collect();
        let (video, audio) = MiniMaxH3Model::forward_usp2d_velocity(
            &mut ranks,
            clique,
            config,
            &given.refined[cond],
            &given.tags[cond],
            &x[0],
            &x[1],
            t,
            h,
            w,
            a,
            sigma,
            &given.cond,
            &given.attn,
        )?;
        Ok(vec![video, audio])
    }

    fn ring_capacity(stages: &[Self], fp8: bool) -> Result<usize> {
        let given = &stages[0].given;
        let config = Usp2dConfig::new(1, stages.len(), fp8)?;
        Ok(given
            .tags
            .iter()
            .map(|tags| {
                stages[0].model.sequence_capacity(config, tags.len(), given.dims, &given.cond)
            })
            .max()
            .unwrap_or(0))
    }
}

// ---------------------------------------------------------------------------------------
// Flux.1
// ---------------------------------------------------------------------------------------

struct FluxGiven {
    /// `[tokens, 4096]` text rows and the `[768]` pooled vector of each conditioning.
    text: Vec<Vec<f32>>,
    pooled: Vec<Vec<f32>>,
    guidance: f32,
    side: usize,
}

struct FluxFamily {
    checkpoint: PathBuf,
    given: Arc<FluxGiven>,
}

struct FluxStage {
    engine: FluxEngine,
    given: Arc<FluxGiven>,
}

impl FluxFamily {
    const TEXT_WIDTH: usize = 4096;
    const CHANNELS: usize = 16;
}

impl Family for FluxFamily {
    type S = FluxStage;

    fn name(&self) -> String {
        format!("flux1 latent {0}x{0}", self.given.side)
    }

    fn load(&self, backend: &Arc<CudaBackend>) -> Result<FluxStage> {
        Ok(FluxStage {
            engine: FluxEngine::load(backend, &self.checkpoint)?,
            given: Arc::clone(&self.given),
        })
    }

    fn noise(&self) -> Latents {
        vec![pytorch_cpu_randn_f32(42, Self::CHANNELS * self.given.side * self.given.side)]
    }

    fn sigmas(&self, steps: usize) -> Result<Vec<f32>> {
        simple_sample_schedule(steps, SamplerKind::Euler)
    }
}

impl Stage for FluxStage {
    fn backend(&self) -> &Arc<CudaBackend> {
        self.engine.backend()
    }

    fn block_bytes(&self) -> Vec<usize> {
        self.engine.block_device_bytes()
    }

    fn set_window(&mut self, window: Option<Range<usize>>) -> Result<()> {
        self.engine.set_block_window(window)
    }

    fn window(&self) -> Option<Range<usize>> {
        self.engine.block_window()
    }

    fn forward(
        &mut self,
        x: &Latents,
        sigma: f32,
        cond: usize,
        span: BlockSpan<'_>,
    ) -> Result<Option<Latents>> {
        let g = Arc::clone(&self.given);
        let tokens = g.text[cond].len() / FluxFamily::TEXT_WIDTH;
        Ok(self
            .engine
            .forward_span_host_f32(
                &x[0],
                &[sigma],
                &g.text[cond],
                tokens,
                Some(&g.pooled[cond]),
                Some(&[g.guidance]),
                1,
                g.side,
                g.side,
                span,
            )?
            .map(|image| vec![image]))
    }

    fn idle(&mut self) {
        self.engine.leave_workspace_idle();
    }

    fn begin_step(&mut self, sigma: f32, max_sigma: f32) -> Result<()> {
        self.engine.update_hook_step_scales(sigma, max_sigma, 1, None).map(drop)
    }

    fn attach_hooks(&mut self, lora: &Path) -> Result<usize> {
        self.engine.attach_adapter_hooks(vec![AdapterHookSpec::new_bypass(lora, 1.0)])
    }

    fn attach_control(&mut self) {
        // A residual for the first double block. It is never read: the window is refused.
        let blocks = self.engine.depth_double();
        let mut double = vec![None; blocks];
        double[0] = Some((std::ptr::NonNull::<c_void>::dangling().as_ptr() as *const c_void, 1.0));
        self.engine.set_control_residual_slots(double, vec![None; self.engine.depth_single()]);
    }

    fn host_owners(&self) -> Vec<usize> {
        self.engine
            .host_weight_owners()
            .iter()
            .map(|owner| Arc::as_ptr(owner) as *const () as usize)
            .collect()
    }

    fn resident_blocks(&self) -> usize {
        self.engine.num_resident_blocks()
    }
}

// ---------------------------------------------------------------------------------------
// Strategies and the sampler
// ---------------------------------------------------------------------------------------

enum Plan {
    /// Every prediction on the first stage.
    One,
    /// Each prediction through the stages in order, each running its block window.
    Pipeline,
    /// The same, with the two predictions of a guided step overlapped: the second stage
    /// runs the first prediction while the first stage runs the second.
    Overlapped,
    /// One prediction on each stage at the same time, each holding the whole model.
    Guidance,
    Ring { fp8: bool },
}

#[derive(Default)]
struct Handoff {
    copies: Cell<usize>,
    bytes: Cell<usize>,
    seconds: Cell<f64>,
}

struct Runner<S: Stage> {
    stages: Vec<S>,
    plan: Plan,
    link: Option<StageLink>,
    clique: Option<Arc<MultiGpuCommClique>>,
    handoff: Handoff,
}

/// Lets a stage that is used by one thread at a time cross to that thread.
struct OnItsThread<T>(T);
unsafe impl<T> Send for OnItsThread<T> {}

impl<S: Stage> Runner<S> {
    fn backends(&self) -> Vec<Arc<CudaBackend>> {
        self.stages.iter().map(|s| Arc::clone(s.backend())).collect()
    }

    fn predict(&mut self, x: &Latents, sigma: f32, conds: usize) -> Result<Vec<Latents>> {
        match self.plan {
            Plan::One => (0..conds)
                .map(|cond| {
                    self.stages[0]
                        .forward(x, sigma, cond, BlockSpan::whole())?
                        .context("a whole forward returned no prediction")
                })
                .collect(),
            Plan::Pipeline => {
                let backends = self.backends();
                let link = self.link.as_ref().context("a pipeline needs a link")?;
                let handoff = &self.handoff;
                let stages = RefCell::new(&mut self.stages);
                (0..conds)
                    .map(|cond| {
                        // SAFETY: `backends[s]` is the backend of `stages[s]`, whose forward
                        // is the model's own over a span and names its own workspace. The
                        // span reaches it with its buffers unchanged, timing aside, and a
                        // stage's workspace is let go only by `idle`.
                        unsafe {
                            run_block_pipeline(
                                &backends,
                                link,
                                |s, span| {
                                    let BlockSpan { receive, hand_on } = span;
                                    let hand_on: Option<&mut HandOver<'_>> = match hand_on {
                                        Some(hand_on) => Some(hand_on),
                                        None => None,
                                    };
                                    let mut timed;
                                    let span = match receive {
                                        Some(inner) => {
                                            timed = |be: &Arc<CudaBackend>, bufs: &[CarriedBuf]| {
                                                let began = Instant::now();
                                                let done = inner(be, bufs);
                                                handoff.copies.set(handoff.copies.get() + 1);
                                                handoff.bytes.set(
                                                    handoff.bytes.get()
                                                        + bufs.iter().map(|b| b.bytes).sum::<usize>(),
                                                );
                                                handoff.seconds.set(
                                                    handoff.seconds.get()
                                                        + began.elapsed().as_secs_f64(),
                                                );
                                                done
                                            };
                                            BlockSpan { receive: Some(&mut timed), hand_on }
                                        }
                                        None => BlockSpan { receive: None, hand_on },
                                    };
                                    stages.borrow_mut()[s].forward(x, sigma, cond, span)
                                },
                                |s| stages.borrow_mut()[s].idle(),
                            )
                        }
                    })
                    .collect()
            }
            Plan::Overlapped => self.predict_overlapped(x, sigma, conds),
            Plan::Guidance => {
                if conds == 1 {
                    return Ok(vec![self.stages[0]
                        .forward(x, sigma, 0, BlockSpan::whole())?
                        .context("a whole forward returned no prediction")?]);
                }
                let (first, second) = self.stages.split_at_mut(1);
                let other = OnItsThread(&mut second[0]);
                let (a, b) = std::thread::scope(|scope| {
                    let peer = scope.spawn(move || {
                        let other = other;
                        other.0.forward(x, sigma, 1, BlockSpan::whole()).map(OnItsThread)
                    });
                    let a = first[0].forward(x, sigma, 0, BlockSpan::whole());
                    (a, peer.join().expect("the second device's thread panicked").map(|p| p.0))
                });
                first[0].backend().bind_thread();
                Ok(vec![
                    a?.context("a whole forward returned no prediction")?,
                    b?.context("a whole forward returned no prediction")?,
                ])
            }
            Plan::Ring { fp8 } => {
                let clique = self.clique.clone().context("ring needs a clique")?;
                (0..conds).map(|cond| S::ring(&mut self.stages, &clique, fp8, x, sigma, cond)).collect()
            }
        }
    }

    /// The predictions of one step through two stages, with stage 1 running a prediction's
    /// blocks while stage 0 runs the next prediction's. Stage 0 waits until stage 1 has
    /// copied its hidden state before it writes the next one over it.
    fn predict_overlapped(&mut self, x: &Latents, sigma: f32, conds: usize) -> Result<Vec<Latents>> {
        if self.stages.len() != 2 {
            bail!("overlapped predictions are written for two stages");
        }
        let clique = self.clique.clone();
        let (first, second) = self.stages.split_at_mut(1);
        let first = &mut first[0];
        let src_be = Arc::clone(first.backend());
        let second = OnItsThread(&mut second[0]);
        let (hand, handed) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>)>();
        let (copied, was_copied) = std::sync::mpsc::channel::<()>();
        let (ran, peer) = std::thread::scope(|scope| {
            let peer = scope.spawn(move || -> Result<(Vec<Latents>, usize, usize, f64)> {
                let second = second;
                let mut outs = Vec::new();
                let (mut copies, mut bytes, mut seconds) = (0usize, 0usize, 0f64);
                for (cond, from) in handed {
                    let mut receive = |be: &Arc<CudaBackend>, dst: &[CarriedBuf]| -> Result<()> {
                        let began = Instant::now();
                        if dst.len() != from.len() || dst.iter().zip(&from).any(|(d, f)| d.bytes != f.1) {
                            bail!("the stages disagree on the hidden state they carry");
                        }
                        for (d, &(ptr, n)) in dst.iter().zip(&from) {
                            // SAFETY: `from` is stage 0's hidden state in its own
                            // workspace, which stage 0 leaves as it is until `copied`
                            // is answered below; `dst` is this stage's own workspace.
                            unsafe {
                                copy_between_stages(clique.as_deref(), false, 1, be, d.ptr, 0, &src_be, ptr as *const c_void, n)?;
                            }
                            bytes += n;
                        }
                        be.bind_thread();
                        be.sync_compute()?;
                        copies += 1;
                        seconds += began.elapsed().as_secs_f64();
                        let _ = copied.send(());
                        Ok(())
                    };
                    let span = BlockSpan { receive: Some(&mut receive), hand_on: None };
                    outs.push(
                        second.0.forward(x, sigma, cond, span)?.context("the last stage returned no prediction")?,
                    );
                }
                Ok((outs, copies, bytes, seconds))
            });
            let mut run_first = || -> Result<()> {
                for cond in 0..conds {
                    first.backend().bind_thread();
                    let mut from = Vec::new();
                    let mut hand_on = |_: &Arc<CudaBackend>, src: &[CarriedBuf]| -> Result<()> {
                        from = src.iter().map(|b| (b.ptr as usize, b.bytes)).collect();
                        Ok(())
                    };
                    first.forward(x, sigma, cond, BlockSpan { receive: None, hand_on: Some(&mut hand_on) })?;
                    // A stage 1 that failed has hung up; its error is reported below.
                    if hand.send((cond, from)).is_err() || was_copied.recv().is_err() {
                        break;
                    }
                }
                Ok(())
            };
            let ran = run_first();
            drop(hand);
            (ran, peer.join().expect("the second stage's thread panicked"))
        });
        for stage in &mut self.stages {
            stage.backend().bind_thread();
            stage.idle();
        }
        self.stages[0].backend().bind_thread();
        ran?;
        let (outs, copies, bytes, seconds) = peer?;
        self.handoff.copies.set(self.handoff.copies.get() + copies);
        self.handoff.bytes.set(self.handoff.bytes.get() + bytes);
        self.handoff.seconds.set(self.handoff.seconds.get() + seconds);
        Ok(outs)
    }

    /// One sample: plain Euler from `noise` over `sigmas`. Returns the latents and the
    /// seconds each step took.
    fn sample(&mut self, noise: &Latents, sigmas: &[f32], cfg: f32) -> Result<(Latents, Vec<f64>)> {
        let conds = if cfg == 1.0 { 1 } else { 2 };
        let mut x = noise.clone();
        let mut step_seconds = Vec::new();
        for pair in sigmas.windows(2) {
            let began = Instant::now();
            for stage in &mut self.stages {
                stage.backend().bind_thread();
                stage.begin_step(pair[0], sigmas[0])?;
            }
            let predictions = self.predict(&x, pair[0], conds)?;
            let dt = pair[1] - pair[0];
            for (k, stream) in x.iter_mut().enumerate() {
                for (i, value) in stream.iter_mut().enumerate() {
                    let v = if conds == 2 {
                        let (pos, neg) = (predictions[0][k][i], predictions[1][k][i]);
                        neg + cfg * (pos - neg)
                    } else {
                        predictions[0][k][i]
                    };
                    *value += dt * v;
                }
            }
            step_seconds.push(began.elapsed().as_secs_f64());
        }
        Ok((x, step_seconds))
    }
}

// ---------------------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------------------

fn round(value: f64, places: i32) -> f64 {
    let scale = 10f64.powi(places);
    (value * scale).round() / scale
}

fn gib(bytes: usize) -> f64 {
    round(bytes as f64 / GIB, 3)
}

fn card(stage: &impl Stage) -> Value {
    let be = stage.backend();
    let pool = pool_stats(be);
    let budget = be.vram_budget_bytes();
    json!({
        "device": be.device_ordinal(),
        "limit_gib": if budget > (1usize << 46) { Value::Null } else { json!(gib(budget)) },
        "weights_gib": gib(pool.held_for(PoolUse::Weights)),
        "weight_ring_gib": gib(pool.held_for(PoolUse::WeightRing)),
        "workspace_gib": gib(pool.held_for(PoolUse::Workspace)),
        "exportable_gib": gib(pool.held_for(PoolUse::Exportable)),
        "allocated_gib": gib(be.allocated_vram_bytes()),
        "peak_gib": gib(be.peak_vram_bytes()),
        "refused": pool.refused,
        "window": stage.window().map(|w| json!([w.start, w.end])),
        // Blocks outside a window hold no memory and are never streamed.
        "blocks_on_device_whole": match stage.window() {
            Some(w) => stage.resident_blocks().min(w.len()),
            None => stage.resident_blocks(),
        },
    })
}

fn fnv(latents: &Latents) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for stream in latents {
        for value in stream {
            for byte in value.to_le_bytes() {
                hash = (hash ^ byte as u64).wrapping_mul(0x100000001b3);
            }
        }
    }
    format!("{hash:016x}")
}

fn closeness(a: &Latents, b: &Latents) -> Value {
    let (mut dot, mut na, mut nb, mut max_abs) = (0f64, 0f64, 0f64, 0f64);
    let mut equal = a.len() == b.len();
    for (sa, sb) in a.iter().zip(b) {
        equal &= sa.len() == sb.len();
        for (&x, &y) in sa.iter().zip(sb) {
            equal &= x.to_bits() == y.to_bits();
            let (x, y) = (x as f64, y as f64);
            dot += x * y;
            na += x * x;
            nb += y * y;
            max_abs = max_abs.max((x - y).abs());
        }
    }
    json!({
        "identical": equal,
        "cosine": dot / (na.sqrt() * nb.sqrt()).max(1e-30),
        "max_abs_difference": max_abs,
    })
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[sorted.len() / 2]
}

struct Args {
    model: String,
    case: String,
    label: String,
    models: PathBuf,
    conditioning: PathBuf,
    out: PathBuf,
    limits: Vec<f64>,
    reserve: f64,
    steps: usize,
    samples: usize,
    cfg: f32,
    link: String,
    lora: Option<PathBuf>,
    reference: Option<String>,
    checkpoint: Option<String>,
    frames: usize,
    height: usize,
    width: usize,
    audio: usize,
    side: usize,
}

impl Args {
    fn parse() -> Result<Self> {
        let mut a = Self {
            model: String::new(),
            case: String::new(),
            label: String::new(),
            models: PathBuf::new(),
            conditioning: PathBuf::new(),
            out: PathBuf::new(),
            limits: Vec::new(),
            reserve: 0.0,
            steps: 4,
            samples: 3,
            cfg: 1.0,
            link: "peer".into(),
            lora: None,
            reference: None,
            checkpoint: None,
            frames: 17,
            height: 720,
            width: 1280,
            audio: 93,
            side: 1024,
        };
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let mut value = || args.next().with_context(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--model" => a.model = value()?,
                "--case" => a.case = value()?,
                "--label" => a.label = value()?,
                "--models" => a.models = value()?.into(),
                "--conditioning" => a.conditioning = value()?.into(),
                "--out" => a.out = value()?.into(),
                "--limits" => {
                    a.limits = value()?
                        .split(',')
                        .map(|v| v.parse::<f64>().context("--limits takes GiB values"))
                        .collect::<Result<_>>()?
                }
                "--reserve" => a.reserve = value()?.parse()?,
                "--steps" => a.steps = value()?.parse()?,
                "--samples" => a.samples = value()?.parse()?,
                "--cfg" => a.cfg = value()?.parse()?,
                "--link" => a.link = value()?,
                "--lora" => a.lora = Some(value()?.into()),
                "--reference" => a.reference = Some(value()?),
                "--checkpoint" => a.checkpoint = Some(value()?),
                "--frames" => a.frames = value()?.parse()?,
                "--height" => a.height = value()?.parse()?,
                "--width" => a.width = value()?.parse()?,
                "--audio" => a.audio = value()?.parse()?,
                "--side" => a.side = value()?.parse()?,
                other => bail!("unknown argument {other}"),
            }
        }
        if a.label.is_empty() {
            a.label = a.case.clone();
        }
        if a.model.is_empty() || a.case.is_empty() || a.out.as_os_str().is_empty() {
            bail!("--model, --case and --out are required");
        }
        Ok(a)
    }

    /// The budget of device `i`: its limit, or everything the device has without one.
    fn budget(&self, i: usize) -> usize {
        match self.limits.get(i) {
            Some(&limit) if limit > 0.0 => (limit * GIB) as usize,
            _ => usize::MAX,
        }
    }

    fn room(&self, i: usize) -> usize {
        match self.limits.get(i) {
            Some(&limit) if limit > 0.0 => ((limit - self.reserve).max(0.0) * GIB) as usize,
            _ => usize::MAX / 4,
        }
    }
}

fn open<F: Family>(family: &F, args: &Args, devices: usize) -> Result<Vec<F::S>> {
    if CudaBackend::device_count() < devices {
        bail!("this case needs {devices} visible devices");
    }
    let mut stages = Vec::new();
    for device in 0..devices {
        let backend = CudaBackend::new_on_device(device, args.budget(device))?;
        backend.bind_thread();
        let began = Instant::now();
        let mut stage = family.load(&backend)?;
        eprintln!("loaded on device {device} in {:.1} s", began.elapsed().as_secs_f64());
        if let Some(lora) = &args.lora {
            let sites = stage.attach_hooks(lora)?;
            eprintln!("adapter hooks on device {device}: {sites} sites");
            if sites == 0 {
                bail!("the adapter matched no site of the model");
            }
        }
        stages.push(stage);
    }
    Ok(stages)
}

fn link_for<S: Stage>(stages: &[S], kind: &str, large_bytes: usize) -> Result<(StageLink, Option<Arc<MultiGpuCommClique>>, Value)> {
    match kind {
        "peer" => {
            let backends = stages.iter().map(|s| Arc::clone(s.backend())).collect();
            let clique = MultiGpuCommClique::new(backends, 1024, large_bytes.max(1 << 20))?;
            let direct = clique.has_direct_p2p();
            Ok((
                StageLink::Clique(Arc::clone(&clique)),
                Some(clique),
                json!({"kind": "clique", "direct_peer_access": direct}),
            ))
        }
        "host" => Ok((StageLink::Host, None, json!({"kind": "host memory"}))),
        other => bail!("unknown --link {other}; expected peer or host"),
    }
}

fn apply_bounds<S: Stage>(stages: &mut [S], bounds: &[usize]) -> Result<f64> {
    let began = Instant::now();
    // Blocks leave a device before they join the other, so neither holds both sets.
    for (s, stage) in stages.iter_mut().enumerate() {
        stage.backend().bind_thread();
        let (start, end) = (bounds[s], bounds[s + 1]);
        let shrinks = stage.window().is_none_or(|w| start >= w.start && end <= w.end);
        if shrinks {
            stage.set_window(Some(start..end))?;
        }
    }
    for (s, stage) in stages.iter_mut().enumerate() {
        stage.backend().bind_thread();
        stage.set_window(Some(bounds[s]..bounds[s + 1]))?;
    }
    Ok(began.elapsed().as_secs_f64())
}

fn lift_windows<S: Stage>(stages: &mut [S]) -> Result<()> {
    for stage in stages {
        stage.backend().bind_thread();
        stage.set_window(None)?;
    }
    Ok(())
}

fn one_host_copy<S: Stage>(stages: &[S]) -> bool {
    let first = stages[0].host_owners();
    !first.is_empty() && stages.iter().all(|s| s.host_owners() == first)
}

struct Timed {
    record: Value,
    last: Latents,
}

/// A first sample, which places weights and captures graphs, then `samples` timed ones.
fn timed<S: Stage>(runner: &mut Runner<S>, noise: &Latents, sigmas: &[f32], args: &Args) -> Result<Timed> {
    let began = Instant::now();
    let (first, first_steps) = runner.sample(noise, sigmas, args.cfg)?;
    let first_seconds = began.elapsed().as_secs_f64();
    runner.handoff = Handoff::default();
    let mut seconds = Vec::new();
    let mut steps = Vec::new();
    let mut last = first.clone();
    let mut repeatable = true;
    for _ in 0..args.samples {
        let began = Instant::now();
        let (out, step_seconds) = runner.sample(noise, sigmas, args.cfg)?;
        seconds.push(began.elapsed().as_secs_f64());
        steps.extend(step_seconds);
        repeatable &= fnv(&out) == fnv(&first);
        last = out;
    }
    let copies = runner.handoff.copies.get().max(1) as f64;
    let record = json!({
        "first_sample_seconds": round(first_seconds, 3),
        "first_sample_step_seconds": first_steps.iter().map(|s| round(*s, 4)).collect::<Vec<_>>(),
        "sample_seconds": seconds.iter().map(|s| round(*s, 4)).collect::<Vec<_>>(),
        "median_sample_seconds": round(median(&seconds), 4),
        "median_step_seconds": round(median(&steps), 4),
        "samples_identical_to_first": repeatable,
        "handoff": if runner.handoff.copies.get() > 0 {
            json!({
                "copies_per_sample": runner.handoff.copies.get() / args.samples.max(1),
                "mib_per_copy": round(runner.handoff.bytes.get() as f64 / copies / (1 << 20) as f64, 1),
                "milliseconds_per_copy": round(runner.handoff.seconds.get() / copies * 1e3, 2),
            })
        } else {
            Value::Null
        },
        "digest": fnv(&last),
    });
    Ok(Timed { record, last })
}

fn save(args: &Args, name: &str, latents: &Latents) -> Result<()> {
    for (k, stream) in latents.iter().enumerate() {
        let path = args.out.join(format!("{name}.{k}.f32"));
        let bytes: Vec<u8> = stream.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(())
}

fn load_saved(args: &Args, name: &str, streams: usize) -> Result<Latents> {
    (0..streams).map(|k| read_f32(&args.out.join(format!("{name}.{k}.f32")))).collect()
}

fn against_reference(args: &Args, latents: &Latents) -> Result<Value> {
    Ok(match &args.reference {
        Some(name) => {
            let reference = load_saved(args, name, latents.len())?;
            json!({"reference": name, "closeness": closeness(latents, &reference)})
        }
        None => Value::Null,
    })
}

fn split<S: Stage>(stages: &[S], args: &Args, previous: Option<&[usize]>) -> (Vec<usize>, Vec<usize>, Option<Vec<usize>>) {
    let blocks = stages[0].block_bytes();
    let room: Vec<usize> = (0..stages.len()).map(|i| args.room(i)).collect();
    let bounds = split_blocks_by_room(&blocks, &room, previous);
    (blocks, room, bounds)
}

fn run<F: Family>(family: &F, args: &Args) -> Result<Value> {
    let sigmas = family.sigmas(args.steps)?;
    let noise = family.noise();
    HostRamPool::global().reset_stats();
    let mut record = json!({
        "model": family.name(),
        "case": args.case,
        "label": args.label,
        "steps": sigmas.len() - 1,
        "cfg": args.cfg,
        "limits_gib": args.limits,
        "reserve_gib": args.reserve,
        "adapter_hooks": args.lora.as_ref().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()),
    });
    let mut put = |key: &str, value: Value| record[key] = value;

    match args.case.as_str() {
        "probe" => {
            let stages = open(family, args, 1)?;
            let blocks = stages[0].block_bytes();
            let mut runner = Runner { stages, plan: Plan::One, link: None, clique: None, handoff: Handoff::default() };
            let out = timed(&mut runner, &noise, &sigmas, args)?;
            let be = Arc::clone(runner.stages[0].backend());
            let total: usize = blocks.iter().sum();
            put("timing", out.record);
            put("cards", json!([card(&runner.stages[0])]));
            put(
                "blocks",
                json!({
                    "count": blocks.len(),
                    "total_gib": gib(total),
                    "largest_gib": gib(blocks.iter().copied().max().unwrap_or(0)),
                    "smallest_gib": gib(blocks.iter().copied().min().unwrap_or(0)),
                }),
            );
            put("beside_blocks_at_peak_gib", json!(gib(be.peak_vram_bytes().saturating_sub(total))));
            save(args, &args.label, &out.last)?;
        }
        "one" => {
            let stages = open(family, args, 1)?;
            let mut runner = Runner { stages, plan: Plan::One, link: None, clique: None, handoff: Handoff::default() };
            let out = timed(&mut runner, &noise, &sigmas, args)?;
            put("timing", out.record);
            put("cards", json!([card(&runner.stages[0])]));
            put("against", against_reference(args, &out.last)?);
            save(args, &args.label, &out.last)?;
        }
        "pipeline" | "overlapped" => {
            let mut stages = open(family, args, 2)?;
            put("one_host_copy", json!(one_host_copy(&stages)));
            let (blocks, room, bounds) = split(&stages, args, None);
            put("room_gib", json!(room.iter().map(|r| gib(*r)).collect::<Vec<_>>()));
            let Some(bounds) = bounds else {
                bail!(
                    "no split: blocks of {:.2} GiB do not fit rooms of {:?} GiB",
                    blocks.iter().sum::<usize>() as f64 / GIB,
                    room.iter().map(|r| gib(*r)).collect::<Vec<_>>()
                );
            };
            let placing = apply_bounds(&mut stages, &bounds)?;
            put("bounds", json!(bounds));
            put("set_windows_seconds", json!(round(placing, 3)));
            let (link, clique, how) = link_for(&stages, &args.link, 0)?;
            put("link", how);
            let plan = if args.case == "overlapped" { Plan::Overlapped } else { Plan::Pipeline };
            let mut runner = Runner { stages, plan, link: Some(link), clique, handoff: Handoff::default() };
            let out = timed(&mut runner, &noise, &sigmas, args)?;
            put("timing", out.record);
            put("cards", json!(runner.stages.iter().map(card).collect::<Vec<_>>()));
            put("against", against_reference(args, &out.last)?);
            save(args, &args.label, &out.last)?;
        }
        "guidance" => {
            if args.cfg == 1.0 {
                bail!("the guidance case needs --cfg other than 1");
            }
            let stages = open(family, args, 2)?;
            put("one_host_copy", json!(one_host_copy(&stages)));
            let mut runner = Runner { stages, plan: Plan::Guidance, link: None, clique: None, handoff: Handoff::default() };
            let out = timed(&mut runner, &noise, &sigmas, args)?;
            put("timing", out.record);
            put("cards", json!(runner.stages.iter().map(card).collect::<Vec<_>>()));
            put("against", against_reference(args, &out.last)?);
            save(args, &args.label, &out.last)?;
        }
        "ring" | "ring_fp8" => {
            let fp8 = args.case == "ring_fp8";
            let stages = open(family, args, 2)?;
            put("one_host_copy", json!(one_host_copy(&stages)));
            let capacity = F::S::ring_capacity(&stages, fp8)?;
            let (_, clique, how) = link_for(&stages, "peer", capacity)?;
            put("link", how);
            let mut runner = Runner { stages, plan: Plan::Ring { fp8 }, link: None, clique, handoff: Handoff::default() };
            let out = timed(&mut runner, &noise, &sigmas, args)?;
            put("timing", out.record);
            put("cards", json!(runner.stages.iter().map(card).collect::<Vec<_>>()));
            put("against", against_reference(args, &out.last)?);
            save(args, &args.label, &out.last)?;
        }
        "moving" => {
            let stages = open(family, args, 2)?;
            let (blocks, room, bounds) = split(&stages, args, None);
            let first = bounds.context("no split fits these limits")?;
            // The cut moves toward the first device by as many blocks as the second has
            // room for, four at most, and then back.
            let mut moved = first.clone();
            while first[1] - moved[1] < 4 && moved[1] > 1 {
                let next = moved[1] - 1;
                if blocks[next..].iter().sum::<usize>() > room[1] {
                    break;
                }
                moved[1] = next;
            }
            if moved == first {
                bail!("the second device has no room for another block at these limits");
            }
            // A cut that still fits is kept when the split is chosen again.
            let (_, _, kept) = split(&stages, args, Some(&moved));
            put("a_cut_that_fits_is_kept", json!(kept.as_deref() == Some(&moved[..])));
            let (link, clique, how) = link_for(&stages, &args.link, 0)?;
            put("link", how);
            let mut phases = Vec::new();
            let mut outputs: Vec<Latents> = Vec::new();
            let mut runner = Runner { stages, plan: Plan::Pipeline, link: Some(link), clique, handoff: Handoff::default() };
            for bounds in [&first, &moved, &first] {
                let moving = apply_bounds(&mut runner.stages, bounds)?;
                let out = timed(&mut runner, &noise, &sigmas, args)?;
                phases.push(json!({
                    "bounds": bounds,
                    "set_windows_seconds": round(moving, 3),
                    "timing": out.record,
                    "cards": runner.stages.iter().map(card).collect::<Vec<_>>(),
                }));
                outputs.push(out.last);
            }
            put("phases", json!(phases));
            put("moved_cut_against_first", closeness(&outputs[1], &outputs[0]));
            put("cut_moved_back_against_first", closeness(&outputs[2], &outputs[0]));
            put("against", against_reference(args, &outputs[2])?);
            save(args, &args.label, &outputs[2])?;
        }
        "refusal" => {
            let mut stages = open(family, args, 2)?;
            let (blocks, room, bounds) = split(&stages, args, None);
            put("room_gib", json!(room.iter().map(|r| gib(*r)).collect::<Vec<_>>()));
            put("split_for_these_rooms", json!(bounds));
            // Windows that the first device cannot hold: all blocks but the last one.
            let forced = vec![0, blocks.len() - 1, blocks.len()];
            let placing = apply_bounds(&mut stages, &forced);
            put("forced_bounds", json!(forced));
            put("set_windows", json!(match &placing {
                Ok(seconds) => format!("accepted in {seconds:.3} s; the pass decides"),
                Err(error) => format!("{error:#}"),
            }));
            let (link, clique, how) = link_for(&stages, &args.link, 0)?;
            put("link", how);
            let mut runner = Runner { stages, plan: Plan::Pipeline, link: Some(link), clique, handoff: Handoff::default() };
            let refused = match runner.sample(&noise, &sigmas, args.cfg) {
                Ok(_) => bail!("windows of {forced:?} ran, and they should not fit"),
                Err(error) => error,
            };
            let typed = refused.downcast_ref::<BlockWindowDoesNotFit>().copied();
            put("pass_error", json!(format!("{refused:#}")));
            put("pass_error_is_block_window_does_not_fit", json!(typed.is_some()));
            if typed.is_none() {
                bail!("the pass failed with something other than BlockWindowDoesNotFit: {refused:#}");
            }
            // The answer to the refusal: lift the windows and run on one device.
            lift_windows(&mut runner.stages)?;
            runner.plan = Plan::One;
            let out = timed(&mut runner, &noise, &sigmas, args)?;
            put("timing_after_lifting_windows", out.record);
            put("cards", json!(runner.stages.iter().map(card).collect::<Vec<_>>()));
            put("against", against_reference(args, &out.last)?);
            save(args, &args.label, &out.last)?;
        }
        "controls" => {
            let mut stages = open(family, args, 2)?;
            let blocks = stages[0].block_bytes().len();
            // A control attached before the window: the window is refused.
            stages[0].attach_control();
            let refused = stages[0].set_window(Some(0..blocks / 2));
            put("window_on_a_model_with_a_control", json!(match &refused {
                Ok(()) => "accepted".to_string(),
                Err(error) => format!("{error:#}"),
            }));
            // A control attached after the window: the forward is refused.
            stages[1].set_window(Some(blocks / 2..blocks))?;
            stages[1].attach_control();
            let mut ignore = |_: &Arc<CudaBackend>, _: &[CarriedBuf]| -> Result<()> { Ok(()) };
            let forward = stages[1].forward(&noise, sigmas[0], 0, BlockSpan { receive: Some(&mut ignore), hand_on: None });
            put("forward_over_a_window_with_a_control", json!(match &forward {
                Ok(_) => "ran".to_string(),
                Err(error) => format!("{error:#}"),
            }));
            if refused.is_ok() || forward.is_ok() {
                bail!("a block window ran with a control attached");
            }
        }
        other => bail!("unknown --case {other}"),
    }
    let host = HostRamPool::global().stats();
    record["host_held_gib"] = json!(gib(host.held_host_bytes));
    record["host_peak_held_gib"] = json!(gib(host.peak_held_host_bytes));
    Ok(record)
}

fn main() -> Result<()> {
    let args = Args::parse()?;
    std::fs::create_dir_all(&args.out)?;
    let record = match args.model.as_str() {
        "minimax" => {
            let checkpoint = args.models.join(args.checkpoint.as_deref().unwrap_or(
                "diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors",
            ));
            let plain = read_f32(&args.conditioning.join("plain.raw"))?;
            let rows = plain.len() / H3Family::TEXT_WIDTH;
            // The second conditioning of a `--cfg` run is the first rows of the prompt: a
            // shorter text that is not a negative prompt, and all that guidance needs here.
            let short = plain[..(rows / 2).max(1) * H3Family::TEXT_WIDTH].to_vec();
            let family = H3Family {
                checkpoint,
                hidden: vec![plain, short],
                dims: [args.frames, args.height / 16, args.width / 16, args.audio],
                steps: args.steps,
                given: OnceLock::new(),
            };
            run(&family, &args)?
        }
        "flux" => {
            let checkpoint = args
                .models
                .join(args.checkpoint.as_deref().unwrap_or("diffusion_models/flux1-dev.safetensors"));
            let given = FluxGiven {
                text: vec![
                    read_f32(&args.conditioning.join("flux_text.raw"))?,
                    read_f32(&args.conditioning.join("flux_text_negative.raw"))?,
                ],
                pooled: vec![
                    read_f32(&args.conditioning.join("flux_pooled.raw"))?,
                    read_f32(&args.conditioning.join("flux_pooled_negative.raw"))?,
                ],
                guidance: 3.5,
                side: args.side / 8,
            };
            run(&FluxFamily { checkpoint, given: Arc::new(given) }, &args)?
        }
        other => bail!("unknown --model {other}; expected minimax or flux"),
    };
    let line = serde_json::to_string(&record)?;
    println!("{line}");
    std::fs::write(args.out.join(format!("{}.json", args.label)), serde_json::to_string_pretty(&record)?)?;
    Ok(())
}
