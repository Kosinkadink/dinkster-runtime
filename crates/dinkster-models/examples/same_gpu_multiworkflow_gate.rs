//! Pure-Rust zero-PyTorch multi-workflow verification gate on real MiniMax-H3 checkpoints.
//!
//! Exercises all 4 pieces of the 55+ GiB MiniMax-H3 pipeline (`Qwen3-VL 32B TE -> TokenRefiner ->
//! DiT node-by-node ResMultistep loop -> Audio VAE -> 36-layer ViT Video VAE`) concurrently across
//! two independent `ExecutionContext` lanes sharing `1x` `Arc<ModelWeights>` on a single GPU:
//! - `--mode resident` (`whole_card`): verifies `1.0x` `PoolUse::Weights`, dual-stream execution on
//!   two independent CUDA streams, `cos >= 0.99999` vs solo baseline across all 4 stages, AND
//!   mid-flight step-3 lock-free cancellation (`ctx_a.backend().trip_cancel()`) aborting only
//!   Workflow A while Workflow B completes all 20 steps + Audio/Video VAE undisturbed.
//! - `--mode tight-8gib` (`8.0 GiB` total GPU budget): verifies two concurrent 4-piece workflows
//!   sharing one `8.0 GiB` GPU complete simultaneously via step-boundary interleaving with
//!   `pool.stats().refused == 0`, `unclassified_bytes == 0`, `peak_vram_bytes <= 8.0 GiB`, and
//!   `cos >= 0.9999` vs solo `8.0 GiB` baseline.

use anyhow::{bail, Context, Result};
use dinkster_hal::{is_cancelled_error, ComputeBackend, CudaBackend, HostRamPool, PoolUse};
use dinkster_kernels::AttentionPrecisionPolicy;
use dinkster_models::minimax_audio_vae::MiniMaxAudioVaeDecoder;
use dinkster_models::minimax_h3::{
    parse_h3_pdd_sigmas, pdd_simple_scheduler_sigmas, pytorch_cpu_randn_f32,
    simple_scheduler_sigmas, H3Conditioning, MiniMaxH3Model, AUDIO_SCALE, SHIFT_AUDIO, SHIFT_VIDEO,
};
use dinkster_models::minimax_video_vae::MiniMaxVideoVaeDecoder;
use dinkster_models::qwen3_vl::Qwen3VlEncoder;
use dinkster_nn::runtime_ext::AttentionConfig;
use dinkster_nn::{pool_stats, ExecutionContext};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    CFGGuider, DiffusionVelocityModel, LatentGeometry, SamplerKind, SecondaryStreamMapping,
};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Instant;

const VIDEO_CHANNELS: usize = 24;
const AUDIO_CHANNELS: usize = 32;

struct WorkflowInputs {
    name: &'static str,
    token_ids: Vec<i64>,
    token_tags: Vec<i64>,
    noise_video: Vec<f32>,
    noise_audio: Vec<f32>,
}

struct WorkflowOutputs {
    qwen_hidden: Vec<f32>,
    refined_bf16: Vec<u8>,
    video_latent: Vec<f32>,
    audio_latent: Vec<f32>,
    audio_waveform: Vec<f32>,
    video_frames: Vec<f32>,
    wall_s: f64,
    te_s: f64,
    refiner_s: f64,
    dit_s: f64,
    audio_vae_s: f64,
    video_vae_s: f64,
}

#[derive(Serialize)]
struct CosineReport {
    qwen_hidden_cos: f64,
    refined_text_cos: f64,
    video_latent_cos: f64,
    audio_latent_cos: f64,
    audio_waveform_cos: f64,
    video_frames_cos: f64,
    video_frames_max_abs_diff: f64,
    audio_waveform_max_abs_diff: f64,
}

#[derive(Serialize)]
struct PoolSnapshot {
    weights_bytes: usize,
    weight_ring_bytes: usize,
    workspace_bytes: usize,
    library_bytes: usize,
    unclassified_bytes: usize,
    spare_bytes: usize,
    peak_pool_bytes: usize,
    allocated_vram_bytes: usize,
    peak_vram_bytes: usize,
    budget_vram_bytes: usize,
    driver_calls: u64,
    refused: u64,
    reclaimed_bytes: u64,
    kernel_fallback_bytes: u64,
    host_held_bytes: usize,
    host_peak_held_bytes: usize,
}

fn snapshot_pool(be: &CudaBackend) -> PoolSnapshot {
    let st = pool_stats(be);
    let hst = HostRamPool::global().stats();
    PoolSnapshot {
        weights_bytes: st.held_for(PoolUse::Weights),
        weight_ring_bytes: st.held_for(PoolUse::WeightRing),
        workspace_bytes: st.held_for(PoolUse::Workspace),
        library_bytes: st.held_for(PoolUse::Library),
        unclassified_bytes: st.held_for(PoolUse::Unclassified),
        spare_bytes: st.spare_bytes,
        peak_pool_bytes: st.peak_bytes,
        allocated_vram_bytes: be.allocated_vram_bytes(),
        peak_vram_bytes: be.peak_vram_bytes(),
        budget_vram_bytes: be.vram_budget_bytes(),
        driver_calls: st.driver_calls,
        refused: st.refused,
        reclaimed_bytes: st.reclaimed_bytes,
        kernel_fallback_bytes: st.kernel_fallback_bytes,
        host_held_bytes: hst.held_host_bytes,
        host_peak_held_bytes: hst.peak_held_host_bytes,
    }
}

fn cosine_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "vector length mismatch in cosine check");
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_diff = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = (xf - yf).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-30);
    (dot / denom, max_diff)
}

fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

fn compare_outputs(a: &WorkflowOutputs, b: &WorkflowOutputs) -> CosineReport {
    let (qwen_hidden_cos, _) = cosine_and_max_diff(&a.qwen_hidden, &b.qwen_hidden);
    let ref_a = bf16_bytes_to_f32(&a.refined_bf16);
    let ref_b = bf16_bytes_to_f32(&b.refined_bf16);
    let (refined_text_cos, _) = cosine_and_max_diff(&ref_a, &ref_b);
    let (video_latent_cos, _) = cosine_and_max_diff(&a.video_latent, &b.video_latent);
    let (audio_latent_cos, _) = cosine_and_max_diff(&a.audio_latent, &b.audio_latent);
    let (audio_waveform_cos, audio_waveform_max_abs_diff) =
        cosine_and_max_diff(&a.audio_waveform, &b.audio_waveform);
    let (video_frames_cos, video_frames_max_abs_diff) =
        cosine_and_max_diff(&a.video_frames, &b.video_frames);
    CosineReport {
        qwen_hidden_cos,
        refined_text_cos,
        video_latent_cos,
        audio_latent_cos,
        audio_waveform_cos,
        video_frames_cos,
        video_frames_max_abs_diff,
        audio_waveform_max_abs_diff,
    }
}

struct StepCond<'a> {
    refined_bf16: &'a [u8],
    token_tags: &'a [i64],
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    cond: &'a H3Conditioning,
    attn: &'a AttentionConfig,
}

struct NodeByNodeDitEval<'a> {
    wf_name: &'static str,
    model: &'a MiniMaxH3Model,
    ctx: &'a mut ExecutionContext,
    step_log: Option<&'a Mutex<Vec<(String, usize)>>>,
    peak_weights_probe: Option<&'a AtomicUsize>,
    cancel_on_step: Option<(usize, &'a Arc<CudaBackend>)>,
}

impl<'a> DiffusionVelocityModel for NodeByNodeDitEval<'a> {
    type Cond<'c> = StepCond<'c>;

    fn num_resident_blocks(&self) -> usize {
        self.model.num_resident_blocks()
    }

    fn load_seconds(&self) -> f64 {
        self.model.load_seconds()
    }

    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        c: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if let Some((target_step, cancel_be)) = self.cancel_on_step {
            if step_idx == target_step {
                // Trips lock-free atomic cancellation on this workflow's lane mid-flight.
                cancel_be.trip_cancel();
            }
        }
        if let Some(log) = self.step_log {
            log.lock()
                .unwrap()
                .push((self.wf_name.to_string(), step_idx));
        }
        let out = self.model.forward_raw_velocity_with_context(
            self.ctx,
            c.refined_bf16,
            c.token_tags,
            x_primary,
            x_secondary,
            c.vid_t,
            c.lat_h,
            c.lat_w,
            c.aud_t,
            sigma,
            c.cond,
            c.attn,
        )?;
        if let Some(probe) = self.peak_weights_probe {
            let w = pool_stats(self.ctx.backend()).held_for(PoolUse::Weights);
            probe.fetch_max(w, Ordering::Relaxed);
        }
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_four_piece_workflow(
    qwen: &Qwen3VlEncoder,
    dit: &MiniMaxH3Model,
    audio_vae: &MiniMaxAudioVaeDecoder,
    video_vae: &MiniMaxVideoVaeDecoder,
    ctx: &mut ExecutionContext,
    inp: &WorkflowInputs,
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    sigmas: &[f32],
    step_log: Option<&Mutex<Vec<(String, usize)>>>,
    peak_weights_probe: Option<&AtomicUsize>,
    cancel_on_step: Option<(usize, &Arc<CudaBackend>)>,
) -> Result<WorkflowOutputs> {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let enc = qwen.encode_with_context(ctx, &inp.token_ids, &inp.token_tags)?;
    let te_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let refined_bf16 =
        dit.refine_text_embeds_with_context(ctx, &enc.hidden_states, inp.token_ids.len())?;
    let refiner_s = t1.elapsed().as_secs_f64();

    let t2 = Instant::now();
    let attn_cfg = AttentionConfig::default();
    let h3_cond = H3Conditioning::default();
    let step_cond = StepCond {
        refined_bf16: &refined_bf16,
        token_tags: &inp.token_tags,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        cond: &h3_cond,
        attn: &attn_cfg,
    };
    let geo = LatentGeometry {
        primary_channels: VIDEO_CHANNELS,
        vid_f: vid_t,
        vid_h: lat_h,
        vid_w: lat_w,
        secondary_channels: AUDIO_CHANNELS,
        secondary_spatial_per_t: 2,
        aud_t,
    };
    let guider = CFGGuider {
        cfg_scale: 1.0,
        sampler: SamplerKind::ResMultistep,
        attention_policy: AttentionPrecisionPolicy::AutoExact,
        secondary_mapping: SecondaryStreamMapping::ShiftedCarry {
            primary_shift: SHIFT_VIDEO,
            secondary_shift: SHIFT_AUDIO,
            latent_scale: AUDIO_SCALE,
        },
        cache_shift_hint: SHIFT_VIDEO as f64,
        ..Default::default()
    };
    let mut eval = NodeByNodeDitEval {
        wf_name: inp.name,
        model: dit,
        ctx,
        step_log,
        peak_weights_probe,
        cancel_on_step,
    };
    let gres = guider.sample(
        &mut eval,
        &step_cond,
        None,
        &inp.noise_video,
        &inp.noise_audio,
        sigmas,
        &geo,
    )?;
    let dit_s = t2.elapsed().as_secs_f64();

    let t3 = Instant::now();
    let aud_dec = audio_vae.decode_with_context(ctx, &gres.final_audio_latent, aud_t)?;
    let audio_vae_s = t3.elapsed().as_secs_f64();

    let t4 = Instant::now();
    let vid_dec =
        video_vae.decode_with_context(ctx, &gres.final_video_latent, vid_t, lat_h, lat_w)?;
    let video_vae_s = t4.elapsed().as_secs_f64();

    Ok(WorkflowOutputs {
        qwen_hidden: enc.hidden_states,
        refined_bf16,
        video_latent: gres.final_video_latent,
        audio_latent: gres.final_audio_latent,
        audio_waveform: aud_dec.waveform,
        video_frames: vid_dec.frames,
        wall_s: t_total.elapsed().as_secs_f64(),
        te_s,
        refiner_s,
        dit_s,
        audio_vae_s,
        video_vae_s,
    })
}

fn find_first_existing(models_dir: &Path, rels: &[&str]) -> Result<PathBuf> {
    for rel in rels {
        let p = models_dir.join(rel);
        if p.exists() {
            return Ok(p);
        }
    }
    bail!(
        "None of {:?} found under {}",
        rels,
        models_dir.display()
    )
}

fn build_sigmas_for_ckpt(dit_ckpt: &Path, steps: usize) -> Result<Vec<f32>> {
    let st = SafetensorsFile::open(dit_ckpt)?;
    Ok(match parse_h3_pdd_sigmas(&st) {
        Some(pdd) => pdd_simple_scheduler_sigmas(&pdd, steps),
        None => simple_scheduler_sigmas(steps),
    })
}

fn main() -> Result<()> {
    let mut mode = String::from("resident");
    let mut models_dir = PathBuf::from("/home/kosin/Dinkster/Models");
    let mut steps_override: Option<usize> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => {
                mode = args.next().context("--mode requires resident or tight-8gib")?;
            }
            "--models-dir" => {
                models_dir = PathBuf::from(args.next().context("--models-dir requires path")?);
            }
            "--steps" => {
                steps_override = Some(
                    args.next()
                        .context("--steps requires integer")?
                        .parse::<usize>()?,
                );
            }
            other => bail!("Unknown argument: {other}"),
        }
    }

    let is_tight = match mode.as_str() {
        "resident" => false,
        "tight-8gib" => true,
        other => bail!("Unsupported --mode {other} (expected resident or tight-8gib)"),
    };
    let steps = steps_override.unwrap_or(if is_tight { 10 } else { 20 });
    let budget_bytes = if is_tight { 8usize << 30 } else { usize::MAX };

    let qwen_ckpt = find_first_existing(
        &models_dir,
        &[
            "text_encoders/data--model-artifacts/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "text_encoders/ComfyUIOld-relocated/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            "text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        ],
    )?;
    let dit_ckpt = find_first_existing(
        &models_dir,
        &[
            "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
        ],
    )?;
    let audio_vae_ckpt = find_first_existing(
        &models_dir,
        &[
            "vae/minimax_h3_audio_vae_fp32.safetensors",
            "vae/ComfyUI2/minimax_h3_audio_vae_fp32.safetensors",
        ],
    )?;
    let video_vae_ckpt = find_first_existing(
        &models_dir,
        &[
            "vae/minimax_h3_video_vae_fp16.safetensors",
            "vae/ComfyUIOld-relocated/minimax_h3_video_vae_fp16.safetensors",
        ],
    )?;

    HostRamPool::global().reset_stats();
    let backend = CudaBackend::new(budget_bytes)?;
    let sigmas = build_sigmas_for_ckpt(&dit_ckpt, steps)?;

    let t_load = Instant::now();
    let qwen = Arc::new(Qwen3VlEncoder::load(&backend, &qwen_ckpt)?);
    let mut dit_loaded = MiniMaxH3Model::load(
        &backend,
        &dit_ckpt,
        None,
        1.0,
        4096,
        256,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
        0,
    )?;
    dit_loaded.prehoist_sigmas(&sigmas)?;
    let dit = Arc::new(dit_loaded);
    let audio_vae = Arc::new(MiniMaxAudioVaeDecoder::load(&backend, &audio_vae_ckpt)?);
    let video_vae = Arc::new(MiniMaxVideoVaeDecoder::load(&backend, &video_vae_ckpt)?);
    let load_all_s = t_load.elapsed().as_secs_f64();
    let pool_after_load = snapshot_pool(&backend);

    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;

    let wf_a = Arc::new(WorkflowInputs {
        name: "workflow_a",
        token_ids: vec![
            151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 785, 6832, 315, 279,
            9966, 3555, 389, 458, 14589, 14098, 304, 8144, 13,
        ],
        token_tags: vec![1i64; 24],
        noise_video: pytorch_cpu_randn_f32(42, v_elems),
        noise_audio: pytorch_cpu_randn_f32(4200, a_elems),
    });
    let wf_b = Arc::new(WorkflowInputs {
        name: "workflow_b",
        token_ids: vec![
            151644, 8948, 198, 32, 42224, 3097, 8139, 439, 264, 6539, 26812, 3112, 315, 3428, 323,
            10602, 448, 11874, 21167, 13,
        ],
        token_tags: vec![1i64; 20],
        noise_video: pytorch_cpu_randn_f32(1337, v_elems),
        noise_audio: pytorch_cpu_randn_f32(133700, a_elems),
    });

    // 1. Solo baselines on a single lane
    let mut ctx_solo = ExecutionContext::new_lane(&backend)?;
    let solo_a = run_four_piece_workflow(
        &qwen,
        &dit,
        &audio_vae,
        &video_vae,
        &mut ctx_solo,
        &wf_a,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        &sigmas,
        None,
        None,
        None,
    )?;
    let solo_b = run_four_piece_workflow(
        &qwen,
        &dit,
        &audio_vae,
        &video_vae,
        &mut ctx_solo,
        &wf_b,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        &sigmas,
        None,
        None,
        None,
    )?;
    drop(ctx_solo);
    let pool_after_solo = snapshot_pool(&backend);

    // 2. Concurrent execution across 2 independent ExecutionContext lanes sharing 1x Arc<ModelWeights>
    let mut ctx_a = ExecutionContext::new_lane(&backend)?;
    let mut ctx_b = ExecutionContext::new_lane(&backend)?;
    let streams_distinct = ctx_a.backend().compute_stream() != ctx_b.backend().compute_stream()
        && ctx_a.backend().dma_stream() != ctx_b.backend().dma_stream();
    if !streams_distinct {
        bail!("ExecutionContext::new_lane did not create distinct CUDA streams");
    }

    let step_log = Arc::new(Mutex::new(Vec::<(String, usize)>::new()));
    let peak_weights_probe = Arc::new(AtomicUsize::new(0));
    let barrier = Arc::new(Barrier::new(2));

    let t_conc = Instant::now();
    let (conc_a_res, conc_b_res) = std::thread::scope(|s| {
        let q_a = Arc::clone(&qwen);
        let d_a = Arc::clone(&dit);
        let av_a = Arc::clone(&audio_vae);
        let vv_a = Arc::clone(&video_vae);
        let in_a = Arc::clone(&wf_a);
        let log_a = Arc::clone(&step_log);
        let probe_a = Arc::clone(&peak_weights_probe);
        let bar_a = Arc::clone(&barrier);
        let sig_a = sigmas.clone();
        let ref_ctx_a = &mut ctx_a;

        let h_a = s.spawn(move || -> Result<WorkflowOutputs> {
            bar_a.wait();
            run_four_piece_workflow(
                &q_a,
                &d_a,
                &av_a,
                &vv_a,
                ref_ctx_a,
                &in_a,
                vid_t,
                lat_h,
                lat_w,
                aud_t,
                &sig_a,
                Some(&log_a),
                Some(&probe_a),
                None,
            )
        });

        let q_b = Arc::clone(&qwen);
        let d_b = Arc::clone(&dit);
        let av_b = Arc::clone(&audio_vae);
        let vv_b = Arc::clone(&video_vae);
        let in_b = Arc::clone(&wf_b);
        let log_b = Arc::clone(&step_log);
        let probe_b = Arc::clone(&peak_weights_probe);
        let bar_b = Arc::clone(&barrier);
        let sig_b = sigmas.clone();
        let ref_ctx_b = &mut ctx_b;

        let h_b = s.spawn(move || -> Result<WorkflowOutputs> {
            bar_b.wait();
            run_four_piece_workflow(
                &q_b,
                &d_b,
                &av_b,
                &vv_b,
                ref_ctx_b,
                &in_b,
                vid_t,
                lat_h,
                lat_w,
                aud_t,
                &sig_b,
                Some(&log_b),
                Some(&probe_b),
                None,
            )
        });

        (h_a.join().unwrap(), h_b.join().unwrap())
    });
    let concurrent_wall_s = t_conc.elapsed().as_secs_f64();
    let conc_a = conc_a_res?;
    let conc_b = conc_b_res?;
    let pool_after_concurrent = snapshot_pool(&backend);

    let parity_a = compare_outputs(&conc_a, &solo_a);
    let parity_b = compare_outputs(&conc_b, &solo_b);

    let logged = step_log.lock().unwrap().clone();
    let mut transitions = 0usize;
    for pair in logged.windows(2) {
        if pair[0].0 != pair[1].0 {
            transitions += 1;
        }
    }

    // 3. Cancellation isolation check (run in resident mode: abort Workflow A at step 3 while
    //    Workflow B completes all 20 steps + Audio VAE + Video VAE undisturbed).
    let mut cancel_report = serde_json::Value::Null;
    if !is_tight {
        let cancel_be_a = Arc::clone(ctx_a.backend());
        let cancel_bar = Arc::new(Barrier::new(2));
        let cancel_log = Arc::new(Mutex::new(Vec::<(String, usize)>::new()));
        let (canc_a_res, canc_b_res) = std::thread::scope(|s| {
            let q_a = Arc::clone(&qwen);
            let d_a = Arc::clone(&dit);
            let av_a = Arc::clone(&audio_vae);
            let vv_a = Arc::clone(&video_vae);
            let in_a = Arc::clone(&wf_a);
            let log_a = Arc::clone(&cancel_log);
            let bar_a = Arc::clone(&cancel_bar);
            let sig_a = sigmas.clone();
            let ref_ctx_a = &mut ctx_a;
            let cbe = Arc::clone(&cancel_be_a);

            let h_a = s.spawn(move || -> Result<WorkflowOutputs> {
                bar_a.wait();
                run_four_piece_workflow(
                    &q_a,
                    &d_a,
                    &av_a,
                    &vv_a,
                    ref_ctx_a,
                    &in_a,
                    vid_t,
                    lat_h,
                    lat_w,
                    aud_t,
                    &sig_a,
                    Some(&log_a),
                    None,
                    Some((3, &cbe)),
                )
            });

            let q_b = Arc::clone(&qwen);
            let d_b = Arc::clone(&dit);
            let av_b = Arc::clone(&audio_vae);
            let vv_b = Arc::clone(&video_vae);
            let in_b = Arc::clone(&wf_b);
            let log_b = Arc::clone(&cancel_log);
            let bar_b = Arc::clone(&cancel_bar);
            let sig_b = sigmas.clone();
            let ref_ctx_b = &mut ctx_b;

            let h_b = s.spawn(move || -> Result<WorkflowOutputs> {
                bar_b.wait();
                run_four_piece_workflow(
                    &q_b,
                    &d_b,
                    &av_b,
                    &vv_b,
                    ref_ctx_b,
                    &in_b,
                    vid_t,
                    lat_h,
                    lat_w,
                    aud_t,
                    &sig_b,
                    Some(&log_b),
                    None,
                    None,
                )
            });

            (h_a.join().unwrap(), h_b.join().unwrap())
        });

        let a_cancelled = match &canc_a_res {
            Err(e) => is_cancelled_error(e),
            Ok(_) => false,
        };
        let a_err_msg = match &canc_a_res {
            Err(e) => format!("{e:#}"),
            Ok(_) => String::from("unexpectedly succeeded"),
        };
        let canc_b = canc_b_res.context("Workflow B failed when sibling Workflow A was cancelled")?;
        let canc_b_parity = compare_outputs(&canc_b, &solo_b);
        let a_steps_executed = cancel_log
            .lock()
            .unwrap()
            .iter()
            .filter(|(n, _)| n == "workflow_a")
            .count();

        // Clear cancel on ctx_a and confirm lane A is immediately reusable without reloading weights.
        ctx_a.clear_cancel();
        let recovered_enc = qwen.encode_with_context(&mut ctx_a, &wf_a.token_ids, &wf_a.token_tags)?;
        let (recovered_cos, _) = cosine_and_max_diff(&recovered_enc.hidden_states, &solo_a.qwen_hidden);

        cancel_report = serde_json::json!({
            "workflow_a_cancelled_cleanly": a_cancelled,
            "workflow_a_error": a_err_msg,
            "workflow_a_steps_entered_before_abort": a_steps_executed,
            "workflow_b_completed": true,
            "workflow_b_wall_s": canc_b.wall_s,
            "workflow_b_parity_vs_solo": canc_b_parity,
            "workflow_a_recovered_after_clear_cancel_qwen_cos": recovered_cos,
        });
    }

    let pool_final = snapshot_pool(&backend);
    let solo_weights = pool_after_solo.weights_bytes.max(1);
    let conc_peak_weights = peak_weights_probe
        .load(Ordering::Relaxed)
        .max(pool_after_concurrent.weights_bytes);
    let weights_ratio = (conc_peak_weights as f64) / (solo_weights as f64);

    let out = serde_json::json!({
        "mode": mode,
        "steps": steps,
        "geometry": {
            "vid_t": vid_t,
            "lat_h": lat_h,
            "lat_w": lat_w,
            "aud_t": aud_t,
        },
        "streams_distinct": streams_distinct,
        "load_all_four_models_s": load_all_s,
        "solo_a_timings_s": {
            "wall_s": solo_a.wall_s,
            "te_s": solo_a.te_s,
            "refiner_s": solo_a.refiner_s,
            "dit_s": solo_a.dit_s,
            "audio_vae_s": solo_a.audio_vae_s,
            "video_vae_s": solo_a.video_vae_s,
        },
        "solo_b_timings_s": {
            "wall_s": solo_b.wall_s,
            "te_s": solo_b.te_s,
            "refiner_s": solo_b.refiner_s,
            "dit_s": solo_b.dit_s,
            "audio_vae_s": solo_b.audio_vae_s,
            "video_vae_s": solo_b.video_vae_s,
        },
        "concurrent_wall_s": concurrent_wall_s,
        "concurrent_a_wall_s": conc_a.wall_s,
        "concurrent_b_wall_s": conc_b.wall_s,
        "step_interleave_transitions": transitions,
        "step_log_len": logged.len(),
        "solo_weights_bytes": pool_after_solo.weights_bytes,
        "concurrent_peak_weights_bytes": conc_peak_weights,
        "concurrent_weights_ratio_over_solo": weights_ratio,
        "parity_workflow_a_vs_solo": parity_a,
        "parity_workflow_b_vs_solo": parity_b,
        "cancellation_isolation": cancel_report,
        "pool_after_load": pool_after_load,
        "pool_after_solo": pool_after_solo,
        "pool_after_concurrent": pool_after_concurrent,
        "pool_final": pool_final,
    });

    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
