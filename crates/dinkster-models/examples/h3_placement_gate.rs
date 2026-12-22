//! Checks that MiniMax H3 outputs do not depend on where device memory puts the weights
//! and the scratch.
//!
//! Each stage of the workflow (text encoder, token refiner, denoiser, windowed denoiser,
//! audio decoder, video decoder, video encoder) runs from the same inputs at each device
//! budget given. The first budget is the reference, and every later budget must return the
//! same bits. A stage's inputs never come from another stage's output at that budget, so a
//! difference names the stage that made it.
//!
//! ```text
//! h3_placement_gate --qwen Q --dit D --audio-vae A --video-vae V \
//!     --budgets-gib 0,12,8,3.1 --out report.json
//! ```
//!
//! A budget of `0` is the whole card. `--dump DIR` writes every stage's output as raw
//! little-endian `f32`, for comparing against another implementation.
//!
//! The `lazy_rows` stage runs the first denoiser pass again on two models of their own, one
//! told its schedule and one not, and fails unless both return the bits of the `denoiser`
//! stage at the same budget:
//! host memory decides whether timestep rows are computed for a schedule or step by step.
//!
//! `--rows-after-weights` computes a schedule's rows after the denoiser's weights are on the
//! device instead of before, so that the rows' first products run on a device the weights
//! have filled.
//!
//! Equal bits prove nothing where a budget placed a stage as the reference did. The report's
//! `coverage` says of each output whether a budget placed it differently
//! (`changed_placement`), every comparison ran with the reference's placement
//! (`equal_output_only`), or no other budget produced it (`not_compared`). The gate fails
//! when no output was compared across different placements; choose budgets until the
//! stages under test are `changed_placement`.

use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, HostRamPool, PoolUse};
use dinkster_models::minimax_audio_vae::MiniMaxAudioVaeDecoder;
use dinkster_models::minimax_h3::{
    parse_h3_pdd_sigmas, pdd_simple_scheduler_sigmas, pytorch_cpu_randn_f32,
    simple_scheduler_sigmas, H3Conditioning, MiniMaxH3Model, WindowStatePlacement,
};
use dinkster_models::minimax_video_vae::MiniMaxVideoVaeDecoder;
use dinkster_models::minimax_video_vae_encode::MiniMaxVideoVaeFrameEncoder;
use dinkster_models::qwen3_vl::Qwen3VlEncoder;
use dinkster_nn::runtime_ext::{AttentionConfig, ContextWindowConfig};
use dinkster_nn::{pool_stats, WeightPlacement};
use dinkster_safetensors::SafetensorsFile;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const VIDEO_CHANNELS: usize = 24;
const AUDIO_CHANNELS: usize = 32;
const VAE_RATIO: usize = 16;
const STAGES: [&str; 8] = [
    "text",
    "refiner",
    "denoiser",
    "windows",
    "lazy_rows",
    "audio_decode",
    "video_decode",
    "video_encode",
];

struct Args {
    qwen: Option<PathBuf>,
    dit: Option<PathBuf>,
    audio_vae: Option<PathBuf>,
    video_vae: Option<PathBuf>,
    device: usize,
    budgets: Vec<usize>,
    stages: Vec<String>,
    /// Latent frames, latent height, latent width and audio ticks.
    shape: [usize; 4],
    passes: usize,
    window: [usize; 2],
    out: Option<PathBuf>,
    dump: Option<PathBuf>,
    /// Compute a schedule's timestep rows after the denoiser's weights are loaded.
    rows_after_weights: bool,
}

fn parse_args() -> Result<Args> {
    let mut a = Args {
        qwen: None,
        dit: None,
        audio_vae: None,
        video_vae: None,
        device: 0,
        budgets: vec![usize::MAX],
        stages: STAGES.iter().map(|s| s.to_string()).collect(),
        shape: [17, 24, 40, 93],
        passes: 6,
        window: [7, 2],
        out: None,
        dump: None,
        rows_after_weights: false,
    };
    let list = |v: &str| -> Result<Vec<usize>> {
        v.split(',')
            .map(|s| s.trim().parse::<usize>().with_context(|| format!("not a number: {s}")))
            .collect()
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        if flag == "--rows-after-weights" {
            a.rows_after_weights = true;
            continue;
        }
        let mut value = || it.next().with_context(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--qwen" => a.qwen = Some(value()?.into()),
            "--dit" => a.dit = Some(value()?.into()),
            "--audio-vae" => a.audio_vae = Some(value()?.into()),
            "--video-vae" => a.video_vae = Some(value()?.into()),
            "--device" => a.device = value()?.parse()?,
            "--budgets-gib" => {
                a.budgets = value()?
                    .split(',')
                    .map(|s| {
                        let gib: f64 = s.trim().parse().with_context(|| format!("not a number: {s}"))?;
                        Ok(if gib == 0.0 { usize::MAX } else { (gib * (1u64 << 30) as f64) as usize })
                    })
                    .collect::<Result<_>>()?;
            }
            "--stages" => a.stages = value()?.split(',').map(|s| s.trim().to_string()).collect(),
            "--shape" => {
                a.shape = list(&value()?)?.try_into().ok().context("--shape takes t,h,w,audio")?;
            }
            "--passes" => a.passes = value()?.parse()?,
            "--window" => {
                a.window = list(&value()?)?.try_into().ok().context("--window takes length,overlap")?;
            }
            "--out" => a.out = Some(value()?.into()),
            "--dump" => a.dump = Some(value()?.into()),
            other => bail!("unknown argument {other}"),
        }
    }
    if a.budgets.is_empty() {
        bail!("--budgets-gib needs at least one budget");
    }
    for s in &a.stages {
        if !STAGES.contains(&s.as_str()) {
            bail!("unknown stage {s}; stages are {STAGES:?}");
        }
    }
    Ok(a)
}

fn fnv1a(bytes: &[u8]) -> String {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// How `got` differs from `want`, both read as `f32`.
fn difference(want: &[f32], got: &[f32]) -> Value {
    if want.len() != got.len() {
        return json!({ "equal": false, "lengths": [want.len(), got.len()] });
    }
    let mut first = None;
    let mut count = 0usize;
    let mut max_abs = 0.0f64;
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (i, (&w, &g)) in want.iter().zip(got).enumerate() {
        if w.to_bits() != g.to_bits() {
            count += 1;
            first.get_or_insert(i);
            max_abs = max_abs.max((w as f64 - g as f64).abs());
        }
        dot += w as f64 * g as f64;
        na += w as f64 * w as f64;
        nb += g as f64 * g as f64;
    }
    json!({
        "equal": count == 0,
        "differing_values": count,
        "first_differing_index": first,
        "max_abs_difference": max_abs,
        "cosine": if na > 0.0 && nb > 0.0 { dot / (na.sqrt() * nb.sqrt()) } else { 1.0 },
    })
}

fn weights_json(p: WeightPlacement) -> Value {
    json!({
        "blocks": p.blocks,
        "resident_blocks": p.resident_blocks,
        "by_operation": p.by_operation,
        "device_mib": p.device_bytes >> 20,
    })
}

fn pool_json(be: &CudaBackend) -> Value {
    let s = pool_stats(be);
    let host = HostRamPool::global().stats();
    json!({
        "host_held_mib": host.held_host_bytes >> 20,
        "host_peak_mib": host.peak_held_host_bytes >> 20,
        "weights_mib": s.held_for(PoolUse::Weights) >> 20,
        "weight_ring_mib": s.held_for(PoolUse::WeightRing) >> 20,
        "workspace_mib": s.held_for(PoolUse::Workspace) >> 20,
        "unclassified_mib": s.held_for(PoolUse::Unclassified) >> 20,
        "peak_mib": s.peak_bytes >> 20,
        "refused": s.refused,
    })
}

/// The outputs of one budget, by `stage` or `stage.pass`, and how each was placed.
#[derive(Default)]
struct Run {
    outputs: BTreeMap<String, Vec<f32>>,
    placement: BTreeMap<String, Value>,
    seconds: BTreeMap<String, f64>,
    /// Stages that did not finish at this budget, and why. The other stages still ran.
    errors: BTreeMap<String, String>,
    /// The device pool as each of those stages left it.
    failed_pool: BTreeMap<String, Value>,
    /// Outputs of this budget that had to equal another output of it and did not.
    mismatches: Vec<String>,
}

impl Run {
    fn put(&mut self, key: &str, out: Vec<f32>, placement: Value, t0: Instant) {
        eprintln!("  {key}: {} values, {}", out.len(), fnv1a(bytemuck::cast_slice(&out)));
        self.seconds.insert(key.to_string(), t0.elapsed().as_secs_f64());
        self.placement.insert(key.to_string(), placement);
        self.outputs.insert(key.to_string(), out);
    }

    fn finish(&mut self, be: &CudaBackend, stage: &str, result: Result<()>) {
        if let Err(e) = result {
            eprintln!("  {stage}: did not finish: {e:#}");
            self.errors.insert(stage.to_string(), format!("{e:#}"));
            self.failed_pool.insert(stage.to_string(), pool_json(be));
        }
    }
}

fn bf16_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

fn f32_to_bf16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| half::bf16::from_f32(x).to_bits().to_le_bytes()).collect()
}

/// A moving gradient in `[-1, 1]`, `[frames, 3, height, width]`.
fn synthetic_video(frames: usize, height: usize, width: usize) -> Vec<f32> {
    let mut px = Vec::with_capacity(frames * 3 * height * width);
    for t in 0..frames {
        for c in 0..3 {
            for y in 0..height {
                for x in 0..width {
                    let phase = (x + 3 * t) as f32 / width as f32 + (y * (c + 1)) as f32 / height as f32;
                    px.push((phase * std::f32::consts::TAU).sin() * 0.8);
                }
            }
        }
    }
    px
}

fn need<'a>(path: &'a Option<PathBuf>, flag: &str, stage: &str) -> Result<&'a Path> {
    path.as_deref().with_context(|| format!("stage {stage} needs {flag}"))
}

fn run_budget(a: &Args, budget: usize, reference: Option<&Run>) -> Result<Run> {
    let be: Arc<CudaBackend> = CudaBackend::new_on_device(a.device, budget)?;
    let [vid_t, lat_h, lat_w, aud_t] = a.shape;
    let has = |s: &str| a.stages.iter().any(|x| x == s);
    let mut run = Run::default();

    let tokens: Vec<i64> = vec![
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 785, 6832, 315, 279,
        9966, 3555, 389, 458, 14589, 14098, 304, 8144, 13,
    ];
    let tags = vec![1i64; tokens.len()];
    let noise_v = pytorch_cpu_randn_f32(42, VIDEO_CHANNELS * vid_t * lat_h * lat_w);
    let noise_a = pytorch_cpu_randn_f32(4200, AUDIO_CHANNELS * 2 * aud_t);

    if has("text") {
        let done = (|| {
            let t0 = Instant::now();
            let mut qwen = Qwen3VlEncoder::load(&be, need(&a.qwen, "--qwen", "text")?)?;
            let enc = qwen.encode(&tokens, &tags)?;
            let placed = json!({ "weights": weights_json(qwen.weight_placement()), "pool": pool_json(&be) });
            run.put("text", enc.hidden_states, placed, t0);
            Ok(())
        })();
        run.finish(&be, "text", done);
    }

    // Later stages read the reference budget's text encoding, so that a text encoder that
    // depends on placement does not also fail them.
    let text_hidden = reference
        .and_then(|r| r.outputs.get("text"))
        .or(run.outputs.get("text"))
        .cloned();

    if has("refiner") || has("denoiser") || has("windows") || has("lazy_rows") {
        let done = (|| {
            let dit_path = need(&a.dit, "--dit", "denoiser")?;
            let st = SafetensorsFile::open(dit_path)?;
            let sigmas = match parse_h3_pdd_sigmas(&st) {
                Some(pdd) => pdd_simple_scheduler_sigmas(&pdd, a.passes),
                None => simple_scheduler_sigmas(a.passes),
            };
            drop(st);
            let attn = AttentionConfig::default();
            let cond = H3Conditioning::default();
            let t0 = Instant::now();
            // A model told its schedule computes the schedule's timestep rows before it loads
            // its weights, as the sampler's model does, or after them when asked to.
            let schedule = MiniMaxH3Model::expand_sigmas_to_adaln_t_vals(&sigmas);
            let load = |rows: Option<&[f32]>| -> Result<MiniMaxH3Model> {
                let before = rows.filter(|_| !a.rows_after_weights);
                let mut dit = MiniMaxH3Model::load(&be, dit_path, None, 1.0, 4096, 256, 8, &attn, before, 0)?;
                if let (Some(rows), true) = (rows, a.rows_after_weights) {
                    dit.prehoist_timesteps(rows)?;
                }
                Ok(dit)
            };
            let mut dit = load(Some(&schedule))?;
            eprintln!("  denoiser loaded in {:.1} s", t0.elapsed().as_secs_f64());
            let placement = |dit: &MiniMaxH3Model| {
                let p = dit.placement();
                json!({
                    "weights": weights_json(p.weights),
                    "workspace_mib": p.workspace_bytes >> 20,
                    "sequence_rows": p.sequence_rows,
                    "mlp_tile_rows": p.mlp_tile_rows,
                    "window_state": match p.window_state {
                        WindowStatePlacement::None => "none",
                        WindowStatePlacement::Device => "device",
                        WindowStatePlacement::Host => "host",
                    },
                    "pool": pool_json(&be),
                })
            };

            let hidden = text_hidden.context("the denoiser stages need the text stage")?;
            let t0 = Instant::now();
            let refined = dit.refine_text_embeds(&hidden, tokens.len())?;
            if has("refiner") {
                run.put("refiner", bf16_to_f32(&refined), placement(&dit), t0);
            }
            let refined = match reference.and_then(|r| r.outputs.get("refiner")) {
                Some(r) => f32_to_bf16(r),
                None => refined,
            };

            if has("denoiser") {
                // Several passes in a row: the weight arena changes its placement over the
                // first passes of a shape.
                for (i, &sigma) in sigmas.iter().take(a.passes).enumerate() {
                    let t0 = Instant::now();
                    let (v, au) = dit.forward_raw_velocity(
                        &refined, &tags, &noise_v, &noise_a, vid_t, lat_h, lat_w, aud_t, sigma, &cond, &attn,
                    )?;
                    let placed = placement(&dit);
                    run.put(&format!("denoiser.{i}.video"), v, placed.clone(), t0);
                    run.put(&format!("denoiser.{i}.audio"), au, placed, t0);
                }
            }
            if has("windows") {
                let cw = ContextWindowConfig {
                    context_length: a.window[0],
                    context_overlap: a.window[1],
                    ..Default::default()
                };
                for (i, &sigma) in sigmas.iter().take(a.passes.min(2)).enumerate() {
                    let t0 = Instant::now();
                    let (v, au) = dit.forward_windowed_velocity(
                        &refined, &tags, &noise_v, &noise_a, vid_t, lat_h, lat_w, aud_t, sigma, i, &cond, &cw,
                        &attn,
                    )?;
                    let placed = placement(&dit);
                    run.put(&format!("windows.{i}.video"), v, placed.clone(), t0);
                    run.put(&format!("windows.{i}.audio"), au, placed, t0);
                }
            }
            if has("lazy_rows") {
                // The first denoiser pass again on two models of their own, after the first
                // model and its rows are gone. One is told its schedule, as the `denoiser`
                // stage's model was. The other is told nothing and computes each step's rows
                // in that step, with its weights on the device, as a model does when the
                // host has no room for a schedule's rows. Both must return the bits of the
                // `denoiser` stage: the first shows that a model of its own repeats the pass,
                // the second that rows computed in their step are the schedule's rows.
                drop(dit);
                let done = (|| {
                    for (rows, told) in [("schedule", Some(schedule.as_slice())), ("step", None)] {
                        let t0 = Instant::now();
                        let mut model = load(told)?;
                        let (v, au) = model.forward_raw_velocity(
                            &refined, &tags, &noise_v, &noise_a, vid_t, lat_h, lat_w, aud_t, sigmas[0], &cond, &attn,
                        )?;
                        let placed = placement(&model);
                        drop(model);
                        for (stream, got) in [("video", v), ("audio", au)] {
                            let want = run
                                .outputs
                                .get(&format!("denoiser.0.{stream}"))
                                .context("the lazy_rows stage compares with the denoiser stage")?;
                            let diff = difference(want, &got);
                            if diff["equal"] != json!(true) {
                                run.mismatches.push(format!(
                                    "lazy_rows.{rows}.{stream} differs from denoiser.0.{stream}: {diff}"
                                ));
                            }
                            run.put(&format!("lazy_rows.{rows}.{stream}"), got, placed.clone(), t0);
                        }
                    }
                    Ok(())
                })();
                run.finish(&be, "lazy_rows", done);
            }
            Ok(())
        })();
        run.finish(&be, "denoiser", done);
    }

    if has("audio_decode") {
        let done = (|| {
            let t0 = Instant::now();
            let mut vae = MiniMaxAudioVaeDecoder::load(&be, need(&a.audio_vae, "--audio-vae", "audio_decode")?)?;
            let wave = vae.decode(&noise_a, aud_t)?.waveform;
            let placed = json!({ "weights": weights_json(vae.weight_placement()), "pool": pool_json(&be) });
            run.put("audio_decode", wave, placed, t0);
            Ok(())
        })();
        run.finish(&be, "audio_decode", done);
    }

    if has("video_decode") {
        let done = (|| {
            let t0 = Instant::now();
            let mut vae = MiniMaxVideoVaeDecoder::load(&be, need(&a.video_vae, "--video-vae", "video_decode")?)?;
            let frames = vae.decode(&noise_v, vid_t, lat_h, lat_w)?.frames;
            let placed = json!({ "weights": weights_json(vae.weight_placement()), "pool": pool_json(&be) });
            run.put("video_decode", frames, placed, t0);
            Ok(())
        })();
        run.finish(&be, "video_decode", done);
    }

    if has("video_encode") {
        let done = (|| {
            let t0 = Instant::now();
            let mut vae =
                MiniMaxVideoVaeFrameEncoder::load(&be, need(&a.video_vae, "--video-vae", "video_encode")?)?;
            let frames = 2 * 17;
            let (height, width) = (lat_h * VAE_RATIO, lat_w * VAE_RATIO);
            let latent = vae.encode_video(&synthetic_video(frames, height, width), frames, height, width)?;
            let placed = json!({ "weights": weights_json(vae.weight_placement()), "pool": pool_json(&be) });
            run.put("video_encode", latent, placed, t0);
            Ok(())
        })();
        run.finish(&be, "video_encode", done);
    }
    Ok(run)
}

/// Whether two passes differ in anything that changes how they compute: which blocks were
/// on the device, how the others were read, the MLP tiling, or where window state was.
fn placed_differently(reference: &Value, got: &Value) -> bool {
    ["resident_blocks", "by_operation"]
        .iter()
        .any(|k| reference["weights"][k] != got["weights"][k])
        || ["mlp_tile_rows", "window_state"].iter().any(|k| reference[k] != got[k])
}

fn budget_name(budget: usize) -> String {
    if budget == usize::MAX {
        "whole card".to_string()
    } else {
        format!("{:.2} GiB", budget as f64 / (1u64 << 30) as f64)
    }
}

fn main() -> Result<()> {
    let a = parse_args()?;
    if let Some(dir) = &a.dump {
        std::fs::create_dir_all(dir)?;
    }
    let mut reference: Option<Run> = None;
    let mut levels = Vec::new();
    let mut failures = Vec::new();
    let mut same_placement = Vec::new();
    let mut changed_placement = Vec::new();
    // What the budgets after the reference showed for each output: `changed_placement` when
    // one of them placed it differently, `equal_output_only` when every comparison ran with
    // the reference's placement, `not_compared` when no other budget produced it.
    let mut coverage: BTreeMap<String, &str> = BTreeMap::new();
    for &budget in &a.budgets {
        let name = budget_name(budget);
        eprintln!("budget: {name}");
        // A stage that does not finish is a failure of its own; the stages that did finish
        // are still compared. What the reference budget did not finish has nothing to be
        // compared with and stays `not_compared`.
        let run = run_budget(&a, budget, reference.as_ref()).with_context(|| format!("at {name}"))?;
        for (stage, e) in &run.errors {
            failures.push(format!("{stage} did not finish at {name}: {e}"));
        }
        for mismatch in &run.mismatches {
            failures.push(format!("{mismatch} at {name}"));
        }
        let mut stages = serde_json::Map::new();
        for (key, out) in &run.outputs {
            let bytes: &[u8] = bytemuck::cast_slice(out);
            let mut entry = json!({
                "values": out.len(),
                "fnv1a64": fnv1a(bytes),
                "seconds": run.seconds[key],
                "placement": run.placement[key],
            });
            let covered = coverage.entry(key.clone()).or_insert("not_compared");
            if let Some(r) = reference.as_ref().filter(|r| r.outputs.contains_key(key)) {
                let diff = difference(&r.outputs[key], out);
                if diff["equal"] != json!(true) {
                    failures.push(format!("{key} at {name}: {diff}"));
                }
                entry["against_reference"] = diff;
                // Equal bits from the same placement say nothing about placement.
                let moved = placed_differently(&r.placement[key], &run.placement[key]);
                entry["placement_differs_from_reference"] = json!(moved);
                if moved {
                    changed_placement.push(format!("{key} at {name}"));
                    *covered = "changed_placement";
                } else {
                    same_placement.push(format!("{key} at {name}"));
                    if *covered == "not_compared" {
                        *covered = "equal_output_only";
                    }
                }
            }
            if let Some(dir) = &a.dump {
                let file = format!("{}.{key}.f32", name.replace(' ', "_"));
                std::fs::write(dir.join(file), bytes)?;
            }
            stages.insert(key.clone(), entry);
        }
        let did_not_finish: BTreeMap<&String, Value> = run
            .errors
            .iter()
            .map(|(stage, e)| (stage, json!({ "error": e, "pool": run.failed_pool[stage] })))
            .collect();
        levels.push(json!({ "budget": name, "stages": stages, "did_not_finish": did_not_finish }));
        if reference.is_none() {
            reference = Some(run);
        }
    }
    if changed_placement.is_empty() {
        failures.push("No output was compared across different placements".to_string());
    }
    let report = json!({
        "reference_budget": budget_name(a.budgets[0]),
        "shape": { "latent_frames": a.shape[0], "latent_height": a.shape[1], "latent_width": a.shape[2], "audio_ticks": a.shape[3] },
        "schedule_rows": if a.rows_after_weights { "after the weights" } else { "before the weights" },
        "levels": levels,
        "failures": failures,
        "same_placement_as_reference": same_placement,
        "changed_placement_from_reference": changed_placement,
        "coverage": coverage,
        "passed": failures.is_empty(),
    });
    let text = serde_json::to_string_pretty(&report)?;
    match &a.out {
        Some(path) => std::fs::write(path, &text)?,
        None => println!("{text}"),
    }
    for f in &failures {
        eprintln!("FAILED: {f}");
    }
    if !failures.is_empty() {
        bail!("{} placement checks failed", failures.len());
    }
    for (key, covered) in coverage.iter().filter(|(_, c)| **c != "changed_placement") {
        eprintln!("NOT A PLACEMENT TEST: {key} is {covered}");
    }
    eprintln!("every output matched the reference budget");
    Ok(())
}
