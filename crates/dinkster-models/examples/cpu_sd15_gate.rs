//! Checks Stable Diffusion 1.5 run on the CPU backend against an independent FP32 reference
//! written by `benches/sd15_fp32_reference.py`.
//!
//! The reference files `<prefix>.json`, `.ids.u32`, `.clip.f32`, `.latent.f32`, `.eps.f32`,
//! `.decode_in.f32` and `.image.f32` carry the token ids, the starting latent and the output
//! of each stage. The gate runs each stage on the reference's input to it, so one stage's
//! error is not read as the next one's, and fails unless
//! - CLIP-L's last hidden state, the UNet's output for the first step and the VAE decoder's
//!   image each agree with the reference (cosine similarity),
//! - with the three models loaded, the process holds no more memory than
//!   `--max-loaded-rss-ratio` times the checkpoint, which is what holding the weights once
//!   comes to, and
//! - every kernel entry the run called has a CPU implementation.
//!
//! It then runs prompt to pixels on its own outputs (four Euler steps with classifier-free
//! guidance, then the decode) and reports how close the image is to the reference's and how
//! long it took. `--backend default` runs the same on the default hardware backend, for the
//! numbers the CPU's are read beside; the kernel entry check is then skipped. The receipt
//! also carries the peak resident memory and how far it is above the loaded models, which
//! is the working memory of the run and follows the image size, not the checkpoint.
//!
//! It prints one JSON receipt, writes it to `--out-json` when given, and exits non-zero on a
//! failed check.

use anyhow::{bail, Context, Result};
use dinkster_hal::{BackendKind, CudaBackend, HostRamPool};
use dinkster_kernels::{cpu, trace};
use dinkster_models::autoencoder_kl::AutoencoderKlEngine;
use dinkster_models::text_encoders::ClipTextEngine;
use dinkster_models::unet::ConvUNetEngine;
use dinkster_nn::orchestrator::ParkableStage;
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Deserialize)]
struct Reference {
    sigmas: Vec<f32>,
    timesteps: Vec<f32>,
    cfg: f32,
    latent_hw: usize,
}

struct Args {
    ckpt: PathBuf,
    reference_prefix: String,
    on_cpu: bool,
    budget_gib: f64,
    min_cosine: f64,
    max_loaded_rss_ratio: f64,
    out_json: Option<PathBuf>,
    out_image: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut ckpt = None;
    let mut reference_prefix = None;
    let mut a = Args {
        ckpt: PathBuf::new(),
        reference_prefix: String::new(),
        on_cpu: true,
        budget_gib: 0.0,
        min_cosine: 0.9999,
        max_loaded_rss_ratio: 1.25,
        out_json: None,
        out_image: None,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < argv.len() {
        let name = argv[i].as_str();
        i += 1;
        let value = argv
            .get(i)
            .with_context(|| format!("Missing {name} value"))?;
        match name {
            "--ckpt" => ckpt = Some(PathBuf::from(value)),
            "--reference-prefix" => reference_prefix = Some(value.clone()),
            "--backend" => {
                a.on_cpu = match value.as_str() {
                    "cpu" => true,
                    "default" => false,
                    other => bail!("--backend is cpu or default, not {other}"),
                }
            }
            "--budget-gib" => a.budget_gib = value.parse()?,
            "--min-cosine" => a.min_cosine = value.parse()?,
            "--max-loaded-rss-ratio" => a.max_loaded_rss_ratio = value.parse()?,
            "--out-json" => a.out_json = Some(PathBuf::from(value)),
            "--out-image" => a.out_image = Some(PathBuf::from(value)),
            other => bail!("Unknown argument: {other}"),
        }
        i += 1;
    }
    a.ckpt = ckpt.context("--ckpt is required")?;
    a.reference_prefix = reference_prefix.context("--reference-prefix is required")?;
    Ok(a)
}

/// One `kB` field of `/proc/self/status` in bytes; `None` where that file does not exist.
fn proc_status_bytes(field: &str) -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/self/status").ok()?;
    let rest = txt.lines().find_map(|l| l.strip_prefix(field))?;
    let kb: u64 = rest
        .trim_start_matches(':')
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    Some(kb * 1024)
}

fn cpu_model_name() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("model name"))
                .map(|r| r.trim_start_matches([' ', '\t', ':']).to_string())
        })
        .unwrap_or_default()
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn read_f32(prefix: &str, name: &str, len: usize) -> Result<Vec<f32>> {
    let path = format!("{prefix}.{name}.f32");
    let v: Vec<f32> = std::fs::read(&path)
        .with_context(|| format!("reading {path}"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if v.len() != len {
        bail!("{path} holds {} values, expected {len}", v.len());
    }
    Ok(v)
}

const SEQ: usize = 77;
const CLIP_DIM: usize = 768;

/// The UNet's output for latent `lat` at `sigma`, for the unconditional and the conditional
/// row of `ctx`.
fn unet_step(
    unet: &mut ConvUNetEngine,
    lat: &[f32],
    sigma: f32,
    timestep: f32,
    ctx: &[f32],
    hw: usize,
) -> Result<Vec<f32>> {
    let c_in = 1.0 / (sigma * sigma + 1.0).sqrt();
    let mut x = Vec::with_capacity(2 * lat.len());
    for _ in 0..2 {
        x.extend(lat.iter().map(|v| v * c_in));
    }
    unet.forward_host_f32(&x, &[timestep, timestep], ctx, 2, SEQ, None, 2, hw, hw)
}

fn main() -> Result<()> {
    let args = parse_args()?;
    trace::record();

    let prefix = args.reference_prefix.as_str();
    let reference: Reference = serde_json::from_str(
        &std::fs::read_to_string(format!("{prefix}.json")).context("reading the reference JSON")?,
    )?;
    let hw = reference.latent_hw;
    let steps = reference.timesteps.len();
    if steps == 0 || reference.sigmas.len() != steps + 1 {
        bail!("the reference names {steps} timesteps and {} sigmas", reference.sigmas.len());
    }
    let lat_len = 4 * hw * hw;
    let ids: Vec<u32> = std::fs::read(format!("{prefix}.ids.u32"))
        .context("reading the reference token ids")?
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if ids.len() != 2 * SEQ {
        bail!("the reference holds {} token ids, expected {}", ids.len(), 2 * SEQ);
    }
    let ref_clip = read_f32(prefix, "clip", 2 * SEQ * CLIP_DIM)?;
    let ref_latent = read_f32(prefix, "latent", lat_len)?;
    let ref_eps = read_f32(prefix, "eps", 2 * lat_len)?;
    let ref_decode_in = read_f32(prefix, "decode_in", lat_len)?;
    let ref_image = read_f32(prefix, "image", 3 * 64 * hw * hw)?;
    let ckpt_bytes = std::fs::metadata(&args.ckpt)?.len();

    let rss_start = proc_status_bytes("VmRSS");
    let budget_bytes = (args.budget_gib * (1u64 << 30) as f64) as usize;
    let backend = if args.on_cpu {
        CudaBackend::open_kind(BackendKind::Cpu, 0, budget_bytes)?
    } else {
        CudaBackend::new(budget_bytes)?
    };
    let t_load = Instant::now();
    let mut clip = ClipTextEngine::load(&backend, &args.ckpt)?;
    let mut unet = ConvUNetEngine::load(&backend, &args.ckpt)?;
    let mut vae = AutoencoderKlEngine::load(&backend, &args.ckpt)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let rss_loaded = proc_status_bytes("VmRSS");

    // Each stage on the reference's input to it.
    unet.park_to_host()?;
    vae.park_to_host()?;
    let t = Instant::now();
    let own_clip = clip.encode_ids(&ids, 2, SEQ)?.final_hidden_f32;
    let clip_ms = t.elapsed().as_secs_f64() * 1e3;
    let clip_cosine = cosine(&own_clip, &ref_clip);
    clip.park_to_host()?;

    unet.resume_on_gpu(256 << 20)?;
    let eps = unet_step(&mut unet, &ref_latent, reference.sigmas[0], reference.timesteps[0], &ref_clip, hw)?;
    let eps_cosine = cosine(&eps, &ref_eps);
    unet.park_to_host()?;

    vae.resume_on_gpu(256 << 20)?;
    let image = vae.decode_nchw_f32(&ref_decode_in, 1, hw, hw)?;
    let image_cosine = cosine(&image, &ref_image);
    vae.park_to_host()?;

    // Prompt to pixels on the runtime's own outputs.
    let t_pipe = Instant::now();
    unet.resume_on_gpu(256 << 20)?;
    let mut lat = ref_latent.clone();
    let mut step_ms = Vec::with_capacity(steps);
    for step in 0..steps {
        let t = Instant::now();
        let (s_cur, s_next) = (reference.sigmas[step], reference.sigmas[step + 1]);
        let eps = unet_step(&mut unet, &lat, s_cur, reference.timesteps[step], &own_clip, hw)?;
        for k in 0..lat_len {
            let (eu, ec) = (eps[k], eps[lat_len + k]);
            lat[k] += (s_next - s_cur) * (eu + reference.cfg * (ec - eu));
        }
        step_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    unet.park_to_host()?;
    vae.resume_on_gpu(256 << 20)?;
    for v in &mut lat {
        *v /= 0.18215;
    }
    let t = Instant::now();
    let own_image = vae.decode_nchw_f32(&lat, 1, hw, hw)?;
    let decode_ms = t.elapsed().as_secs_f64() * 1e3;
    vae.park_to_host()?;
    let pipeline_ms = t_pipe.elapsed().as_secs_f64() * 1e3;
    let pipeline_image_cosine = cosine(&own_image, &ref_image);
    if let Some(path) = &args.out_image {
        let bytes: Vec<u8> = own_image.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
    }

    let rss_peak = proc_status_bytes("VmHWM");
    let peak_rss_ratio = match (rss_start, rss_peak) {
        (Some(start), Some(peak)) => Some(peak.saturating_sub(start) as f64 / ckpt_bytes as f64),
        _ => None,
    };
    // Measure each stage separately so one reload cannot satisfy both checks.
    let pool = HostRamPool::global();
    pool.release(pool.stats().held_host_bytes);
    let before = pool.stats().tier2_reloaded_bytes;
    unet.resume_on_gpu(256 << 20)?;
    let restored_eps = unet_step(&mut unet, &ref_latent, reference.sigmas[0], reference.timesteps[0], &ref_clip, hw)?;
    let unet_reloaded = pool.stats().tier2_reloaded_bytes - before;
    unet.park_to_host()?;
    let before = pool.stats().tier2_reloaded_bytes;
    vae.resume_on_gpu(256 << 20)?;
    let restored = vae.decode_nchw_f32(&ref_decode_in, 1, hw, hw)?;
    let vae_reloaded = pool.stats().tier2_reloaded_bytes - before;
    vae.park_to_host()?;
    let called = trace::called_entries();
    let unsupported = if args.on_cpu {
        cpu::unsupported_entries(called.iter().copied())
    } else {
        Vec::new()
    };

    let mut failed: Vec<String> = Vec::new();
    if args.on_cpu || backend.pool().maps_pages(&backend) && !backend.memory_telemetry().is_integrated
    {
        for (stage, bytes) in [("UNet", unet_reloaded), ("VAE", vae_reloaded)] {
            if bytes == 0 {
                failed.push(format!("the {stage} did not reload any weights after host eviction"));
            }
        }
    }
    if restored_eps != eps {
        failed.push("UNet output changed after host eviction".into());
    }
    if restored != image {
        failed.push("VAE pixels changed after host eviction".into());
    }
    for (what, cos) in [
        ("CLIP-L last hidden state", clip_cosine),
        ("UNet first step", eps_cosine),
        ("VAE decode", image_cosine),
    ] {
        if !(cos >= args.min_cosine) {
            failed.push(format!("{what}: cosine {cos:.6} is below {}", args.min_cosine));
        }
    }
    if !own_image.iter().all(|v| v.is_finite()) {
        failed.push("the prompt to pixels image is not finite".into());
    }
    let loaded_rss_ratio = match (rss_start, rss_loaded) {
        (Some(start), Some(loaded)) => Some(loaded.saturating_sub(start) as f64 / ckpt_bytes as f64),
        _ => None,
    };
    match loaded_rss_ratio {
        Some(r) if args.on_cpu && r > args.max_loaded_rss_ratio => failed.push(format!(
            "resident memory with the models loaded is {r:.3}x the checkpoint, above {}x",
            args.max_loaded_rss_ratio
        )),
        _ => {}
    }
    if !unsupported.is_empty() {
        failed.push(format!(
            "kernel entries without a CPU implementation were called: {}",
            unsupported.join(", ")
        ));
    }

    let receipt = json!({
        "gate": "cpu_sd15_gate",
        "status": if failed.is_empty() { "pass" } else { "fail" },
        "failed_checks": failed,
        "backend": if args.on_cpu { "cpu" } else { "default" },
        "cpu_model": cpu_model_name(),
        "logical_cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "dk_cpu_threads": std::env::var("DK_CPU_THREADS").ok(),
        "ckpt": args.ckpt.file_name().map(|s| s.to_string_lossy().into_owned()),
        "ckpt_bytes": ckpt_bytes,
        "image_pixels": [8 * hw, 8 * hw],
        "steps": steps,
        "clip_cosine": clip_cosine,
        "unet_first_step_cosine": eps_cosine,
        "unet_reloaded_bytes": unet_reloaded,
        "vae_decode_cosine": image_cosine,
        "vae_reloaded_bytes": vae_reloaded,
        "min_cosine": args.min_cosine,
        "prompt_to_pixels_image_cosine": pipeline_image_cosine,
        "load_s": load_s,
        "clip_ms": clip_ms,
        "unet_step_ms": step_ms,
        "vae_decode_ms": decode_ms,
        "prompt_to_pixels_ms": pipeline_ms,
        "rss_start_bytes": rss_start,
        "rss_loaded_bytes": rss_loaded,
        "rss_peak_bytes": rss_peak,
        "rss_anon_end_bytes": proc_status_bytes("RssAnon"),
        "rss_file_end_bytes": proc_status_bytes("RssFile"),
        "loaded_rss_over_ckpt": loaded_rss_ratio,
        "max_loaded_rss_ratio": args.max_loaded_rss_ratio,
        "peak_rss_over_ckpt": peak_rss_ratio,
        "working_memory_bytes_above_loaded": match (rss_loaded, rss_peak) {
            (Some(loaded), Some(peak)) => Some(peak.saturating_sub(loaded)),
            _ => None,
        },
        "kernel_entries_called": called,
        "kernel_entries_unsupported": unsupported,
    });
    let text = serde_json::to_string_pretty(&receipt)? + "\n";
    if let Some(path) = &args.out_json {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, &text)?;
    }
    print!("{text}");
    if receipt["status"] != "pass" {
        std::process::exit(1);
    }
    Ok(())
}
