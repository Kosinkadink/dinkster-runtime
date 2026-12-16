//! Checks a workflow whose stages run on different backends in one process: the MiniMax-H3
//! text encoder on the CPU backend, reading its weights in place from host memory, and the
//! diffusion model on CUDA, both under the one host memory pool.
//!
//! The gate encodes a prompt with the text encoder on the CPU, then loads the diffusion model
//! on CUDA while the encoder is still loaded, refines the conditioning and evaluates the first
//! step's velocity. It then encodes the same prompt with the text encoder on CUDA and repeats
//! the refinement and the step, and does both once more from the hidden states of the FP32
//! reference (`benches/minimax_h3_text_encoder_fp32_reference.py`, `--reference-prefix`). It
//! fails unless
//! - every kernel entry the CPU encode called has a CPU implementation,
//! - the CPU's hidden states, refined conditioning and first-step video and audio velocities
//!   are each as accurate as CUDA's, and
//! - with `--host-ram-cap-gib`, the host memory pool never held more than the cap.
//!
//! Accuracy is measured against the reference, not between the backends. The encoder keeps
//! its hidden states in BF16 on every backend, and over its 50 layers each backend drifts
//! from FP32 by more than the two differ from each other at any one layer, so the backends'
//! distance from each other says how much rounding there is and not which of them is right.
//! A quantity passes when the CPU's cosine with the reference is at or above `--min-cosine`,
//! or when its distance from the reference (one minus the cosine) is at most
//! `MAX_DISTANCE_RATIO` times CUDA's.
//!
//! `--write-prompt-ids <file>` writes the prompt's token ids for the reference script and
//! does nothing else.
//!
//! It reports the encode time on each backend, the resident memory after the CPU encoder
//! loaded and at its peak split into anonymous and file-backed pages, and the pool's counters.
//! It prints one JSON receipt, writes it to `--out-json` when given, and exits non-zero on a
//! failed check.

use anyhow::{bail, Context, Result};
use dinkster_hal::{BackendKind, CudaBackend, HostRamPool};
use dinkster_kernels::{cpu, trace};
use dinkster_models::minimax_h3::{
    parse_h3_pdd_sigmas, pdd_simple_scheduler_sigmas, pytorch_cpu_randn_f32,
    simple_scheduler_sigmas, H3Conditioning, MiniMaxH3Model,
};
use dinkster_models::qwen3_vl::{MiniMaxTokenizer, Qwen3VlEncoder};
use dinkster_nn::runtime_ext::AttentionConfig;
use dinkster_nn::ExecutionContext;
use dinkster_safetensors::SafetensorsFile;
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const VIDEO_CHANNELS: usize = 24;
const AUDIO_CHANNELS: usize = 32;
const VID_T: usize = 3;
const LAT_HW: usize = 16;
const AUD_T: usize = 16;
/// How much further from the FP32 reference than CUDA's the CPU's result may be before it
/// counts as less accurate. Two backends that round differently are two draws of the same
/// noise: over the encoder's depth the ratio of their distances was measured between 0.73
/// and 1.15.
const MAX_DISTANCE_RATIO: f64 = 1.5;
const PROMPT: &str = "A sweeping golden-hour aerial tracking shot over rugged coastal cliffs where emerald ocean waves crash against basalt sea stacks, gulls wheel in the spray and a lighthouse beam turns slowly through the mist.";

struct Args {
    text_encoder: PathBuf,
    dit: PathBuf,
    tokenizer: PathBuf,
    tokens: usize,
    budget_gib: f64,
    host_ram_cap_gib: Option<f64>,
    min_cosine: f64,
    reference_prefix: Option<String>,
    write_prompt_ids: Option<PathBuf>,
    out_json: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Reference {
    prompt_ids: Vec<i64>,
    hidden_size: usize,
}

fn parse_args() -> Result<Args> {
    let mut text_encoder = None;
    let mut dit = None;
    let mut a = Args {
        text_encoder: PathBuf::new(),
        dit: PathBuf::new(),
        tokenizer: PathBuf::from("assets/tokenizer/tokenizer.json"),
        tokens: 256,
        budget_gib: 0.0,
        host_ram_cap_gib: None,
        min_cosine: 0.9999,
        reference_prefix: None,
        write_prompt_ids: None,
        out_json: None,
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
            "--text-encoder-ckpt" => text_encoder = Some(PathBuf::from(value)),
            "--dit-ckpt" => dit = Some(PathBuf::from(value)),
            "--tokenizer" => a.tokenizer = PathBuf::from(value),
            "--tokens" => a.tokens = value.parse()?,
            "--budget-gib" => a.budget_gib = value.parse()?,
            "--host-ram-cap-gib" => a.host_ram_cap_gib = Some(value.parse()?),
            "--min-cosine" => a.min_cosine = value.parse()?,
            "--reference-prefix" => a.reference_prefix = Some(value.clone()),
            "--write-prompt-ids" => a.write_prompt_ids = Some(PathBuf::from(value)),
            "--out-json" => a.out_json = Some(PathBuf::from(value)),
            other => bail!("Unknown argument: {other}"),
        }
        i += 1;
    }
    a.text_encoder = text_encoder.context("--text-encoder-ckpt is required")?;
    a.dit = dit.context("--dit-ckpt is required")?;
    if a.write_prompt_ids.is_none() && a.reference_prefix.is_none() {
        bail!("--reference-prefix is required: the gate measures accuracy against the FP32 reference");
    }
    if a.tokens == 0 {
        bail!("--tokens must be at least 1");
    }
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
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

/// The mean over tokens of each token's cosine, so one large token does not hide the rest.
fn per_token_mean_cosine(a: &[f32], b: &[f32], hidden: usize) -> f64 {
    let n = a.len() / hidden;
    (0..n)
        .map(|t| cosine(&a[t * hidden..(t + 1) * hidden], &b[t * hidden..(t + 1) * hidden]))
        .sum::<f64>()
        / n.max(1) as f64
}

fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

struct StepOutput {
    refined: Vec<f32>,
    video_velocity: Vec<f32>,
    audio_velocity: Vec<f32>,
}

/// Refines `hidden` and evaluates the first step's velocity on fixed noise.
fn first_step(
    dit: &MiniMaxH3Model,
    ctx: &mut ExecutionContext,
    hidden: &[f32],
    tags: &[i64],
    sigma: f32,
) -> Result<StepOutput> {
    let refined = dit.refine_text_embeds_with_context(ctx, hidden, tags.len())?;
    let noise_video = pytorch_cpu_randn_f32(303, VIDEO_CHANNELS * VID_T * LAT_HW * LAT_HW);
    let noise_audio = pytorch_cpu_randn_f32(30300, AUDIO_CHANNELS * 2 * AUD_T);
    let (video_velocity, audio_velocity) = dit.forward_raw_velocity_with_context(
        ctx,
        &refined,
        tags,
        &noise_video,
        &noise_audio,
        VID_T,
        LAT_HW,
        LAT_HW,
        AUD_T,
        sigma,
        &H3Conditioning::default(),
        &AttentionConfig::default(),
    )?;
    Ok(StepOutput {
        refined: bf16_bytes_to_f32(&refined),
        video_velocity,
        audio_velocity,
    })
}

fn main() -> Result<()> {
    let args = parse_args()?;
    trace::record();
    let pool = HostRamPool::global();
    if let Some(cap) = args.host_ram_cap_gib {
        pool.set_explicit_cap_bytes(Some((cap * (1u64 << 30) as f64) as usize));
    }
    pool.reset_stats();

    let tokenizer = MiniMaxTokenizer::from_file(&args.tokenizer)?;
    // One prompt long enough for `--tokens`, encoded once: the chat template's tokens appear
    // where a real prompt has them and nowhere else.
    let mut text = String::from(PROMPT);
    let mut ids = tokenizer.encode_t2va(&text)?.0;
    if ids.is_empty() {
        bail!("the tokenizer returned no tokens for the prompt");
    }
    while ids.len() < args.tokens {
        text.push(' ');
        text.push_str(PROMPT);
        ids = tokenizer.encode_t2va(&text)?.0;
    }
    ids.truncate(args.tokens);
    if let Some(path) = &args.write_prompt_ids {
        std::fs::write(path, serde_json::to_string(&ids)? + "\n")
            .with_context(|| format!("writing {}", path.display()))?;
        return Ok(());
    }
    let tags = vec![1i64; ids.len()];
    let reference_prefix = args.reference_prefix.as_deref().unwrap_or_default();
    let reference: Reference = serde_json::from_str(
        &std::fs::read_to_string(format!("{reference_prefix}.json"))
            .with_context(|| format!("reading {reference_prefix}.json"))?,
    )?;
    if reference.prompt_ids != ids {
        bail!("{reference_prefix}.json was made for other token ids than this prompt's");
    }
    let reference_hidden: Vec<f32> = std::fs::read(format!("{reference_prefix}.hidden.f32"))
        .with_context(|| format!("reading {reference_prefix}.hidden.f32"))?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if reference_hidden.len() != ids.len() * reference.hidden_size {
        bail!(
            "{reference_prefix}.hidden.f32 holds {} values, not {} tokens of {}",
            reference_hidden.len(),
            ids.len(),
            reference.hidden_size
        );
    }

    let text_encoder_bytes = std::fs::metadata(&args.text_encoder)?.len();
    let budget_bytes = if args.budget_gib > 0.0 {
        (args.budget_gib * (1u64 << 30) as f64) as usize
    } else {
        usize::MAX
    };

    // The text encoder on the CPU. Nothing has touched CUDA yet, so the entries recorded up
    // to the end of this encode are the CPU stage's alone.
    let rss_start = proc_status_bytes("VmRSS");
    let cpu_backend: Arc<CudaBackend> = CudaBackend::open_kind(BackendKind::Cpu, 0, 0)?;
    let t = Instant::now();
    let cpu_encoder = Qwen3VlEncoder::load(&cpu_backend, &args.text_encoder)?;
    let cpu_load_s = t.elapsed().as_secs_f64();
    let hidden_size = cpu_encoder.arch().hidden_size;
    if hidden_size != reference.hidden_size {
        bail!(
            "the reference's hidden states are {} wide, the text encoder's {hidden_size}",
            reference.hidden_size
        );
    }
    let mut cpu_ctx = ExecutionContext::new_lane(&cpu_backend)?;
    let t = Instant::now();
    let cpu_hidden = cpu_encoder
        .encode_with_context(&mut cpu_ctx, &ids, &tags)?
        .hidden_states;
    let cpu_encode_s = t.elapsed().as_secs_f64();
    let cpu_called = trace::called_entries();
    let unsupported: Vec<String> = cpu::unsupported_entries(cpu_called.iter().copied())
        .into_iter()
        .map(str::to_string)
        .collect();
    let rss_after_cpu_encode = proc_status_bytes("VmRSS");
    let anon_after_cpu_encode = proc_status_bytes("RssAnon");
    let file_after_cpu_encode = proc_status_bytes("RssFile");
    let pool_after_cpu_encode = pool.stats();

    // The diffusion model on CUDA, loaded while the CPU text encoder is still loaded.
    let cuda_backend = CudaBackend::new(budget_bytes)?;
    let sigma0 = {
        let st = SafetensorsFile::open(&args.dit)?;
        match parse_h3_pdd_sigmas(&st) {
            Some(pdd) => pdd_simple_scheduler_sigmas(&pdd, 8)[0],
            None => simple_scheduler_sigmas(8)[0],
        }
    };
    let t = Instant::now();
    let dit = MiniMaxH3Model::load(
        &cuda_backend,
        &args.dit,
        None,
        1.0,
        4096,
        256,
        8,
        &AttentionConfig::default(),
        Some(&[sigma0]),
        0,
    )?;
    let dit_load_s = t.elapsed().as_secs_f64();
    let mut cuda_ctx = ExecutionContext::new_lane(&cuda_backend)?;
    let from_cpu = first_step(&dit, &mut cuda_ctx, &cpu_hidden, &tags, sigma0)?;
    let pool_with_both = pool.stats();
    let rss_with_both = proc_status_bytes("VmRSS");
    drop(cpu_ctx);
    drop(cpu_encoder);

    // The same text encoder on CUDA, for the numbers the CPU's are read beside.
    let t = Instant::now();
    let cuda_encoder = Qwen3VlEncoder::load(&cuda_backend, &args.text_encoder)?;
    let cuda_load_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let cuda_hidden = cuda_encoder
        .encode_with_context(&mut cuda_ctx, &ids, &tags)?
        .hidden_states;
    let cuda_encode_s = t.elapsed().as_secs_f64();
    drop(cuda_encoder);
    let from_cuda = first_step(&dit, &mut cuda_ctx, &cuda_hidden, &tags, sigma0)?;
    let from_reference = first_step(&dit, &mut cuda_ctx, &reference_hidden, &tags, sigma0)?;
    let pool_end = pool.stats();

    // Each quantity as (name, CPU against the reference, CUDA against the reference, CPU
    // against CUDA). The hidden states are compared token by token.
    let quantities = [
        (
            "text encoder hidden states, mean over tokens",
            per_token_mean_cosine(&cpu_hidden, &reference_hidden, hidden_size),
            per_token_mean_cosine(&cuda_hidden, &reference_hidden, hidden_size),
            per_token_mean_cosine(&cpu_hidden, &cuda_hidden, hidden_size),
        ),
        (
            "refined conditioning",
            cosine(&from_cpu.refined, &from_reference.refined),
            cosine(&from_cuda.refined, &from_reference.refined),
            cosine(&from_cpu.refined, &from_cuda.refined),
        ),
        (
            "first step video velocity",
            cosine(&from_cpu.video_velocity, &from_reference.video_velocity),
            cosine(&from_cuda.video_velocity, &from_reference.video_velocity),
            cosine(&from_cpu.video_velocity, &from_cuda.video_velocity),
        ),
        (
            "first step audio velocity",
            cosine(&from_cpu.audio_velocity, &from_reference.audio_velocity),
            cosine(&from_cuda.audio_velocity, &from_reference.audio_velocity),
            cosine(&from_cpu.audio_velocity, &from_cuda.audio_velocity),
        ),
    ];

    let mut failed: Vec<String> = Vec::new();
    for (what, cpu, cuda, _) in quantities {
        let as_accurate = (1.0 - cpu) <= MAX_DISTANCE_RATIO * (1.0 - cuda);
        if !(cpu >= args.min_cosine || as_accurate) {
            failed.push(format!(
                "{what}: the CPU's cosine with the FP32 reference is {cpu:.6}, below {} and further from the reference than {MAX_DISTANCE_RATIO} times CUDA's {cuda:.6}",
                args.min_cosine
            ));
        }
    }
    if !unsupported.is_empty() {
        failed.push(format!(
            "kernel entries without a CPU implementation were called: {}",
            unsupported.join(", ")
        ));
    }
    if pool_end.explicit_cap_bytes > 0 && pool_end.peak_held_host_bytes > pool_end.explicit_cap_bytes
    {
        failed.push(format!(
            "the host memory pool held {} bytes at its peak, above its {} byte cap",
            pool_end.peak_held_host_bytes, pool_end.explicit_cap_bytes
        ));
    }

    let pool_json = |s: &dinkster_hal::HostRamPoolStats| {
        json!({
            "held_host_bytes": s.held_host_bytes,
            "peak_held_host_bytes": s.peak_held_host_bytes,
            "explicit_cap_bytes": s.explicit_cap_bytes,
            "tier2_evicted_bytes": s.tier2_evicted_bytes,
            "tier2_reloaded_bytes": s.tier2_reloaded_bytes,
        })
    };
    let receipt = json!({
        "gate": "hybrid_stage_gate",
        "status": if failed.is_empty() { "pass" } else { "fail" },
        "failed_checks": failed,
        "cpu": cpu_model_name(),
        "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "text_encoder_ckpt": args.text_encoder,
        "text_encoder_ckpt_bytes": text_encoder_bytes,
        "dit_ckpt": args.dit,
        "tokens": ids.len(),
        "min_cosine": args.min_cosine,
        "max_distance_ratio": MAX_DISTANCE_RATIO,
        "reference_prefix": reference_prefix,
        "cosines": quantities.iter().map(|(what, cpu, cuda, between)| json!({
            "quantity": what,
            "cpu_against_fp32_reference": cpu,
            "cuda_against_fp32_reference": cuda,
            "cpu_against_cuda": between,
        })).collect::<Vec<_>>(),
        "cpu_text_encoder_load_s": cpu_load_s,
        "cpu_text_encoder_encode_s": cpu_encode_s,
        "cuda_text_encoder_load_s": cuda_load_s,
        "cuda_text_encoder_encode_s": cuda_encode_s,
        "dit_load_s": dit_load_s,
        "rss_start_bytes": rss_start,
        "rss_after_cpu_encode_bytes": rss_after_cpu_encode,
        "rss_anon_after_cpu_encode_bytes": anon_after_cpu_encode,
        "rss_file_after_cpu_encode_bytes": file_after_cpu_encode,
        "rss_with_cpu_encoder_and_cuda_dit_bytes": rss_with_both,
        "rss_peak_bytes": proc_status_bytes("VmHWM"),
        "host_ram_pool_after_cpu_encode": pool_json(&pool_after_cpu_encode),
        "host_ram_pool_with_cpu_encoder_and_cuda_dit": pool_json(&pool_with_both),
        "host_ram_pool_end": pool_json(&pool_end),
        "kernel_entries_called_by_cpu_encode": cpu_called,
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
