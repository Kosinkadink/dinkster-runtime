//! Checks a decoder language model run as a hybrid pipeline, its first layers on the CPU
//! backend and its last `--gpu-layers` layers on the default hardware backend, against the
//! whole model on the hardware backend.
//!
//! The reference files `<prefix>.json` and `<prefix>.logits.f32`, written by
//! `benches/qwen3_fp32_reference.py`, carry the prompt and, for the numbers reported beside
//! the check, the greedy continuation and the logits of the token after the prompt.
//!
//! The gate fails unless
//! - the hybrid pipeline's greedy continuation is token-for-token the whole model's, and
//! - the bytes that cross between host memory and the device for each decoded token are one
//!   row of hidden states and the 8 bytes of the token and position fed back.
//!
//! The CPU stage embeds the tokens and reads its weights where the checkpoint's are; the
//! hardware stage holds only its layers and the output head. The receipt reports the device
//! memory each of the two runs held, their speeds, and the process's peak resident memory.
//! `--budget-gib` is the device budget of each hardware backend.
//!
//! It prints one JSON receipt, writes it to `--out-json` when given, and exits non-zero on a
//! failed check.

use anyhow::{bail, Context, Result};
use dinkster_hal::{BackendKind, ComputeBackend, CudaBackend};
use dinkster_models::llm::{
    LlmGenerateResult, LlmLoadOptions, LlmSamplingParams, Qwen3LlmModel, Qwen3LlmWorkgroup,
};
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Deserialize)]
struct Reference {
    prompt_ids: Vec<i32>,
    generated_ids: Vec<i32>,
    vocab_size: usize,
}

struct Args {
    ckpt: PathBuf,
    reference_prefix: String,
    gpu_layers: usize,
    max_new_tokens: usize,
    budget_gib: f64,
    out_json: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut ckpt = None;
    let mut reference_prefix = None;
    let mut gpu_layers = None;
    let mut a = Args {
        ckpt: PathBuf::new(),
        reference_prefix: String::new(),
        gpu_layers: 0,
        max_new_tokens: 24,
        budget_gib: 0.0,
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
            "--ckpt" => ckpt = Some(PathBuf::from(value)),
            "--reference-prefix" => reference_prefix = Some(value.clone()),
            "--gpu-layers" => gpu_layers = Some(value.parse()?),
            "--max-new-tokens" => a.max_new_tokens = value.parse()?,
            "--budget-gib" => a.budget_gib = value.parse()?,
            "--out-json" => a.out_json = Some(PathBuf::from(value)),
            other => bail!("Unknown argument: {other}"),
        }
        i += 1;
    }
    a.ckpt = ckpt.context("--ckpt is required")?;
    a.reference_prefix = reference_prefix.context("--reference-prefix is required")?;
    a.gpu_layers = gpu_layers.context("--gpu-layers is required")?;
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

fn greedy(max_new_tokens: usize) -> LlmSamplingParams {
    LlmSamplingParams {
        max_new_tokens,
        do_sample: false,
        stop_tokens: Vec::new(),
        truncate_at_eos: false,
        ..LlmSamplingParams::default()
    }
}

/// What one of the two models did with the prompt.
struct Run {
    /// The logits of the token after the prompt.
    first_logits: Vec<f32>,
    generated_ids: Vec<i32>,
    /// Every full run gave `generated_ids`.
    repeatable: bool,
    prefill_ms: f64,
    decode_tok_per_s: f64,
    decode_tok_per_s_runs: Vec<f64>,
    load_s: f64,
}

/// Runs the prompt as `cpu_llm_gate` does: once for one token, whose logits are kept, once
/// in full as the warm-up, and three times in full, of which the middle by decode speed is
/// reported.
fn measure<M>(
    n: usize,
    model: &mut M,
    generate: impl Fn(&mut M, &LlmSamplingParams) -> Result<LlmGenerateResult>,
    last_logits: impl Fn(&mut M) -> Result<Vec<f32>>,
) -> Result<Run> {
    generate(model, &greedy(1))?;
    let first_logits = last_logits(model)?;
    let warm = generate(model, &greedy(n))?;
    let mut runs = Vec::new();
    for _ in 0..3 {
        runs.push(generate(model, &greedy(n))?);
    }
    runs.sort_by(|a, b| a.decode_tok_per_s.total_cmp(&b.decode_tok_per_s));
    let timed = &runs[1];
    Ok(Run {
        first_logits,
        repeatable: runs
            .iter()
            .all(|r| r.generated_ids == warm.generated_ids),
        generated_ids: timed.generated_ids.clone(),
        prefill_ms: timed.prefill_ms,
        decode_tok_per_s: timed.decode_tok_per_s,
        decode_tok_per_s_runs: runs.iter().map(|r| r.decode_tok_per_s).collect(),
        load_s: timed.load_s,
    })
}

fn main() -> Result<()> {
    let args = parse_args()?;

    let reference: Reference = serde_json::from_str(
        &std::fs::read_to_string(format!("{}.json", args.reference_prefix))
            .context("reading the reference JSON")?,
    )?;
    let ref_logits: Vec<f32> = std::fs::read(format!("{}.logits.f32", args.reference_prefix))
        .context("reading the reference logits")?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if ref_logits.len() != reference.vocab_size {
        bail!(
            "reference logits hold {} values, the reference JSON says {}",
            ref_logits.len(),
            reference.vocab_size
        );
    }
    let n = args.max_new_tokens;
    if n < 2 {
        bail!("--max-new-tokens must be at least 2");
    }
    let prompt = &reference.prompt_ids;
    let ckpt_bytes = std::fs::metadata(&args.ckpt)?.len();
    let budget_bytes = (args.budget_gib * (1u64 << 30) as f64) as usize;
    let opts = LlmLoadOptions {
        max_seq_len: prompt.len() + n + 16,
        max_prefill_len: prompt.len().max(128),
        rope_theta_override: None,
        rms_norm_eps_override: None,
    };
    let rss_start = proc_status_bytes("VmRSS");

    // The whole model on the hardware backend. It is dropped before the pipeline loads, so
    // that neither run has the other's weights beside its own.
    let (whole, whole_device_bytes, whole_device_peak_bytes, num_layers, hidden_size) = {
        let backend = CudaBackend::new(budget_bytes)?;
        let mut model = Qwen3LlmModel::load(&backend, &args.ckpt, &opts)?;
        let run = measure(
            n,
            &mut model,
            |model, sampling| model.generate(prompt, sampling),
            |model| model.last_logits_f32(),
        )?;
        let cfg = model.config();
        (
            run,
            backend.allocated_vram_bytes(),
            backend.peak_vram_bytes(),
            cfg.num_layers,
            cfg.hidden_size,
        )
    };
    let rss_after_whole = proc_status_bytes("VmRSS");
    if args.gpu_layers == 0 || args.gpu_layers >= num_layers {
        bail!(
            "--gpu-layers must leave both stages at least 1 of the model's {num_layers} layers"
        );
    }

    // The pipeline: the first layers on the CPU backend, the last on the hardware backend.
    let cpu_backend = CudaBackend::open_kind(BackendKind::Cpu, 0, 0)?;
    let gpu_backend = CudaBackend::new(budget_bytes)?;
    let stages = [
        (Arc::clone(&cpu_backend), num_layers - args.gpu_layers),
        (Arc::clone(&gpu_backend), args.gpu_layers),
    ];
    let mut pipeline = Qwen3LlmWorkgroup::load_pipeline(&stages, &args.ckpt, &opts)?;
    let rss_hybrid_loaded = proc_status_bytes("VmRSS");
    let hybrid = measure(
        n,
        &mut pipeline,
        |pipeline, sampling| pipeline.generate(prompt, sampling),
        |pipeline| pipeline.last_logits_f32(),
    )?;
    let hybrid_device_bytes = gpu_backend.allocated_vram_bytes();
    let hybrid_device_peak_bytes = gpu_backend.peak_vram_bytes();
    let crossing_bytes = pipeline.host_device_bytes_per_token();
    let expected_crossing_bytes = 2 * hidden_size + 8;
    let rss_peak = proc_status_bytes("VmHWM");

    let first_difference = whole
        .generated_ids
        .iter()
        .zip(&hybrid.generated_ids)
        .position(|(a, b)| a != b)
        .or_else(|| {
            (whole.generated_ids.len() != hybrid.generated_ids.len())
                .then(|| whole.generated_ids.len().min(hybrid.generated_ids.len()))
        });
    let tokens_match = first_difference.is_none() && whole.repeatable && hybrid.repeatable;
    let run_json = |run: &Run, device_bytes: usize, device_peak_bytes: usize| {
        let shared = n.min(reference.generated_ids.len());
        json!({
            "generated_ids": run.generated_ids,
            "tokens_match_reference": run.generated_ids.len() >= shared
                && run.generated_ids[..shared] == reference.generated_ids[..shared],
            "first_token_logit_cosine": cosine(&run.first_logits, &ref_logits),
            "decode_tok_per_s": run.decode_tok_per_s,
            "decode_tok_per_s_runs": run.decode_tok_per_s_runs,
            "prefill_ms": run.prefill_ms,
            "load_s": run.load_s,
            "device_bytes": device_bytes,
            "device_peak_bytes": device_peak_bytes,
        })
    };

    let mut failed: Vec<String> = Vec::new();
    if let Some(at) = first_difference {
        failed.push(format!(
            "the hybrid pipeline's greedy continuation differs from the whole model's at token {at}"
        ));
    }
    if !whole.repeatable {
        failed.push("the whole model's greedy continuation changed between runs".into());
    }
    if !hybrid.repeatable {
        failed.push("the hybrid pipeline's greedy continuation changed between runs".into());
    }
    if crossing_bytes != expected_crossing_bytes {
        failed.push(format!(
            "{crossing_bytes} bytes cross between host and device per token, not the {expected_crossing_bytes} of one row of hidden states and the token and position"
        ));
    }

    let receipt = json!({
        "gate": "hybrid_llm_gate",
        "status": if failed.is_empty() { "pass" } else { "fail" },
        "failed_checks": failed,
        "ckpt": args.ckpt.file_name().map(|s| s.to_string_lossy().into_owned()),
        "ckpt_bytes": ckpt_bytes,
        "num_layers": num_layers,
        "cpu_layers": num_layers - args.gpu_layers,
        "gpu_layers": args.gpu_layers,
        "hidden_size": hidden_size,
        "logical_cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "dk_cpu_threads": std::env::var("DK_CPU_THREADS").ok(),
        "prompt_tokens": prompt.len(),
        "generated_tokens": n,
        "tokens_match": tokens_match,
        "first_differing_index": first_difference,
        "hybrid_vs_whole_first_token_logit_cosine": cosine(&hybrid.first_logits, &whole.first_logits),
        "whole": run_json(&whole, whole_device_bytes, whole_device_peak_bytes),
        "hybrid": run_json(&hybrid, hybrid_device_bytes, hybrid_device_peak_bytes),
        "host_device_bytes_per_token": crossing_bytes,
        "expected_host_device_bytes_per_token": expected_crossing_bytes,
        "rss_start_bytes": rss_start,
        "rss_after_whole_model_bytes": rss_after_whole,
        "rss_hybrid_loaded_bytes": rss_hybrid_loaded,
        "rss_peak_bytes": rss_peak,
        "rss_anon_end_bytes": proc_status_bytes("RssAnon"),
        "rss_file_end_bytes": proc_status_bytes("RssFile"),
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
