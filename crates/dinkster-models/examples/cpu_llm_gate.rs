//! Checks a decoder language model run on the CPU backend against an independent FP32
//! reference written by `benches/qwen3_fp32_reference.py`.
//!
//! The reference files `<prefix>.json` and `<prefix>.logits.f32` carry the prompt, the greedy
//! continuation and the logits of the token after the prompt. The gate fails unless
//! - those logits agree with the reference (cosine similarity, same argmax),
//! - the greedy continuation is token-for-token the reference's,
//! - the process never held more memory than `--max-peak-rss-ratio` times the checkpoint,
//! - decode ran at `--min-decode-tok-per-s` or faster, and
//! - every kernel entry the run called has a CPU implementation.
//!
//! `--backend default` runs the same comparison on the default hardware backend, for the numbers
//! the CPU's are read beside; the kernel entry check is then skipped.
//!
//! It prints one JSON receipt, writes it to `--out-json` when given, and exits non-zero on a
//! failed check. `--out-logits` writes the logits it compared, little-endian FP32.

use anyhow::{bail, Context, Result};
use dinkster_hal::{BackendKind, CudaBackend};
use dinkster_kernels::{cpu, trace};
use dinkster_models::llm::{LlmLoadOptions, LlmSamplingParams, Qwen3LlmModel};
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Reference {
    prompt_ids: Vec<i32>,
    generated_ids: Vec<i32>,
    vocab_size: usize,
}

struct Args {
    ckpt: PathBuf,
    reference_prefix: String,
    max_new_tokens: usize,
    on_cpu: bool,
    budget_gib: f64,
    min_logit_cosine: f64,
    max_peak_rss_ratio: f64,
    min_decode_tok_per_s: f64,
    out_json: Option<PathBuf>,
    out_logits: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut ckpt = None;
    let mut reference_prefix = None;
    let mut a = Args {
        ckpt: PathBuf::new(),
        reference_prefix: String::new(),
        max_new_tokens: 24,
        on_cpu: true,
        budget_gib: 0.0,
        min_logit_cosine: 0.9999,
        max_peak_rss_ratio: 1.25,
        min_decode_tok_per_s: 0.0,
        out_json: None,
        out_logits: None,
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
            "--max-new-tokens" => a.max_new_tokens = value.parse()?,
            "--backend" => {
                a.on_cpu = match value.as_str() {
                    "cpu" => true,
                    "default" => false,
                    other => bail!("--backend is cpu or default, not {other}"),
                }
            }
            "--budget-gib" => a.budget_gib = value.parse()?,
            "--min-logit-cosine" => a.min_logit_cosine = value.parse()?,
            "--max-peak-rss-ratio" => a.max_peak_rss_ratio = value.parse()?,
            "--min-decode-tok-per-s" => a.min_decode_tok_per_s = value.parse()?,
            "--out-json" => a.out_json = Some(PathBuf::from(value)),
            "--out-logits" => a.out_logits = Some(PathBuf::from(value)),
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

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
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

fn main() -> Result<()> {
    let args = parse_args()?;
    trace::record();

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
    if n < 2 || n > reference.generated_ids.len() {
        bail!(
            "--max-new-tokens must be between 2 and the reference's {} tokens",
            reference.generated_ids.len()
        );
    }
    let prompt = &reference.prompt_ids;
    let ckpt_bytes = std::fs::metadata(&args.ckpt)?.len();

    let rss_start = proc_status_bytes("VmRSS");
    let budget_bytes = (args.budget_gib * (1u64 << 30) as f64) as usize;
    let backend = if args.on_cpu {
        CudaBackend::open_kind(BackendKind::Cpu, 0, budget_bytes)?
    } else {
        CudaBackend::new(budget_bytes)?
    };
    let opts = LlmLoadOptions {
        max_seq_len: prompt.len() + n + 16,
        max_prefill_len: prompt.len().max(128),
        rope_theta_override: None,
        rms_norm_eps_override: None,
    };
    let mut model = Qwen3LlmModel::load(&backend, &args.ckpt, &opts)?;
    let rss_loaded = proc_status_bytes("VmRSS");

    let first = model.generate(prompt, &greedy(1))?;
    let logits = model.last_logits_f32()?;
    if logits.len() != ref_logits.len() {
        bail!(
            "the model has {} logits, the reference {}",
            logits.len(),
            ref_logits.len()
        );
    }
    if let Some(path) = &args.out_logits {
        let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
    }
    let logit_cosine = cosine(&logits, &ref_logits);
    let first_token_matches = argmax(&logits) == argmax(&ref_logits)
        && first.generated_ids.first() == reference.generated_ids.first();

    // The first full run doubles as the warm-up; the middle of three timed runs is reported.
    let warm = model.generate(prompt, &greedy(n))?;
    let mut runs = Vec::new();
    for _ in 0..3 {
        runs.push(model.generate(prompt, &greedy(n))?);
    }
    runs.sort_by(|a, b| a.decode_tok_per_s.total_cmp(&b.decode_tok_per_s));
    let timed = &runs[1];
    let tokens_match = warm.generated_ids[..] == reference.generated_ids[..n]
        && runs
            .iter()
            .all(|r| r.generated_ids[..] == reference.generated_ids[..n]);

    let rss_peak = proc_status_bytes("VmHWM");
    let peak_rss_ratio = match (rss_start, rss_peak) {
        (Some(start), Some(peak)) => Some(peak.saturating_sub(start) as f64 / ckpt_bytes as f64),
        _ => None,
    };

    let called = trace::called_entries();
    let unsupported = if args.on_cpu {
        cpu::unsupported_entries(called.iter().copied())
    } else {
        Vec::new()
    };

    let mut failed: Vec<String> = Vec::new();
    if !(logit_cosine >= args.min_logit_cosine) {
        failed.push(format!(
            "first-token logit cosine {logit_cosine:.6} is below {}",
            args.min_logit_cosine
        ));
    }
    if !first_token_matches {
        failed.push("the first token differs from the reference".into());
    }
    if !tokens_match {
        failed.push("the greedy continuation differs from the reference".into());
    }
    match peak_rss_ratio {
        Some(r) if args.on_cpu && r > args.max_peak_rss_ratio => failed.push(format!(
            "peak resident memory is {r:.3}x the checkpoint, above {}x",
            args.max_peak_rss_ratio
        )),
        _ => {}
    }
    if timed.decode_tok_per_s < args.min_decode_tok_per_s {
        failed.push(format!(
            "decode ran at {:.1} tokens/s, below {}",
            timed.decode_tok_per_s, args.min_decode_tok_per_s
        ));
    }
    if !unsupported.is_empty() {
        failed.push(format!(
            "kernel entries without a CPU implementation were called: {}",
            unsupported.join(", ")
        ));
    }

    let cfg = model.config();
    let receipt = json!({
        "gate": "cpu_llm_gate",
        "status": if failed.is_empty() { "pass" } else { "fail" },
        "failed_checks": failed,
        "backend": if args.on_cpu { "cpu" } else { "default" },
        "cpu_model": cpu_model_name(),
        "logical_cpus": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
        "dk_cpu_threads": std::env::var("DK_CPU_THREADS").ok(),
        "ckpt": args.ckpt.file_name().map(|s| s.to_string_lossy().into_owned()),
        "ckpt_bytes": ckpt_bytes,
        "num_layers": cfg.num_layers,
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "prompt_tokens": prompt.len(),
        "generated_tokens": n,
        "generated_ids": timed.generated_ids,
        "first_token_logit_cosine": logit_cosine,
        "min_logit_cosine": args.min_logit_cosine,
        "first_token_matches": first_token_matches,
        "tokens_match_reference": tokens_match,
        "load_s": timed.load_s,
        "prefill_ms": timed.prefill_ms,
        "decode_tok_per_s": timed.decode_tok_per_s,
        "decode_tok_per_s_runs": runs.iter().map(|r| r.decode_tok_per_s).collect::<Vec<_>>(),
        "min_decode_tok_per_s": args.min_decode_tok_per_s,
        "rss_start_bytes": rss_start,
        "rss_loaded_bytes": rss_loaded,
        "rss_peak_bytes": rss_peak,
        "rss_anon_end_bytes": proc_status_bytes("RssAnon"),
        "rss_file_end_bytes": proc_status_bytes("RssFile"),
        "peak_rss_over_ckpt": peak_rss_ratio,
        "max_peak_rss_ratio": args.max_peak_rss_ratio,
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
