//! `dinkster-cli`: End-to-End Parity Verifier & 8 GB -> 96 GB VRAM Benchmark Runner for `dinkster-runtime`.

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
use dinkster_models::{
    autoencoder_kl::AutoencoderKlEngine,
    flux::FluxEngine,
    llm::{LlmLoadOptions, LlmSamplingParams, Qwen3LlmModel},
    ltx2::{sample_ltx2_av_with_options, Ltx2SampleOptions},
    minimax_audio_vae::decode_minimax_audio_vae,
    minimax_h3::{sample_minimax_h3_with_options, H3SampleOptions},
    minimax_video_vae::decode_minimax_video_vae,
    qwen3_vl::{encode_qwen3vl_tokens, MiniMaxTokenizer},
    unet::{
        AnimateDiffConfig, AnimateDiffContextOptions, AnimateDiffFuseMethod, AnimateDiffSchedule,
        ConvUNetEngine,
    },
    wan::WanEngine,
};
use dinkster_nn::runtime_ext::{
    AttentionConfig, ContextFuseKind, ContextScheduleKind, ContextWindowConfig, DenseAttentionKind,
    SinkConditioning, SolSparseConfig, StepCacheConfig, StepCacheKind,
};
use dinkster_safetensors::SafetensorsFile;
use serde::Serialize;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::thread;
use std::time::{Duration, Instant};

const OFFICIAL_PROMPT: &str = concat!(
    "Realistic live-action cinematic look, action movie trailer: practical film photography style, ",
    "a post-rain dusk metropolis, anamorphic lens, shallow depth of field, film grain, city volumetric fog, ",
    "flying-car traffic between the towers, restrained grading for a premium feel, powerful natural movement.\n\n",
    "Scene overview: at dusk on a cluster of skyscrapers, the protagonist is being chased, sprinting and leaping ",
    "across rooftops, jumping from one building's roof to the next with pursuers closing in behind.\n\n",
    "Audio: wind, rapid footsteps, city ambience, low score underneath, an accent hit on each leap."
);

const DEFAULT_LANE: &str = "/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206";
const DEFAULT_MODELS: &str = "/home/kosin/Dinkster/Models";

#[derive(Args, Clone, Debug)]
struct RuntimeOpts {
    /// Attention backend: `flash` | `ck_int8` | `sol_flash` | `sol_ck_int8`
    #[arg(long, default_value = "flash")]
    attn_mode: String,
    #[arg(long, default_value_t = 1.0)]
    sol_tau: f32,
    #[arg(long, default_value_t = 0.0)]
    sol_topk: f32,
    #[arg(long, default_value = "0,1")]
    sol_dense_blocks: String,
    #[arg(long, default_value_t = 0.0)]
    sol_start: f32,
    #[arg(long, default_value_t = 1.0)]
    sol_end: f32,
    /// Step cache mode (orthogonal to BF16 / INT8 / attention): `none` | `easy` | `lazy`
    #[arg(long, default_value = "none")]
    cache_mode: String,
    #[arg(long, default_value_t = 0.20)]
    cache_threshold: f64,
    #[arg(long, default_value_t = 0.15)]
    cache_start: f64,
    #[arg(long, default_value_t = 0.95)]
    cache_end: f64,
    /// Optional context window length in latent frames (`0` = disabled)
    #[arg(long, default_value_t = 0)]
    context_length: usize,
    #[arg(long, default_value_t = 5)]
    context_overlap: usize,
    #[arg(long, default_value = "standard_static")]
    context_schedule: String,
    #[arg(long, default_value = "pyramid")]
    context_fuse: String,
}

impl RuntimeOpts {
    fn to_h3_options(&self) -> Result<H3SampleOptions> {
        let (dense, use_sol) = match self.attn_mode.as_str() {
            "flash" | "sdpa" => (DenseAttentionKind::FlashBf16, false),
            "ck_int8" | "comfy_kitchen_int8" => (DenseAttentionKind::ComfyKitchenInt8, false),
            "sol_flash" | "sol_sdpa" => (DenseAttentionKind::FlashBf16, true),
            "sol_ck_int8" | "sol_comfy_kitchen_int8" => (DenseAttentionKind::ComfyKitchenInt8, true),
            other => bail!("Unknown --attn-mode `{other}` (expected flash|ck_int8|sol_flash|sol_ck_int8)"),
        };
        let sol_sparse = if use_sol {
            Some(SolSparseConfig {
                tau: self.sol_tau,
                topk_ratio: self.sol_topk,
                start_percent: self.sol_start,
                end_percent: self.sol_end,
                min_tokens: 1024,
                dense_blocks: SolSparseConfig::parse_dense_blocks(&self.sol_dense_blocks),
                sink_conditioning: SinkConditioning::ExactKvAndRows,
                extra_tokens: 0,
                tail_mode: 1,
            })
        } else {
            None
        };
        let step_cache = match self.cache_mode.as_str() {
            "none" => None,
            "easy" | "easycache" => Some(StepCacheConfig {
                kind: StepCacheKind::EasyCache,
                reuse_threshold: self.cache_threshold,
                start_percent: self.cache_start,
                end_percent: self.cache_end,
                subsample_factor: 8,
            }),
            "lazy" | "lazycache" => Some(StepCacheConfig {
                kind: StepCacheKind::LazyCache,
                reuse_threshold: self.cache_threshold,
                start_percent: self.cache_start,
                end_percent: self.cache_end,
                subsample_factor: 8,
            }),
            other => bail!("Unknown --cache-mode `{other}` (expected none|easy|lazy)"),
        };
        let context_windows = if self.context_length > 0 {
            Some(ContextWindowConfig {
                schedule: ContextScheduleKind::from_name(&self.context_schedule)?,
                fuse_method: ContextFuseKind::from_name(&self.context_fuse)?,
                context_length: self.context_length,
                context_overlap: self.context_overlap,
                context_stride: 1,
                closed_loop: false,
                causal_window_fix: true,
            })
        } else {
            None
        };
        Ok(H3SampleOptions {
            attn: AttentionConfig { dense, sol_sparse },
            step_cache,
            conditioning: Default::default(),
            context_windows,
            sequential_warmup: Default::default(),
        })
    }

    fn to_ltx2_options(&self, frame_rate: f32) -> Result<Ltx2SampleOptions> {
        let h3 = self.to_h3_options()?;
        Ok(Ltx2SampleOptions {
            attn: h3.attn,
            step_cache: h3.step_cache,
            context_windows: h3.context_windows,
            frame_rate,
            custom_sigmas: None,
        })
    }
}

#[derive(Parser)]
#[command(name = "dinkster-cli", about = "Next-gen Rust runtime for MiniMax H3 (`dinkster-runtime`)")]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Verifies seam-by-seam and end-to-end numerical parity against PyTorch reference goldens.
    VerifyParity {
        #[arg(long, default_value_t = 48.0)]
        budget_gib: f64,
        #[arg(long, default_value = "int8")]
        clip_variant: String,
        #[arg(long, default_value = "pruned_int8")]
        dit_variant: String,
        #[arg(long)]
        use_lora: bool,
        #[arg(long, default_value_t = 8)]
        steps: usize,
        #[arg(long)]
        golden_path: PathBuf,
        #[arg(long)]
        out_json: Option<PathBuf>,
        #[arg(long)]
        dump_raw_dir: Option<PathBuf>,
        #[command(flatten)]
        rt: RuntimeOpts,
    },
    /// Runs a single isolated benchmark worker process under a hard VRAM budget.
    BenchWorker {
        #[arg(long)]
        budget_gib: f64,
        #[arg(long, default_value = "int8")]
        clip_variant: String,
        #[arg(long, default_value = "pruned_int8")]
        dit_variant: String,
        #[arg(long, default_value = "fp16")]
        vae_variant: String,
        #[arg(long)]
        use_lora: bool,
        #[arg(long, default_value_t = 8)]
        steps: usize,
        #[arg(long, default_value_t = 17)]
        vid_t: usize,
        #[arg(long, default_value_t = 30)]
        lat_h: usize,
        #[arg(long, default_value_t = 52)]
        lat_w: usize,
        #[arg(long, default_value_t = 93)]
        aud_t: usize,
        #[arg(long)]
        golden_noise_path: PathBuf,
        #[arg(long)]
        out_json: PathBuf,
        #[arg(long)]
        dump_raw_dir: Option<PathBuf>,
        #[arg(long)]
        skip_vae: bool,
        #[command(flatten)]
        rt: RuntimeOpts,
    },
    /// Orchestrates fresh subprocesses across the full 96 GiB -> 8 GiB VRAM matrix.
    BenchSweep {
        #[arg(long)]
        out_dir: PathBuf,
    },
    /// Runs an isolated LTX-2.5 22B AV benchmark & optional golden parity check under a hard VRAM budget.
    BenchLtx2 {
        #[arg(long)]
        budget_gib: f64,
        #[arg(long)]
        ckpt_path: Option<PathBuf>,
        #[arg(long)]
        inputs_path: PathBuf,
        #[arg(long, default_value_t = 8)]
        steps: usize,
        #[arg(long, default_value_t = 17)]
        vid_f: usize,
        #[arg(long, default_value_t = 16)]
        vid_h: usize,
        #[arg(long, default_value_t = 24)]
        vid_w: usize,
        #[arg(long, default_value_t = 136)]
        aud_t: usize,
        #[arg(long, default_value_t = 25.0)]
        frame_rate: f32,
        #[arg(long)]
        out_json: PathBuf,
        #[command(flatten)]
        rt: RuntimeOpts,
    },
    /// Runs an isolated Autoregressive LLM / VLM decode benchmark under a hard VRAM budget.
    BenchLlm {
        #[arg(long)]
        budget_gib: f64,
        #[arg(long)]
        ckpt_path: PathBuf,
        #[arg(long, default_value_t = 128)]
        prompt_len: usize,
        #[arg(long)]
        prompt_ids_json: Option<PathBuf>,
        #[arg(long, default_value_t = 256)]
        max_new_tokens: usize,
        #[arg(long, default_value_t = 2048)]
        max_seq_len: usize,
        #[arg(long)]
        do_sample: bool,
        #[arg(long, default_value_t = 0.7)]
        temperature: f32,
        #[arg(long, default_value_t = 50)]
        top_k: usize,
        #[arg(long, default_value_t = 0.9)]
        top_p: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Runs an isolated pure-Rust ConvUNet (`SD1.5` / `SDXL` + optional `AnimateDiff` + `AutoencoderKL`) benchmark.
    BenchUnet {
        #[arg(long, default_value_t = 24.0)]
        budget_gib: f64,
        #[arg(long)]
        ckpt_path: PathBuf,
        #[arg(long)]
        vae_path: Option<PathBuf>,
        #[arg(long)]
        animatediff_path: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        video_frames: usize,
        #[arg(long, default_value_t = 0)]
        ad_context_length: usize,
        #[arg(long, default_value_t = 4)]
        ad_context_overlap: usize,
        #[arg(long, default_value_t = 20)]
        steps: usize,
        #[arg(long, default_value_t = 2)]
        batch_n: usize,
        #[arg(long, default_value_t = 64)]
        lat_h: usize,
        #[arg(long, default_value_t = 64)]
        lat_w: usize,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Runs an isolated pure-Rust Flux MMDiT (`Flux.1-dev` / `Flux.1-schnell` / `Flux.2-Klein`) benchmark.
    BenchFlux {
        #[arg(long, default_value_t = 24.0)]
        budget_gib: f64,
        #[arg(long)]
        ckpt_path: PathBuf,
        #[arg(long, default_value_t = 4)]
        steps: usize,
        #[arg(long, default_value_t = 1)]
        batch_b: usize,
        #[arg(long, default_value_t = 128)]
        lat_h: usize,
        #[arg(long, default_value_t = 128)]
        lat_w: usize,
        #[arg(long, default_value_t = 256)]
        s_txt: usize,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Runs an isolated pure-Rust Wan 2.1 / 2.2 Cross-Attn DiT benchmark.
    BenchWan {
        #[arg(long, default_value_t = 24.0)]
        budget_gib: f64,
        #[arg(long)]
        ckpt_path: PathBuf,
        #[arg(long, default_value_t = 8)]
        steps: usize,
        #[arg(long, default_value_t = 2)]
        batch_b: usize,
        #[arg(long, default_value_t = 5)]
        lat_f: usize,
        #[arg(long, default_value_t = 32)]
        lat_h: usize,
        #[arg(long, default_value_t = 32)]
        lat_w: usize,
        #[arg(long, default_value_t = 256)]
        s_txt: usize,
        #[arg(long)]
        out_json: PathBuf,
    },
}

#[derive(Debug, Clone, Serialize)]
struct TensorMetrics {
    cosine_sim: f64,
    sqnr_db: f64,
    psnr_01_db: f64,
    max_abs_diff: f64,
    mean_abs_diff: f64,
}

fn compute_metrics(a: &[f32], b: &[f32]) -> TensorMetrics {
    assert_eq!(a.len(), b.len(), "Tensor length mismatch: {} vs {}", a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut err_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;

    for (&va, &vb) in a.iter().zip(b.iter()) {
        let fa = va as f64;
        let fb = vb as f64;
        let d = (fa - fb).abs();
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
        err_sq += d * d;
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d;
    }

    let n = a.len() as f64;
    let cosine_sim = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    let sqnr_db = if err_sq > 0.0 && nb > 0.0 {
        10.0 * (nb / err_sq).log10()
    } else {
        999.0
    };
    let mse = err_sq / n;
    let psnr_01_db = if mse > 0.0 {
        10.0 * (1.0 / mse).log10()
    } else {
        999.0
    };

    TensorMetrics {
        cosine_sim,
        sqnr_db,
        psnr_01_db,
        max_abs_diff: max_abs,
        mean_abs_diff: sum_abs / n,
    }
}

/// Polls `backend.hardware_used_delta_bytes()` every 5 ms on a background thread (matching `NvmlMonitor` in Python).
struct NvmlPoller {
    stop: Arc<AtomicBool>,
    peaks: Arc<Mutex<(usize, usize)>>, // (overall_peak_delta, stage_peak_delta)
    handle: Option<thread::JoinHandle<()>>,
    backend: Arc<CudaBackend>,
}

impl NvmlPoller {
    fn start(backend: &Arc<CudaBackend>) -> Self {
        let cur = backend.hardware_used_delta_bytes();
        let stop = Arc::new(AtomicBool::new(false));
        let peaks = Arc::new(Mutex::new((cur, cur)));
        let stop_c = Arc::clone(&stop);
        let peaks_c = Arc::clone(&peaks);
        let be_c = Arc::clone(backend);

        let handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                let d = be_c.hardware_used_delta_bytes();
                let mut g = peaks_c.lock().unwrap();
                if d > g.0 {
                    g.0 = d;
                }
                if d > g.1 {
                    g.1 = d;
                }
                drop(g);
                thread::sleep(Duration::from_millis(5));
            }
        });

        Self {
            stop,
            peaks,
            handle: Some(handle),
            backend: Arc::clone(backend),
        }
    }

    fn reset_stage(&self) {
        let cur = self.backend.hardware_used_delta_bytes();
        let mut g = self.peaks.lock().unwrap();
        if cur > g.0 {
            g.0 = cur;
        }
        g.1 = cur;
    }

    fn read_stage_peak(&self) -> usize {
        let cur = self.backend.hardware_used_delta_bytes();
        let mut g = self.peaks.lock().unwrap();
        if cur > g.0 {
            g.0 = cur;
        }
        if cur > g.1 {
            g.1 = cur;
        }
        g.1
    }

    fn finish(mut self) -> usize {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let cur = self.backend.hardware_used_delta_bytes();
        let mut g = self.peaks.lock().unwrap();
        if cur > g.0 {
            g.0 = cur;
        }
        g.0
    }
}

struct ModelPaths {
    tokenizer_json: PathBuf,
    clip_int8: PathBuf,
    clip_bf16: PathBuf,
    dit_pruned_int8: PathBuf,
    dit_ref2va_pruned_int8: PathBuf,
    dit_full_int8: PathBuf,
    dit_pruned_bf16: PathBuf,
    dit_full_bf16: PathBuf,
    lora_8step: PathBuf,
    video_vae_fp16: PathBuf,
    video_vae_int8: PathBuf,
    audio_vae_fp32: PathBuf,
}

impl ModelPaths {
    fn resolve() -> Self {
        let repo_tok = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .map(|p| p.join("assets/tokenizer/tokenizer.json"))
            .unwrap_or_else(|| Path::new(DEFAULT_LANE).join("dinkster-runtime/assets/tokenizer/tokenizer.json"));
        let tokenizer_json = if repo_tok.exists() {
            repo_tok
        } else {
            Path::new(DEFAULT_LANE).join("dinkster-runtime/assets/tokenizer/tokenizer.json")
        };
        let m = Path::new(DEFAULT_MODELS);
        Self {
            tokenizer_json,
            clip_int8: m.join("text_encoders/data--model-artifacts/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
            clip_bf16: m.join("text_encoders/research-data3/qwen3vl_32b_minimax_h3_bf16.safetensors"),
            dit_pruned_int8: m.join("diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
            dit_ref2va_pruned_int8: m.join("diffusion_models/research-data3/minimax_h3_ref2va_pruned_int8_convrot.safetensors"),
            dit_full_int8: m.join("diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors"),
            dit_pruned_bf16: m.join("diffusion_models/research-data3/minimax_h3_fl2va_pruned_bf16.safetensors"),
            dit_full_bf16: m.join("diffusion_models/minimax_h3_fl2va_bf16.safetensors"),
            lora_8step: m.join("loras/ComfyUI2/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"),
            video_vae_fp16: m.join("vae/minimax_h3_video_vae_fp16.safetensors"),
            video_vae_int8: m.join("vae/research-data3/minimax_h3_video_vae_int8_convrot.safetensors"),
            audio_vae_fp32: m.join("vae/minimax_h3_audio_vae_fp32.safetensors"),
        }
    }

    fn clip_ckpt(&self, variant: &str) -> Result<&Path> {
        match variant {
            "int8" => Ok(&self.clip_int8),
            "bf16" => Ok(&self.clip_bf16),
            other => bail!("Unknown --clip-variant `{other}` (expected int8|bf16)"),
        }
    }

    fn dit_ckpt(&self, variant: &str) -> Result<&Path> {
        match variant {
            "pruned_int8" => Ok(&self.dit_pruned_int8),
            "ref2va_pruned_int8" => Ok(&self.dit_ref2va_pruned_int8),
            "full_int8" => Ok(&self.dit_full_int8),
            "pruned_bf16" => Ok(&self.dit_pruned_bf16),
            "full_bf16" => Ok(&self.dit_full_bf16),
            other => bail!("Unknown --dit-variant `{other}` (expected pruned_int8|ref2va_pruned_int8|full_int8|pruned_bf16|full_bf16)"),
        }
    }
}

fn deterministic_noise(golden: &SafetensorsFile, key: &str, target_len: usize) -> Result<Vec<f32>> {
    let base = golden.read_f32_vec(key)?;
    if base.len() == target_len {
        return Ok(base);
    }
    if base.len() > target_len {
        return Ok(base[..target_len].to_vec());
    }
    // Tile with deterministic sign flip per cycle if larger shape requested
    let mut out = Vec::with_capacity(target_len);
    let mut cycle = 0usize;
    while out.len() < target_len {
        let sign = if cycle % 2 == 0 { 1.0f32 } else { -1.0f32 };
        let take = (target_len - out.len()).min(base.len());
        out.extend(base[..take].iter().map(|&v| v * sign));
        cycle += 1;
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn run_verify_parity(
    budget_gib: f64,
    clip_variant: &str,
    dit_variant: &str,
    use_lora: bool,
    steps: usize,
    golden_path: &Path,
    out_json: Option<&Path>,
    dump_raw_dir: Option<&Path>,
    rt: &RuntimeOpts,
) -> Result<()> {
    let paths = ModelPaths::resolve();
    let h3_opts = rt.to_h3_options()?;
    let golden = SafetensorsFile::open(golden_path)?;

    let budget_bytes = (budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
    let backend = CudaBackend::new(budget_bytes)?;

    // 1. Tokenizer check
    let tok = MiniMaxTokenizer::from_file(&paths.tokenizer_json)?;
    let (tok_ids, tok_tags) = tok.encode_t2va(OFFICIAL_PROMPT)?;
    let g_tok_ids = golden.read_i64_vec("token_ids")?;
    let g_tok_tags = golden.read_i64_vec("token_tags")?;
    let tokens_exact = tok_ids == g_tok_ids && tok_tags == g_tok_tags;
    println!("[Parity 1/6] Tokenizer exact_match = {tokens_exact} (len={})", tok_ids.len());

    // 2. Qwen3-VL-32B check
    let clip_ckpt = paths.clip_ckpt(clip_variant)?;
    let qwen_out = encode_qwen3vl_tokens(&backend, clip_ckpt, &tok_ids, &tok_tags)?;
    let g_qwen = golden.read_f32_vec("qwen_hidden_states")?;
    let m_qwen = compute_metrics(&qwen_out.hidden_states, &g_qwen);
    println!(
        "[Parity 2/6] Qwen3-VL-32B ({clip_variant}): cos={:.6}, sqnr={:.2} dB, max_abs={:.5}",
        m_qwen.cosine_sim, m_qwen.sqnr_db, m_qwen.max_abs_diff
    );

    // 3. Isolated DiT check (from golden Qwen hidden states + golden noise)
    let dit_ckpt = paths.dit_ckpt(dit_variant)?;
    let lora_opt = if use_lora {
        Some(paths.lora_8step.as_path())
    } else {
        None
    };

    let noise_v = golden.read_f32_vec("noise_video")?;
    let noise_a = golden.read_f32_vec("noise_audio")?;
    let g_sigmas = golden.read_f32_vec("sigmas")?;
    let g_step0_v = golden.read_f32_vec("step0_denoised_video")?;
    let g_step0_a = golden.read_f32_vec("step0_denoised_audio")?;
    let g_final_v = golden.read_f32_vec("final_video_latent")?;
    let g_final_a = golden.read_f32_vec("final_audio_latent")?;

    let vid_t = 17usize;
    let lat_h = 30usize;
    let lat_w = 52usize;
    let aud_t = 93usize;

    let dit_iso = sample_minimax_h3_with_options(
        &backend,
        dit_ckpt,
        lora_opt,
        1.0,
        &g_qwen,
        &g_tok_tags,
        &noise_v,
        &noise_a,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        steps,
        &h3_opts,
    )?;

    let m_sigmas = compute_metrics(&dit_iso.sigmas, &g_sigmas);
    let m_step0_v = compute_metrics(&dit_iso.step0_denoised_video, &g_step0_v);
    let m_step0_a = compute_metrics(&dit_iso.step0_denoised_audio, &g_step0_a);
    let m_final_v = compute_metrics(&dit_iso.final_video_latent, &g_final_v);
    let m_final_a = compute_metrics(&dit_iso.final_audio_latent, &g_final_a);
    println!(
        "[Parity 3/6] Isolated DiT ({dit_variant}, lora={use_lora}, attn={}, cache={}):\n  sigmas max_abs={:.2e}\n  step0_v: cos={:.6}, sqnr={:.2} dB\n  step0_a: cos={:.6}, sqnr={:.2} dB\n  final_v: cos={:.6}, sqnr={:.2} dB\n  final_a: cos={:.6}, sqnr={:.2} dB",
        rt.attn_mode, rt.cache_mode,
        m_sigmas.max_abs_diff,
        m_step0_v.cosine_sim, m_step0_v.sqnr_db,
        m_step0_a.cosine_sim, m_step0_a.sqnr_db,
        m_final_v.cosine_sim, m_final_v.sqnr_db,
        m_final_a.cosine_sim, m_final_a.sqnr_db
    );

    // 4. Isolated Video VAE check (from golden final_video_latent)
    let g_frames = golden.read_f32_vec("decoded_video_frames")?;
    let vvae_iso = decode_minimax_video_vae(&backend, &paths.video_vae_fp16, &g_final_v, vid_t, lat_h, lat_w)?;
    let m_vvae_iso = compute_metrics(&vvae_iso.frames, &g_frames);
    println!(
        "[Parity 4/6] Isolated Video VAE (FP16): cos={:.6}, PSNR={:.2} dB, max_abs={:.5}",
        m_vvae_iso.cosine_sim, m_vvae_iso.psnr_01_db, m_vvae_iso.max_abs_diff
    );

    // 5. Isolated Audio VAE check (from golden final_audio_latent)
    let g_audio = golden.read_f32_vec("decoded_audio_waveform")?;
    let avae_iso = decode_minimax_audio_vae(&backend, &paths.audio_vae_fp32, &g_final_a, aud_t)?;
    let m_avae_iso = compute_metrics(&avae_iso.waveform, &g_audio);
    println!(
        "[Parity 5/6] Isolated Audio VAE (FP32): cos={:.6}, SNR={:.2} dB, max_abs={:.5}",
        m_avae_iso.cosine_sim, m_avae_iso.sqnr_db, m_avae_iso.max_abs_diff
    );

    // 6. Full End-to-End Chained check (Rust Qwen -> Rust DiT -> Rust Video VAE -> Rust Audio VAE)
    let dit_e2e = sample_minimax_h3_with_options(
        &backend,
        dit_ckpt,
        lora_opt,
        1.0,
        &qwen_out.hidden_states,
        &qwen_out.token_tags,
        &noise_v,
        &noise_a,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        steps,
        &h3_opts,
    )?;
    let vvae_e2e = decode_minimax_video_vae(
        &backend,
        &paths.video_vae_fp16,
        &dit_e2e.final_video_latent,
        vid_t,
        lat_h,
        lat_w,
    )?;
    let avae_e2e = decode_minimax_audio_vae(&backend, &paths.audio_vae_fp32, &dit_e2e.final_audio_latent, aud_t)?;

    let m_e2e_vlat = compute_metrics(&dit_e2e.final_video_latent, &g_final_v);
    let m_e2e_alat = compute_metrics(&dit_e2e.final_audio_latent, &g_final_a);
    let m_e2e_frames = compute_metrics(&vvae_e2e.frames, &g_frames);
    let m_e2e_audio = compute_metrics(&avae_e2e.waveform, &g_audio);
    println!(
        "[Parity 6/6] End-to-End Chained:\n  video_latent: cos={:.6}, sqnr={:.2} dB\n  audio_latent: cos={:.6}, sqnr={:.2} dB\n  video_frames: cos={:.6}, PSNR={:.2} dB\n  audio_wave:   cos={:.6}, SNR={:.2} dB",
        m_e2e_vlat.cosine_sim, m_e2e_vlat.sqnr_db,
        m_e2e_alat.cosine_sim, m_e2e_alat.sqnr_db,
        m_e2e_frames.cosine_sim, m_e2e_frames.psnr_01_db,
        m_e2e_audio.cosine_sim, m_e2e_audio.sqnr_db
    );

    let cache_json = dit_e2e.cache_stats.as_ref().map(|cs| {
        json!({
            "total_steps": cs.total_steps,
            "total_steps_skipped": cs.total_steps_skipped,
            "skipped_step_indices": cs.skipped_step_indices,
        })
    });

    let report = json!({
        "clip_variant": clip_variant,
        "dit_variant": dit_variant,
        "use_lora": use_lora,
        "steps": steps,
        "attn_mode": rt.attn_mode,
        "cache_mode": rt.cache_mode,
        "cache_stats": cache_json,
        "tokens_exact_match": tokens_exact,
        "qwen_hidden_states": m_qwen,
        "isolated_dit": {
            "sigmas": m_sigmas,
            "step0_denoised_video": m_step0_v,
            "step0_denoised_audio": m_step0_a,
            "final_video_latent": m_final_v,
            "final_audio_latent": m_final_a,
        },
        "isolated_video_vae_fp16": m_vvae_iso,
        "isolated_audio_vae_fp32": m_avae_iso,
        "end_to_end_chained": {
            "final_video_latent": m_e2e_vlat,
            "final_audio_latent": m_e2e_alat,
            "decoded_video_frames": m_e2e_frames,
            "decoded_audio_waveform": m_e2e_audio,
        }
    });

    if let Some(op) = out_json {
        if let Some(parent) = op.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(op, serde_json::to_string_pretty(&report)? + "\n")?;
    }

    if let Some(dd) = dump_raw_dir {
        std::fs::create_dir_all(dd)?;
        let write_f32 = |p: PathBuf, s: &[f32]| -> Result<()> {
            let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
            std::fs::write(p, bytes)?;
            Ok(())
        };
        write_f32(dd.join("rust_e2e_frames.f32"), &vvae_e2e.frames)?;
        write_f32(dd.join("rust_e2e_audio.f32"), &avae_e2e.waveform)?;
        write_f32(dd.join("rust_iso_vvae_frames.f32"), &vvae_iso.frames)?;
        write_f32(dd.join("rust_iso_avae_audio.f32"), &avae_iso.waveform)?;
        let meta = json!({
            "video_shape": vvae_e2e.shape,
            "audio_shape": avae_e2e.shape,
        });
        std::fs::write(dd.join("shapes.json"), serde_json::to_string_pretty(&meta)? + "\n")?;
    }
    Ok(())
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn round2_mib(bytes: usize) -> f64 {
    ((bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0
}

#[allow(clippy::too_many_arguments)]
fn run_bench_worker(
    budget_gib: f64,
    clip_variant: &str,
    dit_variant: &str,
    vae_variant: &str,
    use_lora: bool,
    steps: usize,
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    golden_noise_path: &Path,
    out_json: &Path,
    dump_raw_dir: Option<&Path>,
    skip_vae: bool,
    rt: &RuntimeOpts,
) -> Result<()> {
    let paths = ModelPaths::resolve();
    let h3_opts = rt.to_h3_options()?;
    let gpu_uuid = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    let budget_bytes = (budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;

    // Load deterministic reference noise on CPU before timing so noise matches PyTorch baseline bit-for-bit
    let g_st = SafetensorsFile::open(golden_noise_path)?;
    let noise_v = deterministic_noise(&g_st, "noise_video", 24 * vid_t * lat_h * lat_w)?;
    let noise_a = deterministic_noise(&g_st, "noise_audio", 64 * aud_t)?;
    drop(g_st);

    let backend = CudaBackend::new(budget_bytes)?;
    let poller = NvmlPoller::start(&backend);

    let run_res = (|| -> Result<serde_json::Value> {
        // Stage 1: Qwen3-VL-32B Text Encode
        poller.reset_stage();
        backend.reset_peak_stats();
        let t0 = Instant::now();
        let tok = MiniMaxTokenizer::from_file(&paths.tokenizer_json)?;
        let (tok_ids, tok_tags) = tok.encode_t2va(OFFICIAL_PROMPT)?;
        let clip_ckpt = paths.clip_ckpt(clip_variant)?;
        let qwen_out = encode_qwen3vl_tokens(&backend, clip_ckpt, &tok_ids, &tok_tags)?;
        let t_clip = t0.elapsed().as_secs_f64();
        let clip_nvml = poller.read_stage_peak();
        let clip_vmm = backend.peak_vram_bytes();

        // Stage 2: MiniMax H3 DiT Sampling
        poller.reset_stage();
        backend.reset_peak_stats();
        let dit_ckpt = paths.dit_ckpt(dit_variant)?;
        let lora_opt = if use_lora {
            Some(paths.lora_8step.as_path())
        } else {
            None
        };
        let dit_res = sample_minimax_h3_with_options(
            &backend,
            dit_ckpt,
            lora_opt,
            1.0,
            &qwen_out.hidden_states,
            &qwen_out.token_tags,
            &noise_v,
            &noise_a,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            steps,
            &h3_opts,
        )?;
        let dit_nvml = poller.read_stage_peak();
        let dit_vmm = backend.peak_vram_bytes();

        let (t_vvae, vvae_nvml, vvae_vmm, vvae_shape, vvae_res_blocks, t_avae, avae_nvml, avae_vmm, avae_shape) =
            if skip_vae {
                (0.0, 0, 0, [0usize; 5], 0, 0.0, 0, 0, [0usize; 3])
            } else {
                // Stage 3: Video VAE Decode
                poller.reset_stage();
                backend.reset_peak_stats();
                let t0 = Instant::now();
                let vvae_ckpt = if vae_variant == "int8" {
                    &paths.video_vae_int8
                } else {
                    &paths.video_vae_fp16
                };
                let vvae_res = decode_minimax_video_vae(
                    &backend,
                    vvae_ckpt,
                    &dit_res.final_video_latent,
                    vid_t,
                    lat_h,
                    lat_w,
                )?;
                let t_vvae = t0.elapsed().as_secs_f64();
                let vvae_nvml = poller.read_stage_peak();
                let vvae_vmm = backend.peak_vram_bytes();

                // Stage 4: Audio VAE Decode
                poller.reset_stage();
                backend.reset_peak_stats();
                let t0 = Instant::now();
                let avae_res = decode_minimax_audio_vae(
                    &backend,
                    &paths.audio_vae_fp32,
                    &dit_res.final_audio_latent,
                    aud_t,
                )?;
                let t_avae = t0.elapsed().as_secs_f64();
                let avae_nvml = poller.read_stage_peak();
                let avae_vmm = backend.peak_vram_bytes();

                if let Some(dd) = dump_raw_dir {
                    std::fs::create_dir_all(dd)?;
                    let write_f32 = |p: PathBuf, s: &[f32]| -> Result<()> {
                        let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
                        std::fs::write(p, bytes)?;
                        Ok(())
                    };
                    write_f32(dd.join("rust_e2e_frames.f32"), &vvae_res.frames)?;
                    write_f32(dd.join("rust_e2e_audio.f32"), &avae_res.waveform)?;
                    write_f32(dd.join("rust_final_vlat.f32"), &dit_res.final_video_latent)?;
                    write_f32(dd.join("rust_final_alat.f32"), &dit_res.final_audio_latent)?;
                    let meta = json!({
                        "video_shape": vvae_res.shape,
                        "audio_shape": avae_res.shape,
                    });
                    std::fs::write(dd.join("shapes.json"), serde_json::to_string_pretty(&meta)? + "\n")?;
                }

                (
                    t_vvae,
                    vvae_nvml,
                    vvae_vmm,
                    vvae_res.shape,
                    vvae_res.num_resident_blocks,
                    t_avae,
                    avae_nvml,
                    avae_vmm,
                    avae_res.shape,
                )
            };

        if skip_vae {
            if let Some(dd) = dump_raw_dir {
                std::fs::create_dir_all(dd)?;
                let write_f32 = |p: PathBuf, s: &[f32]| -> Result<()> {
                    let bytes = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
                    std::fs::write(p, bytes)?;
                    Ok(())
                };
                write_f32(dd.join("rust_final_vlat.f32"), &dit_res.final_video_latent)?;
                write_f32(dd.join("rust_final_alat.f32"), &dit_res.final_audio_latent)?;
            }
        }

        let skipped_set: std::collections::BTreeSet<usize> = dit_res
            .cache_stats
            .as_ref()
            .map(|c| c.skipped_step_indices.iter().copied().collect())
            .unwrap_or_default();
        let computed_warm: Vec<f64> = dit_res
            .step_times_s
            .iter()
            .enumerate()
            .filter(|(idx, _)| *idx > 0 && !skipped_set.contains(idx))
            .map(|(_, &t)| t)
            .collect();
        let warm_steps = if dit_res.step_times_s.len() > 1 {
            &dit_res.step_times_s[1..]
        } else {
            &dit_res.step_times_s[..]
        };
        let warm_mean = warm_steps.iter().sum::<f64>() / warm_steps.len().max(1) as f64;
        let computed_warm_mean = if computed_warm.is_empty() {
            warm_mean
        } else {
            computed_warm.iter().sum::<f64>() / computed_warm.len() as f64
        };
        let total_wall = t_clip + dit_res.load_s + dit_res.sample_wall_s + t_vvae + t_avae;

        let cache_json = dit_res.cache_stats.as_ref().map(|cs| {
            json!({
                "total_steps": cs.total_steps,
                "total_steps_skipped": cs.total_steps_skipped,
                "skipped_step_indices": cs.skipped_step_indices,
            })
        });

        Ok(json!({
            "total_wall_s": round4(total_wall),
            "stages": {
                "text_encode": {
                    "wall_s": round4(t_clip),
                    "peak_nvml_delta_mib": round2_mib(clip_nvml),
                    "vmm_peak_mib": round2_mib(clip_vmm),
                },
                "dit_sample": {
                    "load_s": round4(dit_res.load_s),
                    "sample_wall_s": round4(dit_res.sample_wall_s),
                    "step0_s": round4(dit_res.step_times_s[0]),
                    "warm_step_mean_s": round4(warm_mean),
                    "computed_warm_step_mean_s": round4(computed_warm_mean),
                    "step_times_s": dit_res.step_times_s.iter().map(|&x| round4(x)).collect::<Vec<_>>(),
                    "num_resident_blocks": dit_res.num_resident_blocks,
                    "cache_stats": cache_json,
                    "peak_nvml_delta_mib": round2_mib(dit_nvml),
                    "vmm_peak_mib": round2_mib(dit_vmm),
                },
                "video_vae_decode": {
                    "wall_s": round4(t_vvae),
                    "output_shape": vvae_shape,
                    "num_resident_blocks": vvae_res_blocks,
                    "peak_nvml_delta_mib": round2_mib(vvae_nvml),
                    "vmm_peak_mib": round2_mib(vvae_vmm),
                },
                "audio_vae_decode": {
                    "wall_s": round4(t_avae),
                    "output_shape": avae_shape,
                    "peak_nvml_delta_mib": round2_mib(avae_nvml),
                    "vmm_peak_mib": round2_mib(avae_vmm),
                },
            }
        }))
    })();

    let overall_nvml = poller.finish();

    let final_json = match run_res {
        Ok(mut val) => {
            let obj = val.as_object_mut().unwrap();
            obj.insert("engine".into(), json!("dinkster-runtime"));
            obj.insert("status".into(), json!("ok"));
            obj.insert("budget_gib".into(), json!(budget_gib));
            obj.insert("budget_bytes".into(), json!(budget_bytes));
            obj.insert("gpu_uuid".into(), json!(gpu_uuid));
            obj.insert("clip_variant".into(), json!(clip_variant));
            obj.insert("dit_variant".into(), json!(dit_variant));
            obj.insert("vae_variant".into(), json!(vae_variant));
            obj.insert("use_lora".into(), json!(use_lora));
            obj.insert("steps".into(), json!(steps));
            obj.insert("attn_mode".into(), json!(rt.attn_mode));
            obj.insert("cache_mode".into(), json!(rt.cache_mode));
            obj.insert("latent_shape".into(), json!([vid_t, lat_h, lat_w, aud_t]));
            obj.insert("overall_peak_nvml_delta_mib".into(), json!(round2_mib(overall_nvml)));
            val
        }
        Err(e) => json!({
            "engine": "dinkster-runtime",
            "status": "error",
            "budget_gib": budget_gib,
            "clip_variant": clip_variant,
            "dit_variant": dit_variant,
            "vae_variant": vae_variant,
            "use_lora": use_lora,
            "steps": steps,
            "attn_mode": rt.attn_mode,
            "cache_mode": rt.cache_mode,
            "error": format!("{e:#}"),
            "overall_peak_nvml_delta_mib": round2_mib(overall_nvml),
        }),
    };

    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let txt = serde_json::to_string_pretty(&final_json)? + "\n";
    std::fs::write(out_json, &txt)?;
    println!("{txt}");
    Ok(())
}

fn run_bench_sweep(out_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let self_exe = std::env::current_exe()?;
    let lane = Path::new(DEFAULT_LANE);
    let g_pruned = lane.join("ref-goldens/goldens_pruned_int8_lora1_fp16.safetensors");
    let g_full = lane.join("ref-goldens/goldens_full_int8_lora0_fp16.safetensors");

    let mut summary = Vec::new();

    // 1. Official 8-step LoRA + Pruned INT8 DiT + FP16 Video VAE across 96 -> 8 GiB
    for &budget in &[96.0f64, 48.0, 24.0, 16.0, 12.0, 8.0] {
        let out_json = out_dir.join(format!("pruned_int8_lora8_fp16vae_{}gib.json", budget as u32));
        println!("=== [dinkster-runtime] pruned_int8 + 8step LoRA + FP16 VAE @ {budget} GiB ===");
        let status = Command::new(&self_exe)
            .args([
                "bench-worker",
                "--budget-gib",
                &budget.to_string(),
                "--dit-variant",
                "pruned_int8",
                "--vae-variant",
                "fp16",
                "--use-lora",
                "--steps",
                "8",
                "--golden-noise-path",
                g_pruned.to_str().unwrap(),
                "--out-json",
                out_json.to_str().unwrap(),
            ])
            .status()
            .context("Failed to spawn bench-worker")?;
        if !status.success() {
            eprintln!("Worker exited with status: {status}");
        }
        if out_json.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out_json)?)?;
            summary.push(v);
        }
    }

    // 2. Unpruned 32 GB INT8 DiT across 96, 24, 12, 8 GiB (4 steps, no LoRA, FP16 Video VAE)
    for &budget in &[96.0f64, 24.0, 12.0, 8.0] {
        let out_json = out_dir.join(format!("full_int8_nolora_fp16vae_{}gib.json", budget as u32));
        println!("=== [dinkster-runtime] full_int8 (32GB) @ {budget} GiB ===");
        let status = Command::new(&self_exe)
            .args([
                "bench-worker",
                "--budget-gib",
                &budget.to_string(),
                "--dit-variant",
                "full_int8",
                "--vae-variant",
                "fp16",
                "--steps",
                "4",
                "--golden-noise-path",
                g_full.to_str().unwrap(),
                "--out-json",
                out_json.to_str().unwrap(),
            ])
            .status()
            .context("Failed to spawn bench-worker")?;
        if !status.success() {
            eprintln!("Worker exited with status: {status}");
        }
        if out_json.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out_json)?)?;
            summary.push(v);
        }
    }

    // 3. Bonus: Ultra-low-VRAM 8 GiB run with INT8 ConvRot Video VAE (`minimax_h3_video_vae_int8_convrot.safetensors`)
    {
        let out_json = out_dir.join("pruned_int8_lora8_int8vae_8gib.json");
        println!("=== [dinkster-runtime] pruned_int8 + 8step LoRA + INT8 Video VAE @ 8 GiB ===");
        let _ = Command::new(&self_exe)
            .args([
                "bench-worker",
                "--budget-gib",
                "8.0",
                "--dit-variant",
                "pruned_int8",
                "--vae-variant",
                "int8",
                "--use-lora",
                "--steps",
                "8",
                "--golden-noise-path",
                g_pruned.to_str().unwrap(),
                "--out-json",
                out_json.to_str().unwrap(),
            ])
            .status();
        if out_json.exists() {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&out_json)?)?;
            summary.push(v);
        }
    }

    std::fs::write(
        out_dir.join("summary.json"),
        serde_json::to_string_pretty(&summary)? + "\n",
    )?;
    println!("=== ALL dinkster-runtime BENCHMARK RUNS COMPLETE ===");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench_ltx2(
    budget_gib: f64,
    ckpt_path: Option<&Path>,
    inputs_path: &Path,
    steps: usize,
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    aud_t: usize,
    frame_rate: f32,
    out_json: &Path,
    rt: &RuntimeOpts,
) -> Result<()> {
    let default_ckpt = Path::new(DEFAULT_MODELS)
        .join("diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors");
    let ckpt = ckpt_path.unwrap_or(&default_ckpt);
    let mut ltx_opts = rt.to_ltx2_options(frame_rate)?;

    let inp = SafetensorsFile::open(inputs_path)?;
    let (ctx_f32, ctx_tok, already_proc) = if inp.contains("raw_context") {
        let m = inp.meta("raw_context")?;
        let t = if m.shape.len() == 3 { m.shape[1] } else { m.shape[0] };
        (inp.read_f32_vec("raw_context")?, t, false)
    } else {
        let m = inp.meta("processed_context")?;
        let t = if m.shape.len() == 3 { m.shape[1] } else { m.shape[0] };
        (inp.read_f32_vec("processed_context")?, t, true)
    };
    if inp.contains("sigmas") {
        ltx_opts.custom_sigmas = Some(inp.read_f32_vec("sigmas")?);
    }
    let noise_v = deterministic_noise(&inp, "noise_video", 128 * vid_f * vid_h * vid_w)?;
    let noise_a = deterministic_noise(&inp, "noise_audio", 128 * aud_t)?;
    let ref_step0_v = if inp.contains("step0_denoised_video") {
        Some(inp.read_f32_vec("step0_denoised_video")?)
    } else {
        None
    };
    let ref_step0_a = if inp.contains("step0_denoised_audio") {
        Some(inp.read_f32_vec("step0_denoised_audio")?)
    } else {
        None
    };
    let ref_final_v = if inp.contains("final_video_latent") {
        Some(inp.read_f32_vec("final_video_latent")?)
    } else {
        None
    };
    let ref_final_a = if inp.contains("final_audio_latent") {
        Some(inp.read_f32_vec("final_audio_latent")?)
    } else {
        None
    };
    drop(inp);

    let gpu_uuid = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    let budget_bytes = (budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
    let backend = CudaBackend::new(budget_bytes)?;
    let poller = NvmlPoller::start(&backend);

    let run_res = (|| -> Result<serde_json::Value> {
        poller.reset_stage();
        backend.reset_peak_stats();
        let res = sample_ltx2_av_with_options(
            &backend,
            ckpt,
            &ctx_f32,
            ctx_tok,
            already_proc,
            &noise_v,
            &noise_a,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            steps,
            &ltx_opts,
        )?;
        let dit_nvml = poller.read_stage_peak();
        let dit_vmm = backend.peak_vram_bytes();

        let skipped_set: std::collections::BTreeSet<usize> = res
            .cache_stats
            .as_ref()
            .map(|c| c.skipped_step_indices.iter().copied().collect())
            .unwrap_or_default();
        let computed_warm: Vec<f64> = res
            .step_times_s
            .iter()
            .enumerate()
            .filter(|(idx, _)| *idx > 0 && !skipped_set.contains(idx))
            .map(|(_, &t)| t)
            .collect();
        let warm_steps = if res.step_times_s.len() > 1 {
            &res.step_times_s[1..]
        } else {
            &res.step_times_s[..]
        };
        let warm_mean = warm_steps.iter().sum::<f64>() / warm_steps.len().max(1) as f64;
        let computed_warm_mean = if computed_warm.is_empty() {
            warm_mean
        } else {
            computed_warm.iter().sum::<f64>() / computed_warm.len() as f64
        };

        let mut parity = serde_json::Map::new();
        if let Some(ref rv) = ref_step0_v {
            if rv.len() == res.step0_denoised_video.len() {
                parity.insert("step0_video".into(), serde_json::to_value(compute_metrics(&res.step0_denoised_video, rv))?);
            }
        }
        if let Some(ref ra) = ref_step0_a {
            if ra.len() == res.step0_denoised_audio.len() {
                parity.insert("step0_audio".into(), serde_json::to_value(compute_metrics(&res.step0_denoised_audio, ra))?);
            }
        }
        if let Some(ref rv) = ref_final_v {
            if rv.len() == res.final_video_latent.len() {
                parity.insert("final_video".into(), serde_json::to_value(compute_metrics(&res.final_video_latent, rv))?);
            }
        }
        if let Some(ref ra) = ref_final_a {
            if ra.len() == res.final_audio_latent.len() {
                parity.insert("final_audio".into(), serde_json::to_value(compute_metrics(&res.final_audio_latent, ra))?);
            }
        }

        let cache_json = res.cache_stats.as_ref().map(|cs| {
            json!({
                "total_steps": cs.total_steps,
                "total_steps_skipped": cs.total_steps_skipped,
                "skipped_step_indices": cs.skipped_step_indices,
            })
        });

        Ok(json!({
            "total_wall_s": round4(res.load_s + res.sample_wall_s),
            "parity": parity,
            "stages": {
                "dit_sample": {
                    "load_s": round4(res.load_s),
                    "sample_wall_s": round4(res.sample_wall_s),
                    "step0_s": round4(res.step_times_s[0]),
                    "warm_step_mean_s": round4(warm_mean),
                    "computed_warm_step_mean_s": round4(computed_warm_mean),
                    "step_times_s": res.step_times_s.iter().map(|&x| round4(x)).collect::<Vec<_>>(),
                    "num_resident_blocks": res.num_resident_blocks,
                    "cache_stats": cache_json,
                    "peak_nvml_delta_mib": round2_mib(dit_nvml),
                    "vmm_peak_mib": round2_mib(dit_vmm),
                }
            }
        }))
    })();

    let overall_nvml = poller.finish();
    let final_json = match run_res {
        Ok(mut val) => {
            let obj = val.as_object_mut().unwrap();
            obj.insert("engine".into(), json!("dinkster-runtime"));
            obj.insert("model".into(), json!("ltx-2.5-22b-av"));
            obj.insert("status".into(), json!("ok"));
            obj.insert("budget_gib".into(), json!(budget_gib));
            obj.insert("budget_bytes".into(), json!(budget_bytes));
            obj.insert("gpu_uuid".into(), json!(gpu_uuid));
            obj.insert("steps".into(), json!(steps));
            obj.insert("attn_mode".into(), json!(rt.attn_mode));
            obj.insert("cache_mode".into(), json!(rt.cache_mode));
            obj.insert("latent_shape".into(), json!([vid_f, vid_h, vid_w, aud_t]));
            obj.insert("overall_peak_nvml_delta_mib".into(), json!(round2_mib(overall_nvml)));
            val
        }
        Err(e) => json!({
            "engine": "dinkster-runtime",
            "model": "ltx-2.5-22b-av",
            "status": "error",
            "budget_gib": budget_gib,
            "steps": steps,
            "attn_mode": rt.attn_mode,
            "cache_mode": rt.cache_mode,
            "error": format!("{e:#}"),
            "overall_peak_nvml_delta_mib": round2_mib(overall_nvml),
        }),
    };

    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let txt = serde_json::to_string_pretty(&final_json)? + "\n";
    std::fs::write(out_json, &txt)?;
    println!("{txt}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench_llm(
    budget_gib: f64,
    ckpt_path: &Path,
    prompt_len: usize,
    prompt_ids_json: Option<&Path>,
    max_new_tokens: usize,
    max_seq_len: usize,
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_json: &Path,
) -> Result<()> {
    let prompt_ids: Vec<i32> = if let Some(p) = prompt_ids_json {
        serde_json::from_str(&std::fs::read_to_string(p)?)
            .context("Failed to parse --prompt-ids-json as Vec<i32>")?
    } else {
        let paths = ModelPaths::resolve();
        let tok = MiniMaxTokenizer::from_file(&paths.tokenizer_json)?;
        let (ids, _) = tok.encode_t2va(OFFICIAL_PROMPT)?;
        let mut v: Vec<i32> = ids.into_iter().map(|x| x as i32).collect();
        while v.len() < prompt_len {
            let ext = v.clone();
            v.extend(ext);
        }
        v.truncate(prompt_len);
        v
    };

    let gpu_uuid = std::env::var("CUDA_VISIBLE_DEVICES").unwrap_or_default();
    let budget_bytes = (budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
    let backend = CudaBackend::new(budget_bytes)?;
    let poller = NvmlPoller::start(&backend);

    let run_res = (|| -> Result<serde_json::Value> {
        poller.reset_stage();
        backend.reset_peak_stats();
        let opts = LlmLoadOptions {
            max_seq_len: max_seq_len.max(prompt_ids.len() + max_new_tokens + 16),
            max_prefill_len: prompt_ids.len().max(128),
            rope_theta_override: None,
            rms_norm_eps_override: None,
        };
        let mut engine = Qwen3LlmModel::load(&backend, ckpt_path, &opts)?;

        // Warmup run (captures CUgraph and warms instruction / L2 caches)
        let warm_sp = LlmSamplingParams {
            max_new_tokens: 16.min(max_new_tokens.max(2)),
            do_sample,
            temperature,
            top_k,
            top_p,
            seed,
            stop_tokens: Vec::new(),
            truncate_at_eos: false,
        };
        let _ = engine.generate(&prompt_ids, &warm_sp)?;

        // Timed run
        let sp = LlmSamplingParams {
            max_new_tokens,
            do_sample,
            temperature,
            top_k,
            top_p,
            seed,
            stop_tokens: Vec::new(),
            truncate_at_eos: false,
        };
        let res = engine.generate(&prompt_ids, &sp)?;
        let stage_nvml = poller.read_stage_peak();
        let vmm_peak = backend.peak_vram_bytes();
        let cfg = engine.config().clone();

        Ok(json!({
            "ckpt_path": ckpt_path.to_string_lossy(),
            "arch": {
                "vocab_size": cfg.vocab_size,
                "hidden_size": cfg.hidden_size,
                "intermediate_size": cfg.intermediate_size,
                "num_layers": cfg.num_layers,
                "num_q_heads": cfg.num_q_heads,
                "num_kv_heads": cfg.num_kv_heads,
                "head_dim": cfg.head_dim,
                "is_int8_blocks": cfg.is_int8_blocks,
                "tie_word_embeddings": cfg.tie_word_embeddings,
                "rope_theta": cfg.rope_theta,
                "model_weight_bytes": cfg.model_weight_bytes,
            },
            "prompt_tokens": res.prompt_tokens,
            "generated_tokens": res.generated_tokens,
            "do_sample": do_sample,
            "load_s": round4(res.load_s),
            "prefill_ms": round4(res.prefill_ms),
            "decode_ms": round4(res.decode_ms),
            "total_gen_ms": round4(res.total_gen_ms),
            "prefill_tok_per_s": round4(res.prefill_tok_per_s),
            "decode_tok_per_s": round4(res.decode_tok_per_s),
            "decode_ms_per_tok": round4(res.decode_ms_per_tok),
            "effective_gb_per_s": round4(res.effective_gb_per_s),
            "hbm_bandwidth_util_pct": round4((res.effective_gb_per_s / 1792.0) * 100.0),
            "whole_model_cuda_graph": res.whole_model_cuda_graph,
            "num_resident_layers": res.num_resident_layers,
            "peak_nvml_delta_mib": round2_mib(stage_nvml),
            "vmm_peak_mib": round2_mib(vmm_peak),
            "generated_ids": res.generated_ids,
        }))
    })();

    let overall_nvml = poller.finish();
    let final_json = match run_res {
        Ok(mut val) => {
            let obj = val.as_object_mut().unwrap();
            obj.insert("engine".into(), json!("dinkster-runtime"));
            obj.insert("status".into(), json!("ok"));
            obj.insert("budget_gib".into(), json!(budget_gib));
            obj.insert("budget_bytes".into(), json!(budget_bytes));
            obj.insert("gpu_uuid".into(), json!(gpu_uuid));
            obj.insert("overall_peak_nvml_delta_mib".into(), json!(round2_mib(overall_nvml)));
            val
        }
        Err(e) => json!({
            "engine": "dinkster-runtime",
            "status": "error",
            "budget_gib": budget_gib,
            "ckpt_path": ckpt_path.to_string_lossy(),
            "error": format!("{e:#}"),
            "overall_peak_nvml_delta_mib": round2_mib(overall_nvml),
        }),
    };

    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let txt = serde_json::to_string_pretty(&final_json)? + "\n";
    std::fs::write(out_json, &txt)?;
    println!(
        "[bench-llm] status={} budget={}GiB load={:.2}s prefill={:.2}ms ({:.1} tok/s) decode={:.2}ms ({:.1} tok/s, {:.3} ms/tok, {:.1} GB/s) whole_graph={} nvml_peak={:.1}MiB",
        final_json["status"],
        budget_gib,
        final_json["load_s"].as_f64().unwrap_or(0.0),
        final_json["prefill_ms"].as_f64().unwrap_or(0.0),
        final_json["prefill_tok_per_s"].as_f64().unwrap_or(0.0),
        final_json["decode_ms"].as_f64().unwrap_or(0.0),
        final_json["decode_tok_per_s"].as_f64().unwrap_or(0.0),
        final_json["decode_ms_per_tok"].as_f64().unwrap_or(0.0),
        final_json["effective_gb_per_s"].as_f64().unwrap_or(0.0),
        final_json["whole_model_cuda_graph"].as_bool().unwrap_or(false),
        final_json["overall_peak_nvml_delta_mib"].as_f64().unwrap_or(0.0),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench_unet(
    budget_gib: f64,
    ckpt_path: &Path,
    vae_path: Option<&Path>,
    animatediff_path: Option<&Path>,
    video_frames: usize,
    ad_context_length: usize,
    ad_context_overlap: usize,
    steps: usize,
    batch_n: usize,
    lat_h: usize,
    lat_w: usize,
    out_json: &Path,
) -> Result<()> {
    let budget_bytes = (budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
    let backend = CudaBackend::new(budget_bytes)?;
    let poller = NvmlPoller::start(&backend);

    let run_res = (|| -> Result<serde_json::Value> {
        let t_load0 = Instant::now();
        let mut engine = ConvUNetEngine::load(&backend, ckpt_path)?;
        if let Some(ad_p) = animatediff_path {
            let ctx_opts = if ad_context_length > 0 {
                Some(AnimateDiffContextOptions {
                    context_length: ad_context_length,
                    context_stride: 1,
                    context_overlap: ad_context_overlap,
                    schedule: AnimateDiffSchedule::UniformStandard,
                    fuse_method: AnimateDiffFuseMethod::Pyramid,
                    closed_loop: false,
                })
            } else {
                None
            };
            engine.attach_animatediff(
                ad_p,
                AnimateDiffConfig {
                    video_frames,
                    effect_multival: 1.0,
                    scale_multival: 1.0,
                    context_options: ctx_opts,
                },
            )?;
        }
        let load_s = t_load0.elapsed().as_secs_f64();

        let eff_n = if animatediff_path.is_some() {
            batch_n * video_frames
        } else {
            batch_n
        };
        let b_ctx = batch_n;
        let l_ctx = 77usize;
        let ctx_dim = engine.context_dim();
        let stream = backend.compute_stream();

        let x_vmm = VmmAllocation::alloc(&backend, eff_n * engine.in_channels() * lat_h * lat_w * 2)?;
        let out_vmm = VmmAllocation::alloc(&backend, eff_n * engine.out_channels() * lat_h * lat_w * 2)?;
        let ctx_vmm = VmmAllocation::alloc(&backend, b_ctx * l_ctx * ctx_dim * 2)?;
        let y_vmm_opt = if let Some(adm_ch) = engine.adm_in_channels() {
            Some(VmmAllocation::alloc(&backend, b_ctx * adm_ch * 2)?)
        } else {
            None
        };
        let y_ptr = y_vmm_opt
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null());

        let mut step_ms = Vec::with_capacity(steps);
        for si in 0..steps {
            let ts = [999.0f32 * (1.0 - (si as f32) / (steps.max(1) as f32))];
            let t0 = Instant::now();
            unsafe {
                engine.forward_device(
                    x_vmm.as_ptr(),
                    DType::BF16,
                    &ts,
                    ctx_vmm.as_ptr(),
                    b_ctx,
                    l_ctx,
                    0x1234_5678_9ABC_DEF0,
                    y_ptr,
                    out_vmm.ptr_offset(0),
                    DType::BF16,
                    eff_n,
                    lat_h,
                    lat_w,
                )?;
            }
            backend.sync_compute()?;
            step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let total_denoise_s: f64 = step_ms.iter().sum::<f64>() / 1000.0;
        let warm_slice = if step_ms.len() > 2 { &step_ms[2..] } else { &step_ms[..] };
        let warm_step_ms = warm_slice.iter().sum::<f64>() / (warm_slice.len().max(1) as f64);

        let vae_decode_ms = if let Some(vp) = vae_path {
            let mut vae = AutoencoderKlEngine::load(&backend, vp)?;
            let dec_n = if animatediff_path.is_some() { video_frames } else { 1 };
            let img_vmm = VmmAllocation::alloc(&backend, dec_n * 3 * (lat_h * 8) * (lat_w * 8) * 2)?;
            // 1 warmup + 1 timed
            vae.decode_device(out_vmm.as_ptr(), DType::BF16, img_vmm.ptr_offset(0), DType::BF16, dec_n, lat_h, lat_w)?;
            backend.sync_compute()?;
            let tv0 = Instant::now();
            vae.decode_device(out_vmm.as_ptr(), DType::BF16, img_vmm.ptr_offset(0), DType::BF16, dec_n, lat_h, lat_w)?;
            let _ = stream;
            backend.sync_compute()?;
            tv0.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        Ok(json!({
            "engine": "dinkster-runtime",
            "family": if animatediff_path.is_some() { "unet_animatediff" } else { "unet" },
            "load_s": round4(load_s),
            "steps": steps,
            "eff_batch_n": eff_n,
            "lat_h": lat_h,
            "lat_w": lat_w,
            "total_denoise_s": round4(total_denoise_s),
            "warm_step_ms": round4(warm_step_ms),
            "vae_decode_ms": round4(vae_decode_ms),
            "peak_vmm_mib": round2_mib(backend.peak_vram_bytes()),
        }))
    })();

    let overall_nvml = poller.finish();
    let final_json = match run_res {
        Ok(mut v) => {
            v["status"] = json!("ok");
            v["budget_gib"] = json!(budget_gib);
            v["overall_peak_nvml_delta_mib"] = json!(round2_mib(overall_nvml));
            v
        }
        Err(e) => json!({
            "engine": "dinkster-runtime",
            "status": "error",
            "budget_gib": budget_gib,
            "error": format!("{e:#}"),
            "overall_peak_nvml_delta_mib": round2_mib(overall_nvml),
        }),
    };
    if let Some(p) = out_json.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(out_json, serde_json::to_string_pretty(&final_json)? + "\n")?;
    println!(
        "[bench-unet] status={} load={:.3}s denoise={:.3}s warm={:.2}ms/step vae={:.2}ms nvml_peak={:.1}MiB",
        final_json["status"],
        final_json["load_s"].as_f64().unwrap_or(0.0),
        final_json["total_denoise_s"].as_f64().unwrap_or(0.0),
        final_json["warm_step_ms"].as_f64().unwrap_or(0.0),
        final_json["vae_decode_ms"].as_f64().unwrap_or(0.0),
        final_json["overall_peak_nvml_delta_mib"].as_f64().unwrap_or(0.0),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench_flux(
    budget_gib: f64,
    ckpt_path: &Path,
    steps: usize,
    batch_b: usize,
    lat_h: usize,
    lat_w: usize,
    s_txt: usize,
    out_json: &Path,
) -> Result<()> {
    let budget_bytes = (budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
    let backend = CudaBackend::new(budget_bytes)?;
    let poller = NvmlPoller::start(&backend);

    let run_res = (|| -> Result<serde_json::Value> {
        let t_load0 = Instant::now();
        let mut engine = FluxEngine::load(&backend, ckpt_path)?;
        let load_s = t_load0.elapsed().as_secs_f64();

        let x_vmm = VmmAllocation::alloc(&backend, batch_b * engine.in_channels() * lat_h * lat_w * 2)?;
        let out_vmm = VmmAllocation::alloc(&backend, batch_b * engine.out_channels() * lat_h * lat_w * 2)?;
        let ctx_vmm = VmmAllocation::alloc(&backend, batch_b * s_txt * engine.context_in_dim() * 2)?;
        let y_vmm_opt = engine
            .vec_in_dim()
            .map(|vd| VmmAllocation::alloc(&backend, batch_b * vd * 2))
            .transpose()?;
        let y_ptr = y_vmm_opt
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null());
        let g_arr = [3.5f32];
        let g_opt = if engine.has_guidance_embed() {
            Some(&g_arr[..])
        } else {
            None
        };

        let mut step_ms = Vec::with_capacity(steps);
        for si in 0..steps {
            let ts = [1.0f32 - (si as f32) / (steps.max(1) as f32)];
            let t0 = Instant::now();
            unsafe {
                engine.forward_device(
                    x_vmm.as_ptr(),
                    DType::BF16,
                    &ts,
                    ctx_vmm.as_ptr(),
                    s_txt,
                    y_ptr,
                    g_opt,
                    out_vmm.ptr_offset(0),
                    DType::BF16,
                    batch_b,
                    lat_h,
                    lat_w,
                )?;
            }
            backend.sync_compute()?;
            step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let total_denoise_s: f64 = step_ms.iter().sum::<f64>() / 1000.0;
        let warm_slice = if step_ms.len() > 1 { &step_ms[1..] } else { &step_ms[..] };
        let warm_step_ms = warm_slice.iter().sum::<f64>() / (warm_slice.len().max(1) as f64);

        Ok(json!({
            "engine": "dinkster-runtime",
            "family": "flux",
            "load_s": round4(load_s),
            "num_resident_blocks": engine.num_resident_blocks(),
            "total_blocks": engine.total_blocks(),
            "steps": steps,
            "batch_b": batch_b,
            "lat_h": lat_h,
            "lat_w": lat_w,
            "s_txt": s_txt,
            "total_denoise_s": round4(total_denoise_s),
            "warm_step_ms": round4(warm_step_ms),
            "peak_vmm_mib": round2_mib(backend.peak_vram_bytes()),
        }))
    })();

    let overall_nvml = poller.finish();
    let final_json = match run_res {
        Ok(mut v) => {
            v["status"] = json!("ok");
            v["budget_gib"] = json!(budget_gib);
            v["overall_peak_nvml_delta_mib"] = json!(round2_mib(overall_nvml));
            v
        }
        Err(e) => json!({
            "engine": "dinkster-runtime",
            "status": "error",
            "budget_gib": budget_gib,
            "error": format!("{e:#}"),
            "overall_peak_nvml_delta_mib": round2_mib(overall_nvml),
        }),
    };
    if let Some(p) = out_json.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(out_json, serde_json::to_string_pretty(&final_json)? + "\n")?;
    println!(
        "[bench-flux] status={} budget={}GiB resident={}/{} load={:.3}s denoise={:.3}s warm={:.2}ms/step nvml_peak={:.1}MiB",
        final_json["status"],
        budget_gib,
        final_json["num_resident_blocks"].as_u64().unwrap_or(0),
        final_json["total_blocks"].as_u64().unwrap_or(0),
        final_json["load_s"].as_f64().unwrap_or(0.0),
        final_json["total_denoise_s"].as_f64().unwrap_or(0.0),
        final_json["warm_step_ms"].as_f64().unwrap_or(0.0),
        final_json["overall_peak_nvml_delta_mib"].as_f64().unwrap_or(0.0),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bench_wan(
    budget_gib: f64,
    ckpt_path: &Path,
    steps: usize,
    batch_b: usize,
    lat_f: usize,
    lat_h: usize,
    lat_w: usize,
    s_txt: usize,
    out_json: &Path,
) -> Result<()> {
    let budget_bytes = (budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
    let backend = CudaBackend::new(budget_bytes)?;
    let poller = NvmlPoller::start(&backend);

    let run_res = (|| -> Result<serde_json::Value> {
        let t_load0 = Instant::now();
        let mut engine = WanEngine::load(&backend, ckpt_path)?;
        let load_s = t_load0.elapsed().as_secs_f64();

        let x_vmm = VmmAllocation::alloc(&backend, batch_b * engine.in_dim() * lat_f * lat_h * lat_w * 2)?;
        let out_vmm = VmmAllocation::alloc(&backend, batch_b * engine.out_dim() * lat_f * lat_h * lat_w * 2)?;
        let ctx_vmm = VmmAllocation::alloc(&backend, batch_b * s_txt * engine.text_dim() * 2)?;

        let mut step_ms = Vec::with_capacity(steps);
        for si in 0..steps {
            let ts = [1000.0f32 * (1.0 - (si as f32) / (steps.max(1) as f32))];
            let t0 = Instant::now();
            unsafe {
                engine.forward_device(
                    x_vmm.as_ptr(),
                    DType::BF16,
                    &ts,
                    ctx_vmm.as_ptr(),
                    batch_b,
                    s_txt,
                    0xCAFE_BABE_1234_5678,
                    std::ptr::null(),
                    0,
                    out_vmm.ptr_offset(0),
                    DType::BF16,
                    batch_b,
                    lat_f,
                    lat_h,
                    lat_w,
                )?;
            }
            backend.sync_compute()?;
            step_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let total_denoise_s: f64 = step_ms.iter().sum::<f64>() / 1000.0;
        let warm_slice = if step_ms.len() > 1 { &step_ms[1..] } else { &step_ms[..] };
        let warm_step_ms = warm_slice.iter().sum::<f64>() / (warm_slice.len().max(1) as f64);

        Ok(json!({
            "engine": "dinkster-runtime",
            "family": "wan",
            "load_s": round4(load_s),
            "num_resident_blocks": engine.num_resident_blocks(),
            "total_blocks": engine.num_layers(),
            "steps": steps,
            "batch_b": batch_b,
            "lat_f": lat_f,
            "lat_h": lat_h,
            "lat_w": lat_w,
            "s_txt": s_txt,
            "total_denoise_s": round4(total_denoise_s),
            "warm_step_ms": round4(warm_step_ms),
            "peak_vmm_mib": round2_mib(backend.peak_vram_bytes()),
        }))
    })();

    let overall_nvml = poller.finish();
    let final_json = match run_res {
        Ok(mut v) => {
            v["status"] = json!("ok");
            v["budget_gib"] = json!(budget_gib);
            v["overall_peak_nvml_delta_mib"] = json!(round2_mib(overall_nvml));
            v
        }
        Err(e) => json!({
            "engine": "dinkster-runtime",
            "status": "error",
            "budget_gib": budget_gib,
            "error": format!("{e:#}"),
            "overall_peak_nvml_delta_mib": round2_mib(overall_nvml),
        }),
    };
    if let Some(p) = out_json.parent() {
        std::fs::create_dir_all(p)?;
    }
    std::fs::write(out_json, serde_json::to_string_pretty(&final_json)? + "\n")?;
    println!(
        "[bench-wan] status={} budget={}GiB resident={}/{} load={:.3}s denoise={:.3}s warm={:.2}ms/step nvml_peak={:.1}MiB",
        final_json["status"],
        budget_gib,
        final_json["num_resident_blocks"].as_u64().unwrap_or(0),
        final_json["total_blocks"].as_u64().unwrap_or(0),
        final_json["load_s"].as_f64().unwrap_or(0.0),
        final_json["total_denoise_s"].as_f64().unwrap_or(0.0),
        final_json["warm_step_ms"].as_f64().unwrap_or(0.0),
        final_json["overall_peak_nvml_delta_mib"].as_f64().unwrap_or(0.0),
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::VerifyParity {
            budget_gib,
            clip_variant,
            dit_variant,
            use_lora,
            steps,
            golden_path,
            out_json,
            dump_raw_dir,
            rt,
        } => run_verify_parity(
            budget_gib,
            &clip_variant,
            &dit_variant,
            use_lora,
            steps,
            &golden_path,
            out_json.as_deref(),
            dump_raw_dir.as_deref(),
            &rt,
        ),
        Commands::BenchWorker {
            budget_gib,
            clip_variant,
            dit_variant,
            vae_variant,
            use_lora,
            steps,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            golden_noise_path,
            out_json,
            dump_raw_dir,
            skip_vae,
            rt,
        } => run_bench_worker(
            budget_gib,
            &clip_variant,
            &dit_variant,
            &vae_variant,
            use_lora,
            steps,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            &golden_noise_path,
            &out_json,
            dump_raw_dir.as_deref(),
            skip_vae,
            &rt,
        ),
        Commands::BenchSweep { out_dir } => run_bench_sweep(&out_dir),
        Commands::BenchLtx2 {
            budget_gib,
            ckpt_path,
            inputs_path,
            steps,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            frame_rate,
            out_json,
            rt,
        } => run_bench_ltx2(
            budget_gib,
            ckpt_path.as_deref(),
            &inputs_path,
            steps,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            frame_rate,
            &out_json,
            &rt,
        ),
        Commands::BenchLlm {
            budget_gib,
            ckpt_path,
            prompt_len,
            prompt_ids_json,
            max_new_tokens,
            max_seq_len,
            do_sample,
            temperature,
            top_k,
            top_p,
            seed,
            out_json,
        } => run_bench_llm(
            budget_gib,
            &ckpt_path,
            prompt_len,
            prompt_ids_json.as_deref(),
            max_new_tokens,
            max_seq_len,
            do_sample,
            temperature,
            top_k,
            top_p,
            seed,
            &out_json,
        ),
        Commands::BenchUnet {
            budget_gib,
            ckpt_path,
            vae_path,
            animatediff_path,
            video_frames,
            ad_context_length,
            ad_context_overlap,
            steps,
            batch_n,
            lat_h,
            lat_w,
            out_json,
        } => run_bench_unet(
            budget_gib,
            &ckpt_path,
            vae_path.as_deref(),
            animatediff_path.as_deref(),
            video_frames,
            ad_context_length,
            ad_context_overlap,
            steps,
            batch_n,
            lat_h,
            lat_w,
            &out_json,
        ),
        Commands::BenchFlux {
            budget_gib,
            ckpt_path,
            steps,
            batch_b,
            lat_h,
            lat_w,
            s_txt,
            out_json,
        } => run_bench_flux(budget_gib, &ckpt_path, steps, batch_b, lat_h, lat_w, s_txt, &out_json),
        Commands::BenchWan {
            budget_gib,
            ckpt_path,
            steps,
            batch_b,
            lat_f,
            lat_h,
            lat_w,
            s_txt,
            out_json,
        } => run_bench_wan(
            budget_gib,
            &ckpt_path,
            steps,
            batch_b,
            lat_f,
            lat_h,
            lat_w,
            s_txt,
            &out_json,
        ),
    }
}
