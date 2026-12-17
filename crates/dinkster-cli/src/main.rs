//! `dinkster-cli`: End-to-End Parity Verifier & 8 GB -> 96 GB VRAM Benchmark Runner for `dinkster-runtime`.

mod bench_models;
mod bench_quant4;
mod quantize;
mod serve;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
use dinkster_models::{
    autoencoder_kl::AutoencoderKlEngine,
    flux::{FluxConditioning, FluxEngine, FluxMultiGpuEngine},
    llm::{LlmLoadOptions, LlmParallelMode, LlmSamplingParams, Qwen3LlmModel, Qwen3LlmWorkgroup},
    ltx2::{sample_ltx2_av_with_options, Ltx2SampleOptions},
    minimax_audio_vae::decode_minimax_audio_vae,
    minimax_h3::{sample_minimax_h3_with_options, H3SampleOptions},
    minimax_video_vae::decode_minimax_video_vae,
    qwen3_vl::{encode_qwen3vl_tokens, MiniMaxTokenizer},
    unet::{
        AnimateDiffConfig, AnimateDiffContextOptions, AnimateDiffFuseMethod, AnimateDiffSchedule,
        ConvUNetEngine,
    },
    wan::{WanConditioning, WanEngine, WanMultiGpuEngine},
};
use dinkster_nn::window_plan::WindowPlanLayer;
use dinkster_samplers::multigpu::MultiGpuDiffusionMode;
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
            spatial_window_layers: Vec::new(),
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
    /// Runs the 1-GPU vs 2-GPU Multi-GPU scaling & numerical parity suite (`LLM TP/PP`, `Flux Window & Ulysses`, `Wan Guidance & Window`).
    BenchMultigpu {
        #[arg(long, default_value_t = 2)]
        num_gpus: usize,
        #[arg(long, default_value_t = 48.0)]
        per_gpu_budget_gib: f64,
        #[arg(long)]
        llm_bf16_ckpt: Option<PathBuf>,
        #[arg(long)]
        llm_int8_ckpt: Option<PathBuf>,
        #[arg(long)]
        flux_ckpt: Option<PathBuf>,
        #[arg(long)]
        wan_ckpt: Option<PathBuf>,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// GPU-accelerated offline 4-bit (`nvfp4` / `w4a8`) + `SVDQuant` (`--svd-rank 32`) checkpoint quantizer.
    Quantize {
        #[arg(long, default_value_t = 32.0)]
        budget_gib: f64,
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value = "nvfp4")]
        format: String,
        #[arg(long, default_value_t = 0)]
        svd_rank: usize,
        #[arg(long, default_value_t = 0.5)]
        smooth_alpha: f32,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    /// Runs the low-bit 4-bit quantization, sparse-attention, & 16.84 MP image benchmark suite (`NVFP4`, `W4A8`, `SVDQuant`, `PV-Skip`, `MiniMax-H3-Image` + `2D VAE`, 4-bit `Qwen3-VL` + Prefix KV Cache).
    #[command(alias = "bench-stage3")]
    BenchQuant4 {
        #[arg(long, default_value = DEFAULT_MODELS)]
        models_dir: PathBuf,
        #[arg(long, default_value = "/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/scratch_quant")]
        scratch_dir: PathBuf,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Runs the full real-checkpoint parity & latency suite across `CLIP-L/G`, `T5-XXL`, `UMT5-XXL`, `NextDiT` (`Z-Image`, `OmniGen2`), `Chroma`, `Qwen-Image FP8`, `Wan VACE`, `Wan 2.1/2.2 3D VAE`, `ControlNet`s, and pure-Rust prompt-to-pixels.
    BenchModels {
        #[arg(long, default_value = DEFAULT_MODELS)]
        models_dir: PathBuf,
        #[arg(long)]
        comfy_ref_dir: Option<PathBuf>,
        #[arg(long)]
        only: Option<String>,
        #[arg(long)]
        out_json: PathBuf,
    },
    /// Launches the persistent `dinkster-runtime` binary-framed inference daemon over a Unix socket or TCP endpoint.
    Serve(serve::ServeArgs),
}

#[derive(Debug, Clone, Serialize)]
struct TensorMetrics {
    cosine_sim: f64,
    sqnr_db: f64,
    psnr_01_db: f64,
    peak_psnr_db: f64,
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
    let mut min_ref = f64::INFINITY;
    let mut max_ref = f64::NEG_INFINITY;

    for (&va, &vb) in a.iter().zip(b.iter()) {
        let fa = va as f64;
        let fb = vb as f64;
        if fa < min_ref {
            min_ref = fa;
        }
        if fa > max_ref {
            max_ref = fa;
        }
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
    let span = if max_ref > min_ref { (max_ref - min_ref).max(1.0) } else { 1.0 };
    let peak_psnr_db = if mse > 0.0 {
        10.0 * ((span * span) / mse).log10()
    } else {
        999.0
    };

    TensorMetrics {
        cosine_sim,
        sqnr_db,
        psnr_01_db,
        peak_psnr_db,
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
            ..Default::default()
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
            ..Default::default()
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
        Commands::BenchMultigpu {
            num_gpus,
            per_gpu_budget_gib,
            llm_bf16_ckpt,
            llm_int8_ckpt,
            flux_ckpt,
            wan_ckpt,
            out_json,
        } => run_bench_multigpu(
            num_gpus,
            per_gpu_budget_gib,
            llm_bf16_ckpt.as_deref(),
            llm_int8_ckpt.as_deref(),
            flux_ckpt.as_deref(),
            wan_ckpt.as_deref(),
            &out_json,
        ),
        Commands::Quantize {
            budget_gib,
            input,
            output,
            format,
            svd_rank,
            smooth_alpha,
            out_json,
        } => quantize::run_quantize_cli(
            budget_gib,
            &input,
            &output,
            &format,
            svd_rank,
            smooth_alpha,
            out_json.as_deref(),
        ),
        Commands::BenchQuant4 {
            models_dir,
            scratch_dir,
            out_json,
        } => bench_quant4::run_bench_quant4(&models_dir, &scratch_dir, &out_json),
        Commands::BenchModels {
            models_dir,
            comfy_ref_dir,
            only,
            out_json,
        } => bench_models::run_bench_models(
            &models_dir,
            comfy_ref_dir.as_deref(),
            only.as_deref(),
            &out_json,
        ),
        Commands::Serve(ref args) => serve::run_serve(args),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bench_multigpu(
    num_gpus: usize,
    per_gpu_budget_gib: f64,
    llm_bf16_ckpt: Option<&Path>,
    llm_int8_ckpt: Option<&Path>,
    flux_ckpt: Option<&Path>,
    wan_ckpt: Option<&Path>,
    out_json: &Path,
) -> Result<()> {
    let visible = CudaBackend::device_count();
    if visible < num_gpus {
        bail!("bench-multigpu requires {num_gpus} visible GPUs, got {visible}");
    }
    let budget_bytes = (per_gpu_budget_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
    let models_dir = Path::new(DEFAULT_MODELS);

    let bf16_llm_p = llm_bf16_ckpt
        .map(Path::to_path_buf)
        .unwrap_or_else(|| models_dir.join("text_encoders/qwen_3_8b.safetensors"));
    let int8_llm_p = llm_int8_ckpt
        .map(Path::to_path_buf)
        .unwrap_or_else(|| models_dir.join("text_encoders/qwen3vl_8b_int8_convrot.safetensors"));
    let flux_p = flux_ckpt
        .map(Path::to_path_buf)
        .unwrap_or_else(|| models_dir.join("diffusion_models/flux1-dev.safetensors"));
    let wan_p = wan_ckpt.map(Path::to_path_buf).unwrap_or_else(|| {
        let p14 = models_dir.join("diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors");
        if p14.exists() {
            p14
        } else {
            models_dir.join("diffusion_models/wan2.2_ti2v_5B_fp16.safetensors")
        }
    });

    let mut report = serde_json::Map::new();
    report.insert("visible_gpus".into(), json!(visible));
    report.insert("num_gpus".into(), json!(num_gpus));
    report.insert("per_gpu_budget_gib".into(), json!(per_gpu_budget_gib));

    // Deterministic synthetic helper
    let det_f32 = |n: usize, seed: u64, scale: f32| -> Vec<f32> {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15u64;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s & 0x00FF_FFFF) as f32) / 16_777_215.0;
            v.push((u * 2.0 - 1.0) * scale);
        }
        v
    };

    // ========================================================================
    // 1. LLM Tensor Parallel (`TP=2`) & Pipeline Parallel (`PP=2`) vs `1 GPU`
    // ========================================================================
    let mut llm_results = serde_json::Map::new();
    for (tag, ckpt) in [("qwen3_8b_bf16", &bf16_llm_p), ("qwen3vl_8b_int8", &int8_llm_p)] {
        if !ckpt.exists() {
            continue;
        }
        println!("[bench-multigpu] Running LLM {tag} ({}) ...", ckpt.display());
        let opts = LlmLoadOptions {
            max_seq_len: 1024,
            max_prefill_len: 256,
            ..Default::default()
        };
        let prompt: Vec<i32> = (0..128).map(|i| 100 + ((i * 17) % 4000) as i32).collect();
        let samp = LlmSamplingParams {
            max_new_tokens: 256,
            do_sample: false,
            ..Default::default()
        };

        // 1a. 1-GPU baseline
        let (r1_tps, r1_gbps, r1_prefill_ms, r1_ids) = {
            let be0 = CudaBackend::new_on_device(0, budget_bytes)?;
            let mut m1 = Qwen3LlmModel::load(&be0, ckpt, &opts)?;
            let _ = m1.generate(&prompt, &samp)?; // warmup + CUgraph capture
            let r1 = m1.generate(&prompt, &samp)?;
            let r2 = m1.generate(&prompt, &samp)?;
            let best_tps = r1.decode_tok_per_s.max(r2.decode_tok_per_s);
            let best_gbps = r1.effective_gb_per_s.max(r2.effective_gb_per_s);
            (best_tps, best_gbps, r2.prefill_ms, r2.generated_ids)
        };

        // 1b. Multi-GPU Tensor Parallel (`TP = num_gpus`)
        let (tp_tps, tp_gbps, tp_prefill_ms, tp_graph, tp_ids, tp_load_s) = {
            let mut mtp = Qwen3LlmWorkgroup::load(
                num_gpus,
                budget_bytes,
                LlmParallelMode::TensorParallel,
                ckpt,
                &opts,
            )?;
            let _ = mtp.generate(&prompt, &samp)?; // warmup + per-rank CUgraph capture
            let r1 = mtp.generate(&prompt, &samp)?;
            let r2 = mtp.generate(&prompt, &samp)?;
            (
                r1.decode_tok_per_s.max(r2.decode_tok_per_s),
                r1.effective_gb_per_s.max(r2.effective_gb_per_s),
                r2.prefill_ms,
                r2.whole_model_cuda_graph,
                r2.generated_ids,
                mtp.load_seconds(),
            )
        };

        // 1c. Multi-GPU Pipeline Parallel (`PP = num_gpus`) under tight half-model VRAM budget!
        let pp_tight_budget = if tag.contains("bf16") {
            10usize << 30 // 10 GiB/GPU fits 16 GB BF16 8B model 100% resident across 2 GPUs!
        } else {
            6usize << 30 // 6 GiB/GPU fits 8.5 GB INT8 8B model 100% resident across 2 GPUs!
        };
        let (pp_tps, pp_prefill_ms, pp_graph, pp_ids, pp_res_layers) = {
            let mut mpp = Qwen3LlmWorkgroup::load(
                num_gpus,
                pp_tight_budget,
                LlmParallelMode::PipelineParallel,
                ckpt,
                &opts,
            )?;
            let _ = mpp.generate(&prompt, &samp)?;
            let r2 = mpp.generate(&prompt, &samp)?;
            (
                r2.decode_tok_per_s,
                r2.prefill_ms,
                r2.whole_model_cuda_graph,
                r2.generated_ids,
                r2.num_resident_layers,
            )
        };

        let tp_exact_prefix = r1_ids
            .iter()
            .zip(tp_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let pp_exact_match = r1_ids == pp_ids;
        println!(
            "  [{tag}] 1-GPU: {r1_tps:.1} tok/s ({r1_gbps:.1} GB/s) | TP={num_gpus}: {tp_tps:.1} tok/s ({tp_gbps:.1} GB/s, {:.2}x, exact_prefix={tp_exact_prefix}/256) | PP={num_gpus} ({:.1} GiB/GPU): {pp_tps:.1} tok/s (exact_match={pp_exact_match})",
            tp_tps / r1_tps,
            pp_tight_budget as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        llm_results.insert(
            tag.into(),
            json!({
                "single_gpu_decode_tok_per_s": r1_tps,
                "single_gpu_effective_gb_per_s": r1_gbps,
                "single_gpu_prefill_ms": r1_prefill_ms,
                "tp_num_gpus": num_gpus,
                "tp_load_s": tp_load_s,
                "tp_decode_tok_per_s": tp_tps,
                "tp_effective_gb_per_s": tp_gbps,
                "tp_prefill_ms": tp_prefill_ms,
                "tp_decode_speedup": tp_tps / r1_tps,
                "tp_prefill_speedup": r1_prefill_ms / tp_prefill_ms,
                "tp_whole_model_cuda_graph": tp_graph,
                "tp_greedy_exact_prefix_tokens": tp_exact_prefix,
                "pp_num_gpus": num_gpus,
                "pp_per_gpu_budget_gib": pp_tight_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                "pp_decode_tok_per_s": pp_tps,
                "pp_prefill_ms": pp_prefill_ms,
                "pp_whole_stage_cuda_graph": pp_graph,
                "pp_total_resident_layers": pp_res_layers,
                "pp_greedy_exact_100pct_match": pp_exact_match,
            }),
        );
    }
    report.insert("llm".into(), serde_json::Value::Object(llm_results));

    // ========================================================================
    // 2. Flux.1-dev 2048x2048 (`256x256` latent):
    //    (a) `Window` Mode (4-tile MultiDiffusion scatter-gather across 2 GPUs vs 1 GPU)
    //    (b) `Sequence` Mode (Ulysses 2-rank P2P `AllToAll` untiled 16,640-token global attention vs 1 GPU)
    // ========================================================================
    if flux_p.exists() {
        println!(
            "[bench-multigpu] Running Flux.1-dev 2048x2048 Window & Ulysses Sequence ({}) ...",
            flux_p.display()
        );
        let h_lat = 256usize;
        let w_lat = 256usize;
        let s_txt = 256usize;
        let x_in = det_f32(16 * h_lat * w_lat, 101, 1.0);
        let ctx_f32 = det_f32(s_txt * 4096, 202, 0.25);
        let y_f32 = det_f32(768, 303, 0.25);
        let tile_layer = WindowPlanLayer::spatial_multidiffusion(
            144,
            144,
            32,
            32,
            ContextFuseKind::Pyramid,
        );

        let (s1_win_s, s1_win_out, s1_global_s, s1_global_out) = {
            let be0 = CudaBackend::new_on_device(0, budget_bytes)?;
            let mut f1 = FluxEngine::load(&be0, &flux_p)?;

            // Single-GPU 2048x2048 4-tile MultiDiffusion
            f1.set_window_plan_layers(vec![tile_layer.clone()]);
            let _ = f1.forward_host_f32(
                &x_in,
                &[0.75],
                &ctx_f32,
                s_txt,
                Some(&y_f32),
                Some(&[3.5]),
                1,
                h_lat,
                w_lat,
            )?;
            let tw0 = Instant::now();
            let w_out = f1.forward_host_f32(
                &x_in,
                &[0.75],
                &ctx_f32,
                s_txt,
                Some(&y_f32),
                Some(&[3.5]),
                1,
                h_lat,
                w_lat,
            )?;
            let win_s = tw0.elapsed().as_secs_f64();

            // Single-GPU 2048x2048 UNTIlED global 16,640-token attention!
            f1.clear_window_plan();
            let _ = f1.forward_host_f32(
                &x_in,
                &[0.75],
                &ctx_f32,
                s_txt,
                Some(&y_f32),
                Some(&[3.5]),
                1,
                h_lat,
                w_lat,
            )?;
            let tg0 = Instant::now();
            let g_out = f1.forward_host_f32(
                &x_in,
                &[0.75],
                &ctx_f32,
                s_txt,
                Some(&y_f32),
                Some(&[3.5]),
                1,
                h_lat,
                w_lat,
            )?;
            let glob_s = tg0.elapsed().as_secs_f64();
            (win_s, w_out, glob_s, g_out)
        };

        let f_mgpu = FluxMultiGpuEngine::load(num_gpus, budget_bytes, &flux_p)?;
        let pos_cond = FluxConditioning::from_f32(&ctx_f32, s_txt, Some(&y_f32), Some(3.5));

        // 2-GPU `Window` MultiDiffusion
        let _ = f_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Window,
            &x_in,
            0.75,
            0,
            &pos_cond,
            None,
            1.0,
            std::slice::from_ref(&tile_layer),
            1,
            h_lat,
            w_lat,
        )?;
        let tmw0 = Instant::now();
        let mgpu_win_out = f_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Window,
            &x_in,
            0.75,
            0,
            &pos_cond,
            None,
            1.0,
            std::slice::from_ref(&tile_layer),
            1,
            h_lat,
            w_lat,
        )?;
        let mgpu_win_s = tmw0.elapsed().as_secs_f64();
        let win_metrics = compute_metrics(&s1_win_out, &mgpu_win_out);

        // 2-GPU `Sequence` (Ulysses P2P AllToAll untiled 16,640-token global attention)
        let _ = f_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Sequence,
            &x_in,
            0.75,
            0,
            &pos_cond,
            None,
            1.0,
            &[],
            1,
            h_lat,
            w_lat,
        )?;
        let tmu0 = Instant::now();
        let mgpu_uly_out = f_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Sequence,
            &x_in,
            0.75,
            0,
            &pos_cond,
            None,
            1.0,
            &[],
            1,
            h_lat,
            w_lat,
        )?;
        let mgpu_uly_s = tmu0.elapsed().as_secs_f64();
        let uly_metrics = compute_metrics(&s1_global_out, &mgpu_uly_out);
        drop(f_mgpu);

        println!(
            "  [flux1_dev_2048] Window (4-tile): 1-GPU={s1_win_s:.3}s -> {num_gpus}-GPU={mgpu_win_s:.3}s ({:.2}x, cos={:.6}, max_diff={:.6}) | Ulysses SP={num_gpus} (16,640 tok): 1-GPU={s1_global_s:.3}s -> {num_gpus}-GPU={mgpu_uly_s:.3}s ({:.2}x, cos={:.6})",
            s1_win_s / mgpu_win_s,
            win_metrics.cosine_sim,
            win_metrics.max_abs_diff,
            s1_global_s / mgpu_uly_s,
            uly_metrics.cosine_sim,
        );

        report.insert(
            "flux_2048".into(),
            json!({
                "load_s": 0.0,
                "window_single_gpu_step_s": s1_win_s,
                "window_mgpu_step_s": mgpu_win_s,
                "window_speedup": s1_win_s / mgpu_win_s,
                "window_parity": win_metrics,
                "ulysses_single_gpu_step_s": s1_global_s,
                "ulysses_mgpu_step_s": mgpu_uly_s,
                "ulysses_speedup": s1_global_s / mgpu_uly_s,
                "ulysses_parity": uly_metrics,
            }),
        );
    }

    // ========================================================================
    // 3. Wan 2.2 14B `Guidance` (Split-CFG `CFG = 5.0`) & `Window` (4 temporal windows)
    // ========================================================================
    if wan_p.exists() {
        println!(
            "[bench-multigpu] Running Wan 2.2 Guidance & Window ({}) ...",
            wan_p.display()
        );
        let f_lat = 5usize;
        let h_lat = 60usize;
        let w_lat = 104usize; // 480p (832x480) 17-frame clip (`5 x 60 x 104` -> `7,800` tokens!)
        let s_txt = 256usize;
        let cfg_scale = 5.0f32;

        let (in_dim, text_dim, s1_cfg_s, s1_cfg_out, s1_win_s, s1_win_out, win_layer, x_win) = {
            let be0 = CudaBackend::new_on_device(0, budget_bytes)?;
            let mut w1 = WanEngine::load(&be0, &wan_p)?;
            let in_c = w1.in_dim();
            let td = w1.text_dim();
            let x_g = det_f32(in_c * f_lat * h_lat * w_lat, 404, 1.0);
            let p_ctx = det_f32(s_txt * td, 505, 0.25);
            let n_ctx = det_f32(s_txt * td, 606, 0.25);

            // Warmup single-GPU sequential CFG (`pos` then `neg`, matching ComfyUI `CFG=5.0`)
            let _ = w1.forward_host_f32(&x_g, &[750.0], &p_ctx, 1, s_txt, 1, f_lat, h_lat, w_lat)?;
            let _ = w1.forward_host_f32(&x_g, &[750.0], &n_ctx, 1, s_txt, 1, f_lat, h_lat, w_lat)?;
            let tc0 = Instant::now();
            let mut vp =
                w1.forward_host_f32(&x_g, &[750.0], &p_ctx, 1, s_txt, 1, f_lat, h_lat, w_lat)?;
            let vn =
                w1.forward_host_f32(&x_g, &[750.0], &n_ctx, 1, s_txt, 1, f_lat, h_lat, w_lat)?;
            for (p, &u) in vp.iter_mut().zip(vn.iter()) {
                *p = u + cfg_scale * (*p - u);
            }
            let cfg_s = tc0.elapsed().as_secs_f64();

            // Single-GPU Temporal Context Windows (`f_win = 13` latents, `len = 5, overlap = 2` -> 4 windows at 32x32)
            let f_w = 13usize;
            let hw_w = 48usize;
            let x_w = det_f32(in_c * f_w * hw_w * hw_w, 707, 1.0);
            let wl = WindowPlanLayer::Temporal {
                config: ContextWindowConfig {
                    schedule: ContextScheduleKind::from_name("standard_static")?,
                    fuse_method: ContextFuseKind::Pyramid,
                    context_length: 5,
                    context_overlap: 2,
                    context_stride: 1,
                    closed_loop: false,
                    causal_window_fix: false,
                },
                warmup: Default::default(),
                retain_indices: Vec::new(),
            };
            w1.set_window_plan_layers(vec![wl.clone()]);
            let _ = w1.forward_host_f32(&x_w, &[750.0], &p_ctx, 1, s_txt, 1, f_w, hw_w, hw_w)?;
            let tw0 = Instant::now();
            let wo = w1.forward_host_f32(&x_w, &[750.0], &p_ctx, 1, s_txt, 1, f_w, hw_w, hw_w)?;
            let win_s = tw0.elapsed().as_secs_f64();
            (in_c, td, cfg_s, vp, win_s, wo, wl, x_w)
        };

        let x_g = det_f32(in_dim * f_lat * h_lat * w_lat, 404, 1.0);
        let p_ctx = det_f32(s_txt * text_dim, 505, 0.25);
        let n_ctx = det_f32(s_txt * text_dim, 606, 0.25);
        let pos_cond = WanConditioning::from_f32(&p_ctx, 1, s_txt, None, 0);
        let neg_cond = WanConditioning::from_f32(&n_ctx, 1, s_txt, None, 0);

        let w_mgpu = WanMultiGpuEngine::load(num_gpus, budget_bytes, &wan_p)?;

        // 2-GPU `Guidance` (Split-CFG)
        let _ = w_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Guidance,
            &x_g,
            750.0,
            0,
            &pos_cond,
            Some(&neg_cond),
            cfg_scale,
            &[],
            1,
            f_lat,
            h_lat,
            w_lat,
        )?;
        let tmg0 = Instant::now();
        let mgpu_cfg_out = w_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Guidance,
            &x_g,
            750.0,
            0,
            &pos_cond,
            Some(&neg_cond),
            cfg_scale,
            &[],
            1,
            f_lat,
            h_lat,
            w_lat,
        )?;
        let mgpu_cfg_s = tmg0.elapsed().as_secs_f64();
        let cfg_metrics = compute_metrics(&s1_cfg_out, &mgpu_cfg_out);

        // 2-GPU `Window` (4 temporal windows scattered across 2 GPUs)
        let _ = w_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Window,
            &x_win,
            750.0,
            0,
            &pos_cond,
            None,
            1.0,
            std::slice::from_ref(&win_layer),
            1,
            13,
            48,
            48,
        )?;
        let tmw0 = Instant::now();
        let mgpu_win_out = w_mgpu.forward_step_f32(
            MultiGpuDiffusionMode::Window,
            &x_win,
            750.0,
            0,
            &pos_cond,
            None,
            1.0,
            std::slice::from_ref(&win_layer),
            1,
            13,
            48,
            48,
        )?;
        let mgpu_win_s = tmw0.elapsed().as_secs_f64();
        let win_metrics = compute_metrics(&s1_win_out, &mgpu_win_out);

        println!(
            "  [wan22] Guidance (CFG=5): 1-GPU={s1_cfg_s:.3}s -> {num_gpus}-GPU={mgpu_cfg_s:.3}s ({:.2}x, cos={:.6}, max_diff={:.6}) | Window (4w): 1-GPU={s1_win_s:.3}s -> {num_gpus}-GPU={mgpu_win_s:.3}s ({:.2}x, cos={:.6}, max_diff={:.6})",
            s1_cfg_s / mgpu_cfg_s,
            cfg_metrics.cosine_sim,
            cfg_metrics.max_abs_diff,
            s1_win_s / mgpu_win_s,
            win_metrics.cosine_sim,
            win_metrics.max_abs_diff,
        );

        report.insert(
            "wan".into(),
            json!({
                "checkpoint": wan_p.display().to_string(),
                "load_s": w_mgpu.load_seconds(),
                "guidance_single_gpu_step_s": s1_cfg_s,
                "guidance_mgpu_step_s": mgpu_cfg_s,
                "guidance_speedup": s1_cfg_s / mgpu_cfg_s,
                "guidance_parity": cfg_metrics,
                "window_single_gpu_step_s": s1_win_s,
                "window_mgpu_step_s": mgpu_win_s,
                "window_speedup": s1_win_s / mgpu_win_s,
                "window_parity": win_metrics,
            }),
        );
    }

    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(out_json, serde_json::to_string_pretty(&report)?)?;
    println!("[bench-multigpu] Saved summary to {}", out_json.display());
    Ok(())
}
