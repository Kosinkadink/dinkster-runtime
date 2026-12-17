//! Persistent Inference Daemon (`dinkster-cli serve`) for `dinkster-runtime`.
//.
//! Provides a lightweight, typed binary framing protocol (`DKSV` v1) over Unix domain sockets
//! (`--unix-socket`) or TCP loopback (`--bind`) with:
//! - `< 5 ms` cold-boot to a bound, ready listening socket (`--ready-file` atomic readiness handshake).
//! - Multi-stream binary tensor payloads (`comfy.LATENT.video` + `comfy.LATENT.audio`, `comfy.IMAGE`,
//!   `comfy.CONDITIONING`) without base64 or JSON float serialization overhead.
//! - Content-addressed asset digest engine caching (`canonical_path` + `size` + `mtime` + header prefix).
//! - Automatic `ParkableStage` multi-stage GPU VMM residency (`park_to_host` / `resume_on_gpu` with `0`
//!   inactive-stage VRAM fragmentation).
//! - Persistent `Qwen3-VL` prefix KV cache (`Qwen3VlPrefixCache`) across daemon requests so repeated
//!   system/template prompts execute incremental continuation in `< 90 ms`.

use anyhow::{bail, Context, Result};
use clap::Args;
use dinkster_hal::{
    is_cancelled_error, CancelScope, CancelToken, ComputeBackend, CudaBackend, CudaIpcScope, DType,
    HostRamPool, HostRamReclaimer, VmmAllocation,
};
use dinkster_models::{
    audio_music::{AudioOobleckVaeEngine, MusicDcaeVocoderEngine},
    autoencoder_kl::AutoencoderKlEngine,
    dit_control::MiniMaxH3FunControlEngine,
    flux::FluxEngine,
    ltx_media::{LtxAudioVaeEngine, LtxLatentUpscalerEngine, LtxVideoVaeEngine},
    minimax_h3::{H3Conditioning, H3Keyframe, H3RefBlock, H3RefKind, MiniMaxH3ControlHook, MiniMaxH3Model},
    minimax_audio_vae::decode_minimax_audio_vae,
    minimax_video_vae::{decode_minimax_image_vae, decode_minimax_video_vae},
    nextdit::NextDiTEngine,
    qwen3_vl::{MiniMaxTokenizer, Qwen3VlEncoder, Qwen3VlPrefixCache},
    qwen_image::QwenImageEngine,
    tae::TinyAutoEncoderEngine,
    text_encoders::{ClipTextEngine, ClipTokenizer, T5EncoderEngine, T5FastTokenizer},
    three_d::{Hunyuan3DShapeVaeDecoder, Trellis2StructDecoder, TripoSplatGaussianDecoder},
    unet::ConvUNetEngine,
    unified::{
        load_any_diffusion_model_from_archive, sample_diffusion_gang_borrowed_f32,
        sample_diffusion_model_dual_f32, ControlSlotSpec, DiffusionConditioning,
        DiffusionFamilyKind, DiffusionModel, DiffusionTensorShape, H3UnifiedCondExt,
        Ltx2UnifiedCondExt, UniversalMultiGpuEngine,
    },
    upscale::{PixelUpscaleEngine, SeedVr2ColorFixMode, SeedVr2RestorerEngine},
    video_vae_ext::{HunyuanVideoVaeEngine, SeedVr2VaeEngine},
    vision_encoders::{mask_volume_from_opt, VisionEncoderEngine},
    vision_preprocessors::{VisionPreprocessParams, VisionPreprocessorEngine},
    wan::WanEngine,
    wan_vae::WanVaeEngine,
};
use dinkster_nn::{
    adapter_hooks::{AdapterHookSpec, ConditioningScope, HookInterpolation},
    control_slots::{
        ControlLatentKeyframeGroup, ControlScheduleDeviceTable, ControlSlotEnvelope,
        ControlTimestepKeyframe, ControlTimestepKeyframeGroup, ControlWeightCurve, ControlWeights,
    },
    orchestrator::ParkableStage,
    runtime_ext::{
        AttentionConfig, ContextFuseKind, ContextScheduleKind, ContextWindowConfig,
        DenseAttentionKind, StepCacheConfig, StepCacheKind, StepCacheStats,
    },
    window_plan::{SequentialWarmupConfig, WindowPlanLayer},
    AttentionOptions, AttentionPrecisionPolicy, AttentionStepGuard,
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    multigpu::MultiGpuDiffusionMode, prepare_seed_noise_f32, CFGGuider,
    DifferentialDiffusionConfig, ModalityGuidanceConfig, PerturbedAttentionGuidanceConfig,
    SamplerKind, SamplerProgressEvent, SchedulerKind, SdeOptions, SeedNoiseMode,
    SkipLayerGuidanceConfig,
};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::File;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Instant, UNIX_EPOCH};

pub const DKSV_MAGIC: [u8; 4] = *b"DKSV";
pub const DKSV_VERSION: u32 = 1;
pub const DK_RUNTIME_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DK_GIT_SHA: &str = env!("DK_GIT_SHA");
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
const MAX_PAYLOAD_BYTES: usize = 4 * 1024 * 1024 * 1024;
const DEFAULT_HEADROOM_BYTES: usize = 256 << 20;
const MAX_PREFIX_CACHE_ENTRIES: usize = 16;

#[derive(Args, Clone, Debug)]
pub struct ServeArgs {
    /// Unix domain socket path to listen on (e.g. `/tmp/dinkster.sock`).
    #[arg(long)]
    pub unix_socket: Option<PathBuf>,
    /// TCP `host:port` address to listen on (e.g. `127.0.0.1:17890` or `127.0.0.1:0`).
    #[arg(long)]
    pub bind: Option<String>,
    /// Hard GPU VMM budget in GiB managed per GPU `CudaBackend`.
    #[arg(long, default_value_t = 24.0)]
    pub budget_gib: f64,
    /// Optional comma-separated list of allowed CUDA device ordinals (e.g. `0,1` or `1,2` or `auto`).
    #[arg(long)]
    pub devices: Option<String>,
    /// Optional path to atomically write JSON readiness metadata once the socket is bound.
    #[arg(long)]
    pub ready_file: Option<PathBuf>,
    /// Optional path to `tokenizer.json` for `Qwen3-VL` text encoding.
    #[arg(long)]
    pub qwen_tokenizer_path: Option<PathBuf>,
    /// Initialize CUDA primary context eagerly before accepting connections (default: lazy on first GPU op for `< 5 ms` socket readiness).
    #[arg(long)]
    pub eager_cuda_init: bool,
}

mod cluster;
mod wire;

pub use cluster::*;
pub use wire::*;

struct CachedStage<E> {
    path: PathBuf,
    digest: String,
    engine: E,
}

#[derive(Default)]
struct IdlePrefixes {
    entries: Mutex<VecDeque<Qwen3VlPrefixCache>>,
    last_use: AtomicU64,
}

impl IdlePrefixes {
    fn new() -> Arc<Self> {
        let cache = Arc::new(Self::default());
        let holder: Arc<dyn HostRamReclaimer> = cache.clone();
        HostRamPool::global().register_holder(Arc::downgrade(&holder));
        cache
    }

    // Remove the entry while encoding: the encoder can itself ask the pool for RAM.
    fn take(&self, ids: &[i64], tags: &[i64]) -> Option<Qwen3VlPrefixCache> {
        let mut entries = self.entries.lock().unwrap();
        let index = entries.iter().position(|entry| entry.matches(ids, tags))?;
        entries.remove(index)
    }

    fn insert(&self, cache: Qwen3VlPrefixCache) {
        let pool = HostRamPool::global();
        let mut entries = self.entries.lock().unwrap();
        if entries.len() == MAX_PREFIX_CACHE_ENTRIES {
            entries.pop_front();
        }
        entries.push_back(cache);
        self.last_use.store(pool.next_tick(), Ordering::Relaxed);
        drop(entries);
        self.discard_cached_results(pool.over_budget_bytes());
    }

    fn stats(&self) -> (usize, usize) {
        let entries = self.entries.lock().unwrap();
        (entries.len(), entries.iter().map(Qwen3VlPrefixCache::host_bytes).sum())
    }
}

impl HostRamReclaimer for IdlePrefixes {
    fn host_holder_id(&self) -> usize {
        self as *const Self as usize
    }

    fn last_used_tick(&self) -> u64 {
        self.last_use.load(Ordering::Relaxed)
    }

    fn held_host_bytes(&self) -> usize {
        self.stats().1
    }

    fn discard_cached_results(&self, target_bytes: usize) -> usize {
        let mut entries = self.entries.lock().unwrap();
        let mut freed = 0;
        while freed < target_bytes {
            let Some(entry) = entries.pop_front() else { break };
            freed += entry.host_bytes();
        }
        freed
    }

    fn is_active_in_dma(&self) -> bool { false }
    fn can_evict_to_disk(&self) -> bool { false }
    fn registered_pinned_bytes(&self) -> usize { 0 }
    fn unregister_pinned_bytes(&self, _: usize) -> usize { 0 }
    fn evict_host_to_disk(&self, _: usize) -> usize { 0 }
}

struct CachedQwen3Vl {
    path: PathBuf,
    digest: String,
    engine: Qwen3VlEncoder,
    prefixes: Arc<IdlePrefixes>,
}

#[derive(Default)]
struct SharedArchiveRegistry {
    archives: Mutex<BTreeMap<String, Arc<SafetensorsFile>>>,
}

impl SharedArchiveRegistry {
    fn open_or_get(&self, path: &Path, digest: &str) -> Result<Arc<SafetensorsFile>> {
        if let Some(found) = self.archives.lock().unwrap().get(digest).cloned() {
            return Ok(found);
        }
        let opened = Arc::new(
            SafetensorsFile::open(path)
                .with_context(|| format!("Failed to open weight archive {}", path.display()))?,
        );
        let mut map = self.archives.lock().unwrap();
        Ok(map.entry(digest.to_string()).or_insert(opened).clone())
    }

    fn remove(&self, digest: &str) -> bool {
        self.archives.lock().unwrap().remove(digest).is_some()
    }

    fn clear(&self) -> usize {
        let mut map = self.archives.lock().unwrap();
        let n = map.len();
        map.clear();
        n
    }

    fn len(&self) -> usize {
        self.archives.lock().unwrap().len()
    }
}

struct DaemonState {
    device_ordinal: usize,
    started_at: Instant,
    budget_bytes: usize,
    soft_budget_bytes: usize,
    baseline_context_vmm_bytes: usize,
    qwen_tokenizer_override: Option<PathBuf>,
    shared_archives: Arc<SharedArchiveRegistry>,
    lru_clock: u64,
    lru_ticks: BTreeMap<(String, String), u64>,
    backend: Option<Arc<CudaBackend>>,
    clip_tok: Option<ClipTokenizer>,
    t5_tok: Option<T5FastTokenizer>,
    minimax_tok: Option<MiniMaxTokenizer>,
    clip_engines: BTreeMap<String, CachedStage<ClipTextEngine>>,
    t5_engines: BTreeMap<String, CachedStage<T5EncoderEngine>>,
    qwen3vl_engines: BTreeMap<String, CachedQwen3Vl>,
    unet_engines: BTreeMap<String, CachedStage<ConvUNetEngine>>,
    flux_engines: BTreeMap<String, CachedStage<FluxEngine>>,
    nextdit_engines: BTreeMap<String, CachedStage<NextDiTEngine>>,
    qwen_image_engines: BTreeMap<String, CachedStage<QwenImageEngine>>,
    wan_engines: BTreeMap<String, CachedStage<WanEngine>>,
    h3_engines: BTreeMap<String, CachedStage<MiniMaxH3Model>>,
    vae2d_engines: BTreeMap<String, CachedStage<AutoencoderKlEngine>>,
    wan_vae_engines: BTreeMap<String, CachedStage<WanVaeEngine>>,
    ltx_video_vae_engines: BTreeMap<String, CachedStage<LtxVideoVaeEngine>>,
    ltx_audio_vae_engines: BTreeMap<String, CachedStage<LtxAudioVaeEngine>>,
    ltx_latent_upscaler_engines: BTreeMap<String, CachedStage<LtxLatentUpscalerEngine>>,
    hunyuan_video_vae_engines: BTreeMap<String, CachedStage<HunyuanVideoVaeEngine>>,
    seedvr2_vae_engines: BTreeMap<String, CachedStage<SeedVr2VaeEngine>>,
    tae_engines: BTreeMap<String, CachedStage<TinyAutoEncoderEngine>>,
    pixel_upscale_engines: BTreeMap<String, CachedStage<PixelUpscaleEngine>>,
    seedvr2_restorer_engines: BTreeMap<String, CachedStage<SeedVr2RestorerEngine>>,
    vision_engines: BTreeMap<String, CachedStage<VisionEncoderEngine>>,
    vision_preprocessor_engines: BTreeMap<String, CachedStage<VisionPreprocessorEngine>>,
    oobleck_vae_engines: BTreeMap<String, CachedStage<AudioOobleckVaeEngine>>,
    music_dcae_engines: BTreeMap<String, CachedStage<MusicDcaeVocoderEngine>>,
    trellis2_struct_vae_engines: BTreeMap<String, CachedStage<Trellis2StructDecoder>>,
    hunyuan3d_vae_engines: BTreeMap<String, CachedStage<Hunyuan3DShapeVaeDecoder>>,
    triposplat_vae_engines: BTreeMap<String, CachedStage<TripoSplatGaussianDecoder>>,
    h3_fun_control_engines: BTreeMap<String, CachedStage<MiniMaxH3FunControlEngine>>,
    h3_refined_text_cache: BTreeMap<(String, u64), Vec<u8>>,
    unified_diffusion_engines: BTreeMap<String, CachedStage<Box<dyn DiffusionModel>>>,
    mgpu_diffusion_engines: BTreeMap<String, CachedStage<UniversalMultiGpuEngine>>,
}

impl DaemonState {
    #[cfg(test)]
    fn new(budget_gib: f64, qwen_tokenizer_override: Option<PathBuf>) -> Self {
        Self::new_on_device(
            0,
            budget_gib,
            qwen_tokenizer_override,
            Arc::new(SharedArchiveRegistry::default()),
        )
    }

    fn new_on_device(
        device_ordinal: usize,
        budget_gib: f64,
        qwen_tokenizer_override: Option<PathBuf>,
        shared_archives: Arc<SharedArchiveRegistry>,
    ) -> Self {
        let budget_bytes = (budget_gib * 1024.0 * 1024.0 * 1024.0).round() as usize;
        Self {
            device_ordinal,
            started_at: Instant::now(),
            budget_bytes,
            soft_budget_bytes: budget_bytes,
            baseline_context_vmm_bytes: 0,
            qwen_tokenizer_override,
            shared_archives,
            lru_clock: 0,
            lru_ticks: BTreeMap::new(),
            backend: None,
            clip_tok: None,
            t5_tok: None,
            minimax_tok: None,
            clip_engines: BTreeMap::new(),
            t5_engines: BTreeMap::new(),
            qwen3vl_engines: BTreeMap::new(),
            unet_engines: BTreeMap::new(),
            flux_engines: BTreeMap::new(),
            nextdit_engines: BTreeMap::new(),
            qwen_image_engines: BTreeMap::new(),
            wan_engines: BTreeMap::new(),
            h3_engines: BTreeMap::new(),
            vae2d_engines: BTreeMap::new(),
            wan_vae_engines: BTreeMap::new(),
            ltx_video_vae_engines: BTreeMap::new(),
            ltx_audio_vae_engines: BTreeMap::new(),
            ltx_latent_upscaler_engines: BTreeMap::new(),
            hunyuan_video_vae_engines: BTreeMap::new(),
            seedvr2_vae_engines: BTreeMap::new(),
            tae_engines: BTreeMap::new(),
            pixel_upscale_engines: BTreeMap::new(),
            seedvr2_restorer_engines: BTreeMap::new(),
            vision_engines: BTreeMap::new(),
            vision_preprocessor_engines: BTreeMap::new(),
            oobleck_vae_engines: BTreeMap::new(),
            music_dcae_engines: BTreeMap::new(),
            trellis2_struct_vae_engines: BTreeMap::new(),
            hunyuan3d_vae_engines: BTreeMap::new(),
            triposplat_vae_engines: BTreeMap::new(),
            h3_fun_control_engines: BTreeMap::new(),
            h3_refined_text_cache: BTreeMap::new(),
            unified_diffusion_engines: BTreeMap::new(),
            mgpu_diffusion_engines: BTreeMap::new(),
        }
    }

    fn ensure_backend(&mut self) -> Result<Arc<CudaBackend>> {
        if let Some(ref be) = self.backend {
            be.bind_thread();
            return Ok(Arc::clone(be));
        }
        let be = CudaBackend::new_on_device(self.device_ordinal, self.budget_bytes)?;
        be.bind_thread();
        self.baseline_context_vmm_bytes = be.allocated_vram_bytes();
        self.backend = Some(Arc::clone(&be));
        Ok(be)
    }

    fn allocated_vmm_bytes(&self) -> usize {
        self.backend
            .as_ref()
            .map(|b| b.allocated_vram_bytes())
            .unwrap_or(0)
    }

    fn model_vmm_bytes(&self) -> usize {
        self.allocated_vmm_bytes()
            .saturating_sub(self.baseline_context_vmm_bytes)
    }

    fn ensure_clip_tokenizer(&mut self) -> Result<&ClipTokenizer> {
        if self.clip_tok.is_none() {
            self.clip_tok = Some(ClipTokenizer::auto_discover()?);
        }
        Ok(self.clip_tok.as_ref().unwrap())
    }

    fn ensure_t5_tokenizer(&mut self) -> Result<&T5FastTokenizer> {
        if self.t5_tok.is_none() {
            self.t5_tok = Some(T5FastTokenizer::auto_discover()?);
        }
        Ok(self.t5_tok.as_ref().unwrap())
    }

    fn ensure_minimax_tokenizer(&mut self) -> Result<&MiniMaxTokenizer> {
        if self.minimax_tok.is_none() {
            let candidates: Vec<PathBuf> = if let Some(ref p) = self.qwen_tokenizer_override {
                vec![p.clone()]
            } else {
                let mut v = Vec::new();
                if let Ok(td) = std::env::var("DK_TOKENIZER_DIR") {
                    v.push(PathBuf::from(td).join("tokenizer.json"));
                }
                v.push(PathBuf::from("assets/tokenizer/tokenizer.json"));
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        v.push(dir.join("assets/tokenizer/tokenizer.json"));
                        v.push(dir.join("../assets/tokenizer/tokenizer.json"));
                        v.push(dir.join("../../assets/tokenizer/tokenizer.json"));
                    }
                }
                v
            };
            let found = candidates
                .iter()
                .find(|p| p.exists())
                .with_context(|| {
                    format!(
                        "Could not locate Qwen3-VL tokenizer.json (searched {:?})",
                        candidates
                    )
                })?;
            self.minimax_tok = Some(MiniMaxTokenizer::from_file(found)?);
        }
        Ok(self.minimax_tok.as_ref().unwrap())
    }

    /// Unconditionally parks every resident stage except `(keep_kind, keep_digest)` to 2 MiB hugepage host RAM.
    fn force_park_other_stages(&mut self, keep_kind: &str, keep_digest: &str) -> Result<usize> {
        let mut freed = 0usize;
        for (d, s) in self.clip_engines.iter_mut() {
            if !(keep_kind == "clip" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.t5_engines.iter_mut() {
            if !(keep_kind == "t5" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.qwen3vl_engines.iter_mut() {
            if !(keep_kind == "qwen3_vl" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.unet_engines.iter_mut() {
            if !(keep_kind == "unet" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.flux_engines.iter_mut() {
            if !(keep_kind == "flux" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.nextdit_engines.iter_mut() {
            if !(keep_kind == "nextdit" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.qwen_image_engines.iter_mut() {
            if !(keep_kind == "qwen_image" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.wan_engines.iter_mut() {
            if !(keep_kind == "wan" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.h3_engines.iter_mut() {
            if !(keep_kind == "minimax_h3" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.vae2d_engines.iter_mut() {
            if !(keep_kind == "vae_2d" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.wan_vae_engines.iter_mut() {
            if !(keep_kind == "wan_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.ltx_video_vae_engines.iter_mut() {
            if !(keep_kind == "ltx_video_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.ltx_audio_vae_engines.iter_mut() {
            if !(keep_kind == "ltx_audio_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.ltx_latent_upscaler_engines.iter_mut() {
            if !(keep_kind == "ltx_latent_upscaler" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.hunyuan_video_vae_engines.iter_mut() {
            if !(keep_kind == "hunyuan_video_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.seedvr2_vae_engines.iter_mut() {
            if !(keep_kind == "seedvr2_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.tae_engines.iter_mut() {
            if !(keep_kind == "tae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.pixel_upscale_engines.iter_mut() {
            if !(keep_kind == "pixel_upscaler" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.seedvr2_restorer_engines.iter_mut() {
            if !(keep_kind == "seedvr2_restorer" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.vision_engines.iter_mut() {
            if !(keep_kind == "vision" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.vision_preprocessor_engines.iter_mut() {
            if !(keep_kind == "vision_preprocessor" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.oobleck_vae_engines.iter_mut() {
            if !(keep_kind == "oobleck_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.music_dcae_engines.iter_mut() {
            if !(keep_kind == "music_dcae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.hunyuan3d_vae_engines.iter_mut() {
            if !(keep_kind == "hunyuan3d_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.triposplat_vae_engines.iter_mut() {
            if !(keep_kind == "triposplat_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (_, s) in self.h3_fun_control_engines.iter_mut() {
            if keep_kind != "minimax_h3" && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.unified_diffusion_engines.iter_mut() {
            if !(keep_kind == "unified_diffusion" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        Ok(freed)
    }

    fn is_stage_hot(&self, kind: &str, digest: &str) -> bool {
        match kind {
            "clip" => self.clip_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "t5" => self.t5_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "qwen3_vl" => self.qwen3vl_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "unet" => self.unet_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "flux" => self.flux_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "nextdit" => self.nextdit_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "qwen_image" => self.qwen_image_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "wan" => self.wan_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "minimax_h3" => self.h3_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "vae_2d" => self.vae2d_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "wan_vae" => self.wan_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "ltx_video_vae" => self.ltx_video_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "ltx_audio_vae" => self.ltx_audio_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "ltx_latent_upscaler" => self.ltx_latent_upscaler_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "hunyuan_video_vae" => self.hunyuan_video_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "seedvr2_vae" => self.seedvr2_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "tae" => self.tae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "pixel_upscaler" => self.pixel_upscale_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "seedvr2_restorer" => self.seedvr2_restorer_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "vision" => self.vision_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "vision_preprocessor" => self.vision_preprocessor_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "oobleck_vae" => self.oobleck_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "music_dcae" => self.music_dcae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "hunyuan3d_vae" => self.hunyuan3d_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "triposplat_vae" => self.triposplat_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "unified_diffusion" => self.unified_diffusion_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            _ => false,
        }
    }

    fn list_hot_stages(&self) -> Vec<(String, String, u64)> {
        let mut out = Vec::new();
        let mut push_if_hot = |k: &str, d: &str, parked: bool| {
            if !parked {
                let tick = self
                    .lru_ticks
                    .get(&(k.to_string(), d.to_string()))
                    .copied()
                    .unwrap_or(0);
                out.push((k.to_string(), d.to_string(), tick));
            }
        };
        for (d, s) in &self.clip_engines { push_if_hot("clip", d, s.engine.is_parked()); }
        for (d, s) in &self.t5_engines { push_if_hot("t5", d, s.engine.is_parked()); }
        for (d, s) in &self.qwen3vl_engines { push_if_hot("qwen3_vl", d, s.engine.is_parked()); }
        for (d, s) in &self.unet_engines { push_if_hot("unet", d, s.engine.is_parked()); }
        for (d, s) in &self.flux_engines { push_if_hot("flux", d, s.engine.is_parked()); }
        for (d, s) in &self.nextdit_engines { push_if_hot("nextdit", d, s.engine.is_parked()); }
        for (d, s) in &self.qwen_image_engines { push_if_hot("qwen_image", d, s.engine.is_parked()); }
        for (d, s) in &self.wan_engines { push_if_hot("wan", d, s.engine.is_parked()); }
        for (d, s) in &self.h3_engines { push_if_hot("minimax_h3", d, s.engine.is_parked()); }
        for (d, s) in &self.vae2d_engines { push_if_hot("vae_2d", d, s.engine.is_parked()); }
        for (d, s) in &self.wan_vae_engines { push_if_hot("wan_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.ltx_video_vae_engines { push_if_hot("ltx_video_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.ltx_audio_vae_engines { push_if_hot("ltx_audio_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.ltx_latent_upscaler_engines { push_if_hot("ltx_latent_upscaler", d, s.engine.is_parked()); }
        for (d, s) in &self.hunyuan_video_vae_engines { push_if_hot("hunyuan_video_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.seedvr2_vae_engines { push_if_hot("seedvr2_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.tae_engines { push_if_hot("tae", d, s.engine.is_parked()); }
        for (d, s) in &self.pixel_upscale_engines { push_if_hot("pixel_upscaler", d, s.engine.is_parked()); }
        for (d, s) in &self.seedvr2_restorer_engines { push_if_hot("seedvr2_restorer", d, s.engine.is_parked()); }
        for (d, s) in &self.vision_engines { push_if_hot("vision", d, s.engine.is_parked()); }
        for (d, s) in &self.vision_preprocessor_engines { push_if_hot("vision_preprocessor", d, s.engine.is_parked()); }
        for (d, s) in &self.oobleck_vae_engines { push_if_hot("oobleck_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.music_dcae_engines { push_if_hot("music_dcae", d, s.engine.is_parked()); }
        for (d, s) in &self.hunyuan3d_vae_engines { push_if_hot("hunyuan3d_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.triposplat_vae_engines { push_if_hot("triposplat_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.h3_fun_control_engines { push_if_hot("minimax_h3_fun_control", d, s.engine.is_parked()); }
        for (d, s) in &self.unified_diffusion_engines { push_if_hot("unified_diffusion", d, s.engine.is_parked()); }
        out.sort_by_key(|x| x.2);
        out
    }

    fn park_single_stage(&mut self, kind: &str, digest: &str) -> Result<usize> {
        match kind {
            "clip" => if let Some(s) = self.clip_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "t5" => if let Some(s) = self.t5_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "qwen3_vl" => if let Some(s) = self.qwen3vl_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "unet" => if let Some(s) = self.unet_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "flux" => if let Some(s) = self.flux_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "nextdit" => if let Some(s) = self.nextdit_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "qwen_image" => if let Some(s) = self.qwen_image_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "wan" => if let Some(s) = self.wan_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "minimax_h3" => if let Some(s) = self.h3_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "vae_2d" => if let Some(s) = self.vae2d_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "wan_vae" => if let Some(s) = self.wan_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "ltx_video_vae" => if let Some(s) = self.ltx_video_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "ltx_audio_vae" => if let Some(s) = self.ltx_audio_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "ltx_latent_upscaler" => if let Some(s) = self.ltx_latent_upscaler_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "hunyuan_video_vae" => if let Some(s) = self.hunyuan_video_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "seedvr2_vae" => if let Some(s) = self.seedvr2_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "tae" => if let Some(s) = self.tae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "pixel_upscaler" => if let Some(s) = self.pixel_upscale_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "seedvr2_restorer" => if let Some(s) = self.seedvr2_restorer_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "vision" => if let Some(s) = self.vision_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "vision_preprocessor" => if let Some(s) = self.vision_preprocessor_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "oobleck_vae" => if let Some(s) = self.oobleck_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "music_dcae" => if let Some(s) = self.music_dcae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "hunyuan3d_vae" => if let Some(s) = self.hunyuan3d_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "triposplat_vae" => if let Some(s) = self.triposplat_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "minimax_h3_fun_control" => if let Some(s) = self.h3_fun_control_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "unified_diffusion" => if let Some(s) = self.unified_diffusion_engines.get_mut(digest) { return s.engine.park_to_host(); },
            _ => {}
        }
        Ok(0)
    }

    /// Budget-aware LRU VMM residency (`park_lru_until_fits`):
    /// Keeps co-resident models mapped in VRAM simultaneously whenever they fit inside `soft_budget_bytes`
    /// (`0.0 ms` multi-workflow model switching), parking ONLY the oldest LRU idle stages to 2 MiB hugepage
    /// mirrors when free VMM headroom is needed!
    fn park_other_stages(&mut self, keep_kind: &str, keep_digest: &str) -> Result<usize> {
        if keep_kind.is_empty() {
            return self.force_park_other_stages("", "");
        }
        self.park_lru_for_stage(keep_kind, keep_digest, None)
    }

    fn park_lru_for_stage(
        &mut self,
        keep_kind: &str,
        keep_digest: &str,
        ckpt_path_hint: Option<&Path>,
    ) -> Result<usize> {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_ticks
            .insert((keep_kind.to_string(), keep_digest.to_string()), self.lru_clock);

        let already_hot = self.is_stage_hot(keep_kind, keep_digest);
        let mut freed = 0usize;
        if already_hot {
            let live_deficit = self
                .backend
                .as_ref()
                .map(|b| b.vram_pressure_deficit(DEFAULT_HEADROOM_BYTES))
                .unwrap_or(0);
            if self.allocated_vmm_bytes() <= self.soft_budget_bytes && live_deficit == 0 {
                return Ok(0);
            }
            for (k, d, _) in self.list_hot_stages() {
                if k == keep_kind && d == keep_digest {
                    continue;
                }
                let rem_deficit = self
                    .backend
                    .as_ref()
                    .map(|b| b.vram_pressure_deficit(DEFAULT_HEADROOM_BYTES))
                    .unwrap_or(0);
                if self.allocated_vmm_bytes() <= self.soft_budget_bytes && rem_deficit == 0 {
                    break;
                }
                freed += self.park_single_stage(&k, &d)?;
            }
            return Ok(freed);
        }

        let est_file_bytes = ckpt_path_hint
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len() as usize)
            .unwrap_or(4 << 30);
        // Reserve estimated model weight + workspace headroom within both `soft_budget_bytes`
        // and live WDDM/hardware physical free VRAM so external desktop/RDP spikes trigger clean LRU parking:
        let needed = est_file_bytes
            .saturating_add(DEFAULT_HEADROOM_BYTES * 3)
            .min(self.soft_budget_bytes);
        for (k, d, _) in self.list_hot_stages() {
            if k == keep_kind && d == keep_digest {
                continue;
            }
            if keep_kind == "minimax_h3" && k == "minimax_h3_fun_control" {
                continue;
            }
            let free_soft = self
                .soft_budget_bytes
                .saturating_sub(self.allocated_vmm_bytes());
            let effective_free = match self.backend.as_ref() {
                Some(b) if b.memory_telemetry().wddm_mode.is_wddm() || b.memory_telemetry().is_integrated => {
                    free_soft.min(b.free_hardware_vram_bytes())
                }
                _ => free_soft,
            };
            if effective_free >= needed {
                break;
            }
            freed += self.park_single_stage(&k, &d)?;
        }
        Ok(freed)
    }

    /// Loads or resumes `unified_diffusion_engines[digest]` using `SharedArchiveRegistry` + budget-aware LRU
    /// residency, with automatic fallback parking if activation scratch exceeds conservative file-size estimation.
    fn ensure_unified_diffusion_loaded(
        &mut self,
        canon: &Path,
        digest: &str,
    ) -> Result<(bool, usize)> {
        let be = self.ensure_backend()?;
        let mut freed = self.park_lru_for_stage("unified_diffusion", digest, Some(canon))?;
        let cache_hit = self.unified_diffusion_engines.contains_key(digest);
        if !cache_hit {
            let st_arc = self.shared_archives.open_or_get(canon, digest)?;
            let model = match load_any_diffusion_model_from_archive(&be, &st_arc) {
                Ok(m) => m,
                Err(_first_err) => {
                    let extra = self.force_park_other_stages("unified_diffusion", digest)?;
                    if extra > 0 {
                        freed += extra;
                        load_any_diffusion_model_from_archive(&be, &st_arc)?
                    } else {
                        return Err(_first_err);
                    }
                }
            };
            self.unified_diffusion_engines.insert(
                digest.to_string(),
                CachedStage {
                    path: canon.to_path_buf(),
                    digest: digest.to_string(),
                    engine: model,
                },
            );
        } else if self
            .unified_diffusion_engines
            .get(digest)
            .map(|s| s.engine.is_parked())
            .unwrap_or(false)
        {
            let resume_res = self
                .unified_diffusion_engines
                .get_mut(digest)
                .unwrap()
                .engine
                .resume_on_gpu(DEFAULT_HEADROOM_BYTES);
            if let Err(first_err) = resume_res {
                let extra = self.force_park_other_stages("unified_diffusion", digest)?;
                if extra > 0 {
                    freed += extra;
                    self.unified_diffusion_engines
                        .get_mut(digest)
                        .unwrap()
                        .engine
                        .resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                } else {
                    return Err(first_err);
                }
            }
        } else if be.vram_pressure_deficit(DEFAULT_HEADROOM_BYTES) > 0 {
            if let Some(st) = self.unified_diffusion_engines.get_mut(digest) {
                freed += st.engine.govern_vram_pressure(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        Ok((cache_hit, freed))
    }

    fn park_all(&mut self) -> Result<usize> {
        self.force_park_other_stages("", "")
    }

    fn set_soft_budget_bytes(&mut self, new_soft_bytes: usize) -> Result<usize> {
        self.soft_budget_bytes = new_soft_bytes.min(self.budget_bytes).max(64 << 20);
        if let Some(ref be) = self.backend {
            be.set_budget_bytes(self.soft_budget_bytes);
        }
        let mut freed = 0usize;
        for (k, d, _) in self.list_hot_stages() {
            if self.allocated_vmm_bytes() <= self.soft_budget_bytes {
                break;
            }
            freed += self.park_single_stage(&k, &d)?;
        }
        Ok(freed)
    }

    fn unload_matching(&mut self, filter_digest: Option<&str>) -> usize {
        let Some(dig) = filter_digest else {
            let count = self.cached_stage_count();
            let _ = self.park_all();
            self.evict_all();
            self.lru_ticks.clear();
            return count;
        };
        let mut removed = 0usize;
        if self.clip_engines.remove(dig).is_some() { removed += 1; }
        if self.t5_engines.remove(dig).is_some() { removed += 1; }
        if self.qwen3vl_engines.remove(dig).is_some() { removed += 1; }
        if self.unet_engines.remove(dig).is_some() { removed += 1; }
        if self.flux_engines.remove(dig).is_some() { removed += 1; }
        if self.nextdit_engines.remove(dig).is_some() { removed += 1; }
        if self.qwen_image_engines.remove(dig).is_some() { removed += 1; }
        if self.wan_engines.remove(dig).is_some() { removed += 1; }
        if self.h3_engines.remove(dig).is_some() { removed += 1; }
        if self.vae2d_engines.remove(dig).is_some() { removed += 1; }
        if self.wan_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.ltx_video_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.ltx_audio_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.ltx_latent_upscaler_engines.remove(dig).is_some() { removed += 1; }
        if self.hunyuan_video_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.seedvr2_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.tae_engines.remove(dig).is_some() { removed += 1; }
        if self.pixel_upscale_engines.remove(dig).is_some() { removed += 1; }
        if self.seedvr2_restorer_engines.remove(dig).is_some() { removed += 1; }
        if self.vision_engines.remove(dig).is_some() { removed += 1; }
        if self.vision_preprocessor_engines.remove(dig).is_some() { removed += 1; }
        if self.oobleck_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.music_dcae_engines.remove(dig).is_some() { removed += 1; }
        if self.trellis2_struct_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.hunyuan3d_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.triposplat_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.h3_fun_control_engines.remove(dig).is_some() { removed += 1; }
        if self.unified_diffusion_engines.remove(dig).is_some() { removed += 1; }
        self.h3_refined_text_cache.retain(|(d, _), _| d != dig);
        self.lru_ticks.retain(|(_, d), _| d != dig);
        removed
    }

    fn cached_stage_count(&self) -> usize {
        self.clip_engines.len()
            + self.t5_engines.len()
            + self.qwen3vl_engines.len()
            + self.unet_engines.len()
            + self.flux_engines.len()
            + self.nextdit_engines.len()
            + self.qwen_image_engines.len()
            + self.wan_engines.len()
            + self.h3_engines.len()
            + self.vae2d_engines.len()
            + self.wan_vae_engines.len()
            + self.ltx_video_vae_engines.len()
            + self.ltx_audio_vae_engines.len()
            + self.ltx_latent_upscaler_engines.len()
            + self.hunyuan_video_vae_engines.len()
            + self.seedvr2_vae_engines.len()
            + self.tae_engines.len()
            + self.pixel_upscale_engines.len()
            + self.seedvr2_restorer_engines.len()
            + self.vision_engines.len()
            + self.vision_preprocessor_engines.len()
            + self.oobleck_vae_engines.len()
            + self.music_dcae_engines.len()
            + self.trellis2_struct_vae_engines.len()
            + self.hunyuan3d_vae_engines.len()
            + self.triposplat_vae_engines.len()
            + self.h3_fun_control_engines.len()
            + self.unified_diffusion_engines.len()
            + self.mgpu_diffusion_engines.len()
    }

    fn affinity_snapshot(&self) -> (BTreeSet<String>, BTreeSet<String>, usize) {
        let mut hot = BTreeSet::new();
        let mut parked = BTreeSet::new();
        let mut record = |d: &String, is_p: bool| {
            if is_p {
                parked.insert(d.clone());
            } else {
                hot.insert(d.clone());
            }
        };
        for (d, s) in &self.clip_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.t5_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.qwen3vl_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.unet_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.flux_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.nextdit_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.qwen_image_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.wan_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.h3_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.vae2d_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.wan_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.ltx_video_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.ltx_audio_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.ltx_latent_upscaler_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.hunyuan_video_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.seedvr2_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.tae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.pixel_upscale_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.seedvr2_restorer_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.vision_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.vision_preprocessor_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.oobleck_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.music_dcae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.hunyuan3d_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.triposplat_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.unified_diffusion_engines { record(d, s.engine.is_parked()); }
        let free_soft = self
            .soft_budget_bytes
            .saturating_sub(self.allocated_vmm_bytes());
        (hot, parked, free_soft)
    }

    fn evict_all(&mut self) {
        self.clip_engines.clear();
        self.t5_engines.clear();
        self.qwen3vl_engines.clear();
        self.unet_engines.clear();
        self.flux_engines.clear();
        self.nextdit_engines.clear();
        self.qwen_image_engines.clear();
        self.wan_engines.clear();
        self.h3_engines.clear();
        self.vae2d_engines.clear();
        self.wan_vae_engines.clear();
        self.ltx_video_vae_engines.clear();
        self.ltx_audio_vae_engines.clear();
        self.ltx_latent_upscaler_engines.clear();
        self.hunyuan_video_vae_engines.clear();
        self.seedvr2_vae_engines.clear();
        self.tae_engines.clear();
        self.pixel_upscale_engines.clear();
        self.seedvr2_restorer_engines.clear();
        self.vision_engines.clear();
        self.vision_preprocessor_engines.clear();
        self.oobleck_vae_engines.clear();
        self.music_dcae_engines.clear();
        self.trellis2_struct_vae_engines.clear();
        self.hunyuan3d_vae_engines.clear();
        self.triposplat_vae_engines.clear();
        self.h3_fun_control_engines.clear();
        self.h3_refined_text_cache.clear();
        self.unified_diffusion_engines.clear();
        self.mgpu_diffusion_engines.clear();
    }

    fn status_json(&self) -> Value {
        let mut stages = Vec::new();
        let push_info =
            |out: &mut Vec<Value>, kind: &str, digest: &str, path: &Path, is_parked: bool, extra: Value| {
                out.push(json!({
                    "kind": kind,
                    "asset_digest": digest,
                    "path": path.display().to_string(),
                    "is_parked": is_parked,
                    "meta": extra,
                }));
            };
        for s in self.clip_engines.values() {
            push_info(&mut stages, "clip", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.t5_engines.values() {
            push_info(&mut stages, "t5", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        let mut total_prefix_entries = 0usize;
        for s in self.qwen3vl_engines.values() {
            let (count, bytes) = s.prefixes.stats();
            total_prefix_entries += count;
            push_info(
                &mut stages,
                "qwen3_vl",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "cached_prefixes": count, "cached_prefix_bytes": bytes }),
            );
        }
        for s in self.unet_engines.values() {
            push_info(&mut stages, "unet", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.flux_engines.values() {
            push_info(&mut stages, "flux", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.nextdit_engines.values() {
            push_info(&mut stages, "nextdit", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.qwen_image_engines.values() {
            push_info(
                &mut stages,
                "qwen_image",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({}),
            );
        }
        for s in self.wan_engines.values() {
            push_info(&mut stages, "wan", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.h3_engines.values() {
            push_info(
                &mut stages,
                "minimax_h3",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({}),
            );
        }
        for s in self.vae2d_engines.values() {
            push_info(&mut stages, "vae_2d", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.wan_vae_engines.values() {
            push_info(&mut stages, "wan_vae", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.ltx_video_vae_engines.values() {
            push_info(&mut stages, "ltx_video_vae", &s.digest, &s.path, s.engine.is_parked(), json!({ "na_diffusion": s.engine.is_na_diffusion_decoder() }));
        }
        for s in self.ltx_audio_vae_engines.values() {
            push_info(&mut stages, "ltx_audio_vae", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.ltx_latent_upscaler_engines.values() {
            push_info(&mut stages, "ltx_latent_upscaler", &s.digest, &s.path, s.engine.is_parked(), json!({ "temporal": s.engine.is_temporal() }));
        }
        for s in self.hunyuan_video_vae_engines.values() {
            push_info(&mut stages, "hunyuan_video_vae", &s.digest, &s.path, s.engine.is_parked(), json!({ "z_channels": s.engine.z_channels(), "spatial_ratio": s.engine.spatial_ratio() }));
        }
        for s in self.seedvr2_vae_engines.values() {
            push_info(&mut stages, "seedvr2_vae", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.tae_engines.values() {
            push_info(&mut stages, "tae", &s.digest, &s.path, s.engine.is_parked(), json!({ "z_channels": s.engine.z_channels(), "spatial_ratio": s.engine.spatial_ratio(), "temporal_ratio": s.engine.temporal_ratio() }));
        }
        for s in self.pixel_upscale_engines.values() {
            push_info(&mut stages, "pixel_upscaler", &s.digest, &s.path, s.engine.is_parked(), json!({ "arch": s.engine.arch().as_str(), "scale": s.engine.scale() }));
        }
        for s in self.seedvr2_restorer_engines.values() {
            push_info(&mut stages, "seedvr2_restorer", &s.digest, &s.path, s.engine.is_parked(), json!({ "is_7b": s.engine.is_7b(), "num_layers": s.engine.num_layers() }));
        }
        for s in self.vision_engines.values() {
            push_info(
                &mut stages,
                "vision",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "arch": s.engine.arch().as_str() }),
            );
        }
        for s in self.vision_preprocessor_engines.values() {
            push_info(
                &mut stages,
                "vision_preprocessor",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "kind": s.engine.kind.as_str() }),
            );
        }
        for s in self.oobleck_vae_engines.values() {
            push_info(
                &mut stages,
                "oobleck_vae",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "sample_rate": s.engine.sample_rate, "hop_length": s.engine.hop_length }),
            );
        }
        for s in self.music_dcae_engines.values() {
            push_info(
                &mut stages,
                "music_dcae",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "sample_rate": s.engine.sample_rate }),
            );
        }
        for s in self.trellis2_struct_vae_engines.values() {
            push_info(&mut stages, "trellis2_struct", &s.digest, &s.path, false, json!({}));
        }
        for s in self.hunyuan3d_vae_engines.values() {
            push_info(&mut stages, "hunyuan3d_vae", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.triposplat_vae_engines.values() {
            push_info(&mut stages, "triposplat_vae", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.h3_fun_control_engines.values() {
            push_info(
                &mut stages,
                "minimax_h3_fun_control",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({}),
            );
        }
        for s in self.unified_diffusion_engines.values() {
            push_info(
                &mut stages,
                "unified_diffusion",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "family": s.engine.family_name() }),
            );
        }
        for s in self.mgpu_diffusion_engines.values() {
            push_info(
                &mut stages,
                "mgpu_diffusion",
                &s.digest,
                &s.path,
                false,
                json!({
                    "family": s.engine.family_kind().as_str(),
                    "world_size": s.engine.world_size(),
                }),
            );
        }

        let host_ram = dinkster_hal::query_host_ram_info();
        let (cuda_init, alloc_vmm, peak_vmm, hw_delta, hw_free, mem_tel) = if let Some(ref be) = self.backend {
            let mt = be.memory_telemetry();
            (
                true,
                be.allocated_vram_bytes(),
                be.peak_vram_bytes(),
                be.hardware_used_delta_bytes(),
                mt.free_hardware_vram_bytes,
                mt,
            )
        } else {
            (false, 0, 0, 0, 0, dinkster_hal::CudaMemoryTelemetry::default())
        };

        let (cudnn_avail, cudnn_ver, sage3_avail) = unsafe {
            (
                dinkster_kernels::dk_has_cudnn_sdpa(),
                dinkster_kernels::dk_cudnn_version(),
                dinkster_kernels::dk_has_sage3_nvfp4(),
            )
        };

        json!({
            "ok": true,
            "device_ordinal": self.device_ordinal,
            "protocol_version": DKSV_VERSION,
            "wire_abi_version": DKSV_VERSION,
            "runtime_version": DK_RUNTIME_VERSION,
            "git_sha": DK_GIT_SHA,
            "pid": std::process::id(),
            "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
            "cuda_initialized": cuda_init,
            "budget_bytes": self.budget_bytes,
            "soft_budget_bytes": self.soft_budget_bytes,
            "baseline_context_vmm_bytes": self.baseline_context_vmm_bytes,
            "allocated_vmm_bytes": alloc_vmm,
            "model_allocated_vmm_bytes": self.model_vmm_bytes(),
            "peak_vmm_bytes": peak_vmm,
            "hardware_vram_delta_bytes": hw_delta,
            "free_hardware_vram_bytes": hw_free,
            "cached_stage_count": stages.len(),
            "qwen3vl_prefix_cache_entries": total_prefix_entries,
            "wddm_and_host_memory": {
                "wddm_mode": mem_tel.wddm_mode.as_str(),
                "is_integrated": mem_tel.is_integrated,
                "is_tcc": mem_tel.is_tcc,
                "local_budget_bytes": mem_tel.local_budget_bytes,
                "local_usage_bytes": mem_tel.local_usage_bytes,
                "nonlocal_budget_bytes": mem_tel.nonlocal_budget_bytes,
                "nonlocal_spill_bytes": mem_tel.nonlocal_spill_bytes,
                "host_total_ram_bytes": host_ram.total_bytes,
                "host_avail_ram_bytes": host_ram.avail_bytes,
                "pinned_host_bytes": host_ram.pinned_used_bytes,
                "pinned_quota_bytes": host_ram.pinned_quota_bytes,
            },
            "attention_capabilities": {
                "cudnn_sdpa": cudnn_avail,
                "cudnn_version": cudnn_ver,
                "sage3_nvfp4": sage3_avail,
                "ck_int8": true,
                "sol_sparse": true,
                "spark_sparse": true,
                "default_policy": dinkster_nn::default_attention_policy().as_str(),
                "supported_policies": [
                    "auto_exact",
                    "builtin_tma_bf16",
                    "builtin_fa2_bf16",
                    "cudnn_bf16",
                    "ck_int8",
                    "sage2_fp8",
                    "sage3_nvfp4",
                    "hybrid_lossless",
                    "sol_sparse",
                    "spark_sparse",
                ],
            },
            "stages": stages,
        })
    }

    fn handle_request(
        &mut self,
        req: &Value,
        payload_bytes: &[u8],
    ) -> Result<(Value, PayloadBuilder, bool)> {
        let t_req = Instant::now();
        let op = req
            .get("op")
            .and_then(|v| v.as_str())
            .context("Missing 'op' string in DKSV request header")?;
        let tensor_descs: Vec<WireTensorDesc> = match req.get("tensors") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone())
                .context("Invalid 'tensors' descriptor array in request header")?,
            _ => Vec::new(),
        };
        let pview = PayloadView::new(&tensor_descs, payload_bytes)?;
        let mut resp_payload = PayloadBuilder::new();

        match op {
            "ping" | "hello" | "health" => {
                let hdr = json!({
                    "ok": true,
                    "op": op,
                    "protocol_version": DKSV_VERSION,
                    "wire_abi_version": DKSV_VERSION,
                    "runtime_version": DK_RUNTIME_VERSION,
                    "git_sha": DK_GIT_SHA,
                    "pid": std::process::id(),
                    "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
                    "cuda_initialized": self.backend.is_some(),
                });
                Ok((hdr, resp_payload, false))
            }
            "status" => Ok((self.status_json(), resp_payload, false)),
            "park_all" => {
                let freed = self.park_all()?;
                let alloc = self
                    .backend
                    .as_ref()
                    .map(|b| b.allocated_vram_bytes())
                    .unwrap_or(0);
                Ok((
                    json!({
                        "ok": true,
                        "op": "park_all",
                        "freed_vmm_bytes": freed,
                        "allocated_vmm_bytes": alloc,
                        "model_allocated_vmm_bytes": self.model_vmm_bytes(),
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ))
            }
            "evict" => {
                let _ = self.park_all();
                self.evict_all();
                let alloc = self
                    .backend
                    .as_ref()
                    .map(|b| b.allocated_vram_bytes())
                    .unwrap_or(0);
                Ok((
                    json!({
                        "ok": true,
                        "op": "evict",
                        "allocated_vmm_bytes": alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ))
            }
            "shutdown" => {
                let _ = self.park_all();
                self.evict_all();
                Ok((
                    json!({
                        "ok": true,
                        "op": "shutdown",
                    }),
                    resp_payload,
                    true,
                ))
            }
            "encode_text" => {
                let hdr = self.handle_encode_text(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "encode_vision" => {
                let hdr = self.handle_encode_vision(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "forward_diffusion" | "denoise_step" => {
                let hdr = self.handle_forward_diffusion(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "diffusion_step" => {
                let hdr = self.handle_diffusion_step(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "diffusion_sample" => {
                let hdr = self.handle_diffusion_sample(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "vae_decode" => {
                let hdr = self.handle_vae_decode(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "vae_encode" => {
                let hdr = self.handle_vae_encode(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "latent_upscale" => {
                let hdr = self.handle_latent_upscale(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "pixel_upscale" => {
                let hdr = self.handle_pixel_upscale(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "seedvr2_restore" => {
                let hdr = self.handle_seedvr2_restore(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "vision_preprocess" => {
                let hdr = self.handle_vision_preprocess(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "swap_adapters" | "attach_or_swap_adapters" => {
                let hdr = self.handle_swap_adapters(req, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "pipeline_prompt_to_image" => {
                let hdr =
                    self.handle_pipeline_prompt_to_image(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            other => bail!("Unknown DKSV daemon op '{other}'"),
        }
    }

    fn resolve_ckpt(req: &Value, field: &str) -> Result<(PathBuf, String)> {
        let raw = req
            .get(field)
            .and_then(|v| v.as_str())
            .with_context(|| format!("Missing required '{field}' path in request header"))?;
        let (canon, digest) = compute_asset_digest(Path::new(raw))?;
        if let Some(exp) = req.get("expected_asset_digest").and_then(|v| v.as_str()) {
            if !exp.is_empty() && exp != digest {
                bail!(
                    "Asset digest mismatch for '{}': expected {exp}, on-disk {digest}",
                    canon.display()
                );
            }
        }
        Ok((canon, digest))
    }

    fn handle_encode_text(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("clip");
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "clip" => {
                let freed = self.park_other_stages("clip", &digest)?;
                let cache_hit = self.clip_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = ClipTextEngine::load(&be, &canon)?;
                    self.clip_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.clip_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }

                let t_exec = Instant::now();
                let out = if let Some((shape, ids)) = pview.optional_u32("token_ids")? {
                    if shape.len() != 2 {
                        bail!("CLIP token_ids expected 2D [B, S], got {:?}", shape);
                    }
                    let st = self.clip_engines.get_mut(&digest).unwrap();
                    st.engine.encode_ids(&ids, shape[0], shape[1])?
                } else {
                    let prompt = req
                        .get("prompt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let pad_with_eos = req
                        .get("pad_with_eos")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let _ = self.ensure_clip_tokenizer()?;
                    let tok = self.clip_tok.as_ref().unwrap();
                    let st = self.clip_engines.get_mut(&digest).unwrap();
                    st.engine.encode_prompt(tok, prompt, pad_with_eos)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let b = out.batch_size;
                let s = out.seq_len;
                let d = out.hidden_size;
                resp_payload.push_f32(
                    "final_hidden",
                    "comfy.CONDITIONING",
                    vec![b, s, d],
                    &out.final_hidden_f32,
                );
                resp_payload.push_f32(
                    "penultimate_hidden",
                    "comfy.CONDITIONING",
                    vec![b, s, d],
                    &out.penultimate_hidden_f32,
                );
                resp_payload.push_f32(
                    "pooled",
                    "comfy.CONDITIONING",
                    vec![b, d],
                    &out.pooled_f32,
                );
                if let Some(ref pp) = out.projected_pooled_f32 {
                    let pd = pp.len() / b.max(1);
                    resp_payload.push_f32(
                        "projected_pooled",
                        "comfy.CONDITIONING",
                        vec![b, pd],
                        pp,
                    );
                }
                Ok(json!({
                    "ok": true,
                    "op": "encode_text",
                    "kind": "clip",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "t5" | "umt5" => {
                let freed = self.park_other_stages("t5", &digest)?;
                let cache_hit = self.t5_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = T5EncoderEngine::open(&be, &canon)?;
                    self.t5_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.t5_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }

                let t_exec = Instant::now();
                let out = if let Some((shape, ids)) = pview.optional_u32("token_ids")? {
                    if shape.len() != 2 {
                        bail!("T5 token_ids expected 2D [B, S], got {:?}", shape);
                    }
                    let st = self.t5_engines.get_mut(&digest).unwrap();
                    st.engine.encode_ids(&ids, shape[0], shape[1])?
                } else {
                    let prompt = req
                        .get("prompt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let has_embedded_spiece = self
                        .t5_engines
                        .get(&digest)
                        .unwrap()
                        .engine
                        .embedded_spiece()
                        .is_some();
                    let min_len = req
                        .get("min_length")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .unwrap_or(if has_embedded_spiece { 512 } else { 256 });
                    let ids: Vec<u32> = if has_embedded_spiece {
                        let st = self.t5_engines.get(&digest).unwrap();
                        let (w, _) = st
                            .engine
                            .embedded_spiece()
                            .unwrap()
                            .tokenize_comfy(prompt, min_len);
                        w.into_iter().map(|(id, _)| id).collect()
                    } else {
                        let tok = self.ensure_t5_tokenizer()?;
                        let (w, _) = tok.tokenize_comfy(prompt, min_len)?;
                        w.into_iter().map(|(id, _)| id).collect()
                    };
                    let seq_len = ids.len();
                    let st = self.t5_engines.get_mut(&digest).unwrap();
                    st.engine.encode_ids(&ids, 1, seq_len)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "hidden_states",
                    "comfy.CONDITIONING",
                    vec![out.batch_size, out.seq_len, out.hidden_size],
                    &out.hidden_states_f32,
                );
                Ok(json!({
                    "ok": true,
                    "op": "encode_text",
                    "kind": kind,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "qwen3_vl" => {
                let freed = self.park_other_stages("qwen3_vl", &digest)?;
                let cache_hit = self.qwen3vl_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = Qwen3VlEncoder::load(&be, &canon)?;
                    self.qwen3vl_engines.insert(
                        digest.clone(),
                        CachedQwen3Vl {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                            prefixes: IdlePrefixes::new(),
                        },
                    );
                } else if let Some(st) = self.qwen3vl_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }

                // Resolve token IDs + modality tags either from explicit payload tensors or prompt strings.
                let (ids, tags, prefix_split_opt): (Vec<i64>, Vec<i64>, Option<usize>) =
                    if let Some((_, p_ids)) = pview.optional_i64("token_ids")? {
                        let p_tags = pview
                            .optional_i64("modality_tags")?
                            .map(|(_, t)| t)
                            .unwrap_or_else(|| vec![0i64; p_ids.len()]);
                        let split = req
                            .get("prefix_token_len")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize);
                        (p_ids, p_tags, split)
                    } else if let Some(prefix_prompt) =
                        req.get("prefix_prompt").and_then(|v| v.as_str())
                    {
                        let suffix_prompt = req
                            .get("prompt")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let full_prompt = format!("{prefix_prompt}{suffix_prompt}");
                        let tok = self.ensure_minimax_tokenizer()?;
                        let (p_ids_only, _) = tok.encode_t2va(prefix_prompt)?;
                        let (full_ids, full_tags) = tok.encode_t2va(&full_prompt)?;
                        // Exact common token prefix length between prefix-only and full prompt
                        let common = full_ids
                            .iter()
                            .zip(p_ids_only.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        let split = if common > 0 && common < full_ids.len() {
                            Some(common)
                        } else {
                            None
                        };
                        (full_ids, full_tags, split)
                    } else {
                        let prompt = req
                            .get("prompt")
                            .and_then(|v| v.as_str())
                            .context("Qwen3-VL encode_text requires 'prompt' or 'token_ids'")?;
                        let tok = self.ensure_minimax_tokenizer()?;
                        let (full_ids, full_tags) = tok.encode_t2va(prompt)?;
                        let split = req
                            .get("prefix_token_len")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize);
                        (full_ids, full_tags, split)
                    };

                if tags.len() != ids.len() {
                    bail!("expected one modality tag per token");
                }
                let st = self.qwen3vl_engines.get_mut(&digest).unwrap();
                let d_model = st.engine.arch().hidden_size;
                let t_exec = Instant::now();
                let mut prefix_cache_hit = false;
                let mut prefix_cached_tokens = 0usize;

                let hidden_states = if let Some(split_at) =
                    prefix_split_opt.filter(|&k| k > 0 && k < ids.len())
                {
                    let pfx_ids = &ids[..split_at];
                    let pfx_tags = &tags[..split_at];
                    let sfx_ids = &ids[split_at..];
                    let sfx_tags = &tags[split_at..];
                    prefix_cached_tokens = split_at;
                    let cached = st.prefixes.take(pfx_ids, pfx_tags);
                    prefix_cache_hit = cached.is_some();
                    let cache = match cached {
                        Some(cache) => cache,
                        None => st.engine.cache_prefix(pfx_ids, pfx_tags)?,
                    };
                    let out = st.engine.encode_with_prefix(&cache, sfx_ids, sfx_tags)?;
                    st.prefixes.insert(cache);
                    out.hidden_states
                } else {
                    st.engine.encode(&ids, &tags)?.hidden_states
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let seq_len = ids.len();
                resp_payload.push_f32(
                    "hidden_states",
                    "comfy.CONDITIONING",
                    vec![seq_len, d_model],
                    &hidden_states,
                );
                resp_payload.push_i64("token_ids", "comfy.CONDITIONING", vec![seq_len], &ids);
                resp_payload.push_i64(
                    "modality_tags",
                    "comfy.CONDITIONING",
                    vec![seq_len],
                    &tags,
                );

                Ok(json!({
                    "ok": true,
                    "op": "encode_text",
                    "kind": "qwen3_vl",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "prefix_cache_hit": prefix_cache_hit,
                    "prefix_cached_tokens": prefix_cached_tokens,
                    "seq_len": seq_len,
                    "hidden_size": d_model,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            other => bail!("Unsupported encode_text kind '{other}'"),
        }
    }

    fn handle_encode_vision(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let freed = self.park_other_stages("vision", &digest)?;
        let cache_hit = self.vision_engines.contains_key(&digest);
        if !cache_hit {
            let eng = VisionEncoderEngine::load(&be, &canon)?;
            self.vision_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.vision_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }

        let mut ipc_scope = CudaIpcScope::new(&be);
        let crop_center = req
            .get("crop_center")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let t_exec = Instant::now();
        let (arch_str, out) = if let Some((pv_shape, pv_f32)) =
            pview.optional_f32_or_ipc("pixel_values", Some((&be, &mut ipc_scope)))?
        {
            if pv_shape.len() != 4 || pv_shape[1] != 3 {
                bail!(
                    "encode_vision 'pixel_values' expected 4D [B, 3, H, W], got {:?}",
                    pv_shape
                );
            }
            let st = self.vision_engines.get_mut(&digest).unwrap();
            let arch = st.engine.arch().as_str();
            let res = st
                .engine
                .encode_preprocessed_nchw_f32(&pv_f32, pv_shape[0])?;
            (arch, res)
        } else {
            let (im_shape, im_f32) =
                pview.require_f32_or_ipc("image", Some((&be, &mut ipc_scope)))?;
            if im_shape.len() != 4 {
                bail!(
                    "encode_vision 'image' expected 4D [B, H, W, C] or [B, C, H, W], got {:?}",
                    im_shape
                );
            }
            let (nhwc, b_i, h_i, w_i, c_i) =
                if im_shape[1] <= 4 && im_shape[2] > 8 && im_shape[3] > 8 {
                    let (b, c, h, w) = (im_shape[0], im_shape[1], im_shape[2], im_shape[3]);
                    let hw = h * w;
                    let mut tr = vec![0.0f32; im_f32.len()];
                    for bi in 0..b {
                        for p in 0..hw {
                            for ci in 0..c {
                                tr[(bi * hw + p) * c + ci] = im_f32[(bi * c + ci) * hw + p];
                            }
                        }
                    }
                    (tr, b, h, w, c)
                } else {
                    (im_f32, im_shape[0], im_shape[1], im_shape[2], im_shape[3])
                };
            let st = self.vision_engines.get_mut(&digest).unwrap();
            let arch = st.engine.arch().as_str();
            let res = st
                .engine
                .encode_rgb_nhwc_f32(&nhwc, b_i, h_i, w_i, c_i, crop_center)?;
            (arch, res)
        };
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        drop(ipc_scope);

        let b = out.batch_size;
        let s = out.seq_len;
        let d = out.hidden_size;
        resp_payload.push_f32(
            "last_hidden_state",
            "comfy.CLIP_VISION_OUTPUT",
            vec![b, s, d],
            &out.last_hidden_state,
        );
        resp_payload.push_f32(
            "penultimate_hidden_states",
            "comfy.CLIP_VISION_OUTPUT",
            vec![b, s, d],
            &out.penultimate_hidden_states,
        );
        let emb_dim = out.image_embeds.len() / b.max(1);
        resp_payload.push_f32(
            "image_embeds",
            "comfy.CLIP_VISION_OUTPUT",
            vec![b, emb_dim],
            &out.image_embeds,
        );
        if let Some([ref low, ref mid, ref high]) = out.uso_hidden_states {
            resp_payload.push_f32("uso_low", "comfy.CLIP_VISION_OUTPUT", vec![b, s, d], low);
            resp_payload.push_f32("uso_mid", "comfy.CLIP_VISION_OUTPUT", vec![b, s, d], mid);
            resp_payload.push_f32("uso_high", "comfy.CLIP_VISION_OUTPUT", vec![b, s, d], high);
        }

        Ok(json!({
            "ok": true,
            "op": "encode_vision",
            "arch": arch_str,
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "batch_size": b,
            "seq_len": s,
            "hidden_size": d,
            "proj_dim": out.proj_dim,
            "has_uso_layers": out.uso_hidden_states.is_some(),
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_forward_diffusion(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .context("Missing 'kind' in forward_diffusion request")?;
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "unet" => {
                let freed = self.park_other_stages("unet", &digest)?;
                let cache_hit = self.unet_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = ConvUNetEngine::load(&be, &canon)?;
                    self.unet_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.unet_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("UNet 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                if ctx_shape.len() != 3 {
                    bail!("UNet 'context' expected 3D [B_ctx, S, D], got {:?}", ctx_shape);
                }
                let (_, ts) = pview.require_f32("timesteps")?;
                let y_opt = pview.optional_f32("y")?.map(|(_, v)| v);
                let t_exec = Instant::now();
                let st = self.unet_engines.get_mut(&digest).unwrap();
                let out = st.engine.forward_host_f32(
                    &x,
                    &ts,
                    &ctx,
                    ctx_shape[0],
                    ctx_shape[1],
                    y_opt.as_deref(),
                    x_shape[0],
                    x_shape[2],
                    x_shape[3],
                )?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "unet",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "qwen_image" => {
                let freed = self.park_other_stages("qwen_image", &digest)?;
                let cache_hit = self.qwen_image_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = QwenImageEngine::load(&be, &canon)?;
                    self.qwen_image_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.qwen_image_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("QwenImage 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let s_txt = if ctx_shape.len() == 3 {
                    ctx_shape[1]
                } else {
                    ctx_shape[0]
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let t_exec = Instant::now();
                let st = self.qwen_image_engines.get_mut(&digest).unwrap();
                let out = st.engine.forward_host_f32(
                    &x,
                    &ts,
                    &ctx,
                    s_txt,
                    x_shape[0],
                    x_shape[2],
                    x_shape[3],
                )?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "qwen_image",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "flux" => {
                let freed = self.park_other_stages("flux", &digest)?;
                let cache_hit = self.flux_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = FluxEngine::load(&be, &canon)?;
                    self.flux_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.flux_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("Flux 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let s_txt = if ctx_shape.len() == 3 {
                    ctx_shape[1]
                } else {
                    ctx_shape[0]
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let guidance = pview.optional_f32("guidance")?.map(|(_, g)| g);
                let y_opt = pview.optional_f32("y")?.map(|(_, y)| y);

                let stream = be.compute_stream();
                let x_bf16: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
                let ctx_bf16: Vec<bf16> = ctx.iter().map(|&v| bf16::from_f32(v)).collect();
                let x_vmm = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
                let ctx_vmm = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
                let out_vmm = VmmAllocation::alloc(&be, x.len() * 4)?;
                x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
                ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;
                let y_vmm = if let Some(ref y) = y_opt {
                    let y_bf16: Vec<bf16> = y.iter().map(|&v| bf16::from_f32(v)).collect();
                    let buf = VmmAllocation::alloc(&be, y_bf16.len() * 2)?;
                    buf.copy_from_host_async(0, bytemuck::cast_slice(&y_bf16), stream)?;
                    Some(buf)
                } else {
                    None
                };

                let t_exec = Instant::now();
                let st = self.flux_engines.get_mut(&digest).unwrap();
                unsafe {
                    st.engine.forward_device(
                        x_vmm.as_ptr(),
                        DType::BF16,
                        &ts,
                        ctx_vmm.as_ptr(),
                        s_txt,
                        y_vmm.as_ref().map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        guidance.as_deref(),
                        out_vmm.ptr_offset(0),
                        DType::F32,
                        x_shape[0],
                        x_shape[2],
                        x_shape[3],
                    )?;
                }
                be.sync_compute()?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let out = out_vmm.download_vec::<f32>(0, x.len())?;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "flux",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "nextdit" => {
                let freed = self.park_other_stages("nextdit", &digest)?;
                let cache_hit = self.nextdit_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = NextDiTEngine::load(&be, &canon)?;
                    self.nextdit_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.nextdit_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("NextDiT 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let (b_ctx, s_cap) = if ctx_shape.len() == 3 {
                    (ctx_shape[0], ctx_shape[1])
                } else {
                    (1, ctx_shape[0])
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let stream = be.compute_stream();
                let x_bf16: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
                let ctx_bf16: Vec<bf16> = ctx.iter().map(|&v| bf16::from_f32(v)).collect();
                let x_vmm = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
                let ctx_vmm = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
                let out_vmm = VmmAllocation::alloc(&be, x.len() * 4)?;
                x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
                ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;

                let t_exec = Instant::now();
                let st = self.nextdit_engines.get_mut(&digest).unwrap();
                unsafe {
                    st.engine.forward_device(
                        x_vmm.as_ptr(),
                        x_shape[0],
                        x_shape[1],
                        x_shape[2],
                        x_shape[3],
                        DType::BF16,
                        &ts,
                        ctx_vmm.as_ptr(),
                        b_ctx,
                        s_cap,
                        out_vmm.ptr_offset(0),
                        DType::F32,
                    )?;
                }
                be.sync_compute()?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let out = out_vmm.download_vec::<f32>(0, x.len())?;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "nextdit",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "wan" | "wan_vace" => {
                let freed = self.park_other_stages("wan", &digest)?;
                let cache_hit = self.wan_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = WanEngine::load(&be, &canon)?;
                    self.wan_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.wan_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 5 {
                    bail!("Wan 'x' expected 5D [B, C, F, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let (b_ctx, s_txt) = if ctx_shape.len() == 3 {
                    (ctx_shape[0], ctx_shape[1])
                } else {
                    (1, ctx_shape[0])
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let t_exec = Instant::now();
                let st = self.wan_engines.get_mut(&digest).unwrap();
                let out_c = st.engine.out_dim();
                let out = if let Some((_, vctx)) = pview.optional_f32("vace_context")? {
                    let vscale = pview
                        .optional_f32("vace_scale")?
                        .map(|(_, s)| s)
                        .unwrap_or_else(|| vec![1.0f32]);
                    st.engine.forward_vace_host_f32(
                        &x,
                        &ts,
                        &ctx,
                        b_ctx,
                        s_txt,
                        &vctx,
                        &vscale,
                        x_shape[0],
                        x_shape[2],
                        x_shape[3],
                        x_shape[4],
                    )?
                } else {
                    st.engine.forward_host_f32(
                        &x,
                        &ts,
                        &ctx,
                        b_ctx,
                        s_txt,
                        x_shape[0],
                        x_shape[2],
                        x_shape[3],
                        x_shape[4],
                    )?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "output",
                    "comfy.LATENT.video",
                    vec![x_shape[0], out_c, x_shape[2], x_shape[3], x_shape[4]],
                    &out,
                );
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": kind,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "minimax_h3" => {
                // Multi-stream `comfy.LATENT.video` + `comfy.LATENT.audio` joint AV / Image DiT velocity evaluation!
                let freed = self.park_other_stages("minimax_h3", &digest)?;
                let attn_cfg = AttentionConfig {
                    dense: DenseAttentionKind::FlashBf16,
                    sol_sparse: None,
                };
                let (v_shape, video_x) = if let Some((d, b)) = pview.find_by_stream("comfy.LATENT.video") {
                    (d.shape.clone(), decode_bytes_to_f32(d, b)?)
                } else {
                    pview.require_f32("video")?
                };
                if v_shape.len() != 4 || v_shape[0] != 24 {
                    bail!(
                        "MiniMax-H3 video stream expected 4D [24, vid_t, lat_h, lat_w], got {:?}",
                        v_shape
                    );
                }
                let (vid_t, lat_h, lat_w) = (v_shape[1], v_shape[2], v_shape[3]);
                let (a_shape, audio_x) = if let Some((d, b)) = pview.find_by_stream("comfy.LATENT.audio") {
                    (d.shape.clone(), decode_bytes_to_f32(d, b)?)
                } else if let Some(pair) = pview.optional_f32("audio")? {
                    pair
                } else {
                    (vec![32, 2, 0], Vec::new())
                };
                if !audio_x.is_empty() && (a_shape.len() != 3 || a_shape[0] != 32 || a_shape[1] != 2) {
                    bail!(
                        "MiniMax-H3 audio stream expected 3D [32, 2, aud_t], got {:?}",
                        a_shape
                    );
                }
                let aud_t = if a_shape.len() == 3 { a_shape[2] } else { 0 };
                let (qh_shape, qwen_hidden) = pview.require_f32("qwen_hidden")?;
                let text_len = qh_shape[0];
                let tags = pview
                    .optional_i64("modality_tags")?
                    .map(|(_, t)| t)
                    .unwrap_or_else(|| vec![0i64; text_len]);
                let sigma = req
                    .get("sigma")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.5) as f32;

                let has_ctrl_req = req
                    .get("control_slots")
                    .and_then(|v| v.as_array())
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
                let h3_headroom = if has_ctrl_req {
                    (2816 << 20).min(self.budget_bytes / 4)
                } else {
                    DEFAULT_HEADROOM_BYTES
                };
                let cache_hit = self.h3_engines.contains_key(&digest);
                if !cache_hit {
                    let est_s = text_len + vid_t * (lat_h / 2).max(1) * (lat_w / 2).max(1) + aud_t + 256;
                    let eng = MiniMaxH3Model::load(
                        &be,
                        &canon,
                        None,
                        1.0,
                        est_s.max(1024),
                        (vid_t * lat_h * lat_w).max(aud_t * 2).max(1024),
                        4,
                        &attn_cfg,
                        None,
                        h3_headroom,
                    )?;
                    self.h3_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.h3_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(h3_headroom)?;
                    }
                }

                let t_exec = Instant::now();
                let mut h3_tables: Vec<ControlScheduleDeviceTable> = Vec::new();
                if let Some(cs_val) = req.get("control_slots") {
                    let mut ipc_scope = CudaIpcScope::new(&be);
                    let parsed_slots =
                        parse_control_slots_from_request(cs_val, pview, &be, &mut ipc_scope)?;
                    let is_uncond = req
                        .get("is_uncond")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let max_sigma = req
                        .get("max_sigma")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32)
                        .unwrap_or(1.0);
                    let percent = req
                        .get("step_percent")
                        .and_then(|v| v.as_f64())
                        .map(|v| (v as f32).clamp(0.0, 1.0))
                        .unwrap_or_else(|| (1.0 - sigma / max_sigma.max(1.0)).clamp(0.0, 1.0));

                    for spec in parsed_slots {
                        let ckpt_p = spec
                            .ckpt_path
                            .as_ref()
                            .context("MiniMax-H3 Fun control_slot requires 'ckpt_path'")?;
                        let hint = spec
                            .hint_f32
                            .as_ref()
                            .context("MiniMax-H3 Fun control_slot requires 'hint' tensor")?;
                        let (c_canon, c_dig) = compute_asset_digest(ckpt_p)?;
                        if !self.h3_fun_control_engines.contains_key(&c_dig) {
                            let avail = be
                                .vram_budget_bytes()
                                .saturating_sub(be.allocated_vram_bytes());
                            let mut parked_h3_for_ctrl = false;
                            if avail < (2688 << 20) {
                                if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                    if !hst.engine.is_parked() {
                                        hst.engine.park_to_host()?;
                                        parked_h3_for_ctrl = true;
                                    }
                                }
                            }
                            let fc_eng = MiniMaxH3FunControlEngine::load(&be, &c_canon)?;
                            self.h3_fun_control_engines.insert(
                                c_dig.clone(),
                                CachedStage {
                                    path: c_canon,
                                    digest: c_dig.clone(),
                                    engine: fc_eng,
                                },
                            );
                            if parked_h3_for_ctrl {
                                if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                    hst.engine.resume_on_gpu(512 << 20)?;
                                }
                            }
                        } else if let Some(cst) = self.h3_fun_control_engines.get_mut(&c_dig) {
                            if cst.engine.is_parked() {
                                let avail = be
                                    .vram_budget_bytes()
                                    .saturating_sub(be.allocated_vram_bytes());
                                let mut parked_h3_for_ctrl = false;
                                if avail < (2688 << 20) {
                                    if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                        if !hst.engine.is_parked() {
                                            hst.engine.park_to_host()?;
                                            parked_h3_for_ctrl = true;
                                        }
                                    }
                                }
                                cst.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                                if parked_h3_for_ctrl {
                                    if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                        hst.engine.resume_on_gpu(512 << 20)?;
                                    }
                                }
                            }
                        }
                        let c_in = match spec.hint_shape.as_slice() {
                            &[c, _, _, _] => c,
                            &[1, c, _, _, _] => c,
                            other => bail!(
                                "MiniMax-H3 Fun control 'hint' expected [C, T, H, W] or [1, C, T, H, W], got {:?}",
                                other
                            ),
                        };
                        let cst = self.h3_fun_control_engines.get_mut(&c_dig).unwrap();
                        let nb = cst.engine.num_blocks().max(1);
                        let t_idx: Vec<usize> = (0..vid_t.max(1)).collect();
                        let (lf2, bw, active) = if is_uncond {
                            let (lf, bw, _) = spec.envelope.evaluate_step_grid(
                                percent,
                                2,
                                vid_t.max(1),
                                &t_idx,
                                nb,
                                None,
                            );
                            let sf = vid_t.max(1);
                            let uc = lf[sf..2 * sf].to_vec();
                            let nz = uc.iter().any(|&v| v.abs() > 1e-8)
                                && bw.iter().any(|&v| v.abs() > 1e-8);
                            (uc, bw, nz)
                        } else {
                            spec.envelope.evaluate_step_grid(
                                percent,
                                1,
                                vid_t.max(1),
                                &t_idx,
                                nb,
                                None,
                            )
                        };
                        if active {
                            cst.engine.prepare_control_latent_host_f32(
                                hint,
                                c_in,
                                vid_t,
                                lat_h,
                                lat_w,
                            )?;
                            cst.engine.set_active_lane_idx(0);
                            let mut tbl = ControlScheduleDeviceTable::new(&be, 64 << 10)?;
                            tbl.set_host_b_lanes(1);
                            tbl.upload(&lf2, &bw, spec.envelope.weight_mask.as_ref())?;
                            h3_tables.push(tbl);
                        }
                    }
                }

                let st = self.h3_engines.get_mut(&digest).unwrap();
                st.engine.clear_control_hooks();
                if !h3_tables.is_empty() {
                    let mut hooks: Vec<*mut dyn MiniMaxH3ControlHook> = Vec::new();
                    let mut ti = 0usize;
                    if let Some(cs_val) = req.get("control_slots").and_then(|v| v.as_array()) {
                        for item in cs_val {
                            if let Some(cp) = item.get("ckpt_path").and_then(|v| v.as_str()) {
                                let (_, c_dig) = compute_asset_digest(Path::new(cp))?;
                                if let Some(cst) = self.h3_fun_control_engines.get_mut(&c_dig) {
                                    if ti < h3_tables.len() {
                                        unsafe {
                                            cst.engine.set_schedule_table(
                                                &h3_tables[ti] as *const ControlScheduleDeviceTable,
                                            );
                                        }
                                        hooks.push(&mut cst.engine as *mut dyn MiniMaxH3ControlHook);
                                        ti += 1;
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        st.engine.set_control_hooks(hooks);
                    }
                }

                let qwen_fp = {
                    let mut h = 0xcbf29ce484222325u64 ^ (qwen_hidden.len() as u64);
                    for &v in &qwen_hidden {
                        for b in v.to_bits().to_le_bytes() {
                            h ^= b as u64;
                            h = h.wrapping_mul(0x100000001b3);
                        }
                    }
                    h
                };
                let cache_key = (digest.clone(), qwen_fp);
                let refined_bf16 = if let Some(cached) = self.h3_refined_text_cache.get(&cache_key) {
                    cached.clone()
                } else {
                    let r = st.engine.refine_text_embeds(&qwen_hidden, text_len)?;
                    if self.h3_refined_text_cache.len() >= 16 {
                        self.h3_refined_text_cache.clear();
                    }
                    self.h3_refined_text_cache.insert(cache_key, r.clone());
                    r
                };
                let st = self.h3_engines.get_mut(&digest).unwrap();
                let cond = H3Conditioning::default();
                let fwd_res = st.engine.forward_raw_velocity(
                    &refined_bf16,
                    &tags,
                    &video_x,
                    &audio_x,
                    vid_t,
                    lat_h,
                    lat_w,
                    aud_t,
                    sigma,
                    &cond,
                    &attn_cfg,
                );
                st.engine.clear_control_hooks();
                drop(h3_tables);
                let (vel_v, vel_a) = fwd_res?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("velocity_video", "comfy.LATENT.video", v_shape, &vel_v);
                if aud_t > 0 && !vel_a.is_empty() {
                    resp_payload.push_f32(
                        "velocity_audio",
                        "comfy.LATENT.audio",
                        vec![32, 2, aud_t],
                        &vel_a,
                    );
                }
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "minimax_h3",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "is_image_model": st.engine.is_image_model(),
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "auto" | "unified" => {
                self.handle_diffusion_step(req, pview, resp_payload, t_req)
            }
            other => bail!("Unsupported forward_diffusion kind '{other}'"),
        }
    }

    /// Model-agnostic single-step diffusion / flow-matching evaluator (`op = "diffusion_step"`).
    ///
    /// Auto-detects any supported checkpoint family (`Flux.1`, `Flux.2`, `Chroma`, `NextDiT`,
    /// `Qwen-Image`, `Wan 2.1/2.2/VACE`, `ConvUNet`) and quantization/archive format (`.safetensors`,
    /// `.ckpt`, `.pt`, `.pth`, `.gguf`, `BF16`, `FP16`, `FP8`, `FP8+SVD`, `MXFP8`, `NVFP4`, `INT8`,
    /// `GGUF Q4/Q5/Q6/Q8`, and heterogeneous `MixedSiblings`), with zero-copy `CUDA IPC` support
    /// on both input `x` and preallocated `"ipc_output"`.
    fn handle_diffusion_step(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let (cache_hit, freed) = self.ensure_unified_diffusion_loaded(&canon, &digest)?;

        let mut ipc_scope = CudaIpcScope::new(&be);
        let mut cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be,
            &mut ipc_scope,
            "context",
            "pooled",
        )?
        .context("Missing required 'context' conditioning tensor in diffusion_step")?;
        if req
            .get("is_uncond")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            cond.is_uncond_lane = true;
        }

        let x_desc = pview
            .find_desc("x")
            .context("Missing required 'x' latent tensor in diffusion_step")?;
        let input_rank = x_desc.shape.len();
        let input_was_5d = input_rank == 5;
        let shape = DiffusionTensorShape::from_dims(&x_desc.shape)?;

        let explicit_ts: Option<Vec<f32>> = if let Some((_, ts_vec)) =
            pview.optional_f32_or_ipc("timesteps", Some((&be, &mut ipc_scope)))?
        {
            Some(ts_vec)
        } else if let Some(arr) = req.get("timesteps").and_then(|v| v.as_array()) {
            let mut v = Vec::with_capacity(arr.len());
            for item in arr {
                v.push(
                    item.as_f64()
                        .context("Non-numeric entry in header 'timesteps'")?
                        as f32,
                );
            }
            Some(v)
        } else {
            None
        };

        let tile_off = (
            req.get("tile_y_patch_offset")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
            req.get("tile_x_patch_offset")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
        );
        let full_hw = match (
            req.get("full_latent_h").and_then(|v| v.as_u64()),
            req.get("full_latent_w").and_then(|v| v.as_u64()),
        ) {
            (Some(fh), Some(fw)) => Some((fh as usize, fw as usize)),
            _ => None,
        };

        let st = self.unified_diffusion_engines.get_mut(&digest).unwrap();
        if req
            .get("clear_adapter_hooks")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            st.engine.clear_adapter_hooks();
        }
        if let Some(hooks_val) = req.get("adapter_hooks") {
            let hooks = parse_adapter_hooks_json(hooks_val)?;
            if hooks.is_empty() {
                st.engine.clear_adapter_hooks();
            } else {
                st.engine.attach_adapter_hooks(hooks)?;
            }
        }
        if let Some(wl_val) = req.get("window_layers") {
            let layers = parse_window_layers_json(wl_val)?;
            if layers.is_empty() {
                st.engine.clear_window_plan();
            } else {
                st.engine.set_window_plan_layers(layers);
            }
        }
        if req
            .get("clear_control_slots")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            st.engine.clear_control_slots();
        }
        if let Some(cs_val) = req.get("control_slots") {
            let slots = parse_control_slots_from_request(cs_val, pview, &be, &mut ipc_scope)?;
            if slots.is_empty() {
                st.engine.clear_control_slots();
            } else {
                st.engine.attach_control_slots(slots)?;
            }
        }

        let family = st.engine.family_kind();
        let out_c = st.engine.out_channels();
        let out_shape = DiffusionTensorShape { c: out_c, ..shape };
        let out_elems = out_shape.numel();

        let sigma_opt = req.get("sigma").and_then(|v| v.as_f64()).map(|v| v as f32);
        let max_sigma = req
            .get("max_sigma")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .or(sigma_opt)
            .unwrap_or(1.0);
        let step_percent_opt = req
            .get("step_percent")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let total_frames_opt = req
            .get("total_frames")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        if let Some(sig) = sigma_opt {
            let _ = st
                .engine
                .update_hook_step_scales(sig, max_sigma, shape.b.max(1), None)?;
        }
        st.engine.update_control_step(
            sigma_opt.unwrap_or(1.0),
            max_sigma,
            step_percent_opt,
            total_frames_opt.or(Some(shape.f.max(1))),
            None,
            (0.0, 1.0),
            (0.0, 1.0),
        )?;

        let (timesteps, unet_cin_scale): (Vec<f32>, Option<f32>) = if let Some(ts) = explicit_ts {
            (ts, None)
        } else {
            let sig = sigma_opt.unwrap_or(1.0);
            match family {
                DiffusionFamilyKind::ConvUNet => {
                    let t = dinkster_models::unified::discrete_eps_sigma_to_timestep(sig);
                    let c_in = 1.0f32 / (sig * sig + 1.0).sqrt();
                    (vec![t; (shape.b * shape.f).max(1)], Some(c_in))
                }
                DiffusionFamilyKind::Wan => {
                    let t = if sig <= 1.0001 { sig * 1000.0 } else { sig };
                    (vec![t; shape.b.max(1)], None)
                }
                _ => (vec![sig; shape.b.max(1)], None),
            }
        };

        let mut tmp_in_vmm: Option<VmmAllocation> = None;
        let mut zero_copy_in = false;
        let (x_ptr, x_dtype) = if x_desc.cuda_ipc_handle_hex.is_some() && unet_cin_scale.is_none() {
            let hex = x_desc.cuda_ipc_handle_hex.as_ref().unwrap();
            let ptr = ipc_scope.open_hex_offset_ptr(hex, x_desc.ipc_offset_bytes)?;
            zero_copy_in = true;
            (ptr as *const std::ffi::c_void, wire_dtype_to_hal(&x_desc.dtype)?)
        } else {
            let (_, mut x_f32) = pview.require_f32_or_ipc("x", Some((&be, &mut ipc_scope)))?;
            if let Some(c_in) = unet_cin_scale {
                for v in &mut x_f32 {
                    *v *= c_in;
                }
            }
            let vmm = VmmAllocation::alloc(&be, (x_f32.len() * 4).max(256))?;
            vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_f32), be.compute_stream())?;
            let ptr = vmm.as_ptr();
            tmp_in_vmm = Some(vmm);
            (ptr, DType::F32)
        };

        let attn_opts = parse_request_attention_options(req)?;
        let req_step_idx = req.get("step_idx").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let req_tot_steps = req
            .get("total_steps")
            .and_then(|v| v.as_u64())
            .unwrap_or(1)
            .max(1) as usize;
        let _attn_step_guard =
            AttentionStepGuard::with_options(attn_opts, req_step_idx, req_tot_steps);
        let ipc_out_desc = pview
            .find_desc("ipc_output")
            .filter(|d| d.cuda_ipc_handle_hex.is_some());
        let mut zero_copy_out = false;
        let t_exec = Instant::now();
        if let Some(odesc) = ipc_out_desc {
            let expected_out: usize = odesc.shape.iter().copied().product();
            if expected_out != out_elems {
                bail!(
                    "ipc_output shape {:?} ({expected_out} elems) != model output shape {:?} ({out_elems} elems)",
                    odesc.shape,
                    out_shape.to_vec_dims_ranked(input_rank)
                );
            }
            let out_dtype = wire_dtype_to_hal(&odesc.dtype)?;
            let out_ptr = ipc_scope.open_hex_offset_ptr(
                odesc.cuda_ipc_handle_hex.as_ref().unwrap(),
                odesc.ipc_offset_bytes,
            )?;
            unsafe {
                st.engine.forward_raw_device(
                    x_ptr,
                    x_dtype,
                    shape,
                    &timesteps,
                    &cond,
                    tile_off,
                    full_hw,
                    out_ptr,
                    out_dtype,
                )?;
            }
            be.sync_compute()?;
            zero_copy_out = true;
        } else {
            let out_vmm = VmmAllocation::alloc(&be, (out_elems * 4).max(256))?;
            unsafe {
                st.engine.forward_raw_device(
                    x_ptr,
                    x_dtype,
                    shape,
                    &timesteps,
                    &cond,
                    tile_off,
                    full_hw,
                    out_vmm.ptr_offset(0),
                    DType::F32,
                )?;
            }
            be.sync_compute()?;
            let out_f32 = out_vmm.download_vec::<f32>(0, out_elems)?;
            let stream_tag = if family.is_video_3d() || input_was_5d {
                "comfy.LATENT.video"
            } else {
                "comfy.LATENT"
            };
            resp_payload.push_f32(
                "output",
                stream_tag,
                out_shape.to_vec_dims_ranked(input_rank),
                &out_f32,
            );
        }
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        let unique_ipc = ipc_scope.unique_open_handles();
        drop(tmp_in_vmm);
        drop(ipc_scope);

        Ok(json!({
            "ok": true,
            "op": "diffusion_step",
            "family": family.as_str(),
            "attention_policy": attn_opts.policy.as_str(),
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "zero_copy_cuda_ipc_in": zero_copy_in,
            "zero_copy_cuda_ipc_out": zero_copy_out,
            "unique_ipc_handles_opened": unique_ipc,
            "output_shape": out_shape.to_vec_dims_ranked(input_rank),
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Model-agnostic multi-step sampling (`op = "diffusion_sample"`) across 1 GPU (`CFGGuider`)
    /// or `2..=8` GPUs (`UniversalMultiGpuEngine` / `DaemonCluster` gang scheduler in `auto`, `guidance`, or `window` mode).
    fn handle_diffusion_sample(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        self.handle_diffusion_sample_with_hooks(req, pview, resp_payload, t_req, None, None)
    }

    fn handle_diffusion_sample_with_hooks(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
        cancel_flag: Option<&AtomicBool>,
        progress_cb: Option<&(dyn Fn(SamplerProgressEvent) -> Result<()> + Send + Sync)>,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let mut ipc_scope = CudaIpcScope::new(&be);

        let pos_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be,
            &mut ipc_scope,
            "context",
            "pooled",
        )?
        .context("Missing required 'context' conditioning tensor in diffusion_sample")?;
        let neg_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be,
            &mut ipc_scope,
            "neg_context",
            "neg_pooled",
        )?;

        let sigmas = resolve_request_sigmas(req, pview, &be, &mut ipc_scope)?;
        let seed_mode = parse_request_seed_mode(req)?;
        let req_seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(0);
        let batch_inds = parse_request_batch_inds(req);

        let (x_dims, mut init_x) = if pview.find_desc("x").is_some() {
            pview.require_f32_or_ipc("x", Some((&be, &mut ipc_scope)))?
        } else if pview.find_desc("latent").is_some() {
            pview.require_f32_or_ipc("latent", Some((&be, &mut ipc_scope)))?
        } else if let Some(sh_arr) = req.get("shape").and_then(|v| v.as_array()) {
            let mut sh = Vec::with_capacity(sh_arr.len());
            for item in sh_arr {
                sh.push(
                    item.as_u64()
                        .context("Non-integer dimension in header 'shape'")?
                        as usize,
                );
            }
            let n = prepare_seed_noise_f32(&sh, req_seed, seed_mode, batch_inds.as_deref())?;
            let s0 = sigmas.first().copied().unwrap_or(1.0);
            (sh, n.into_iter().map(|v| v * s0).collect())
        } else {
            bail!("diffusion_sample requires 'x'/'latent' tensor or header 'shape' + 'seed'");
        };
        if req
            .get("add_noise")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
            && (pview.find_desc("x").is_some() || pview.find_desc("latent").is_some())
        {
            let n = prepare_seed_noise_f32(&x_dims, req_seed, seed_mode, batch_inds.as_deref())?;
            let s0 = sigmas.first().copied().unwrap_or(1.0);
            for (dst, nv) in init_x.iter_mut().zip(n.iter()) {
                *dst += *nv * s0;
            }
        }
        let input_rank = x_dims.len();
        let input_was_5d = input_rank == 5;
        let shape = DiffusionTensorShape::from_dims(&x_dims)?;

        let (aud_shape_opt, init_aud) = if pview.find_desc("audio_x").is_some() {
            let (sh, vec) = pview.require_f32_or_ipc("audio_x", Some((&be, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else if pview.find_desc("audio_latent").is_some() {
            let (sh, vec) =
                pview.require_f32_or_ipc("audio_latent", Some((&be, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else {
            (None, Vec::new())
        };
        let aud_t = parse_secondary_aud_t(req, aud_shape_opt.as_deref());

        let sampler_str = req
            .get("sampler")
            .and_then(|v| v.as_str())
            .unwrap_or("euler");
        let sampler = parse_sampler_kind_str(sampler_str)?;
        let attn_opts = parse_request_attention_options(req)?;
        let (step_cache_opt, cache_shift_override) = parse_request_step_cache(req)?;
        let cfg_scale = req
            .get("cfg")
            .or_else(|| req.get("cfg_scale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let guidance_ext = parse_request_guidance_ext(req)?;
        let window_layers = if let Some(wl) = req.get("window_layers") {
            parse_window_layers_json(wl)?
        } else {
            Vec::new()
        };

        let sde_opt = parse_request_sde_options(req, sampler_str);
        let dm_opt = pview
            .optional_f32_or_ipc("denoise_mask", Some((&be, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let adm_opt = pview
            .optional_f32_or_ipc("audio_denoise_mask", Some((&be, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let orig_clean_opt = pview
            .optional_f32_or_ipc("orig_clean_latent", Some((&be, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let diff_softness = req
            .get("differential_diffusion_softness")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let parsed_control_slots = if let Some(cs_val) = req.get("control_slots") {
            Some(parse_control_slots_from_request(
                cs_val,
                pview,
                &be,
                &mut ipc_scope,
            )?)
        } else {
            None
        };
        let clear_cs = req
            .get("clear_control_slots")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let persist_attachments = req
            .get("persist_attachments")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let had_req_hooks = req.get("adapter_hooks").is_some();
        let had_req_slots = parsed_control_slots.is_some();

        let t_exec = Instant::now();
        let (hit, freed) = self.ensure_unified_diffusion_loaded(&canon, &digest)?;
        let st = self.unified_diffusion_engines.get_mut(&digest).unwrap();
        if req
            .get("clear_adapter_hooks")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            st.engine.clear_adapter_hooks();
        }
        if let Some(hooks_val) = req.get("adapter_hooks") {
            let hooks = parse_adapter_hooks_json(hooks_val)?;
            if hooks.is_empty() {
                st.engine.clear_adapter_hooks();
            } else {
                st.engine.attach_adapter_hooks(hooks)?;
            }
        }
        if clear_cs {
            st.engine.clear_control_slots();
        }
        if let Some(slots) = parsed_control_slots {
            if slots.is_empty() {
                st.engine.clear_control_slots();
            } else {
                st.engine.attach_control_slots(slots)?;
            }
        }
        let fam = st.engine.family_kind();
        let diff_cfg = (diff_softness.is_some() || orig_clean_opt.is_some()).then(|| {
            DifferentialDiffusionConfig {
                softness: diff_softness.unwrap_or(0.0),
                orig_clean_primary: orig_clean_opt.as_deref(),
                orig_clean_secondary: None,
            }
        });
        let guider = CFGGuider {
            cfg_scale,
            secondary_cfg_scale: guidance_ext.secondary_cfg_scale,
            cfg_rescale: guidance_ext.cfg_rescale,
            slg: guidance_ext.slg,
            pag_or_stg: guidance_ext.pag_or_stg,
            modality_guidance: guidance_ext.modality_guidance,
            seed_mode,
            sampler,
            attention_policy: attn_opts.policy,
            attention_options: Some(attn_opts),
            step_cache: step_cache_opt,
            cache_shift_hint: cache_shift_override.unwrap_or(1.0),
            denoise_mask: dm_opt.as_deref(),
            secondary_denoise_mask: adm_opt.as_deref(),
            sde: sde_opt,
            differential_diffusion: diff_cfg,
            cancel_flag,
            progress_cb,
            ..Default::default()
        };
        let mut sample_outcome = sample_diffusion_model_dual_f32(
            st.engine.as_mut(),
            &guider,
            init_x.clone(),
            init_aud.clone(),
            shape,
            aud_t,
            &sigmas,
            &pos_cond,
            neg_cond.as_ref(),
            &window_layers,
        );
        let was_cancelled = cancel_flag
            .map(|f| f.load(std::sync::atomic::Ordering::Relaxed))
            .unwrap_or(false);
        if let Err(ref first_err) = sample_outcome {
            if !was_cancelled && format!("{first_err:#}").contains("VMM alloc") {
                let extra_freed = self.force_park_other_stages("unified_diffusion", &digest)?;
                let demoted = self
                    .unified_diffusion_engines
                    .get_mut(&digest)
                    .unwrap()
                    .engine
                    .govern_vram_pressure(DEFAULT_HEADROOM_BYTES)?;
                if extra_freed > 0 || demoted > 0 {
                    let st_retry = self.unified_diffusion_engines.get_mut(&digest).unwrap();
                    sample_outcome = sample_diffusion_model_dual_f32(
                        st_retry.engine.as_mut(),
                        &guider,
                        init_x,
                        init_aud,
                        shape,
                        aud_t,
                        &sigmas,
                        &pos_cond,
                        neg_cond.as_ref(),
                        &window_layers,
                    );
                }
            }
        }
        let st = self.unified_diffusion_engines.get_mut(&digest).unwrap();
        if !persist_attachments {
            if had_req_hooks {
                st.engine.clear_adapter_hooks();
            }
            if had_req_slots {
                st.engine.clear_control_slots();
            }
        }
        let sample_res = sample_outcome?;
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

        let oc = st.engine.out_channels();
        let out_shape = DiffusionTensorShape { c: oc, ..shape };
        let out_dims = out_shape.to_vec_dims_ranked(input_rank);
        let mut zero_copy_out = false;
        if let Some(odesc) = pview
            .find_desc("ipc_output")
            .filter(|d| d.cuda_ipc_handle_hex.is_some())
        {
            let raw_out = encode_f32_to_wire_bytes(&sample_res.final_video_latent, &odesc.dtype)?;
            let out_ptr = ipc_scope.open_hex_offset_ptr(
                odesc.cuda_ipc_handle_hex.as_ref().unwrap(),
                odesc.ipc_offset_bytes,
            )?;
            unsafe {
                be.h2d_copy_sync(out_ptr, &raw_out)?;
            }
            zero_copy_out = true;
        } else {
            let stream_tag = if fam.is_video_3d() || input_was_5d {
                "comfy.LATENT.video"
            } else {
                "comfy.LATENT"
            };
            resp_payload.push_f32(
                "latent",
                stream_tag,
                out_dims.clone(),
                &sample_res.final_video_latent,
            );
        }
        if !sample_res.final_audio_latent.is_empty() {
            let out_aud_shape = aud_shape_opt.unwrap_or_else(|| {
                if fam == DiffusionFamilyKind::MiniMaxH3 {
                    vec![1, 32, 2, aud_t.max(1)]
                } else {
                    vec![1, 8, aud_t.max(1), 16]
                }
            });
            resp_payload.push_f32(
                "audio_latent",
                "comfy.LATENT.audio",
                out_aud_shape,
                &sample_res.final_audio_latent,
            );
        }
        drop(ipc_scope);

        Ok(json!({
            "ok": true,
            "op": "diffusion_sample",
            "family": fam.as_str(),
            "attention_policy": attn_opts.policy.as_str(),
            "seed_mode": seed_mode.as_str(),
            "asset_digest": digest,
            "device_ordinal": self.device_ordinal,
            "devices_used": [self.device_ordinal],
            "num_gpus": 1,
            "steps": sigmas.len().saturating_sub(1),
            "cache_stats": step_cache_stats_to_json(sample_res.cache_stats.as_ref()),
            "engine_cache_hit": hit,
            "zero_copy_cuda_ipc_out": zero_copy_out,
            "output_shape": out_dims,
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_vae_decode(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("vae_2d");
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "vae_2d" => {
                let freed = self.park_other_stages("vae_2d", &digest)?;
                let cache_hit = self.vae2d_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = AutoencoderKlEngine::load(&be, &canon)?;
                    self.vae2d_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.vae2d_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                if z_shape.len() != 4 {
                    bail!("vae_2d 'latent' expected 4D [N, C, H, W], got {:?}", z_shape);
                }
                let tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);
                let tile_sz = req
                    .get("tile_size")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(64);
                let overlap = req
                    .get("overlap")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(8);
                let t_exec = Instant::now();
                let st = self.vae2d_engines.get_mut(&digest).unwrap();
                let out_c = st.engine.out_channels();
                let sp = st.engine.external_spatial_scale();
                let rgb = if tiled {
                    st.engine.decode_nchw_tiled_f32(
                        &z, z_shape[0], z_shape[2], z_shape[3], tile_sz, tile_sz, overlap,
                    )?
                } else {
                    st.engine
                        .decode_nchw_f32(&z, z_shape[0], z_shape[2], z_shape[3])?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "rgb",
                    "comfy.IMAGE",
                    vec![z_shape[0], out_c, z_shape[2] * sp, z_shape[3] * sp],
                    &rgb,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "vae_2d",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "spatial_scale": sp,
                    "out_channels": out_c,
                    "tiled": tiled,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "wan_vae" | "qwen_image_vae" => {
                let freed = self.park_other_stages("wan_vae", &digest)?;
                let cache_hit = self.wan_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = WanVaeEngine::load(&be, &canon)?;
                    self.wan_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.wan_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let (was_4d, b, t_lat, h_lat, w_lat) = match z_shape.as_slice() {
                    &[b, _, h, w] => (true, b, 1, h, w),
                    &[b, _, t, h, w] => (false, b, t, h, w),
                    other => bail!(
                        "wan_vae 'latent' expected 4D [B, C, H, W] or 5D [B, C, T, H, W], got {:?}",
                        other
                    ),
                };
                let (sp, img_c) = {
                    let e = &self.wan_vae_engines.get(&digest).unwrap().engine;
                    (e.spatial_scale_factor(), e.image_channels())
                };
                let t_vid = if t_lat == 1 { 1 } else { 1 + 4 * t_lat.saturating_sub(1) };
                let h_vid = h_lat * sp;
                let w_vid = w_lat * sp;
                let tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);
                let t_exec = Instant::now();
                let st = self.wan_vae_engines.get_mut(&digest).unwrap();
                let vid = if tiled {
                    let tile_t = req.get("tile_t").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
                    let tile_hw = req.get("tile_size").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
                    let ov_t = req.get("overlap_t").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                    let ov_hw = req.get("overlap").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                    st.engine.decode_tiled_3d_f32(
                        &z, b, t_lat, h_lat, w_lat, tile_t, tile_hw, tile_hw, ov_t, ov_hw, ov_hw,
                    )?
                } else {
                    st.engine.decode_host_f32(&z, b, t_lat, h_lat, w_lat)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                if was_4d {
                    resp_payload.push_f32(
                        "rgb",
                        "comfy.IMAGE",
                        vec![b, img_c, h_vid, w_vid],
                        &vid,
                    );
                } else {
                    resp_payload.push_f32(
                        "video",
                        "comfy.IMAGE",
                        vec![b, img_c, t_vid, h_vid, w_vid],
                        &vid,
                    );
                }
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": kind,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "spatial_scale": sp,
                    "out_channels": img_c,
                    "tiled": tiled,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "ltx_video_vae" => {
                let freed = self.park_other_stages("ltx_video_vae", &digest)?;
                let cache_hit = self.ltx_video_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = LtxVideoVaeEngine::load(&be, &canon)?;
                    self.ltx_video_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.ltx_video_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let (b, t_lat, h_lat, w_lat) = match z_shape.as_slice() {
                    &[b, 128, t, h, w] => (b, t, h, w),
                    &[128, t, h, w] => (1, t, h, w),
                    other => bail!(
                        "ltx_video_vae 'latent' expected [B, 128, T, H, W], got {:?}",
                        other
                    ),
                };
                let tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);
                let t_exec = Instant::now();
                let st = self.ltx_video_vae_engines.get_mut(&digest).unwrap();
                let na_diff = st.engine.is_na_diffusion_decoder();
                let vid = if tiled {
                    let tile_t = req.get("tile_t").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
                    let tile_hw = req.get("tile_size").and_then(|v| v.as_u64()).unwrap_or(16) as usize;
                    let ov_t = req.get("overlap_t").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                    let ov_hw = req.get("overlap").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                    st.engine.decode_tiled_3d_f32(
                        &z, b, t_lat, h_lat, w_lat, tile_t, tile_hw, tile_hw, ov_t, ov_hw, ov_hw,
                    )?
                } else {
                    st.engine.decode_host_f32(&z, b, t_lat, h_lat, w_lat)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let t_vid = 8 * t_lat.saturating_sub(1) + 1;
                resp_payload.push_f32(
                    "video",
                    "comfy.IMAGE",
                    vec![b, 3, t_vid, h_lat * 32, w_lat * 32],
                    &vid,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "ltx_video_vae",
                    "na_diffusion": na_diff,
                    "tiled": tiled,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "ltx_audio_vae" => {
                let freed = self.park_other_stages("ltx_audio_vae", &digest)?;
                let cache_hit = self.ltx_audio_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = LtxAudioVaeEngine::load(&be, &canon)?;
                    self.ltx_audio_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.ltx_audio_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let (b, t_lat, is_packed_bt128, z_norm): (usize, usize, bool, Vec<f32>) =
                    match z_shape.as_slice() {
                        &[b, 8, t, 16] => (b, t, false, z),
                        &[8, t, 16] => (1, t, false, z),
                        &[b, t, 128] => (b, t, true, z),
                        &[t, 128] => (1, t, true, z),
                        &[b, 128, t] => {
                            let mut tr = vec![0.0f32; b * t * 128];
                            for bi in 0..b {
                                for c in 0..128 {
                                    for ti in 0..t {
                                        tr[(bi * t + ti) * 128 + c] = z[(bi * 128 + c) * t + ti];
                                    }
                                }
                            }
                            (b, t, true, tr)
                        }
                        other => bail!(
                            "ltx_audio_vae 'latent' expected [B, 8, T, 16] or [B, T, 128], got {:?}",
                            other
                        ),
                    };
                let output_mel = req
                    .get("output_mel")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let t_exec = Instant::now();
                let st = self.ltx_audio_vae_engines.get_mut(&digest).unwrap();
                if output_mel {
                    let (mel, mel_sh) =
                        st.engine.decode_mel_host_f32(&z_norm, b, t_lat, is_packed_bt128)?;
                    let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                    resp_payload.push_f32("mel", "comfy.AUDIO.mel", mel_sh.to_vec(), &mel);
                    Ok(json!({
                        "ok": true,
                        "op": "vae_decode",
                        "kind": "ltx_audio_vae",
                        "output_mel": true,
                        "asset_digest": digest,
                        "engine_cache_hit": cache_hit,
                        "parked_other_bytes": freed,
                        "allocated_vmm_bytes": be.allocated_vram_bytes(),
                        "exec_ms": exec_ms,
                        "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }))
                } else {
                    let dec =
                        st.engine
                            .decode_waveform_host_f32(&z_norm, b, t_lat, is_packed_bt128)?;
                    let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                    resp_payload.push_f32(
                        "waveform",
                        "comfy.AUDIO",
                        vec![dec.batch, dec.channels, dec.num_samples],
                        &dec.waveform_planar,
                    );
                    Ok(json!({
                        "ok": true,
                        "op": "vae_decode",
                        "kind": "ltx_audio_vae",
                        "sample_rate": dec.sample_rate,
                        "channels": dec.channels,
                        "num_samples": dec.num_samples,
                        "asset_digest": digest,
                        "engine_cache_hit": cache_hit,
                        "parked_other_bytes": freed,
                        "allocated_vmm_bytes": be.allocated_vram_bytes(),
                        "exec_ms": exec_ms,
                        "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }))
                }
            }
            "hunyuan_video_vae" => {
                let freed = self.park_other_stages("hunyuan_video_vae", &digest)?;
                let cache_hit = self.hunyuan_video_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = HunyuanVideoVaeEngine::load(&be, &canon)?;
                    self.hunyuan_video_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.hunyuan_video_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                if z_shape.len() != 5 {
                    bail!(
                        "hunyuan_video_vae 'latent' expected 5D [B, C, T, H, W], got {:?}",
                        z_shape
                    );
                }
                let (b, t_lat, h_lat, w_lat) = (z_shape[0], z_shape[2], z_shape[3], z_shape[4]);
                let tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);
                let t_exec = Instant::now();
                let st = self.hunyuan_video_vae_engines.get_mut(&digest).unwrap();
                let sp = st.engine.spatial_ratio();
                let vid = if tiled {
                    let tile_t = req.get("tile_t").and_then(|v| v.as_u64()).unwrap_or(8) as usize;
                    let tile_hw = req.get("tile_size").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
                    let ov_t = req.get("overlap_t").and_then(|v| v.as_u64()).unwrap_or(2) as usize;
                    let ov_hw = req.get("overlap").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                    st.engine.decode_tiled_3d_f32(
                        &z, b, t_lat, h_lat, w_lat, tile_t, tile_hw, tile_hw, ov_t, ov_hw, ov_hw,
                    )?
                } else {
                    st.engine.decode_host_f32(&z, b, t_lat, h_lat, w_lat)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let t_vid = 4 * t_lat.saturating_sub(1) + 1;
                resp_payload.push_f32(
                    "video",
                    "comfy.IMAGE",
                    vec![b, 3, t_vid, h_lat * sp, w_lat * sp],
                    &vid,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "hunyuan_video_vae",
                    "spatial_scale": sp,
                    "tiled": tiled,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "seedvr2_vae" => {
                let freed = self.park_other_stages("seedvr2_vae", &digest)?;
                let cache_hit = self.seedvr2_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = SeedVr2VaeEngine::load(&be, &canon)?;
                    self.seedvr2_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.seedvr2_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                if z_shape.len() != 5 {
                    bail!(
                        "seedvr2_vae 'latent' expected 5D [B, 16, T, H, W], got {:?}",
                        z_shape
                    );
                }
                let (b, t_lat, h_lat, w_lat) = (z_shape[0], z_shape[2], z_shape[3], z_shape[4]);
                let t_exec = Instant::now();
                let st = self.seedvr2_vae_engines.get_mut(&digest).unwrap();
                let vid = st.engine.decode_host_f32(&z, b, t_lat, h_lat, w_lat)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let t_vid = 4 * t_lat.saturating_sub(1) + 1;
                resp_payload.push_f32(
                    "video",
                    "comfy.IMAGE",
                    vec![b, 3, t_vid, h_lat * 8, w_lat * 8],
                    &vid,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "seedvr2_vae",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "tae" => {
                let freed = self.park_other_stages("tae", &digest)?;
                let cache_hit = self.tae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = TinyAutoEncoderEngine::load(&be, &canon)?;
                    self.tae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.tae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let t_exec = Instant::now();
                let st = self.tae_engines.get_mut(&digest).unwrap();
                let (out_f32, out_shape) = st.engine.decode_f32(&z, &z_shape)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let tname = if out_shape.len() == 5 { "video" } else { "rgb" };
                resp_payload.push_f32(tname, "comfy.IMAGE", out_shape.clone(), &out_f32);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "tae",
                    "output_shape": out_shape,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "minimax_video_vae" => {
                let freed = self.park_all()?;
                let (z_shape, z) = pview.require_f32("latent")?;
                let (t_lat, lat_h, lat_w) = match z_shape.as_slice() {
                    [_, t, h, w] => (*t, *h, *w),
                    [_, _, t, h, w] => (*t, *h, *w),
                    other => bail!(
                        "minimax_video_vae 'latent' expected 4D [C,T,H,W] or 5D [1,C,T,H,W], got {:?}",
                        other
                    ),
                };
                let t_exec = Instant::now();
                let dec = decode_minimax_video_vae(&be, &canon, &z, t_lat, lat_h, lat_w)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("rgb", "comfy.IMAGE", dec.shape.to_vec(), &dec.frames);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "minimax_video_vae",
                    "asset_digest": digest,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "minimax_audio_vae" => {
                let freed = self.park_all()?;
                let (z_shape, z) = pview.require_f32("latent")?;
                let t_aud = match z_shape.as_slice() {
                    [_, _, t] => *t,
                    [_, _, _, t] => *t,
                    other => bail!(
                        "minimax_audio_vae 'latent' expected 3D [C,2,T] or 4D [1,C,2,T], got {:?}",
                        other
                    ),
                };
                let t_exec = Instant::now();
                let dec = decode_minimax_audio_vae(&be, &canon, &z, t_aud)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("waveform", "comfy.AUDIO", dec.shape.to_vec(), &dec.waveform);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "minimax_audio_vae",
                    "asset_digest": digest,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "minimax_image_vae" => {
                let freed = self.park_all()?;
                let (z_shape, z) = pview.require_f32("latent")?;
                let (lat_h, lat_w) = match z_shape.as_slice() {
                    [_, h, w] => (*h, *w),
                    [_, _, h, w] => (*h, *w),
                    other => bail!(
                        "minimax_image_vae 'latent' expected 3D [C,H,W] or 4D [1,C,H,W], got {:?}",
                        other
                    ),
                };
                let t_exec = Instant::now();
                let dec = decode_minimax_image_vae(&be, &canon, &z, lat_h, lat_w)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "rgb",
                    "comfy.IMAGE",
                    dec.shape.to_vec(),
                    &dec.frames,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "minimax_image_vae",
                    "asset_digest": digest,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "oobleck" | "oobleck_vae" | "ace15_vae" | "stable_audio_vae" => {
                let freed = self.park_other_stages("oobleck_vae", &digest)?;
                let cache_hit = self.oobleck_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
                    let eng = AudioOobleckVaeEngine::load_from_archive(Arc::clone(&be), &st_arc)?;
                    self.oobleck_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.oobleck_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let (b, c_lat, t_lat) = match z_shape.as_slice() {
                    &[b, c, t] => (b, c, t),
                    &[c, t] => (1, c, t),
                    &[b, c, 1, t] => (b, c, t),
                    other => bail!("oobleck_vae 'latent' expected [B, 64, T], got {:?}", other),
                };
                let tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);
                let t_exec = Instant::now();
                let st = self.oobleck_vae_engines.get_mut(&digest).unwrap();
                let sr = st.engine.sample_rate;
                let (wav, wav_sh) = if tiled {
                    let tile_t = req.get("tile_t").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
                    let ov_t = req.get("overlap_t").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
                    st.engine.decode_latent_tiled_f32(&z, b, c_lat, t_lat, tile_t, ov_t)?
                } else {
                    st.engine.decode_latent_f32(&z, b, c_lat, t_lat)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("waveform", "comfy.AUDIO", wav_sh.to_vec(), &wav);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "oobleck_vae",
                    "sample_rate": sr,
                    "output_shape": wav_sh,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "music_dcae" | "ace_v1_vae" => {
                let freed = self.park_other_stages("music_dcae", &digest)?;
                let cache_hit = self.music_dcae_engines.contains_key(&digest);
                if !cache_hit {
                    let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
                    let eng = MusicDcaeVocoderEngine::load_from_archive(Arc::clone(&be), &st_arc)?;
                    self.music_dcae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.music_dcae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let (b, c, h, t_lat) = match z_shape.as_slice() {
                    &[b, c, h, t] => (b, c, h, t),
                    &[c, h, t] => (1, c, h, t),
                    other => bail!("music_dcae 'latent' expected [B, 8, 16, T], got {:?}", other),
                };
                let t_exec = Instant::now();
                let st = self.music_dcae_engines.get_mut(&digest).unwrap();
                let sr = st.engine.sample_rate;
                let (wav, wav_sh) = st.engine.decode_latent_f32(&z, b, c, h, t_lat)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("waveform", "comfy.AUDIO", wav_sh.to_vec(), &wav);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "music_dcae",
                    "sample_rate": sr,
                    "output_shape": wav_sh,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "trellis2_struct" | "trellis2_vae" => {
                let cache_hit = self.trellis2_struct_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
                    let eng = Trellis2StructDecoder::load_from_archive(&st_arc)?;
                    self.trellis2_struct_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let (b, r_in) = match z_shape.as_slice() {
                    &[b, 8, rx, ry, rz] if rx == ry && ry == rz => (b, rx),
                    &[b, 8, n] => {
                        let r = (n as f64).cbrt().round() as usize;
                        if r * r * r != n {
                            bail!("trellis2_struct expected cubic N=R^3, got N={n}");
                        }
                        (b, r)
                    }
                    other => bail!(
                        "trellis2_struct 'latent' expected [B, 8, R, R, R] or [B, 8, R^3], got {:?}",
                        other
                    ),
                };
                let t_exec = Instant::now();
                let st = self.trellis2_struct_vae_engines.get(&digest).unwrap();
                let (occ, occ_sh) = st.engine.decode_structure_f32(&z, b, r_in)?;
                let sparse_coords = Trellis2StructDecoder::extract_sparse_coords(&occ, occ_sh);
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("occupancy", "comfy.VOXEL", occ_sh.to_vec(), &occ);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "trellis2_struct",
                    "output_shape": occ_sh,
                    "active_voxels": sparse_coords.len(),
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "hunyuan3d_vae" | "shape_vae" => {
                let freed = self.park_other_stages("hunyuan3d_vae", &digest)?;
                let cache_hit = self.hunyuan3d_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
                    let eng = Hunyuan3DShapeVaeDecoder::load_from_archive(Arc::clone(&be), &st_arc)?;
                    self.hunyuan3d_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.hunyuan3d_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let (b, n_lat) = match z_shape.as_slice() {
                    &[b, 64, n] => (b, n),
                    &[64, n] => (1, n),
                    &[b, 64, 1, n] => (b, n),
                    other => bail!("hunyuan3d_vae 'latent' expected [B, 64, N], got {:?}", other),
                };
                let octree_res = req
                    .get("octree_resolution")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(16) as usize;
                let bounds = req.get("bounds").and_then(|v| v.as_f64()).unwrap_or(1.01) as f32;
                let t_exec = Instant::now();
                let st = self.hunyuan3d_vae_engines.get_mut(&digest).unwrap();
                let (vol, vol_sh) = st.engine.decode_volume_f32(&z, b, n_lat, octree_res, bounds)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("volume", "comfy.VOXEL", vol_sh.to_vec(), &vol);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "hunyuan3d_vae",
                    "output_shape": vol_sh,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "triposplat_vae" => {
                let freed = self.park_other_stages("triposplat_vae", &digest)?;
                let cache_hit = self.triposplat_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
                    let eng =
                        TripoSplatGaussianDecoder::load_from_archive(Arc::clone(&be), &st_arc)?;
                    self.triposplat_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.triposplat_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                let n_cond = match z_shape.as_slice() {
                    &[1, 16, n] | &[16, n] => n,
                    other => bail!("triposplat_vae 'latent' expected [1, 16, N], got {:?}", other),
                };
                let num_points = req
                    .get("num_points")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(256) as usize;
                let octree_levels = req
                    .get("octree_levels")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(6) as usize;
                let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
                let t_exec = Instant::now();
                let st = self.triposplat_vae_engines.get_mut(&digest).unwrap();
                let (gs, gs_sh) =
                    st.engine
                        .decode_gaussians_f32(&z, n_cond, num_points, octree_levels, seed)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("gaussians", "comfy.3DGS", gs_sh.to_vec(), &gs);
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "triposplat_vae",
                    "output_shape": gs_sh,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            other => bail!("Unsupported vae_decode kind '{other}'"),
        }
    }

    fn handle_vae_encode(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("vae_2d");
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "vae_2d" => {
                let freed = self.park_other_stages("vae_2d", &digest)?;
                let cache_hit = self.vae2d_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = AutoencoderKlEngine::load(&be, &canon)?;
                    self.vae2d_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.vae2d_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (img_shape, img) = pview.require_f32("image")?;
                if img_shape.len() != 4 {
                    bail!("vae_2d 'image' expected 4D [N, C, H, W], got {:?}", img_shape);
                }
                let tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);
                let tile_px = req
                    .get("tile_size")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(512);
                let overlap_px = req
                    .get("overlap")
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(64);
                let t_exec = Instant::now();
                let st = self.vae2d_engines.get_mut(&digest).unwrap();
                let z_c = st.engine.external_z_channels();
                let sp = st.engine.external_spatial_scale();
                let apply_bn = st.engine.has_patchified_bn();
                let lat = if tiled {
                    st.engine.encode_nchw_tiled_f32(
                        &img,
                        img_shape[0],
                        img_shape[2],
                        img_shape[3],
                        tile_px,
                        tile_px,
                        overlap_px,
                        apply_bn,
                    )?
                } else {
                    st.engine.encode_nchw_external_f32(
                        &img,
                        img_shape[0],
                        img_shape[2],
                        img_shape[3],
                    )?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "latent",
                    "comfy.LATENT",
                    vec![img_shape[0], z_c, img_shape[2] / sp, img_shape[3] / sp],
                    &lat,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "vae_2d",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "spatial_scale": sp,
                    "z_channels": z_c,
                    "tiled": tiled,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "wan_vae" | "qwen_image_vae" => {
                let freed = self.park_other_stages("wan_vae", &digest)?;
                let cache_hit = self.wan_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = WanVaeEngine::load(&be, &canon)?;
                    self.wan_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.wan_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let tname = if pview.find_desc("video").is_some() {
                    "video"
                } else {
                    "image"
                };
                let (vid_shape, vid) = pview.require_f32(tname)?;
                let (was_4d, b, t_vid, h_vid, w_vid) = match vid_shape.as_slice() {
                    &[b, _, h, w] => (true, b, 1, h, w),
                    &[b, _, t, h, w] => (false, b, t, h, w),
                    other => bail!(
                        "wan_vae '{}' expected 4D [B, C, H, W] or 5D [B, C, T, H, W], got {:?}",
                        tname,
                        other
                    ),
                };
                let (z_dim, sp) = {
                    let e = &self.wan_vae_engines.get(&digest).unwrap().engine;
                    (e.z_dim(), e.spatial_scale_factor())
                };
                let t_lat = 1 + (t_vid.saturating_sub(1)) / 4;
                let h_lat = h_vid / sp;
                let w_lat = w_vid / sp;
                let tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);
                let t_exec = Instant::now();
                let st = self.wan_vae_engines.get_mut(&digest).unwrap();
                let lat = if tiled {
                    let tile_t = req.get("tile_t").and_then(|v| v.as_u64()).unwrap_or(21) as usize;
                    let tile_px = req.get("tile_size").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
                    let ov_t = req.get("overlap_t").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
                    let ov_px = req.get("overlap").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
                    st.engine.encode_tiled_3d_f32(
                        &vid, b, t_vid, h_vid, w_vid, tile_t, tile_px, tile_px, ov_t, ov_px, ov_px,
                    )?
                } else {
                    st.engine.encode_host_f32(&vid, b, t_vid, h_vid, w_vid)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let out_dims = if was_4d {
                    vec![b, z_dim, h_lat, w_lat]
                } else {
                    vec![b, z_dim, t_lat, h_lat, w_lat]
                };
                resp_payload.push_f32(
                    "latent",
                    if was_4d { "comfy.LATENT" } else { "comfy.LATENT.video" },
                    out_dims,
                    &lat,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": kind,
                    "spatial_scale": sp,
                    "z_channels": z_dim,
                    "tiled": tiled,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "ltx_video_vae" => {
                let freed = self.park_other_stages("ltx_video_vae", &digest)?;
                let cache_hit = self.ltx_video_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = LtxVideoVaeEngine::load(&be, &canon)?;
                    self.ltx_video_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.ltx_video_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let tname = if pview.find_desc("video").is_some() { "video" } else { "image" };
                let (vid_shape, vid) = pview.require_f32(tname)?;
                if vid_shape.len() != 5 {
                    bail!("ltx_video_vae 'video' expected 5D [B, 3, T, H, W], got {:?}", vid_shape);
                }
                let (b, t_px, h_px, w_px) = (vid_shape[0], vid_shape[2], vid_shape[3], vid_shape[4]);
                let t_exec = Instant::now();
                let st = self.ltx_video_vae_engines.get_mut(&digest).unwrap();
                let lat = st.engine.encode_host_f32(&vid, b, t_px, h_px, w_px)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let t_lat = 1 + t_px.saturating_sub(1) / 8;
                resp_payload.push_f32(
                    "latent",
                    "comfy.LATENT.video",
                    vec![b, 128, t_lat, h_px / 32, w_px / 32],
                    &lat,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "ltx_video_vae",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "ltx_audio_vae" => {
                let freed = self.park_other_stages("ltx_audio_vae", &digest)?;
                let cache_hit = self.ltx_audio_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = LtxAudioVaeEngine::load(&be, &canon)?;
                    self.ltx_audio_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.ltx_audio_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let tname = if pview.find_desc("mel").is_some() { "mel" } else { "image" };
                let (m_shape, mel) = pview.require_f32(tname)?;
                if m_shape.len() != 4 || m_shape[1] != 2 || m_shape[3] != 64 {
                    bail!(
                        "ltx_audio_vae 'mel' expected 4D [B, 2, T_mel, 64], got {:?}",
                        m_shape
                    );
                }
                let t_exec = Instant::now();
                let st = self.ltx_audio_vae_engines.get_mut(&digest).unwrap();
                let (lat, out_sh) = st.engine.encode_mel_host_f32(&mel, m_shape[0], m_shape[2])?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("latent", "comfy.LATENT.audio", out_sh.to_vec(), &lat);
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "ltx_audio_vae",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "hunyuan_video_vae" => {
                let freed = self.park_other_stages("hunyuan_video_vae", &digest)?;
                let cache_hit = self.hunyuan_video_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = HunyuanVideoVaeEngine::load(&be, &canon)?;
                    self.hunyuan_video_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.hunyuan_video_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let tname = if pview.find_desc("video").is_some() { "video" } else { "image" };
                let (vid_shape, vid) = pview.require_f32(tname)?;
                if vid_shape.len() != 5 {
                    bail!(
                        "hunyuan_video_vae 'video' expected 5D [B, 3, T, H, W], got {:?}",
                        vid_shape
                    );
                }
                let (b, t_px, h_px, w_px) = (vid_shape[0], vid_shape[2], vid_shape[3], vid_shape[4]);
                let t_exec = Instant::now();
                let st = self.hunyuan_video_vae_engines.get_mut(&digest).unwrap();
                let sp = st.engine.spatial_ratio();
                let z_c = st.engine.z_channels();
                let lat = st.engine.encode_host_f32(&vid, b, t_px, h_px, w_px)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let t_lat = 1 + t_px.saturating_sub(1) / 4;
                resp_payload.push_f32(
                    "latent",
                    "comfy.LATENT.video",
                    vec![b, z_c, t_lat, h_px / sp, w_px / sp],
                    &lat,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "hunyuan_video_vae",
                    "spatial_scale": sp,
                    "z_channels": z_c,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "seedvr2_vae" => {
                let freed = self.park_other_stages("seedvr2_vae", &digest)?;
                let cache_hit = self.seedvr2_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = SeedVr2VaeEngine::load(&be, &canon)?;
                    self.seedvr2_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.seedvr2_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let tname = if pview.find_desc("video").is_some() { "video" } else { "image" };
                let (vid_shape, vid) = pview.require_f32(tname)?;
                if vid_shape.len() != 5 {
                    bail!(
                        "seedvr2_vae 'video' expected 5D [B, 3, T, H, W], got {:?}",
                        vid_shape
                    );
                }
                let (b, t_px, h_px, w_px) = (vid_shape[0], vid_shape[2], vid_shape[3], vid_shape[4]);
                let t_exec = Instant::now();
                let st = self.seedvr2_vae_engines.get_mut(&digest).unwrap();
                let lat = st.engine.encode_host_f32(&vid, b, t_px, h_px, w_px)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let t_lat = 1 + t_px.saturating_sub(1) / 4;
                resp_payload.push_f32(
                    "latent",
                    "comfy.LATENT.video",
                    vec![b, 16, t_lat, h_px / 8, w_px / 8],
                    &lat,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "seedvr2_vae",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "tae" => {
                let freed = self.park_other_stages("tae", &digest)?;
                let cache_hit = self.tae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = TinyAutoEncoderEngine::load(&be, &canon)?;
                    self.tae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.tae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (img_shape, img) = pview.require_f32("image")?;
                if img_shape.len() != 4 {
                    bail!("tae 'image' expected 4D [B, 3, H, W], got {:?}", img_shape);
                }
                let t_exec = Instant::now();
                let st = self.tae_engines.get_mut(&digest).unwrap();
                let (lat, out_sh) =
                    st.engine
                        .encode_2d_nchw_01(&img, img_shape[0], img_shape[2], img_shape[3])?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("latent", "comfy.LATENT", out_sh.clone(), &lat);
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "tae",
                    "output_shape": out_sh,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "oobleck" | "oobleck_vae" | "ace15_vae" | "stable_audio_vae" => {
                let freed = self.park_other_stages("oobleck_vae", &digest)?;
                let cache_hit = self.oobleck_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
                    let eng = AudioOobleckVaeEngine::load_from_archive(Arc::clone(&be), &st_arc)?;
                    self.oobleck_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.oobleck_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let tname = if pview.find_desc("waveform").is_some() {
                    "waveform"
                } else {
                    "audio"
                };
                let (w_shape, wav) = pview.require_f32(tname)?;
                let (b, ch, samples) = match w_shape.as_slice() {
                    &[b, c, s] => (b, c, s),
                    &[c, s] => (1, c, s),
                    other => bail!("oobleck_vae '{}' expected [B, 2, samples], got {:?}", tname, other),
                };
                let t_exec = Instant::now();
                let st = self.oobleck_vae_engines.get_mut(&digest).unwrap();
                let (lat, out_sh) = st.engine.encode_audio_f32(&wav, b, ch, samples)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("latent", "comfy.LATENT.audio", out_sh.to_vec(), &lat);
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "oobleck_vae",
                    "output_shape": out_sh,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "music_dcae" | "ace_v1_vae" => {
                let freed = self.park_other_stages("music_dcae", &digest)?;
                let cache_hit = self.music_dcae_engines.contains_key(&digest);
                if !cache_hit {
                    let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
                    let eng = MusicDcaeVocoderEngine::load_from_archive(Arc::clone(&be), &st_arc)?;
                    self.music_dcae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.music_dcae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let tname = if pview.find_desc("mel").is_some() {
                    "mel"
                } else {
                    "image"
                };
                let (m_shape, mel) = pview.require_f32(tname)?;
                if m_shape.len() != 4 {
                    bail!("music_dcae 'mel' expected 4D [B, 2, 128, T], got {:?}", m_shape);
                }
                let t_exec = Instant::now();
                let st = self.music_dcae_engines.get_mut(&digest).unwrap();
                let (lat, out_sh) =
                    st.engine
                        .encode_mel_f32(&mel, m_shape[0], m_shape[1], m_shape[2], m_shape[3])?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("latent", "comfy.LATENT.audio", out_sh.to_vec(), &lat);
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "music_dcae",
                    "output_shape": out_sh,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            other => bail!("Unsupported vae_encode kind '{other}'"),
        }
    }

    fn handle_latent_upscale(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let mut freed = self.park_other_stages("ltx_latent_upscaler", &digest)?;
        let cache_hit = self.ltx_latent_upscaler_engines.contains_key(&digest);
        if !cache_hit {
            let eng = LtxLatentUpscalerEngine::load(&be, &canon)?;
            self.ltx_latent_upscaler_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.ltx_latent_upscaler_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }

        let stats_pair: Option<([f32; 128], [f32; 128])> =
            if req.get("vae_ckpt_path").and_then(|v| v.as_str()).is_some() {
                let (v_canon, v_dig) = Self::resolve_ckpt(req, "vae_ckpt_path")?;
                if !self.ltx_video_vae_engines.contains_key(&v_dig) {
                    freed += self.park_other_stages("ltx_video_vae", &v_dig)?;
                    let veng = LtxVideoVaeEngine::load(&be, &v_canon)?;
                    self.ltx_video_vae_engines.insert(
                        v_dig.clone(),
                        CachedStage {
                            path: v_canon,
                            digest: v_dig.clone(),
                            engine: veng,
                        },
                    );
                }
                let vst = self.ltx_video_vae_engines.get(&v_dig).unwrap();
                Some((*vst.engine.latent_mean(), *vst.engine.latent_std()))
            } else {
                None
            };
        if let Some(st) = self.ltx_latent_upscaler_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }

        let (z_shape, z) = pview.require_f32("latent")?;
        let (b, f_in, h_in, w_in) = match z_shape.as_slice() {
            &[b, 128, f, h, w] => (b, f, h, w),
            &[128, f, h, w] => (1, f, h, w),
            other => bail!(
                "latent_upscale 'latent' expected [B, 128, F, H, W], got {:?}",
                other
            ),
        };
        let t_exec = Instant::now();
        let st = self.ltx_latent_upscaler_engines.get_mut(&digest).unwrap();
        let is_temporal = st.engine.is_temporal();
        let stats_ref = stats_pair.as_ref().map(|(m, s)| (m, s));
        let (out, out_sh) = st
            .engine
            .upscale_host_f32(&z, b, f_in, h_in, w_in, stats_ref)?;
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        resp_payload.push_f32("latent", "comfy.LATENT.video", out_sh.to_vec(), &out);
        Ok(json!({
            "ok": true,
            "op": "latent_upscale",
            "temporal": is_temporal,
            "output_shape": out_sh,
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_pixel_upscale(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let freed = self.park_other_stages("pixel_upscaler", &digest)?;
        let cache_hit = self.pixel_upscale_engines.contains_key(&digest);
        if !cache_hit {
            let eng = PixelUpscaleEngine::load(&be, &canon)?;
            self.pixel_upscale_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.pixel_upscale_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        let (im_shape, im_f32) = pview.require_f32("image")?;
        if im_shape.len() != 4 {
            bail!(
                "pixel_upscale 'image' expected 4D [B, C, H, W] or [B, H, W, C], got {:?}",
                im_shape
            );
        }
        let in_c = self
            .pixel_upscale_engines
            .get(&digest)
            .unwrap()
            .engine
            .in_channels();
        let is_nhwc = req
            .get("layout")
            .and_then(|v| v.as_str())
            .map(|s| s.eq_ignore_ascii_case("nhwc"))
            .unwrap_or_else(|| im_shape[3] == in_c && im_shape[1] != in_c);
        let (nchw, b, h, w) = if is_nhwc {
            let (b, h, w, c) = (im_shape[0], im_shape[1], im_shape[2], im_shape[3]);
            if c != in_c {
                bail!("pixel_upscale expected {in_c} channels, got {c}");
            }
            let hw = h * w;
            let mut tr = vec![0.0f32; im_f32.len()];
            for bi in 0..b {
                for p in 0..hw {
                    for ci in 0..c {
                        tr[(bi * c + ci) * hw + p] = im_f32[(bi * hw + p) * c + ci];
                    }
                }
            }
            (tr, b, h, w)
        } else {
            if im_shape[1] != in_c {
                bail!(
                    "pixel_upscale expected {in_c} input channels, got shape {:?}",
                    im_shape
                );
            }
            (im_f32, im_shape[0], im_shape[2], im_shape[3])
        };

        let tile_sz = req
            .get("tile_size")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let overlap = req
            .get("overlap")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        let force_tiled = req.get("tiled").and_then(|v| v.as_bool()).unwrap_or(false);

        let t_exec = Instant::now();
        let st = self.pixel_upscale_engines.get_mut(&digest).unwrap();
        let arch_str = st.engine.arch().as_str();
        let scale = st.engine.scale();
        let (out_nchw, out_sh) =
            st.engine
                .upscale_nchw_01(&nchw, b, h, w, tile_sz, overlap, force_tiled)?;
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        if is_nhwc {
            let (ob, oc, oh, ow) = (out_sh[0], out_sh[1], out_sh[2], out_sh[3]);
            let ohw = oh * ow;
            let mut nhwc_out = vec![0.0f32; out_nchw.len()];
            for bi in 0..ob {
                for p in 0..ohw {
                    for ci in 0..oc {
                        nhwc_out[(bi * ohw + p) * oc + ci] = out_nchw[(bi * oc + ci) * ohw + p];
                    }
                }
            }
            resp_payload.push_f32("image", "comfy.IMAGE", vec![ob, oh, ow, oc], &nhwc_out);
        } else {
            resp_payload.push_f32("image", "comfy.IMAGE", out_sh.clone(), &out_nchw);
        }
        Ok(json!({
            "ok": true,
            "op": "pixel_upscale",
            "arch": arch_str,
            "scale": scale,
            "output_shape": out_sh,
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_seedvr2_restore(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (dit_canon, dit_digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let (vae_canon, vae_digest) = Self::resolve_ckpt(req, "vae_ckpt_path")?;
        let be = self.ensure_backend()?;
        let mut freed = self.park_other_stages("seedvr2_restorer", &dit_digest)?;

        let dit_hit = self.seedvr2_restorer_engines.contains_key(&dit_digest);
        if !dit_hit {
            let eng = SeedVr2RestorerEngine::load(&be, &dit_canon)?;
            self.seedvr2_restorer_engines.insert(
                dit_digest.clone(),
                CachedStage {
                    path: dit_canon,
                    digest: dit_digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.seedvr2_restorer_engines.get_mut(&dit_digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }

        let vae_hit = self.seedvr2_vae_engines.contains_key(&vae_digest);
        if !vae_hit {
            let veng = SeedVr2VaeEngine::load(&be, &vae_canon)?;
            self.seedvr2_vae_engines.insert(
                vae_digest.clone(),
                CachedStage {
                    path: vae_canon,
                    digest: vae_digest.clone(),
                    engine: veng,
                },
            );
        } else if let Some(vst) = self.seedvr2_vae_engines.get_mut(&vae_digest) {
            if vst.engine.is_parked() {
                if let Err(_e) = vst.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES) {
                    freed += self.force_park_other_stages("seedvr2_restorer", &dit_digest)?;
                    self.seedvr2_vae_engines
                        .get_mut(&vae_digest)
                        .unwrap()
                        .engine
                        .resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                }
            }
        }

        let tname = if pview.find_desc("video").is_some() {
            "video"
        } else {
            "image"
        };
        let (in_shape, in_vid) = pview.require_f32(tname)?;
        let (was_4d, t_vid, in_h, in_w) = match in_shape.as_slice() {
            &[1, 3, h, w] | &[3, h, w] => (true, 1, h, w),
            &[1, 3, t, h, w] => (false, t, h, w),
            other => bail!(
                "seedvr2_restore expected [1, 3, T, H, W] or [1, 3, H, W] in [0, 1], got {:?}",
                other
            ),
        };
        let scale = req.get("scale").and_then(|v| v.as_f64()).unwrap_or(2.0);
        let out_h = req
            .get("out_height")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| ((in_h as f64) * scale).round() as usize);
        let out_w = req
            .get("out_width")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| ((in_w as f64) * scale).round() as usize);
        let steps = req.get("steps").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
        let cfg = req.get("cfg").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
        let seed_mode = parse_request_seed_mode(req)?;
        let color_fix = SeedVr2ColorFixMode::from_name(
            req.get("color_fix")
                .and_then(|v| v.as_str())
                .unwrap_or("wavelet"),
        )?;

        let t_exec = Instant::now();
        let dit_st = self.seedvr2_restorer_engines.get_mut(&dit_digest).unwrap();
        let vae_st = self.seedvr2_vae_engines.get_mut(&vae_digest).unwrap();
        let is_7b = dit_st.engine.is_7b();
        let (restored, out_sh) = dit_st.engine.restore_video_01(
            &mut vae_st.engine,
            &in_vid,
            t_vid,
            in_h,
            in_w,
            out_h,
            out_w,
            steps,
            cfg,
            seed,
            seed_mode,
            color_fix,
        )?;
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        if was_4d {
            resp_payload.push_f32(
                "image",
                "comfy.IMAGE",
                vec![1, 3, out_sh[3], out_sh[4]],
                &restored,
            );
        } else {
            resp_payload.push_f32("video", "comfy.IMAGE", out_sh.to_vec(), &restored);
        }
        Ok(json!({
            "ok": true,
            "op": "seedvr2_restore",
            "is_7b": is_7b,
            "seed_mode": seed_mode.as_str(),
            "output_shape": out_sh,
            "asset_digest": dit_digest,
            "vae_asset_digest": vae_digest,
            "engine_cache_hit": dit_hit && vae_hit,
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_vision_preprocess(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let mut freed = self.park_lru_for_stage("vision_preprocessor", &digest, Some(&canon))?;
        let cache_hit = self.vision_preprocessor_engines.contains_key(&digest);
        if !cache_hit {
            let st_arc = self.shared_archives.open_or_get(&canon, &digest)?;
            let eng = match VisionPreprocessorEngine::from_archive(&be, &st_arc) {
                Ok(e) => e,
                Err(_first_err) => {
                    let extra = self.force_park_other_stages("vision_preprocessor", &digest)?;
                    if extra > 0 {
                        freed += extra;
                        VisionPreprocessorEngine::from_archive(&be, &st_arc)?
                    } else {
                        return Err(_first_err);
                    }
                }
            };
            self.vision_preprocessor_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.vision_preprocessor_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }

        let (img_shape, img) = pview.require_f32("image")?;
        let target_size = req
            .get("target_size")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;
        let score_threshold = req
            .get("score_threshold")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let mut point_prompts_norm = Vec::new();
        if let Some(arr) = req.get("point_prompts").and_then(|v| v.as_array()) {
            for pt in arr {
                if let Some(pa) = pt.as_array() {
                    if pa.len() >= 2 {
                        let px = pa[0].as_f64().unwrap_or(0.5) as f32;
                        let py = pa[1].as_f64().unwrap_or(0.5) as f32;
                        point_prompts_norm.push([px, py]);
                    }
                }
            }
        }
        let box_prompt_norm = req.get("box_prompt").and_then(|v| v.as_array()).and_then(|a| {
            if a.len() >= 4 {
                Some([
                    a[0].as_f64()? as f32,
                    a[1].as_f64()? as f32,
                    a[2].as_f64()? as f32,
                    a[3].as_f64()? as f32,
                ])
            } else {
                None
            }
        });
        let params = VisionPreprocessParams {
            target_size,
            score_threshold,
            point_prompts_norm,
            box_prompt_norm,
        };

        let t_exec = Instant::now();
        let st = self.vision_preprocessor_engines.get_mut(&digest).unwrap();
        let out = st.engine.forward_image_f32(&img, &img_shape, &params)?;
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

        if let Some((pm, psh)) = out.primary_map {
            resp_payload.push_f32("primary_map", "comfy.IMAGE", psh, &pm);
        }
        if let Some((sm, ssh)) = out.secondary_map {
            resp_payload.push_f32("secondary_map", "comfy.MASK", ssh, &sm);
        }
        if let Some((det, dsh)) = out.detections {
            resp_payload.push_f32("detections", "comfy.DETECTIONS", dsh, &det);
        }
        if let Some((kps, ksh)) = out.keypoints {
            resp_payload.push_f32("keypoints", "comfy.KEYPOINTS", ksh, &kps);
        }
        if let Some((pv, vsh)) = out.params_vec {
            resp_payload.push_f32("params_vec", "comfy.PARAMS", vsh, &pv);
        }

        Ok(json!({
            "ok": true,
            "op": "vision_preprocess",
            "kind": out.kind.as_str(),
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_swap_adapters(&mut self, req: &Value, t_req: Instant) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let load_if_missing = req
            .get("load_if_missing")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        if !self.unified_diffusion_engines.contains_key(&digest) && !load_if_missing {
            return Ok(json!({
                "ok": true,
                "op": "swap_adapters",
                "loaded": false,
                "engine_cache_hit": false,
                "active_adapters": 0,
                "asset_digest": digest,
                "swap_ms": 0.0,
                "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
            }));
        }

        let (cache_hit, freed) = self.ensure_unified_diffusion_loaded(&canon, &digest)?;
        let clear = req
            .get("clear_adapter_hooks")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hooks = match req.get("adapter_hooks") {
            Some(v) if !v.is_null() => parse_adapter_hooks_json(v)?,
            _ => Vec::new(),
        };

        let t_swap = Instant::now();
        let (fam_str, active_count) = {
            let st = self.unified_diffusion_engines.get_mut(&digest).unwrap();
            let fam = st.engine.family_kind().as_str();
            if clear && hooks.is_empty() {
                st.engine.clear_adapter_hooks();
                (fam, 0usize)
            } else if hooks.is_empty() {
                st.engine.clear_adapter_hooks();
                (fam, 0usize)
            } else {
                let cnt = hooks.len();
                st.engine.attach_adapter_hooks(hooks)?;
                (fam, cnt)
            }
        };
        be.sync_compute()?;
        let swap_ms = t_swap.elapsed().as_secs_f64() * 1000.0;

        Ok(json!({
            "ok": true,
            "op": "swap_adapters",
            "loaded": true,
            "family": fam_str,
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "active_adapters": active_count,
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "swap_ms": swap_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_pipeline_prompt_to_image(
        &mut self,
        req: &Value,
        _pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let prompt = req
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("A cinematic wide shot of an astronaut walking through a glowing neon forest at night.");
        let neg_prompt = req
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let width = req.get("width").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        let height = req.get("height").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        let steps = req.get("steps").and_then(|v| v.as_u64()).unwrap_or(4).max(1) as usize;
        let cfg = req.get("cfg").and_then(|v| v.as_f64()).unwrap_or(7.5) as f32;
        let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
        let park_on_finish = req
            .get("park_on_finish")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let lat_h = (height / 8).max(8);
        let lat_w = (width / 8).max(8);
        let be = self.ensure_backend()?;
        let _ = self.ensure_clip_tokenizer()?;

        // Stage 1: CLIP TextEncoder (park all other stages first)
        self.force_park_other_stages("clip", &digest)?;
        if !self.clip_engines.contains_key(&digest) {
            let eng = ClipTextEngine::load(&be, &canon)?;
            self.clip_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.clip_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        let t_te = Instant::now();
        let vmm_during_te = self.model_vmm_bytes();
        let (cond, uncond) = {
            let tok = self.clip_tok.as_ref().unwrap();
            let st = self.clip_engines.get_mut(&digest).unwrap();
            let c = st.engine.encode_prompt(tok, prompt, true)?;
            let u = st.engine.encode_prompt(tok, neg_prompt, true)?;
            (c, u)
        };
        let te_ms = t_te.elapsed().as_secs_f64() * 1000.0;
        self.park_all()?;
        let vmm_between_stages = self.model_vmm_bytes();

        // Stage 2: ConvUNet Euler CFG Denoising
        if !self.unet_engines.contains_key(&digest) {
            let eng = ConvUNetEngine::load(&be, &canon)?;
            self.unet_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.unet_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        let t_unet = Instant::now();
        let vmm_during_unet = self.model_vmm_bytes();
        let lat_elems = 4 * lat_h * lat_w;
        let sigma_max = 14.6146f32;
        let seed_mode = parse_request_seed_mode(req)?;
        let mut lat = prepare_seed_noise_f32(&[1, 4, lat_h, lat_w], seed, seed_mode, None)?;
        for v in &mut lat {
            *v *= sigma_max;
        }
        let s_txt = cond.seq_len.min(uncond.seq_len);
        let d_txt = cond.hidden_size;
        let mut cat_ctx = Vec::with_capacity(2 * s_txt * d_txt);
        cat_ctx.extend_from_slice(&uncond.final_hidden_f32[..s_txt * d_txt]);
        cat_ctx.extend_from_slice(&cond.final_hidden_f32[..s_txt * d_txt]);

        let mut x_in_2b = vec![0.0f32; 2 * lat_elems];
        {
            let st = self.unet_engines.get_mut(&digest).unwrap();
            for step in 0..steps {
                let frac0 = step as f32 / steps as f32;
                let frac1 = (step + 1) as f32 / steps as f32;
                let s_cur = sigma_max * (1.0 - frac0).powi(2);
                let s_next = if step + 1 == steps {
                    0.0
                } else {
                    sigma_max * (1.0 - frac1).powi(2)
                };
                let t_val = 999.0 * (1.0 - frac0);
                let c_in = 1.0 / (s_cur * s_cur + 1.0).sqrt();
                for k in 0..lat_elems {
                    let scaled = lat[k] * c_in;
                    x_in_2b[k] = scaled;
                    x_in_2b[lat_elems + k] = scaled;
                }
                let eps_2b = st.engine.forward_host_f32(
                    &x_in_2b,
                    &[t_val, t_val],
                    &cat_ctx,
                    2,
                    s_txt,
                    None,
                    2,
                    lat_h,
                    lat_w,
                )?;
                for k in 0..lat_elems {
                    let eu = eps_2b[k];
                    let ec = eps_2b[lat_elems + k];
                    let d = eu + cfg * (ec - eu);
                    lat[k] += (s_next - s_cur) * d;
                }
            }
        }
        let unet_ms = t_unet.elapsed().as_secs_f64() * 1000.0;
        self.park_all()?;

        // Stage 3: AutoencoderKL 2D VAE Decode
        if !self.vae2d_engines.contains_key(&digest) {
            let eng = AutoencoderKlEngine::load(&be, &canon)?;
            self.vae2d_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.vae2d_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        let t_vae = Instant::now();
        let vmm_during_vae = self.model_vmm_bytes();
        for v in &mut lat {
            *v /= 0.18215;
        }
        let rgb = {
            let st = self.vae2d_engines.get_mut(&digest).unwrap();
            st.engine.decode_nchw_f32(&lat, 1, lat_h, lat_w)?
        };
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        if park_on_finish {
            self.park_all()?;
        }
        let vmm_after = self.model_vmm_bytes();

        resp_payload.push_f32("rgb", "comfy.IMAGE", vec![1, 3, lat_h * 8, lat_w * 8], &rgb);
        Ok(json!({
            "ok": true,
            "op": "pipeline_prompt_to_image",
            "asset_digest": digest,
            "steps": steps,
            "width": lat_w * 8,
            "height": lat_h * 8,
            "vmm_during_te_bytes": vmm_during_te,
            "vmm_between_stages_bytes": vmm_between_stages,
            "vmm_during_unet_bytes": vmm_during_unet,
            "vmm_during_vae_bytes": vmm_during_vae,
            "vmm_after_finish_bytes": vmm_after,
            "te_ms": te_ms,
            "unet_ms": unet_ms,
            "vae_ms": vae_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

fn parse_secondary_aud_t(req: &Value, aud_shape: Option<&[usize]>) -> usize {
    if let Some(at) = req.get("aud_t").and_then(|v| v.as_u64()) {
        return at as usize;
    }
    let Some(sh) = aud_shape else {
        return 0;
    };
    match sh {
        // MiniMax-H3 `[32, 2, T]` or `[1, 32, 2, T]`:
        &[32, 2, t] | &[1, 32, 2, t] => t,
        // LTX-2.5 `[8, T, 16]` or `[1, 8, T, 16]`:
        &[8, t, 16] | &[1, 8, t, 16] => t,
        // 1D packed `[128, T]` or `[1, 128, T]` or `[64, T]`:
        &[_, t] | &[1, _, t] => t,
        other => *other.last().unwrap_or(&0),
    }
}

fn resolve_request_sigmas(
    req: &Value,
    pview: &PayloadView<'_>,
    be: &Arc<CudaBackend>,
    ipc_scope: &mut CudaIpcScope,
) -> Result<Vec<f32>> {
    if let Some((_, s_vec)) = pview.optional_f32_or_ipc("sigmas", Some((be, ipc_scope)))? {
        return Ok(s_vec);
    }
    if let Some(arr) = req.get("sigmas").and_then(|v| v.as_array()) {
        let mut v = Vec::with_capacity(arr.len());
        for item in arr {
            v.push(
                item.as_f64()
                    .context("Non-numeric entry in header 'sigmas'")? as f32,
            );
        }
        return Ok(v);
    }
    if req.get("scheduler").is_some() || req.get("steps").is_some() {
        let sched_name = req
            .get("scheduler")
            .and_then(|v| v.as_str())
            .unwrap_or("simple");
        let mut sched = SchedulerKind::from_name(sched_name)?;
        if matches!(sched, SchedulerKind::Beta { .. }) {
            let a = req
                .get("beta_alpha")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.6);
            let b = req.get("beta_beta").and_then(|v| v.as_f64()).unwrap_or(0.6);
            sched = SchedulerKind::Beta { alpha: a, beta: b };
        }
        let steps = req.get("steps").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
        let shift = req.get("shift").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        if let (Some(smin), Some(smax)) = (
            req.get("sigma_min").and_then(|v| v.as_f64()),
            req.get("sigma_max").and_then(|v| v.as_f64()),
        ) {
            return Ok(sched.build_edm_sigmas(steps, smin, smax));
        }
        return Ok(sched.build_flow_sigmas(steps, shift));
    }
    bail!("diffusion_sample requires 'sigmas' array or ('scheduler' / 'steps') in header or payload")
}

fn parse_request_attention_options(req: &Value) -> Result<AttentionOptions> {
    let mut opts = if let Some(raw) = req
        .get("attention_policy")
        .or_else(|| req.get("attn_policy"))
        .and_then(|v| v.as_str())
    {
        AttentionOptions::from_preset_name(raw)?
    } else {
        AttentionOptions::default()
    };

    if let Some(av) = req
        .get("attention_options")
        .or_else(|| req.get("attn_options"))
        .or_else(|| req.get("attention"))
    {
        if let Some(s) = av.as_str() {
            opts = AttentionOptions::from_preset_name(s)?;
        } else if let Some(obj) = av.as_object() {
            if let Some(p_str) = obj
                .get("policy")
                .or_else(|| obj.get("mode"))
                .and_then(|v| v.as_str())
            {
                let base = AttentionOptions::from_preset_name(p_str)?;
                opts.policy = base.policy;
                if base.topk_permille > 0 {
                    opts.topk_permille = base.topk_permille;
                }
            }
            if let Some(fb_str) = obj
                .get("fallback_policy")
                .or_else(|| obj.get("fallback_dense"))
                .or_else(|| obj.get("fallback"))
                .and_then(|v| v.as_str())
            {
                opts.fallback_policy = AttentionPrecisionPolicy::from_name(fb_str)?;
            }
            if let Some(sp) = obj.get("start_percent").and_then(|v| v.as_f64()) {
                let frac = if sp > 1.0 { sp * 0.01 } else { sp };
                opts.start_permille = (frac.clamp(0.0, 1.0) * 1000.0).round() as u16;
            } else if let Some(spm) = obj.get("start_permille").and_then(|v| v.as_u64()) {
                opts.start_permille = spm.min(1000) as u16;
            }
            if let Some(ep) = obj.get("end_percent").and_then(|v| v.as_f64()) {
                let frac = if ep > 1.0 { ep * 0.01 } else { ep };
                opts.end_permille = (frac.clamp(0.0, 1.0) * 1000.0).round() as u16;
            } else if let Some(epm) = obj.get("end_permille").and_then(|v| v.as_u64()) {
                opts.end_permille = epm.min(1000) as u16;
            }
            if let Some(mt) = obj.get("min_tokens").and_then(|v| v.as_u64()) {
                opts.min_tokens = mt.min(u32::MAX as u64) as u32;
            }
            if let Some(tau) = obj.get("tau").and_then(|v| v.as_f64()) {
                opts.tau_milli = (tau.clamp(0.01, 20.0) * 1000.0).round() as u16;
            }
            if let Some(tk) = obj
                .get("topk_ratio")
                .or_else(|| obj.get("topk"))
                .and_then(|v| v.as_f64())
            {
                let frac = if tk > 1.0 { tk * 0.01 } else { tk };
                opts.topk_permille = (frac.clamp(0.0, 1.0) * 1000.0).round() as u16;
            } else if let Some(tkp) = obj.get("topk_permille").and_then(|v| v.as_u64()) {
                opts.topk_permille = tkp.min(1000) as u16;
            }
            if let Some(st) = obj.get("sink_tokens").and_then(|v| v.as_u64()) {
                opts.sink_tokens = st.min(u32::MAX as u64) as u32;
            }
            if let Some(db) = obj.get("dense_blocks") {
                if let Some(arr) = db.as_array() {
                    let mut mask = 0u64;
                    for item in arr {
                        if let Some(bi) = item.as_u64() {
                            if bi < 64 {
                                mask |= 1u64 << bi;
                            }
                        }
                    }
                    opts.dense_blocks_mask = mask;
                } else if let Some(mask) = db.as_u64() {
                    opts.dense_blocks_mask = mask;
                }
            } else if let Some(mask) = obj.get("dense_blocks_mask").and_then(|v| v.as_u64()) {
                opts.dense_blocks_mask = mask;
            }
            if let Some(rb) = obj
                .get("reblock")
                .or_else(|| obj.get("spark_reblock"))
                .and_then(|v| v.as_bool())
            {
                opts.spark_reblock = rb;
            }
            if let Some(rw) = obj
                .get("reweight")
                .or_else(|| obj.get("spark_reweight"))
                .and_then(|v| v.as_bool())
            {
                opts.spark_reweight = rw;
            }
        } else {
            bail!("'attention_options' must be a JSON object or preset string");
        }
    }
    Ok(opts)
}

fn parse_request_step_cache(req: &Value) -> Result<(Option<StepCacheConfig>, Option<f64>)> {
    let shift_override = req.get("cache_shift_hint").and_then(|v| v.as_f64());
    let Some(sc_val) = req.get("step_cache") else {
        return Ok((None, shift_override));
    };
    if sc_val.is_null() {
        return Ok((None, shift_override));
    }
    if let Some(b) = sc_val.as_bool() {
        return Ok((
            if b {
                Some(StepCacheConfig::easy_default(0.05))
            } else {
                None
            },
            shift_override,
        ));
    }
    if let Some(s) = sc_val.as_str() {
        let low = s.trim().to_ascii_lowercase();
        return match low.as_str() {
            "none" | "off" | "disabled" | "" => Ok((None, shift_override)),
            "easy" | "easy_cache" | "easycache" => {
                Ok((Some(StepCacheConfig::easy_default(0.05)), shift_override))
            }
            "lazy" | "lazy_cache" | "lazycache" => {
                Ok((Some(StepCacheConfig::lazy_default(0.05)), shift_override))
            }
            other => bail!("Unsupported step_cache preset '{other}' (expected easy, lazy, or off)"),
        };
    }
    let obj = sc_val
        .as_object()
        .context("'step_cache' must be a JSON object, preset string, or boolean")?;
    if obj.get("enabled").and_then(|v| v.as_bool()) == Some(false) {
        return Ok((None, shift_override));
    }
    let kind_str = obj
        .get("kind")
        .or_else(|| obj.get("mode"))
        .and_then(|v| v.as_str())
        .unwrap_or("easy")
        .trim()
        .to_ascii_lowercase();
    let kind = match kind_str.as_str() {
        "none" | "off" | "disabled" => return Ok((None, shift_override)),
        "easy" | "easy_cache" | "easycache" => StepCacheKind::EasyCache,
        "lazy" | "lazy_cache" | "lazycache" => StepCacheKind::LazyCache,
        other => bail!("Unsupported step_cache kind '{other}' (expected easy or lazy)"),
    };
    let reuse_threshold = obj
        .get("reuse_threshold")
        .or_else(|| obj.get("threshold"))
        .and_then(|v| v.as_f64())
        .unwrap_or(0.05)
        .max(0.0);
    let norm_pct = |v: f64| if v > 1.0 { (v * 0.01).clamp(0.0, 1.0) } else { v.clamp(0.0, 1.0) };
    let start_percent = obj
        .get("start_percent")
        .and_then(|v| v.as_f64())
        .map(norm_pct)
        .unwrap_or(0.15);
    let end_percent = obj
        .get("end_percent")
        .and_then(|v| v.as_f64())
        .map(norm_pct)
        .unwrap_or(0.95);
    let subsample_factor = obj
        .get("subsample_factor")
        .and_then(|v| v.as_u64())
        .map(|v| (v as usize).max(1))
        .unwrap_or(8);
    let obj_shift = obj
        .get("shift_hint")
        .or_else(|| obj.get("shift"))
        .and_then(|v| v.as_f64())
        .or(shift_override);
    Ok((
        Some(StepCacheConfig {
            kind,
            reuse_threshold,
            start_percent,
            end_percent,
            subsample_factor,
        }),
        obj_shift,
    ))
}

fn step_cache_stats_to_json(stats: Option<&StepCacheStats>) -> Value {
    match stats {
        Some(s) => json!({
            "total_steps": s.total_steps,
            "total_steps_skipped": s.total_steps_skipped,
            "skipped_step_indices": s.skipped_step_indices,
        }),
        None => Value::Null,
    }
}

fn parse_request_sde_options(req: &Value, sampler_str: &str) -> Option<SdeOptions> {
    let default_eta = SamplerKind::default_sde_eta(sampler_str);
    let eta = req
        .get("eta")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(default_eta);
    let s_noise = req
        .get("s_noise")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
    let sub_stage_noise = req
        .get("sub_stage_noise")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if eta > 1e-7 || req.get("eta").is_some() || req.get("s_noise").is_some() || sub_stage_noise {
        Some(SdeOptions {
            eta,
            s_noise,
            seed,
            sub_stage_noise,
        })
    } else {
        None
    }
}

struct ParsedGuidanceExt {
    secondary_cfg_scale: Option<f32>,
    cfg_rescale: f32,
    slg: Option<SkipLayerGuidanceConfig>,
    pag_or_stg: Option<PerturbedAttentionGuidanceConfig>,
    modality_guidance: Option<ModalityGuidanceConfig>,
}

fn parse_request_seed_mode(req: &Value) -> Result<SeedNoiseMode> {
    let raw = req
        .get("seed_mode")
        .or_else(|| req.get("noise_mode"))
        .or_else(|| req.get("rng_source"))
        .and_then(|v| v.as_str());
    SeedNoiseMode::from_str_opt(raw)
}

fn parse_request_batch_inds(req: &Value) -> Option<Vec<i64>> {
    req.get("batch_inds")
        .and_then(|v| v.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_i64()).collect())
}

fn parse_block_list_json(val: Option<&Value>) -> Vec<usize> {
    let Some(v) = val else {
        return Vec::new();
    };
    if let Some(arr) = v.as_array() {
        arr.iter()
            .filter_map(|x| x.as_u64().map(|n| n as usize))
            .collect()
    } else if let Some(n) = v.as_u64() {
        vec![n as usize]
    } else {
        Vec::new()
    }
}

fn parse_request_guidance_ext(req: &Value) -> Result<ParsedGuidanceExt> {
    let secondary_cfg_scale = req
        .get("secondary_cfg_scale")
        .or_else(|| req.get("audio_cfg"))
        .or_else(|| req.get("secondary_cfg"))
        .and_then(|v| v.as_f64())
        .map(|v| v as f32);
    let cfg_rescale = req
        .get("cfg_rescale")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0) as f32;

    let slg = if let Some(obj) = req.get("slg").and_then(|v| v.as_object()) {
        let scale = obj.get("scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let blocks = parse_block_list_json(obj.get("blocks").or_else(|| obj.get("layers")));
        let sigma_start = obj
            .get("sigma_start")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::INFINITY) as f32;
        let sigma_end = obj.get("sigma_end").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        if scale > 0.0 && !blocks.is_empty() {
            Some(SkipLayerGuidanceConfig::from_blocks(
                scale,
                &blocks,
                sigma_start,
                sigma_end,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let pag_val = req.get("pag").or_else(|| req.get("stg"));
    let pag_or_stg = if let Some(obj) = pag_val.and_then(|v| v.as_object()) {
        let scale = obj.get("scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let blocks = parse_block_list_json(obj.get("blocks").or_else(|| obj.get("layers")));
        let sigma_start = obj
            .get("sigma_start")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::INFINITY) as f32;
        let sigma_end = obj.get("sigma_end").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        if scale > 0.0 && !blocks.is_empty() {
            Some(PerturbedAttentionGuidanceConfig::from_blocks(
                scale,
                &blocks,
                sigma_start,
                sigma_end,
            ))
        } else {
            None
        }
    } else {
        None
    };

    let modality_guidance = if let Some(obj) = req
        .get("modality_guidance")
        .and_then(|v| v.as_object())
    {
        let scale = obj.get("scale").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let sigma_start = obj
            .get("sigma_start")
            .and_then(|v| v.as_f64())
            .unwrap_or(f64::INFINITY) as f32;
        let sigma_end = obj.get("sigma_end").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        if scale > 0.0 {
            Some(ModalityGuidanceConfig {
                scale,
                sigma_start,
                sigma_end,
            })
        } else {
            None
        }
    } else {
        None
    };

    Ok(ParsedGuidanceExt {
        secondary_cfg_scale,
        cfg_rescale,
        slg,
        pag_or_stg,
        modality_guidance,
    })
}

fn parse_devices_arg(devices_opt: Option<&str>) -> Result<Option<Vec<usize>>> {
    let Some(raw) = devices_opt else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let ord: usize = p
            .parse()
            .with_context(|| format!("Invalid device ordinal '{p}' in --devices '{raw}'"))?;
        if !out.contains(&ord) {
            out.push(ord);
        }
    }
    if out.is_empty() {
        bail!("--devices '{raw}' did not specify any valid device ordinals");
    }
    out.sort_unstable();
    Ok(Some(out))
}
