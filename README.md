# Dinkster's experimental Rust runtime

For the editor and released Python/PyTorch inference path, follow
[Dinkster](https://github.com/Kosinkadink/Dinkster). You do not need to compile
this repository to run Dinkster.

Use this workspace to develop native kernels, run a standalone inference
daemon or reproduce a Rust benchmark. The native engine runs without PyTorch.
Some integrations use PyTorch tensors through the [Python bridge](python/dinkster_runtime/).
The measurements below describe particular builds and hardware, not expected
performance or output equivalence in the released application.

## Run an SD1.5 UNet on CUDA

On Linux, install stable Rust with Cargo, a C/C++ toolchain, the CUDA toolkit
with `nvcc` on `PATH` and a compatible NVIDIA driver. From the repository
root, replace `sm_120` with your GPU architecture and set the path to a
local Stable Diffusion 1.5 checkpoint. This example uses CUDA 13.2 on an
RTX PRO 6000 Blackwell.

```sh
DK_CUDA_ARCH=sm_120 cargo build --locked --release -p dinkster-cli
./target/release/dinkster-cli bench-unet \
  --ckpt-path /path/to/v1-5-pruned-emaonly.safetensors \
  --budget-gib 8 --steps 3 --batch-n 1 --out-json sd15.json
```

Check `sd15.json` for the model load and forward-pass timings. This benchmark
uses synthetic inputs and real weights. It does not generate an image.

## Choose a build

For NVIDIA builds, install the CUDA toolkit with `nvcc` and a compatible driver.
Set `DK_CUDA_ARCH` for your GPU or use the multi-architecture build below.
The wheel builder requires Python 3.10+ and the compiled library and CLI.

```sh
DK_CUDA_FATBIN=1 cargo build --locked --release -p dinkster-ffi -p dinkster-cli
python3 scripts/build_wheel.py --out-dir dist --no-cargo-build
```

Run `./target/release/dinkster-cli serve --help` to inspect device and memory
options. The daemon speaks a binary protocol, not the Dinkster editor API.
See the [Intel XPU replay guide](benches/xpu/README.md) for a separate backend.

<details>
<summary>Weight formats, kernels and workspace architecture</summary>

It loads `.safetensors`, `.gguf` v2/v3 (including Unsloth Dynamic 2.0 `K`-quants and `IQ4_NL`/`IQ4_XS` `i`-quants), and safe weights-only PyTorch `.ckpt` / `.pt` / `.pth` archives directly into zero-`cudaMalloc` CUDA Driver VMM physical pages, supporting per-layer mixed precision (`FP32`, `BF16`, `FP16`, `FP8 E4M3` + `SVD`, Blackwell `MXFP8`, `INT8 ConvRot`, `W4A8 ConvRot` + `SVD`, `NVFP4` + `SVD`, `GGUF`, and heterogeneous `MixedSiblings`) within a single checkpoint.

## Workspace Architecture

- `crates/dinkster-hal` -- Multi-backend Hardware Abstraction Layer (`ComputeBackend`), zero-`cudaMalloc` CUDA Driver VMM physical page allocator (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`), cross-process zero-copy `CUDA IPC` (`CudaIpcScope` with `[u8; 64]` `cudaIpcMemHandle_t` slab deduplication + `CudaIpcExportAllocation`), lock-free `CancelToken` / `CancelScope` inter-step & intra-step execution abort, Windows WDDM (`IDXGIAdapter3`) `Local` vs `NonLocal` anti-spillover governor, 2 MiB `MADV_HUGEPAGE` + `cudaHostRegister` parallel pinned DMA arenas, `CUgraph` capture/replay, `cuBLASLt` matrix primitives (including Blackwell `VEC32_UE8M0` `MXFP8` and cross-rank deterministic top-16 heuristic autotuning), and CPU-stub CI fallback (`dk_no_cuda`).
- `crates/dinkster-kernels` -- Fused CUDA kernels: CUTLASS CuTe FlashAttention-2 (`dk_fa2_fwd` across `head_dim = 40, 64, 80, 128, 160` with zero-LSE inference elision, occupancy-aware `64x64` vs `128x32` tiling, and 1-warp-per-head WMMA short-sequence dispatch) + GQA Split-KV FlashDecoding (`dk_fa2_splitkv_decode`), Blackwell `sm_120a` `NVFP4` (`m16n8k64`) + `MXFP8` (`dk_mxfp8_quantize_act_swizzled` with fused `GeluTanh`) + native compact `GGUF` (`Q2_K`, `Q3_K`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS` L2-tiled dequant & `M=1` GEMV), CUTLASS fused INT8 dequantization GEMM (`cutlass_int8_dequant` & `cutlass_int8_dequant_residual`), Circulant `H_4` Hadamard `convrot64` rowwise quantizer, fused `M=1` GEMVs, SageAttention2 `FP8 QK^T + FP8 PV + PV-Skip` & `comfy_kitchen_int8` strided attention, block-sparse `sol_attn`, zero-`im2col` Tensor Core `mma.m16n8k16` 2D (`NHWC`) & causal 3D (`NTHWC`) implicit-GEMM convolutions, fused `QK-RMSNorm + RoPE` / `GroupNorm` / `AdaLN` / `SwiGLU`, and `BigVGAN` `SnakeBeta` / Kaiser-sinc filters.
- `crates/dinkster-safetensors` -- Unified `WeightArchive` (`SafetensorsFile`) spanning zero-copy `mmap` `.safetensors`, native `.gguf` v2/v3 (preserving compact quantized blocks in VMM, `[in, out] -> [out, in]` shape mapping, and embedded SentencePiece Unigram tokenizer extraction), and safe weights-only `.ckpt` / `.pt` / `.pth` ZIP + restricted Pickle VM loading (zero arbitrary code execution, hardened header/offset bounds validation), `comfy_quant` layout metadata parsing, and LoRA archive loading.
- `crates/dinkster-nn` -- Composable neural & compiler primitives:
  - `lib.rs` & `linear_exec.rs`: `BlobBuilder`, `LinearSpec` / `LinearEncoding`, `GpuLoraMerger`, `UlyssesAttentionContext`, `exec_attention_bf16`, `exec_linear`, and `exec_linear_gemv_m1`.
  - `streamer.rs` & `orchestrator.rs`: 8-block-chunked `CUgraph`-safe (`PREFIX_GRAPH_CHUNK_BLOCKS = 8`) heterogeneous `VarArena` + 2 MiB hugepage zero-copy pinned offload + 3-slot DMA lookahead `BlockStreamer`, deterministic `VramOrchestrator`, and `< 10 ms` `cuMemUnmap` `ParkableStage` residency (`0` residual inactive VMM bytes).
  - `adapter_hooks.rs` & `control_slots.rs`: Zero-recalculation scheduled & conditioning-scoped `AdapterHookRuntime` (`HookKeyframeGroup` + `CUgraph`-safe `bypass_lora` across `BF16` and `INT8 ConvRot` + fused `B=2` per-lane CFG batching) and 2D `(TimestepKeyframe x LatentKeyframe)` `ControlSlotEnvelope` + `ControlScheduleDeviceTable` (`SoftControlNetWeights`, `ConditioningScope::PositiveOnly`, spatial/temporal `ControlMaskVolume`).
  - `window_plan.rs` & `runtime_ext.rs`: Generalized N-D `CompositeWindowPlan` & `GpuWindowMergeWorkspace` (Cartesian `Temporal x Spatial2D` MultiDiffusion, seamless modulo wrap tiling, static totality checks, per-occurrence `FP32` accumulate-then-normalize, sequential window warmup + joint finish, and `Geiru` `Keystone`/`Capstone`/`Late Lock`/scheduled `Context Noise` anti-drift anchors), plus `EasyCache` and `LazyCache` step caches.
- `crates/dinkster-samplers` -- Model-agnostic single- & dual-stream diffusion ODE/SDE solvers, CFG guidance, & N-D windowed orchestration (`DiffusionVelocityModel`, `WindowedVelocityEvaluator`, `CFGGuider` unifying stock ComfyUI & native `RES4LYF` exponential-integrator solvers `Euler`, `EulerAncestral`, `Heun`, `ResMultistep`, `Dpmpp2m`, `Dpmpp2mSde`, `Dpmpp3mSde`, `UniPc`, `Res2s`, `Res2m`, `Res3s`, `Res3m`, `Deis2m`, `Deis3m`; schedulers `Simple`, `Normal`, `Karras`, `Exponential`, `SgmUniform`, `DdimUniform`, `LinearQuadratic`, `Beta`, `Beta57`, `BongTangent`; `bongmath` flow/EDM `SdeOptions` with `sub_stage_noise`; `MVEx` smoothstep `DifferentialDiffusionConfig` + causal `17k+5`/`4k+1`/`8k+1` `2x2`-patch-exact `pool_causal_patch_mask_3d`; streaming step progress callbacks; and persistent Multi-GPU `PersistentDiffusionWorkgroup`).
- `crates/dinkster-models` -- Unified `DiffusionModel` contract (`unified/{mod,image_dit,video_unet_av,multigpu}.rs`: `load_any_diffusion_model`, `detect_diffusion_family`, `sample_diffusion_model_dual_f32`, `UniversalMultiGpuEngine`, `sample_diffusion_gang_borrowed_f32`) across all supported model families:
  - **Audio-Video & Video DiTs**: `MiniMax-H3` (`50`-layer Joint AV DiT + `16.84 MP` `MiniMax-H3-Image` + `CodecOPSD` 3D-RoPE-preserving sparse `Ref2VA` reference pruning + 3D/2D/1D VAEs), `LTX-2.5 22B` (`48`-layer Joint AV DiT + cached 8-layer text connectors), and `Wan 2.1 / 2.2` (`1.3B`, `5B TI2V`, `14B` + `Wan VACE` + `NTHWC` causal 3D `WanVaeEngine`).
  - **Image MMDiTs, NextDiTs, & UNets**: `Flux.1-schnell/dev`, `Flux.2-Klein 4B`, `Flux.2-dev 32B`, `Chroma`, `Qwen-Image` (`20B`), `NextDiT` (`Z-Image`, `Lumina2`, `OmniGen2`), and `ConvUNet` (`SD1.5`, `SD2.x`, `SDXL` + native `AnimateDiff-Evolved` + `AutoencoderKL`).
  - **Unified Control, Structural Concat, & Encoders**: `ControlNet` / `Union` (`SD1.5`, `SDXL`, `Flux`, `Qwen-Image`), DiT `Fun` / `DiffSynth` / `Uni3C` block-wise ControlNets (`Z-Image Fun`, `Qwen-Image DiffSynth/Fun`, `MiniMax-H3 Fun INT8`, `Wan Uni3C`), `T2I-Adapter`, `ControlLLLite` (`SDXL` & `Anima`), `SparseCtrl`, `Wan`/`Flux` structural channel-concat (`I2V`, `FLF2V` `4x` causal mask, `Fun Control/Inpaint`, `Flux Fill/Depth/Canny`), `Flux.1-Redux`, `USO Style`, `IP-Adapter` (Standard/Plus/Full), `Reference-Only` (`attn+adain`), IEEE `FP32` `VisionEncoderEngine` (`CLIP-ViT-H/bigG/L`, `SigLIP-So400M`), native `CLIP-L/G` & `T5-XXL`/`UMT5-XXL` text encoders, and `Qwen3` / `Qwen3-VL` LLM/VLM prefill & decode (`TP` & `PP`).
- `crates/dinkster-ffi` & `python/dinkster_runtime` -- Zero-dependency `ctypes` C-ABI zero-copy GPU device-pointer `ModelPatcher` bridge and multi-connection `DKSV` v1 daemon client (`clone_connection`, `WireTensor.from_cuda_ipc`, `diffusion_step`, `diffusion_sample` with streaming `on_progress`, `encode_text`, `encode_vision`, `cancel`, `park_models`, `unload_models`, `trim_host_cache`, `set_vram_budget`) passing PyTorch CUDA pointers across processes with `0` wire payload bytes.
- `crates/dinkster-cli` -- Multi-Workflow Multi-GPU persistent binary-framed socket daemon (`serve/{mod,wire,cluster}.rs` backed by `DaemonCluster`, `SharedArchiveRegistry`, budget-aware LRU co-residency, cache-affinity GPU routing, zero-duplication Solo + Multi-GPU Gang lease arbitration, and `CUgraph`-safe inter-step & intra-step `op='cancel'`), offline 4-bit + `SVDQuant` quantizer (`quantize`), parity verifier (`verify-parity`), and benchmark suites (`bench-worker`, `bench-sweep`, `bench-ltx2`, `bench-llm`, `bench-unet`, `bench-flux`, `bench-wan`, `bench-multigpu`, `bench-quant4`, `bench-models`).

</details>

## Measured Performance & Numerical Parity (RTX PRO 6000 Blackwell, `8 GiB -> 96 GiB`)

### 1. Audio-Video DiTs: `MiniMax-H3` & `LTX-2.5 22B` Across VRAM Budgets

#### `MiniMax-H3` (`pruned_int8` + 8-Step Turbo LoRA + `FP16` Video VAE, `832x480`, 56 Frames + Stereo Audio)

| VRAM Budget | Python + `comfy-aimdo` + `comfy-kitchen` | `dinkster-runtime` (CUTLASS + `FlashBf16`) | `dinkster-runtime` (`ck_int8` + `sol_attn`) | Peak NVML VRAM (Base -> Rust) |
| :--- | :---: | :---: | :---: | :---: |
| `96 GiB` | `17.12s` (`14.02s` w/ `sol_ck_int8`) | `13.39s` (`1.28x`) | `12.02s` (`0.482s` warm step) | `36,438 MiB` -> `24,052 MiB` (`-34.0%`) |
| `48 GiB` | `14.70s` | `13.73s` (`1.07x`) | -- | `36,438 MiB` -> `24,052 MiB` (`-34.0%`) |
| `24 GiB` | `27.79s` (`28.86s` w/ `sol_ck_int8`) | `13.40s` (`2.07x`) | `12.00s` (`2.41x` total, `5.33x` DiT) | `24,034 MiB` -> `24,052 MiB` (`50/50` resident) |
| `16 GiB` | `36.27s` | `16.71s` (`2.17x`) | -- | `15,438 MiB` -> `16,186 MiB` (`35/50` resident) |
| `12 GiB` | `38.31s` (`39.45s` w/ `sol_ck_int8`) | `18.00s` (`2.13x`) | `17.20s` (`2.29x` total, `4.45x` DiT) | `11,310 MiB` -> `12,052 MiB` (`24/50` resident) |
| `8 GiB` | `39.24s` (`41.20s` w/ `sol_ck_int8`) | `19.35s` (`2.03x`) | `19.12s` (`2.15x` total, `3.83x` DiT) | `6,872 MiB` -> `7,932 MiB` (`14/50` resident) |

- **Unpruned 32 GB `MiniMax-H3 full_int8` (`4` steps)**: `12.68s` vs `26.03s` at `24 GiB` (`2.05x`, `-51.2%` peak VRAM vs `96 GiB` Python); `14.94s` vs `36.19s` at `8 GiB` (`2.42x`).
- **`CodecOPSD` `70%` Sparse `Ref2VA` (`12,288 -> 3,686` `RefImg` tokens, 4 steps)**: `5,690.95 ms` dense -> `1,295.81 ms` sparse (**`4.39x` speedup**, `cos = 0.8137` across `200` DiT layers while preserving exact 3D `(t, h, w)` RoPE coordinates).
- **`MiniMax-H3-Image` `1024x1024` & `16.84 MP` (`4160x4048`, 6-step `PDD`) + `2D Image VAE`**: `0.867s` total at `1024x1024`; single-pass `16.84 MP` in `13.290s` (`12.172s` DiT + `1.118s` 2D-VAE) inside `21.35 GiB` VMM.
- **Orthogonal `EasyCache` / `LazyCache` (20 steps)**: `1.72x - 2.88x` DiT speedup across `BF16` and `INT8` (`7/20` skipped steps matching reference `[6..18]`, `24.69 dB` PSNR).

#### `LTX-2.5 22B` Joint Audio-Video DiT (`768x512`, 129 Frames + Stereo Audio, 8 Distilled Steps)

| VRAM Budget | Attention | Python Sample (`warm` / `load+sample`) | `dinkster-runtime` Sample (`warm` / `load+sample`) | DiT Speedup | Parity / Bridge Notes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `96 GiB` | `SDPA` / `CuTe FA2` | `6.76s` (`0.460s` / `7.28s`) | `3.71s` (`0.419s` / `7.55s`) | `1.82x` | `0.9968` step-0 video cos, `30.05 dB` audio SQNR |
| `24 GiB` | `ck_int8` | `6.53s` (`0.426s` / `7.06s`) | `3.52s` (`0.396s` / `7.36s`) | `1.86x` | `48/48` blocks resident; Bridge Torch VRAM `48.3 MiB` |
| `8 GiB` | `SDPA` / `CuTe FA2` | `18.91s` (`1.310s` / `19.43s`) | `6.67s` (`0.788s` / `10.18s`) | `2.83x` (`1.91x` total) | `13/48` resident, zero low-VRAM offload drift |

### 2. Image & Video Diffusion, 3D VAEs, & Text Encoders vs Upstream ComfyUI (`237920d`)

| Model / Engine & Workload | Budget / Config | ComfyUI (`237920d`) | `dinkster-runtime` | Speedup | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Flux.1-schnell` (`1024x1024`, 4s E2E) | `96 GiB` | `6.11s` (`225.8 ms` step) | `4.17s` (`221.2 ms` step) | `1.46x` E2E | `cos = 0.999992`, `47.77 dB` SQNR |
| `Flux.1-dev` (`1024x1024`, 12s E2E) | `24 GiB` | `8.11s` (`236.8 ms` step) | `5.93s` (`222.9 ms` step, `57/57` res) | `1.37x` E2E | `cos = 0.999988`, `46.03 dB` SQNR |
| `Flux.2-Klein 4B` (`1024x1024`, 8s denoise) | `8 GiB` | `1.74s` (`146.9 ms` step) | `1.28s` (`122.7 ms` step, `19/25` res) | `1.36x` | `cos = 0.999783`, `33.62 dB` SQNR |
| `Flux.2-dev 32B` (`1024x1024`, 8s E2E) | `96 GiB` | `17.87s` (`789.8 ms` step) | `14.14s` (`782.1 ms` step) | `1.26x` E2E | `cos = 0.999918`, `37.87 dB` SQNR |
| `Chroma1-HD` (`512x512` warm step) | `17.41 GiB` VMM | `55.74 ms` | `51.14 ms` | `1.09x` | `cos = 0.999903`, `37.13 dB` SQNR |
| `NextDiT` `Z-Image` / `OmniGen2` (`512x512` step) | `BF16` | `38.84 ms` / `28.16 ms` | `36.18 ms` / `22.92 ms` | `1.07x` / `1.23x` | `cos = 0.999626` / `0.999835` |
| `Qwen-Image` 20B `FP8 E4M3` (`512x512` step) | `19.57 GiB` VMM | `120.41 ms` | `48.59 ms` (`60/60` res) | `2.48x` | `cos = 0.995753`, `20.72 dB` SQNR |
| `Wan 2.2 TI2V 5B` / `T2V 14B` (denoise) | `24 GiB` | `1.09s` / `3.17s` | `0.85s` / `2.83s` | `1.28x` / `1.12x` | `cos = 0.999817` / `0.999792` |
| `Wan 2.1 VACE 1.3B` (`5x32x32` + 96-ch VACE) | `BF16` | `44.85 ms` | `20.82 ms` | `2.15x` | `cos = 0.999789`, `33.74 dB` SQNR |
| `SDXL 1.0 + AutoencoderKL` (`1024x1024`, 20s) | `8 GiB` | `6.30s` (tiled VAE `2.61s`) | `4.22s` (full seam-free VAE `173 ms`) | `1.49x` (`15.0x` VAE) | `cos = 0.999995`, `50.37 dB` (`54.0 dB` VAE) |
| `SD1.5 + AutoencoderKL` (`512x512`, 20s) | `24 GiB` | `1.09s` (`29.4 ms` step, `176 ms` VAE) | `0.66s` (`14.2 ms` step, `50 ms` VAE) | `2.07x` step / `3.48x` VAE | `cos = 0.999996` (`-47.2%` VRAM) |
| `AnimateDiff-Evolved v2` (`24f` Looped / `16f` CFG) | `24 GiB` | `1.251s` / `199.59 ms` | `1.198s` / `195.99 ms` | `1.045x` / `1.018x` | `1-step cos = 0.999229` / `0.999755` |
| `Wan 2.1` Causal 3D `WanVaeEngine` (`9x128x128`) | `z=16`, `NTHWC` | `25.50 ms` dec / `18.41 ms` enc | `14.85 ms` dec / `7.91 ms` enc | `1.72x` dec / `2.33x` enc | `cos = 0.999978` dec / `0.999992` enc |
| `Wan 2.2` Causal 3D `WanVaeEngine` (`patch=2`) | `z=48`, `NTHWC` | `26.47 ms` dec / `18.66 ms` enc | `20.15 ms` dec / `5.08 ms` enc | `1.31x` dec / `3.68x` enc | `cos = 0.999973` dec / `0.996638` enc |
| `CLIP-L` / `CLIP-G` (`ClipTextEngine`) | Native BPE | `7.44 ms` / `18.30 ms` | `0.69 ms` / `2.38 ms` | `10.78x` / `7.69x` | `tok_exact = true`, `cos >= 0.99995` |
| `T5-XXL` (`256` tok) / `UMT5-XXL` (`512` tok) | `0` embed VRAM | `58.20 ms` / `101.64 ms` | `20.24 ms` / `22.19 ms` | `2.88x` / `4.58x` | `tok_exact = true`, `UMT5 cos = 0.99795` |

### 3. Mixed Precision, Low-Bit Quantization (`NVFP4`, `MXFP8`, `W4A8+SVD`), & Dynamic `.gguf`

| Workload & Checkpoint | Reference / `ComfyUI-GGUF@1.1.4` | `dinkster-runtime` | Speedup / VMM Savings | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: |
| 8-Encoding Mixed DiT (`FP32+BF16+FP16+FP8+FP8_SVD+MXFP8+INT8+NVFP4` + `MixedSiblings`) | Exact `BF16` reference | `5.77 ms` warm step (`2,195 MiB` VMM) | All 8 formats + `FP32` GEMM in 1 model | `cos = 0.996967` vs `BF16` |
| Blackwell `MXFP8` (`Wan22_Bernini_HIGH_mxfp8.safetensors`, `VEC32_UE8M0`) | ComfyUI `comfy_kitchen` `MXFP8`: `106.15 ms` | `54.51 ms` (`15.74 GiB` VMM) | `1.95x` faster | `cos = 0.998883` |
| `Flux.1-dev` 12B `NVFP4` (`1024x1024` step) & `Flux.2-dev` 32B `NVFP4` (`24 GiB` cap) | `BF16`: `22.97 GiB` / `~60 GiB` | `Flux.1`: `204.2 ms` (`10.18 GiB`); `Flux.2`: `56/56` res in `22.96 GiB` | `2.26x - 2.61x` smaller VMM | `Flux.1`: `cos = 0.99603` (`40.36 dB` PSNR) |
| `Wan 2.2` `dinkster-cli quantize` (`NVFP4` & `W4A8 + SVDQuant-32`) | `5B FP16` `9.31 GiB`; `14B FP16` `26.61 GiB` | `5B`: `2.74 GiB` (`8.04s`); `14B`: `7.80 GiB` (`91.95 ms/step`, `1.13x`) | `3.21x - 3.41x` compression | `NVFP4`: `40.07 dB`; `W4A8+SVD32`: `45.44 dB` PSNR |
| `.scale_weight` `FP8` & `MixedSiblings` (`Chroma1-HD` & `Qwen-Image 20B fp8mixed`) | `BF16`: `17.63 GiB` / `39.02 GiB` | `9.56 - 9.83 GiB` (`Chroma`) / `20.19 GiB` (`Qwen`, `93.61 ms`) | `1.79x - 1.93x` VMM savings | `cos = 0.99702 - 0.99985` |
| `flux1-dev-Q8_0.gguf` (`12.7 GB`, `512x512` / `1024x1024` step) | `126.26 ms` / `282.36 ms` (`ComfyUI-GGUF`) | `82.72 ms` / `233.62 ms` (`13.05 GiB` VMM) | `1.53x` / `1.21x` faster (`-10.17 GiB`) | `cos = 0.999938` / `0.999895` |
| `umt5-xxl-encoder-Q8_0.gguf` (`6.04 GB`, `[1, 512, 4096]` prompt encode) | `3.79s` cold, `111.71 ms` warm, `7.07 GiB` | `1.15s` cold, `37.44 ms` warm, `5.53 GiB` VMM | `3.30x` cold, `2.98x` warm, `-1.53 GiB` | `cos = 0.999658` |
| Unsloth Dynamic K-Quant & `UD-Q4_K_XL` (`+ IQ4_XS & IQ4_NL`) `.gguf` (`1024x1024`) | `38.48 ms` (K-Quant) / `818.79 ms` (i-quant CPU) | `23.26 ms` / `23.81 ms` (100% GPU) | `1.65x` / `34.38x` faster | `cos = 0.999963` / `0.999965` |

### 4. Unified `control_slots`, `AdapterHookRuntime`, Vision Encoders, & `RES4LYF` / `MVEx` Samplers

| Control / Conditioning / Sampler Workload | ComfyUI / Reference | `dinkster-runtime` | Speedup | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: |
| `Flux.1-dev` Scheduled `EliGen` LoRA (8s) & `Wan 2.2` Dual-LoRA Switch (4s) | `18.39s` / `20.29s` (`WeightHook`) | `0.535s` / `0.661s` (`AdapterHookRuntime`) | `34.37x` / `30.68x` | `1-step cos = 0.999992 / 1.000000` |
| `CLIP-ViT-H-14` & `SigLIP-So400M-384` (`encode_vision`, IEEE `FP32` GPU ViT) | `47.13 ms` / `60.35 ms` | `17.19 ms` / `37.94 ms` | `2.74x` / `1.59x` | `CLIP cos = 1.00000` vs `FP64`; `SigLIP cos = 0.99976..1.0` |
| `Flux.1-Dev` + `Flux.1-Redux` & `USO Style Reference` (`PositiveOnly` `control_slots`) | `57.79 ms` / `49.40 ms` | `55.16 ms` / `29.43 ms` | `1.05x` / `1.68x` | `cos = 0.999992` (`PositiveOnly` uncond exact `0.0` diff) |
| `SD1.5` + `ControlNet v1.1` (Standard & ACN `0.825^(12-i)` + Spatial Mask) | `34.79 ms` / `43.25 ms` | `13.44 ms` / `13.43 ms` | `2.59x` / `3.22x` | `cos = 0.999992` |
| `SD1.5` + `T2I-Adapter` & `IP-Adapter` (Standard / `PerceiverResampler` Plus) | `84.27 ms` / `29.69 - 31.20 ms` | `9.73 ms` / `9.80 - 9.77 ms` | `8.66x` / `3.03 - 3.19x` | `cos = 0.999991 - 0.999992` |
| `SDXL` + `ControlNet-Union`, `T2I-Adapter`, & `ControlLLLite` | `84.09` / `79.93` / `104.62 ms` | `15.99` / `10.97` / `13.45 ms` | `5.26x` / `7.29x` / `7.78x` | `cos = 0.999990 / 0.999991 / 0.999593` |
| `Z-Image Fun ControlNet` (`2.1-lite` `3L` & `2.1` `15L`) | `33.46 ms` / `43.94 ms` | `13.86 ms` / `18.22 ms` | `2.41x` / `2.41x` | `cos = 0.999750 / 0.999837` |
| `Qwen-Image 20B` `DiffSynth BlockWise` (`60L`) & `Qwen-2512 Fun` | `91.69 ms` / `80.45 ms` | `37.40 ms` / `37.08 ms` | `2.45x` / `2.17x` | `cos = 0.997121 / 0.999905` |
| `MiniMax-H3 INT8` + `MiniMax-H3 Fun ControlNet Union INT8 ConvRot` | `86.90 ms` | `26.36 ms` (`50.11 ms` unified RPC) | `3.30x` | `cos = 0.999305` (`max_abs = 0.0` unified parity) |
| `Wan 2.1 Fun Control` (`Zero-VAE`) & `Fun Inpaint` (`FLF2V` `4x` causal mask) | `34.77 ms` / `35.58 ms` | `3.86 ms` / `3.84 ms` | `9.01x` / `9.27x` | `slot_vs_direct max_abs = 0.0` (`cos = 0.9985+`) |
| Unified `RES4LYF` (`res_2s/2m`, `deis_2m`, `bongmath` SDE) + `UniPC` + `MVEx` Soft Diff | `Z-Image-Turbo` (4-6 steps) | `50.35 - 50.51 ms` (1-eval/step), `85.18 ms` (`res_2s`) | Single `CFGGuider` loop | `MVEx` `mask=0` `max_abs = 0.0`, `4/4` progress frames |

### 5. Multi-GPU Scaling, Multi-Workflow `DaemonCluster`, Zero-Copy `CUDA IPC`, & Autoregressive LLM/VLM

| Multi-GPU / Daemon / LLM Workload | 1-GPU / Baseline | `dinkster-runtime` (`1-2x RTX PRO 6000`) | Scaling / Result | Parity / Invariant |
| :--- | :---: | :---: | :---: | :---: |
| `Wan 2.2` 14B 2-GPU `Window` (4-window) & `Guidance` (Split-CFG `CFG=5.0`) | `0.909s` / `1.354s` per step | `0.481s` / `0.719s` per step | `1.89x` / `1.88x` | `cos = 1.000000` (`Guidance` bit-exact `0.0` diff) |
| `NextDiT` `Z-Image` & `Flux.1-dev` 2-GPU `Guidance` / `Window` MultiDiffusion | `1,191 ms` / `1,095 ms` | `629 ms` / `590 ms` (`0` per-family MGPU code) | `1.89x` / `1.85x` | `cos = 1.000000` |
| `1 GPU` x `2` Concurrent Workflows (`SD1.5` + `Z-Image` on `device=0`, `22 GiB`) | Budget-aware LRU co-residency | `2` hot co-resident models (`27.35 ms` / `83.42 ms`) | `0 B` parked on switch | `100%` hot cache hits |
| `2 GPUs` x `2` Simultaneous Workflows (`Z-Image` GPU 0 `\|\|` `SDXL` GPU 1) | `1,480.81 ms` sequential sum | `964.18 ms` concurrent wall (`99.8%` overlap) | `1.54x` wall speedup | Automatic cache-affinity routing |
| `2-GPU` Gang (`Guidance` `res_2s`) -> `2x` Concurrent `1-GPU` Solo Reuse | Shared per-GPU `DeviceSlot`s | `94.71 ms` Gang -> `[GPU 0, GPU 1]` Solo `[true, true]` hits | `0` duplicate Multi-GPU VRAM | `cos = 1.000000`; `2` total cached instances |
| `CUgraph`-Safe Intra-Step `op='cancel'` + Dynamic `set_vram_budget` Trim | Mid-step multi-tile `res_2s` abort | `53.49 ms` cancel unwind; `1 GiB` trim freed `12.51 GiB` | 8-block `CUgraph` chunks | Post-cancel `CUgraph` healthy; `0 B` final VMM |
| Zero-Copy `CUDA IPC` (`z_image_turbo_nvfp4` via `diffusion_step`) + Daemon Boot | In-band socket wire copy | `0 B` req/resp wire copy (`38.83 ms`), `67.04 ms` cold-boot | `0.178 ms` `ping` RTT | `max_abs_diff = 0.0` vs in-band |
| `Qwen3-VL-32B NVFP4-AWQ` Prefix KV Cache (`24 GiB` Daemon) | `376.18 ms` full encode | `72.15 ms` prefix-cached continuation (`12.99 GiB` VMM) | `5.21x` prefix speedup | `cos = 0.999998` vs full encode |
| `Qwen3-0.6B` / `4B` / `VL-8B` Decode (`BF16`, `INT8`, `W4A8`, `NVFP4`, `TP=2`, `PP=2`) | `22.4 - 58.3 tok/s` (Python) | `731.5 tok/s` (`0.6B`), `302.1 tok/s` (`4B W4A8`), `241.2 tok/s` (`8B NVFP4`), `198.1 tok/s` (`8B INT8 TP=2`) | `3.69x - 12.89x` decode | `100%` bit-exact greedy & `PP=2` tokens |

Raw benchmark and parity JSON records are stored in `benches/results/`.

## CUDA examples

These are separate examples for the release build. The first starts a local
Unix socket server. The second requires the H3 weights and matching reference
noise. Inspect `bench-worker --help` before selecting variants and paths.

```bash
# Launch persistent multi-workflow multi-GPU binary-framed inference daemon:
./target/release/dinkster-cli serve --unix-socket /tmp/dinkster.sock --budget-gib 24 --devices auto

# Run isolated multi-budget MiniMax-H3 benchmark worker:
./target/release/dinkster-cli bench-worker \
  --budget-gib 24 \
  --dit-variant pruned_int8 \
  --vae-variant fp16 \
  --steps 20 \
  --attn-mode sol_ck_int8 \
  --cache-mode easy \
  --golden-noise-path /path/to/goldens_pruned_int8_lora1_fp16.safetensors \
  --out-json ./benches/results/run_24gib.json
```
