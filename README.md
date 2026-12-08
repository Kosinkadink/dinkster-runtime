# dinkster-runtime

`dinkster-runtime` is a native, PyTorch-free Rust inference and training-ready execution runtime designed for ComfyUI-compatible checkpoints (`.safetensors`, `.gguf` v2/v3, safe weights-only `.ckpt` / `.pt` / `.pth`, `comfy_quant` `FP8` / `FP8+SVD` / `MXFP8` / `NVFP4` / `INT8` / `W4A8` / heterogeneous `MixedSiblings`, LoRAs, and native `AnimateDiff-Evolved` motion modules) across `8 GiB` to `96 GiB` single- and multi-GPU systems.

## Workspace Crates

- `crates/dinkster-hal` -- Multi-backend Hardware Abstraction Layer (`ComputeBackend`), zero-`cudaMalloc` CUDA Driver VMM physical page allocator (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`), cross-process zero-copy `CUDA IPC` (`CudaIpcScope` with `[u8; 64]` `cudaIpcMemHandle_t` slab deduplication + `CudaIpcExportAllocation`), Windows WDDM (`IDXGIAdapter3`) `Local` vs `NonLocal` Shared GPU Memory anti-spillover governor, 2 MiB `MADV_HUGEPAGE` + `cudaHostRegister` parallel pinned DMA arenas, `CUgraph` capture/replay, `cuBLASLt` matrix primitives (including Blackwell `VEC32_UE8M0` `MXFP8` and cross-rank deterministic heuristic autotuning), and CPU-stub CI fallback (`dk_no_cuda`).
- `crates/dinkster-kernels` -- Fused CUDA kernels: vendored CUTLASS CuTe FlashAttention-2 (`dk_fa2_fwd` across `head_dim = 40, 64, 80, 128, 160` with zero-LSE inference elision, 2-CTA/SM Blackwell `sm_120` scheduling, and 1-warp-per-head Tensor Core WMMA short-sequence `sq <= 32` dispatch) + GQA Split-KV FlashDecoding (`dk_fa2_splitkv_decode`), Blackwell `sm_120a` `NVFP4` (`m16n8k64`) + `MXFP8` (`dk_mxfp8_quantize_act_swizzled` with fused `GeluTanh` + `dk_mxfp8_dequant_tile` + `dk_mxfp8_gemv_fused_bf16`) + native compact `GGUF` (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K` L2-tiled dequant & `M=1` GEMV), CUTLASS fused INT8 dequantization GEMM (`cutlass_int8_dequant` & `cutlass_int8_dequant_residual`), fused `convrot64` Hadamard rowwise quantizer, fused `M=1` `BF16` & `INT8 ConvRot` GEMVs (`dk_bf16_gemv_fused`, `dk_int8_gemv_convrot_fused`), on-device parallel LLM token sampler (`dk_llm_sample_token_bf16`), zero-transpose strided `comfy_kitchen_int8` Tensor-Core attention (`ck_int8_sdpa_strided`), block-sparse `sol_attn` (`launch_sol_attn`), unified ComfyUI `[..., D/2, 2, 2]` `EmbedND` RoPE (`dk_rms_rope_2x2_strided_bf16`) + strided Split-RoPE (`dk_strided_rms_split_rope_bf16`), L2-cache-tiled `48 MiB` NHWC 2D `im2col` (`dk_im2col_2d_slice_nhwc_bf16`), `GroupNorm32 + SiLU` (`dk_groupnorm_silu_nhwc_bf16`), `GEGLU` (`dk_geglu_bf16`), `AnimateDiff` temporal transforms (`dk_ad_*`), `AdaLN` / `SwiGLU`, causal 3D convolutions, and `BigVGAN` `SnakeBeta` / Kaiser-sinc filters.
- `crates/dinkster-safetensors` -- Unified `WeightArchive` (`SafetensorsFile`) spanning zero-copy `mmap` `.safetensors`, native zero-Python `.gguf` v2/v3 (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` with compact raw block preservation and automatic `[in, out] -> [out, in]` logical shape mapping), and safe weights-only legacy PyTorch `.ckpt` / `.pt` / `.pth` ZIP + restricted Pickle VM loading (zero arbitrary code execution) with Rayon-parallel direct-to-arena `write_bf16_into`, `comfy_quant` (`FP8`, `.scale_weight`, `MXFP8`, `NVFP4`, `INT8`, `W4A8`) layout metadata parsing, and ComfyUI LoRA archive loading with deterministic CRC32 layer seeding.
- `crates/dinkster-nn` -- Composable neural & compiler primitives (`LinearSpec` & `LinearEncoding` spanning `Dense`, `Fp8E4M3` + `SVD`, `MxFp8` + `SVD`, `Gguf`, `NvFp4` + `SVD`, `Int8ConvRot`, `W4A8ConvRot` + `SVD`, and heterogeneous `MixedSiblings`; shared model-agnostic `UlyssesAttentionContext` & `exec_attention_bf16`), deterministic multi-stage **`VramOrchestrator` & `ExactFootprint` / `ParkableStage`** (zero-ghost-parameter VMM accounting + `< 10 ms` `cuMemUnmap` stage parking to 2 MiB hugepage pinned RAM with `0` residual VMM bytes), unified zero-recalculation scheduled & conditioning-scoped **`AdapterHookRuntime`** (unifying `comfy/hooks.py` `HookKeyframeGroup` + per-lane `ConditioningScope` + spatial/temporal masks with `CUgraph`-safe `bypass_lora` across `BF16` and `INT8 ConvRot`, `< 0.05 ms` step scale transitions, and fused `B=2` per-lane CFG batching), generalized N-D **`CompositeWindowPlan` & `GpuWindowMergeWorkspace`** (Cartesian `Temporal x Spatial2D` MultiDiffusion, modulo seamless wrap tiling, static totality proofs, duplicate-occurrence-safe `FP32` accumulate-then-normalize, upstream ComfyUI `CORE-761` `5n+2` AV chunk alignment + sequential warmup, and `Geiru` `Keystone`/`Capstone`/`Late Lock`/scheduled `Context Noise` long-video anti-drift anchors), declarative `SequenceLayout` & `DiTBlockRecipe`, stackable `AttentionConfig` (`FlashBf16`, `ComfyKitchenInt8`, `SolSparseConfig`), orthogonal step caches (`EasyCache` and `LazyCache` across both `BF16` and `INT8`), native Rust training interfaces (`TrainableBlock`, `AdapterGradSlot`, `ActivationCheckpointRing`), `GpuLoraMerger`, `ScheduleHoister`, and 8-block-chunked `CUgraph`-safe (`PREFIX_GRAPH_CHUNK_BLOCKS = 8`) heterogeneous `VarArena` + 2 MiB hugepage zero-copy pinned offload + 3-slot DMA lookahead `BlockStreamer`.
- `crates/dinkster-samplers` -- Model-agnostic single- & dual-stream diffusion ODE/SDE solvers, CFG guidance, & N-D windowed orchestration (`DiffusionVelocityModel` GAT trait, `WindowedVelocityEvaluator` with single-pass `forward_joint_windows_override`, `CFGGuider` unifying stock ComfyUI & native `RES4LYF` exponential-integrator solvers `Euler`, `EulerAncestral`, `Heun`, `ResMultistep`, `Dpmpp2m`, `Dpmpp2mSde`, `Dpmpp3mSde`, `UniPc`, `Res2s`, `Res2m`, `Res3s`, `Res3m`, `Deis2m`, `Deis3m`, schedulers `Simple`, `Normal`, `Karras`, `Exponential`, `SgmUniform`, `DdimUniform`, `LinearQuadratic`, `Beta`, `Beta57`, `BongTangent`, `bongmath` mean-and-variance-preserving flow/EDM `SdeOptions` with `sub_stage_noise`, `MVEx` smoothstep `DifferentialDiffusionConfig` + causal `17k+5`/`4k+1`/`8k+1` `2x2`-patch-exact `pool_causal_patch_mask_3d`, streaming step progress callbacks, and `CUgraph`-safe inter-step & intra-step cancellation).
- `crates/dinkster-models` -- Zero-exception unified `DiffusionModel` contract (`load_any_diffusion_model`, `detect_diffusion_family`, `sample_diffusion_model_dual_f32`, `sample_diffusion_gang_borrowed_f32`) and blanket Multi-GPU `UniversalMultiGpuEngine` across **100% of diffusion families** -- including **MiniMax H3 & H3-Image** (`UnifiedMiniMaxH3Model` wrapping `MiniMaxH3Model` 50-layer Joint Audio-Video DiT + `16.84 MP` `MiniMax-H3-Image` + `MiniMaxH3FunControl` `control_slots` + `CodecOPSD` 3D-RoPE-preserving sparse `Ref2VA` reference pruning + park-aware cached `TokenRefiner` + 3D/2D/1D VAEs), **LTX-2.5 22B** (`UnifiedLtx2Model` wrapping `Ltx2AvModel` 48-layer Joint Audio-Video DiT + park-aware cached 8-layer text connectors), **Flux MMDiT & Chroma** (`Flux.1-schnell`, `Flux.1-dev`, `Flux.2-Klein 4B`, `Flux.2-dev 32B`, `Chroma` `Approximator`), **Qwen-Image** (`BF16`, `FP8`, `fp8mixed`), **NextDiT** (`Z-Image`, `Lumina2`, `OmniGen2`), **Wan Video DiT + VACE + Causal 3D VAEs** (`Wan 2.1`, `Wan 2.2` `5B`/`14B`, `Wan VACE`, `WanVaeEngine`), **ConvUNet + ControlNet + Native AnimateDiff-Evolved + AutoencoderKL**, **Native Text & Vision Encoders** (`CLIP-L/G`, `T5-XXL`/`UMT5-XXL`, IEEE `FP32` `CLIP-ViT`/`SigLIP`), and **Autoregressive LLM / VLM Decode** (`Qwen3LlmModel` & `Qwen3MultiGpuEngine`).
- `crates/dinkster-ffi` & `python/dinkster_runtime` -- Zero-dependency `ctypes` C-ABI zero-copy GPU device-pointer `ModelPatcher` bridge and multi-connection `DKSV` v1 daemon client (`clone_connection`, `WireTensor.from_cuda_ipc`, `diffusion_step`, `diffusion_sample` with streaming `on_progress` frames, `cancel`, `park_models`, `unload_models`, `trim_host_cache`, `set_vram_budget`) passing PyTorch CUDA pointers directly across processes with `0` wire payload bytes and ~0 MB PyTorch model VRAM (`9.1 - 60.0 MiB`).
- `crates/dinkster-cli` -- Multi-Workflow Multi-GPU persistent binary-framed socket daemon (`serve` backed by `DaemonCluster`, `SharedArchiveRegistry`, budget-aware LRU co-residency, automatic hot/parked cache-affinity GPU routing, zero-duplication Solo + Multi-GPU Gang lease arbitration, streaming progress frames, and `CUgraph`-safe inter-step & intra-step `op='cancel'`), seam-by-seam parity verifier (`verify-parity`), offline 4-bit + `SVDQuant` checkpoint quantizer (`quantize`), and isolated multi-budget benchmark runner.

## Measured MiniMax H3 Results (RTX PRO 6000 Blackwell, 8 GiB -> 96 GiB)

### 1. Flagship `pruned_int8` DiT + 8-Step Turbo LoRA + FP16 Video VAE (`832x480`, 56 frames + stereo 24 kHz audio)

| VRAM Budget | `dinkster-inference` + `comfy-aimdo` + `comfy-kitchen` | `dinkster-runtime` (CUTLASS + `FlashBf16`) | `dinkster-runtime` (`ck_int8` + `sol_attn`) | Peak NVML VRAM (Base -> Rust) |
| :--- | :---: | :---: | :---: | :---: |
| `96 GiB` | `17.12s` (`14.02s` w/ `sol_ck_int8`) | `13.39s` (`1.28x`) | `12.02s` (`0.482s` warm step) | `36,438 MiB` -> `24,052 MiB` (`-34.0%`) |
| `48 GiB` | `14.70s` | `13.73s` (`1.07x`) | -- | `36,438 MiB` -> `24,052 MiB` (`-34.0%`) |
| `24 GiB` | `27.79s` (`28.86s` w/ `sol_ck_int8`) | `13.40s` (`2.07x`) | `12.00s` (`2.41x` total, `5.33x` DiT) | `24,034 MiB` -> `24,052 MiB` (`50/50` resident) |
| `16 GiB` | `36.27s` | `16.71s` (`2.17x`) | -- | `15,438 MiB` -> `16,186 MiB` (`35/50` resident) |
| `12 GiB` | `38.31s` (`39.45s` w/ `sol_ck_int8`) | `18.00s` (`2.13x`) | `17.20s` (`2.29x` total, `4.45x` DiT) | `11,310 MiB` -> `12,052 MiB` (`24/50` resident) |
| `8 GiB` | `39.24s` (`41.20s` w/ `sol_ck_int8`) | `19.35s` (`2.03x`) | `19.12s` (`2.15x` total, `3.83x` DiT) | `6,872 MiB` -> `7,932 MiB` (`14/50` resident) |

### 2. Unpruned 32 GB `full_int8` DiT (4 Steps, No LoRA, FP16 Video VAE)

| VRAM Budget | `dinkster-inference` Baseline | `dinkster-runtime` | Speedup | Peak NVML VRAM (Base -> Rust) |
| :--- | :---: | :---: | :---: | :---: |
| `96 GiB` | `13.58s` | `12.65s` | `1.07x` | `49,250 MiB` -> `24,052 MiB` (`-51.2%`) |
| `24 GiB` | `26.03s` | `12.68s` | `2.05x` | `24,034 MiB` -> `24,052 MiB` (`50/50` resident) |
| `12 GiB` | `34.86s` | `14.35s` | `2.43x` | `11,310 MiB` -> `11,938 MiB` (`24/50` resident) |
| `8 GiB` | `36.19s` | `14.94s` | `2.42x` | `6,872 MiB` -> `7,820 MiB` (`14/50` resident) |

### 3. Orthogonal `EasyCache` & `LazyCache` (Pure Unquantized `BF16` vs `INT8`, 20 Steps)

| Precision & Mode (20 Steps) | Budget | Python Wall (DiT) | Rust Wall (DiT) | Speedup | Skipped Steps (Py / Rust) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Pure BF16` + `None` | `96 GiB` | `42.15s` (`24.64s`) | `32.01s` (`21.41s`) | `1.32x` (`-14.9 GiB` VRAM) | `0` / `0` |
| `Pure BF16` + `EasyCache` | `96 GiB` | `26.62s` (`17.59s`) | `24.56s` (`14.00s`) | `1.08x` (`1.26x` DiT) | `7/20` `[6..18]` (exact match, `24.69 dB` PSNR) |
| `Pure BF16` + `LazyCache` | `96 GiB` | `28.63s` (`19.56s`) | `25.97s` (`15.11s`) | `1.10x` (`1.29x` DiT) | `5/20` / `6/20` |
| `Pure BF16` + `EasyCache` | `24 GiB` | `35.79s` (`25.28s`) | `28.81s` (`18.67s`) | `1.24x` (`1.35x` DiT) | `7/20` `[6..18]` (exact match) |
| `INT8` + `EasyCache` (no `ck_int8`) | `8 GiB` | `38.50s` (`22.25s`) | `22.14s` (`11.26s`) | `1.74x` (`1.98x` DiT) | `7/20` `[6..18]` (exact match) |
| `INT8` + `sol_ck_int8` + `EasyCache` | `24 GiB` | `26.69s` (`18.25s`) | `15.50s` (`6.33s`) | `1.72x` (`2.88x` DiT) | `8/20` / `7/20` |
| `INT8` + `sol_ck_int8` + `EasyCache` | `8 GiB` | `38.09s` (`21.92s`) | `21.22s` (`10.37s`) | `1.79x` (`2.11x` DiT) | `8/20` / `7/20` |

### 4. MiniMax H3 Modes (`FL2VA+AddGuide`, `Ref2VA`) & Window-Fused `Context Windows` (`8 GiB` -> `96 GiB`)

| Workflow / Mode (`ck_int8`) | Budget | Python Wall (Sample) | `dinkster-runtime` Wall (Sample) | Speedup | PyTorch DiT VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `H3 FL2VA + AddGuide` (`8` steps, Python Bridge) | `8 GiB` | `21.63s` (`21.37s`) | `12.84s` (`12.51s`) | `1.68x` (`1.86x` warm) | `6,301 MiB` -> `28.6 MiB` (`20,859 MiB` @ 24G) |
| `H3 Ref2VA` (`<Picture 1> + <Audio 1>`, `4` steps, Bridge) | `8 GiB` | `14.48s` (`14.18s`) | `9.23s` (`8.89s`) | `1.57x` (`1.76x` warm) | `6,225 MiB` -> `28.6 MiB` (`20,785 MiB` @ 24G) |
| `H3 Context Windows` (`3` windows/step, `vid_t=33`) | `96 GiB` | `16.82s` (`16.56s`) | `--` (`14.07s` CLI) | `1.18x` DiT (`2.65x` step 0) | `20,805 MiB` -> `56.4 MiB` (Bridge) |
| `H3 Context Windows` (`3` windows/step, `vid_t=33`) | `8 GiB` | `48.18s` (`47.92s`) | `32.64s` Bridge (`28.19s` CLI) | `1.70x` CLI DiT (`3.71x` step 0) | `4,921 MiB` -> `56.4 MiB` (Bridge) |

### 5. Second Model Family (`v4` Fused + CuTe FA2 + Zero-Copy Bridge): `LTX-2.5 22B` Joint Audio-Video DiT (`768x512`, 129 Frames + Stereo Audio, 8 Distilled Steps)

| VRAM Budget | Attention | Python Sample (`warm` / `load+sample`) | `dinkster-runtime` Sample (`warm` / `load+sample`) | DiT Speedup | Parity / Bridge Notes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `96 GiB` | `SDPA` / `CuTe FA2` | `6.76s` (`0.460s` / `7.28s`) | `3.71s` (`0.419s` / `7.55s`) | `1.82x` (`-40.2 ms/step` warm) | `0.9968` step-0 video cos, `30.05 dB` audio SQNR |
| `96 GiB` | `ck_int8` | `6.49s` (`0.423s` / `7.01s`) | `3.50s` (`0.393s` / `7.35s`) | `1.85x` (`-30.0 ms/step` warm) | Bridge warm `0.394s`, Torch VRAM `48.3 MiB` (`26.63 dB` PSNR) |
| `24 GiB` | `ck_int8` | `6.53s` (`0.426s` / `7.06s`) | `3.52s` (`0.396s` / `7.36s`) | `1.86x` (`-30.5 ms/step` warm) | `48/48` blocks resident; Bridge warm `0.395s`, Torch `48.3 MiB` |
| `8 GiB` | `SDPA` / `CuTe FA2` | `18.91s` (`1.310s` / `19.43s`) | `6.67s` (`0.788s` / `10.18s`) | `2.83x` (`1.91x` total) | `13/48` resident, zero low-VRAM offload drift |
| `8 GiB` | `ck_int8` | `18.77s` (`1.292s` / `19.30s`) | `6.71s` (`0.793s` / `10.30s` CLI, `10.81s` Bridge) | `2.80x` (`1.87x` total) | Bridge warm `0.760s`, Torch VRAM `48.3 MiB` |

### 6. CuTe FlashAttention-2 (`FlashBf16`) vs PyTorch cuDNN 9 `SDPA` on `MiniMax H3` (8 Steps, `cache=none`)

| Variant | Budget | PyTorch cuDNN 9 `SDPA` Sample (`warm`) | `dinkster-runtime` `CuTe FA2` Sample (`warm`) | DiT Speedup |
| :--- | :---: | :---: | :---: | :---: |
| `pruned_int8 + LoRA` | `96 GiB` | `7.59s` (`0.6171s`) | `4.83s` (`0.6046s`, `-12.5 ms/step` faster) | `1.57x` |
| `pruned_int8 + LoRA` | `24 GiB` | `19.20s` (`1.4834s`) | `4.86s` (`0.6080s`, `50/50` resident) | `3.95x` |
| `pruned_int8 + LoRA` | `8 GiB` | `23.29s` (`1.7958s`) | `6.69s` (`0.8334s`, `14/50` resident) | `3.48x` |
| `pruned_bf16 (40 GB) + LoRA` | `96 GiB` | `10.84s` (`0.9612s`) | `7.86s` (`0.9839s`, `-14.9 GiB` VRAM) | `1.38x` |
| `pruned_bf16 (40 GB) + LoRA` | `24 GiB` | `18.81s` (`1.9009s`) | `11.06s` (`1.3756s`, `27/50` resident) | `1.70x` |

### 7. SOTA Autoregressive LLM / VLM Text Decode (`128`-Token Prefill + `256` Decoded Tokens, Warm `CUgraph`)

| Model | Budget | `dinkster-inference` (`CLIP.generate`) Prefill / Decode | `dinkster-runtime` (`Qwen3LlmModel`) Prefill / Decode | Decode Speedup | Effective HBM Bandwidth |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-0.6B BF16` | `96 / 24 / 8 GiB` | `2,087 tok/s` / `56.7 - 58.3 tok/s` (`17.2 ms/tok`) | `60,492 tok/s` (`2.12 ms`) / `731.5 tok/s` (`1.367 ms/tok`) | `12.54x - 12.89x` | `872.0 GB/s` (`48.7%` of `1,792 GB/s`) |
| `Qwen3-4B BF16` | `96 / 24 GiB` | `1,869 tok/s` / `43.7 tok/s` (`22.9 ms/tok`) | `17,049 tok/s` (`7.51 ms`) / `161.2 tok/s` (`6.203 ms/tok`) | `3.69x` (`9.12x` prefill) | `1,297.0 GB/s` (`72.4%` of `1,792 GB/s`) |
| `Qwen3-4B BF16` | `8 GiB` | `302 tok/s` / `9.6 tok/s` (`103.6 ms/tok`) | `1,723 tok/s` (`74.3 ms`) / `13.6 tok/s` (`73.55 ms/tok`) | `1.41x` (`5.71x` prefill) | `109.4 GB/s` (`7,814 MiB` NVML) |
| `Qwen3-VL-8B INT8 ConvRot` | `96 / 24 GiB` | `2,161 tok/s` / `22.4 tok/s` (`44.6 ms/tok`) | `17,221 tok/s` (`7.43 ms`) / `155.3 tok/s` (`6.441 ms/tok`) | `6.92x` (`7.97x` prefill) | `1,271.8 GB/s` (`71.0%` of `1,792 GB/s`) |
| `Qwen3-VL-8B INT8 ConvRot` | `8 GiB` | `483 tok/s` / `8.4 tok/s` (`119.5 ms/tok`) | `1,641 tok/s` (`78.0 ms`) / `12.5 tok/s` (`80.26 ms/tok`) | `1.49x` (`3.40x` prefill) | `102.1 GB/s` (`7,770 MiB` NVML) |

### 8. UNet (`SD1.5`, `SDXL`, Native `AnimateDiff-Evolved`) & Modern DiT (`Flux.1`, `Flux.2` 4B/32B, `Wan 2.1/2.2`) vs Latest Upstream ComfyUI (`237920d`, Dec 2026)

Benchmarked head-to-head against latest `Comfy-Org/ComfyUI` (`237920d`, `torch 2.15.0+cu132`, `cuDNN 9.26`, `comfy-aimdo 0.6.2` DynamicVRAM, `comfy-kitchen 0.2.42`, `cuda_malloc` active) + `Kosinkadink/ComfyUI-AnimateDiff-Evolved` (`9257651`, v1.6.0) on RTX PRO 6000 Blackwell across `96 GiB`, `24 GiB`, and `8 GiB` VRAM budgets:

| Model & Workload | Budget | ComfyUI (`237920d`) Load / Denoise (`Warm`) / Total | `dinkster-runtime` Bridge Load / Denoise (`Warm`) / Total | Speedup (Denoise / E2E) | NVML Peak (PyTorch Alloc): Comfy -> Rust | Parity (`1-step cos`, `SQNR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Flux.2-Klein 4B` (`1024x1024`, 8s) | `24 GiB` | `1.71s` / `1.28s` (`107.3 ms`) / `3.01s` | `1.59s` / `1.11s` (`104.0 ms`) / `2.71s` (CLI: `1.00s` den) | `1.16x` / `1.11x` | `8,160` -> `8,402 MiB` (`7,801` -> `37.5 MiB`) | `0.999783`, `33.62 dB` |
| `Flux.2-Klein 4B` (`1024x1024`, 8s) | `8 GiB` | `1.56s` / `1.74s` (`146.9 ms`) / `3.31s` | `1.62s` / `1.28s` (`122.7 ms`) / `2.92s` (`19/25` res) | `1.36x` / `1.13x` | `6,850` -> `7,452 MiB` (`6,097` -> `37.5 MiB`) | `0.999783`, `33.62 dB` |
| `Flux.2-dev 32B` (`60 GB`, `1024`, 8s) | `96 GiB` | `11.11s` / `6.74s` (`789.8 ms`) / `17.87s` | `7.58s` / `6.53s` (`782.1 ms`) / `14.14s` (`56/56` res) | `1.03x` / `1.26x` | `62,788` -> `63,374 MiB` (`62,259` -> `60.0 MiB`) | `0.999918`, `37.87 dB` |
| `Flux.2-dev 32B` (`60 GB`, `1024`, 8s) | `24 GiB` | `8.20s` / `13.51s` (`1636.9 ms`) / `21.73s` | `9.84s` / `13.78s` (`1675.9 ms`) / `23.65s` (`12/56` res) | `0.98x` / `0.92x` | `24,208` -> `23,908 MiB` (`21,917` -> `60.0 MiB`) | `0.999918` (`0` offload drift) |
| `Flux.1-schnell` (`1024x1024`, 4s) | `96 GiB` | `4.81s` / `1.28s` (`225.8 ms`) / `6.11s` | `2.99s` / `1.17s` (`221.2 ms`) / `4.17s` (`57/57` res) | `1.10x` / `1.46x` | `23,460` -> `23,764 MiB` (`23,028` -> `13.5 MiB`) | `0.999992`, `47.77 dB` (`52.6 dB` 4s) |
| `Flux.1-dev` (`1024x1024`, 12s) | `96 GiB` | `4.75s` / `3.16s` (`231.0 ms`) / `7.92s` | `2.94s` / `2.95s` (`222.5 ms`) / `5.91s` (CLI: `2.88s` den) | `1.07x` / `1.34x` | `23,492` -> `23,784 MiB` (`23,048` -> `13.5 MiB`) | `0.999988`, `46.03 dB` |
| `Flux.1-dev` (`1024x1024`, 12s) | `24 GiB` | `4.74s` / `3.36s` (`236.8 ms`) / `8.11s` | `2.97s` / `2.95s` (`222.9 ms`) / `5.93s` (`57/57` res!) | `1.14x` / `1.37x` | `23,008` -> `23,716 MiB` (`22,625` -> `13.5 MiB`) | `0.999988`, `46.03 dB` |
| `Flux.1-dev` (`1024x1024`, 12s) | `8 GiB` | `3.49s` / `8.24s` (`652.6 ms`) / `11.74s` | `3.24s` / `8.22s` (`658.7 ms`) / `11.47s` (`8/57` res) | `1.00x` / `1.02x` | `6,976` -> `7,470 MiB` (`6,273` -> `13.5 MiB`) | `0.999988` (`0` offload drift) |
| `Wan 2.2 TI2V 5B` (8s) | `24 GiB` | `2.22s` / `1.09s` (`78.5 ms`) / `3.34s` | `1.49s` / `0.85s` (`74.7 ms`) / `2.37s` (`30/30` res) | `1.28x` / `1.41x` | `10,024` -> `10,310 MiB` (`9,756` -> `20.4 MiB`) | `0.999817`, `34.37 dB` (`[B,L]` `0.999809`) |
| `Wan 2.2 TI2V 5B` (8s) | `8 GiB` | `1.99s` / `2.02s` (`189.6 ms`) / `4.03s` | `1.62s` / `1.65s` (`171.7 ms`) / `3.30s` (`18/30` res) | `1.22x` / `1.22x` | `6,574` -> `6,958 MiB` (`6,262` -> `20.4 MiB`) | `0.999817`, `34.37 dB` |
| `Wan 2.2 T2V 14B` (6s, `CFG=5`) | `96 GiB` | `5.82s` / `2.33s` (`310.8 ms`) / `8.18s` | `3.74s` / `2.02s` (`293.8 ms`) / `5.78s` (CLI: `1.91s` den) | `1.15x` / `1.42x` | `27,946` -> `28,568 MiB` (`27,629` -> `16.3 MiB`) | `0.999792`, `33.78 dB` (`Wan 2.1`: `0.999871`) |
| `Wan 2.2 T2V 14B` (6s, `CFG=5`) | `24 GiB` | `5.51s` / `3.17s` (`444.2 ms`) / `8.71s` | `3.73s` / `2.83s` (`422.2 ms`) / `6.59s` (`31/40` res) | `1.12x` / `1.32x` | `23,152` -> `23,380 MiB` (`22,685` -> `16.3 MiB`) | `0.999792` (`0` offload drift) |
| `Wan 2.2 T2V 14B` (6s, `CFG=5`) | `8 GiB` | `4.18s` / `5.87s` (`896.2 ms`) / `10.08s` | `3.95s` / `5.40s` (`848.3 ms`) / `9.38s` (`7/40` res) | `1.09x` / `1.07x` | `6,832` -> `7,188 MiB` (`6,183` -> `16.3 MiB`) | `0.999792` (`0` offload drift) |
| `SDXL 1.0 + VAE` (`1024x1024`, 20s) | `24 GiB` | `1.75s` / `1.84s` (`68.7 ms`, VAE `235 ms`) / `3.92s` | `2.38s` / `1.68s` (`64.6 ms`, VAE `173 ms`) / `4.24s` (CLI: `1.45s` den) | `1.10x` (`1.36x` VAE) | `17,096` -> `7,748 MiB` (`-54.7%` VRAM!) | `0.999995`, `50.37 dB` (VAE `54.01 dB` PSNR) |
| `SDXL 1.0 + VAE` (`1024x1024`, 20s) | `8 GiB` | `1.74s` / `1.85s` (`69.0 ms`, tiled VAE `2609 ms`*) / `6.30s` | `2.38s` / `1.67s` (`64.7 ms`, full VAE `173 ms`) / `4.22s` | `1.11x` / `1.49x` (`15.0x` VAE) | `8,300` -> `7,748 MiB` (`7,676` -> `36.5 MiB`) | `0.999995`, `50.37 dB` (`0` tiling seams!) |
| `SD1.5 (.safetensors) + VAE` (`512`, 20s) | `24 GiB` | `0.61s` / `1.09s` (`29.4 ms`, VAE `176 ms`) / `1.97s` | `1.30s` / `0.66s` (`14.2 ms`, VAE `50 ms`) / `2.02s` (CLI: `0.44s`, `13.0 ms`) | `1.65x` (`2.07x` warm, `3.48x` VAE) | `5,128` -> `2,710 MiB` (`-47.2%` VRAM!) | `0.999996`, `50.83 dB` (VAE `50.83 dB` PSNR) |
| `SD1.5 (legacy .ckpt) + VAE` (`512`, 20s) | `24 GiB` | `2.91s` / `1.02s` (`28.0 ms`, VAE `182 ms`) / `4.17s` | `3.55s` / `0.59s` (`14.2 ms`, VAE `50 ms`) / `4.19s` | `1.73x` (`1.97x` warm, `3.63x` VAE) | `5,128` -> `2,710 MiB` (`-47.2%` VRAM!) | `0.999996`, `50.79 dB` (20s `0.998163`) |
| `SD1.5 + AnimateDiff v2` (`16f`, 20s) | `24 GiB` | `2.12s` / `4.35s` (`202.1 ms`) / `6.60s` | `1.58s` / `4.77s` (`218.9 ms`) / `6.42s` | `0.91x` / `1.03x` | `5,160` -> `5,446 MiB` (`4,599` -> `19.8 MiB`) | `0.999820`, `34.43 dB` (`v3`: `0.999808`) |
| `SD1.5 + AnimateDiff v2` (`32f`, `ctx=16`) | `24 GiB` | `2.11s` / `13.98s` (`692.5 ms`) / `16.22s` | `1.53s` / `15.12s` (`744.9 ms`) / `16.72s` | `0.92x` / `0.97x` | `5,160` -> `5,492 MiB` (`4,612` -> `39.7 MiB`) | `0.999825`, `34.57 dB` (`24f`: `0.999829`) |
| `SD1.5 + AnimateDiff v2` (`32f`, `ctx=16`) | `8 GiB` | `2.11s` / `14.20s` (`702.3 ms`) / `16.44s` | `1.54s` / `15.21s` (`750.6 ms`) / `16.83s` | `0.93x` / `0.98x` | `5,160` -> `5,492 MiB` (`4,612` -> `39.7 MiB`) | `0.999825`, `34.57 dB` |

*\*At `8 GiB`, ComfyUI OOMs during regular `1024x1024` SDXL VAE decode and falls back to `2.61s` tiled decoding, whereas `dinkster-runtime`'s L2-tiled `48 MiB` `im2col` `AutoencoderKlEngine` decodes full `1024x1024` natively in `173.4 ms` (`15.0x` faster) within `7,748 MiB` NVML.*

### 9. Unified Zero-Recalc Scheduled `AdapterHookRuntime`, N-D `CompositeWindowPlan`, & `VramOrchestrator` Stage Parking (`v6` vs Upstream ComfyUI `237920d`)

#### 9.1 Zero-Recalculation Scheduled & Conditioning-Scoped `AdapterHookRuntime` (`9.62x - 34.37x` Faster Than ComfyUI `WeightHook`s)

| Workload & Model | Matched Sites | ComfyUI (`237920d`) Wall | `dinkster-runtime` Wall | Speedup | Parity (`1-step cos` / `Full Trajectory cos`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Flux.1-dev` 12B + Scheduled Interpolated `EliGen` LoRA (8 steps, `ease_in_out` `0.15 -> 1.0`) | `304` | `18.390s` | `0.535s` | `34.37x` | `0.999992` (`48.18 dB`) / `0.994044` |
| `Wan 2.2` 14B + Scheduled Dual-LoRA `Lightning HIGH -> LOW` Switch (4 steps, dynamic cross-KV) | `320` | `20.286s` | `0.661s` | `30.68x` | `1.000000` (`66.77 dB`) / `0.999953` (`40.23 dB`) |
| `SD1.5` + 278-Layer `3x3` NHWC LoCon Per-Conditioning-Lane `CFG=7.5` (fused `B=2` `[cond, uncond]`, 12 steps) | `246` (278 mods) | `2.078s` | `0.216s` | `9.62x` | `0.999963` (`41.27 dB`) / `0.994839` (`19.87 dB`) |
| `MiniMax H3` INT8 ConvRot + Dynamic Scheduled `fl2v_turbo_8step` Bypass Hook (`< 0.05 ms` scale update) | `200` | N/A (breaks quant) | `0.0457 ms` / step update | Zero recalc | `v_cos = 0.98846`, `a_cos = 0.99817` vs merged INT8 |

#### 9.2 Generalized N-D `CompositeWindowPlan` (Temporal Context Windows, 2D Spatial MultiDiffusion, Seamless Wrap Tiling, & `CORE-761`)

| Workload & Family | Configuration & VRAM Tier | ComfyUI (`237920d`) | `dinkster-runtime` | Parity / Seam Continuity |
| :--- | :---: | :---: | :---: | :---: |
| `AnimateDiff-Evolved` v2 (`24f`, `SD1.5`, 6s `CFG=7`) | `LoopedUniform` (`ctx=16, ov=4, closed_loop=true, pyramid`) | `1.253s` | `1.473s` | `1-step cos = 0.999512` (`30.1 dB`), `6-step cos = 0.9669` |
| `Flux.1-dev` `2048x2048` 2D Spatial MultiDiffusion | `tile=1024px (128 lat), ov=256px (32 lat)` @ `24 GiB` (`54/57` res) | OOM / no built-in DiT MD | `1.984s / step` (`23,814 MiB` VMM) | `seam / interior grad = 1.0005` (seam-free) |
| `Flux.1-dev` `2048x2048` 2D Spatial MultiDiffusion | `tile=1024px (128 lat), ov=256px (32 lat)` @ `8 GiB` (`7/57` res) | OOM | `6.138s / step` (`7,156 MiB` VMM) | `max_abs_diff = 0.0` (`cos = 1.0` vs `24 GiB`!) |
| `SDXL 1.0` Seamless Wrap-Around Spatial Tiling | `wrap_h=true, wrap_w=true` (`tile=768px, ov=256px`) | Non-wrapped jump `0.1208` | Wrapped jump `0.0121` | `9.96x` edge seam reduction (matches interior `0.0122`) |
| `Wan 2.2 TI2V-5B` GPU-Native `WanContextWindowsManual` | `33f` (`9` lat), `ctx=21f` (`6->7` causal anchor), 4 steps | `0.411s` | `0.395s` (`1.04x`) | `cos = 0.999762` (`33.22 dB` SQNR) |
| `MiniMax H3` 64 GB `BF16` `CORE-761` (`MiniMaxH3ContextWindows`) | `73f + stereo audio` (`5n+2` chunks, `seq_steps=2, carry=5f`) | `4.801s` | `4.979s` (`50/50` res, `-15 GiB` VRAM) | `v_cos = 0.982245`, `a_cos = 0.995273` (`19.9 dB`) |

#### 9.3 `VramOrchestrator` Zero-Fragmentation Stage Park & PCIe DMA Resume (Single `24 GiB` Budget Co-Hosting `22.5 GiB` `Flux.1-dev` + `3.85 GiB` `SD1.5 + AnimateDiff mm`)

| Co-Hosted Stage | Active Mapped VMM | Residual Model VMM While Parked | Repeat `cuMemUnmap` Park Latency | Zero-Disk PCIe DMA Resume | Post-Resume Bit-Exact Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Flux.1-dev` (12B BF16) | `22,534.0 MiB` | `0 bytes` | `9.73 ms` | `863.8 ms` (`26.1 GB/s`) | `cos = 1.0`, `max_abs_diff = 0.0` |
| `SD1.5 + AnimateDiff v2` (`mm` tracked!) | `3,848.0 MiB` | `0 bytes` | `7.37 ms` | `138.8 ms` (`27.7 GB/s`) | `cos = 1.0`, `max_abs_diff = 0.0` |

### 10. Native Rust Multi-GPU Workgroup Scaling & Bit-Exact Parity (`v7` on `2x RTX PRO 6000 Blackwell` over PCIe)

Zero-NCCL P2P `cuMemEnablePeerAccess` + multi-device VMM `cuMemSetAccess` + `CUgraph`-capturable 1-CTA P2P `AllReduce`, `AllToAll` Ulysses sequence parallelism, deadlock-free failure-propagating `PersistentDiffusionWorkgroup`, and whole-model / per-stage `CUgraph` `Qwen3MultiGpuEngine` (`TP` & `PP`):

| Workload & Parallelism Mode | 1-GPU Baseline | 2-GPU (`2x RTX PRO 6000` PCIe) | Scaling / Throughput | Numerical Parity vs 1-GPU |
| :--- | :---: | :---: | :---: | :---: |
| `Wan 2.2` 14B `Window` (4-window temporal context scatter-gather) | `0.909s / step` | `0.481s / step` | `1.89x` | `cos = 1.000000`, `max_abs_diff = 1.19e-7` (`150.8 dB` SQNR) |
| `Wan 2.2` 14B `Guidance` (Split-CFG `CFG=5.0`, per-rank hoisted `(K_ctx, V_ctx)`) | `1.354s / step` | `0.719s / step` | `1.88x` | `cos = 1.000000`, `max_abs_diff = 0.0` (bit-exact) |
| `Flux.1-dev` `2048x2048` `Window` (4-tile `1024x1024` MultiDiffusion) | `1.095s / step` | `0.590s / step` | `1.85x` | `cos = 1.000000`, `max_abs_diff = 1.19e-7` (`149.1 dB` SQNR) |
| `Flux.1-dev` `2048x2048` `Sequence` (`Ulysses SP=2` P2P `AllToAll`, `16,640` tok) | `1.154s / step` | `0.962s / step` | `1.20x` (PCIe) | `cos = 0.999975`, `42.95 dB` SQNR (`49.58 dB` PSNR) |
| `Qwen3-8B` `BF16` (`16.4 GiB`) `TP=2` (per-rank whole-model `CUgraph` + 1-CTA P2P `AllReduce`) | `95.0 tok/s` (`1,556.6 GB/s`) | `130.6 tok/s` (`2,139.4 GB/s`) | `1.37x` (PCIe) | `256 / 256` greedy tokens bit-exact |
| `Qwen3-8B` `BF16` (`16.4 GiB`) `PP=2` (`10.0 GiB/GPU` budget - exceeds 1-GPU cap!) | `95.0 tok/s` (at `48 GiB`) | `94.8 tok/s` (`18L + 18L` `CUgraph`s) | `99.8%` of full-res speed | `256 / 256` greedy tokens bit-exact (`100%`) |
| `Qwen3-VL-8B` `INT8 ConvRot` (`8.2 GiB`) `TP=2` (whole-model `CUgraph` + 1-CTA P2P `AllReduce`) | `155.2 tok/s` (`1,271.7 GB/s`) | `198.1 tok/s` (`1,622.7 GB/s`) | `1.28x` (Py FFI: `201.3 tok/s`) | `256 / 256` greedy tokens bit-exact |
| `Qwen3-VL-8B` `INT8 ConvRot` (`8.2 GiB`) `PP=2` (`6.0 GiB/GPU` budget - exceeds 1-GPU cap!) | `155.2 tok/s` (at `48 GiB`) | `154.7 tok/s` (`18L + 18L` `CUgraph`s) | `99.7%` of full-res speed | `256 / 256` greedy tokens bit-exact (`100%`) |

### 11. Universal 4-Bit `NVFP4` / `W4A8` + `SVDQuant`, `FP8 PV-Skip`, 4-Bit `Qwen3-VL`, & `16.84 MP` `MiniMax-H3-Image` (`v8` on `RTX PRO 6000 Blackwell`)

Universal 4-bit `exec_linear` (`Blackwell sm_120a NVFP4 m16n8k64` + `NVFP4-AWQ W4A16 MMA` + `AsymW4A8Int8` with Circulant `H_4` Hadamard-256 + rank-32 `SVDQuant` residual branch + `FP8 E4M3`), built-in `dinkster-cli quantize`, SageAttention2 `FP8 QK^T + FP8 PV + Dual-Level PV-Skip` (`REG:168, STACK:0`), persistent `Qwen3-VL` prefix KV caching, and native `16.84 MP` `MiniMax-H3-Image` + `2D Image VAE`:

| Workload & Engine | Baseline / Footprint | `dinkster-runtime` (`v8`) | Speedup / Compression | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: |
| `Flux.1-dev` 12B `NVFP4` (`1024x1024` step) | `BF16`: `217.42 ms` (`22.97 GiB` VMM) | `204.20 ms` (`10.18 GiB` VMM, `57/57` resident in `12 GiB`) | `1.06x` faster, `2.26x` smaller | `cos = 0.99603`, `40.36 dB` peak PSNR |
| `Flux.1-dev` `2048x2048` (`16,640` tok) `FP8 + PV-Skip` | Dense `CuTe FA2`: `1,152.66 ms` | `1,145.28 ms` (`10.7%` PV tiles skipped) | `1.01x` vs dense `CuTe FA2` | `cos = 0.99980`, `54.26 dB` peak PSNR (`34.01 dB` SQNR) |
| `Flux.2-dev` 32B `NVFP4` inside `24.0 GiB` VRAM budget | `BF16` (`~60 GiB`, requires PCIe streaming) | `56/56` blocks `100%` resident (`22.96 GiB` VMM, `962.53 ms/step`) | Zero PCIe streaming in `24 GiB` | Official `comfy_quant` `nvfp4` |
| `Wan 2.2 TI2V-5B` `dinkster-cli quantize` (`NVFP4` / `W4A8 + SVDQuant-32`) | `FP16`: `9.31 GiB` file (`9.58 GiB` VMM, `37.04 ms`) | `NVFP4`: `2.74 GiB` (`37.85 ms`, quantized in `8.04s`); `W4A8+SVD32`: `2.90 GiB` (`3.41 GiB` VMM) | `3.21x - 3.39x` compression (`30/30` in `4 GiB`) | `NVFP4`: `40.07 dB` PSNR; `W4A8+SVD32`: `45.44 dB` peak PSNR (`25.72 dB` SQNR) |
| `Wan 2.2 T2V-14B` `dinkster-cli quantize` (`NVFP4`, 400 layers in `21.0s`) | `FP16`: `26.61 GiB` file (`27.00 GiB` VMM, `103.95 ms`) | `7.80 GiB` file (`8.55 GiB` VMM, `91.95 ms/step`, `40/40` in `10 GiB`) | `1.13x` faster, `3.41x` smaller | `cos = 0.995+` |
| `Qwen3-VL-32B` `NVFP4-AWQ` Prompt Encode + Prefix KV Cache (`24 GiB`) | `INT8` (`32 GiB`, PCIe streamed in `24 GiB`) | `50/50` resident in `12.99 GiB` VMM: `249.42 ms` full -> `86.94 ms` prefix-cached | `2.87x` prefix speedup (`< 0.09s`!) | `cos = 0.99976` vs INT8; prefix `cos = 1.000000` (`64.2 dB` SQNR) |
| `Qwen3-VL-8B` `NVFP4` Whole-Model `CUgraph` Decode (`12 GiB`) | `36/36` layers `100%` resident | `241.2 tok/s` (`4.15 ms/tok`, `1,244.4 GB/s`) | `128 / 128` exact prefix-KV tokens | Bit-exact prefix-cached continuation |
| `Qwen3-VL-4B` `W4A8` Whole-Model `CUgraph` Decode (`12 GiB`) | Offline quantized in `5.67s` (`8.27 -> 3.00 GiB`) | `302.1 tok/s` (`3.31 ms/tok`, `853.9 GB/s`) | `2.75x` smaller, `128 / 128` exact tokens | Bit-exact prefix-cached continuation |
| `MiniMax-H3-Image` `1024x1024` & `16.84 MP` (`4160x4048`, 6-step `PDD`) + `2D VAE` | `1024x1024` & `16.84 MP` (`260x253` latent) | `1024x1024`: `0.529s` DiT + `0.338s` 2D-VAE (`0.867s` total); `16.84 MP`: `12.172s` DiT + `1.118s` 2D-VAE (`13.290s` total in `21.35 GiB`) | Native single-pass `16.84 MP` in `< 22 GiB` | Seam-free `MiniMaxH3ImageVAE` (`FP16`) & `PH3ImageVAE` (`INT8`: `0.465s`) |

### 12. Native Text Encoders (`CLIP-L/G`, `T5-XXL`, `UMT5-XXL`), `NextDiT`, `Chroma`, `Qwen-Image FP8`, `Wan VACE`, Causal 3D `WanVAE`s, & Unified `ControlNet`s (`v9` vs Upstream ComfyUI `237920d`)

| Engine & Real Checkpoint | ComfyUI (`237920d`) | `dinkster-runtime` (`v9`) | Speedup / VMM Note | Numerical Parity vs ComfyUI |
| :--- | :---: | :---: | :---: | :---: |
| `CLIP-L` (`ClipTokenizer` + `ClipTextEngine`) | `7.44 ms` | `0.69 ms` (`488 MiB` VMM) | `10.78x` | `tok_exact = true`, `final cos = 0.999949`, `penult cos = 0.999996`, `pooled cos = 0.999954` |
| `CLIP-G` (`ClipTokenizer` + `ClipTextEngine`) | `18.30 ms` | `2.38 ms` (`1,774 MiB` VMM) | `7.69x` | `tok_exact = true`, `penult cos = 0.999832`, `proj_pooled cos = 0.999956` |
| `T5-XXL` (`T5FastTokenizer` + `T5EncoderEngine`, `256` tok) | `58.20 ms` | `20.24 ms` (`9.34 GiB` VMM) | `2.88x` | `tok_exact = true`, `cos = 0.979677` (`FP32` RMSNorm vs `BF16` T5-v1.1) |
| `UMT5-XXL` (pure-Rust embedded `spiece_model` + `T5EncoderEngine`, `512` tok) | `101.64 ms` | `22.19 ms` (`9.44 GiB` VMM) | `4.58x` (`-2.1 GB` embed VRAM) | `spiece_exact = true`, `cos = 0.997953` (`23.88 dB` SQNR) |
| `Qwen-Image` 20B `FP8 E4M3` (`512x512`, 1-byte/param Tensor Core) | `120.41 ms` | `48.59 ms` (`19.57 GiB` VMM, `60/60` res) | `2.48x` | `cos = 0.995753` (`20.72 dB` SQNR) |
| `Qwen-Image` 20B `FP8` + `InstantX ControlNet-Union` (`strength=0.8`) | `133.40 ms` | `61.71 ms` (zero-copy `ceil(60/5)` slots) | `2.16x` | `cos = 0.998948` (`23.11 dB` SQNR) |
| `Wan 2.1 VACE 1.3B` (`5x32x32` video + 96-ch VACE hint blocks) | `44.85 ms` | `20.82 ms` | `2.15x` | `cos = 0.999789` (`33.74 dB` SQNR) |
| `SD1.5 ConvUNet` + `ControlNet v1.1 Scribble` (`512x512`, `strength=0.85`) | `33.60 ms` | `10.66 ms` (NHWC zero-copy skip slots) | `3.15x` | `cos = 0.999994` (`49.40 dB` SQNR) |
| `Flux.1-dev` + `InstantX ControlNet` (`512x512`, `strength=0.75`) | `71.64 ms` | `67.48 ms` (zero-copy double-block slots) | `1.06x` | `cos = 0.999981` (`44.11 dB` SQNR) |
| `Chroma1-HD` (`FluxEngine` `Approximator` strided `342`-vector modulation) | `55.74 ms` | `51.14 ms` (`17.41 GiB` VMM) | `1.09x` | `cos = 0.999903` (`37.13 dB` SQNR) |
| `NextDiT` `Z-Image` (`512x512`, `cap_pad_token` / `x_pad_token` `32`-align) | `38.84 ms` | `36.18 ms` (`12.31 GiB` VMM) | `1.07x` | `cos = 0.999626` (`31.26 dB` SQNR) |
| `NextDiT` `OmniGen2` (`512x512`, dual refiner + joint `[40,40,40]` RoPE) | `28.16 ms` | `22.92 ms` (`7.80 GiB` VMM) | `1.23x` | `cos = 0.999835` (`34.56 dB` SQNR) |
| `Wan 2.1` Causal 3D `WanVaeEngine` (`z=16`, `9x128x128` RGB video) | `25.50 ms` dec / `18.41 ms` enc | `14.85 ms` dec / `7.91 ms` enc (`NTHWC`) | `1.72x` dec / `2.33x` enc | `decode cos = 0.999978`, `encode cos = 0.999992` |
| `Wan 2.2` Causal 3D `WanVaeEngine` (`z=48`, `patch=2`, `DupUp3D`/`AvgDown3D`) | `26.47 ms` dec / `18.66 ms` enc | `20.15 ms` dec / `5.08 ms` enc (`NTHWC`) | `1.31x` dec / `3.68x` enc | `decode cos = 0.999973`, `encode cos = 0.996638` |
| Pure-Rust Prompt -> `ClipTextEngine` -> `ConvUNet` (4s CFG) -> `AutoencoderKL` | Multi-stage Python | `102.22 ms` total (`0 B` inactive model VMM) | Zero Python / zero reload | `100%` finite RGB pixels with `ParkableStage` transitions |

### 13. Persistent `dinkster-cli serve` Daemon (`DKSV` v1), Multi-Arch CUDA Fatbin, & Universal `py3-none-*` Wheel (`v10`)

- **Binary-Framed Multi-Stream Socket Daemon (`dinkster-cli serve`)**: Listens on Unix domain sockets (`--unix-socket`) or TCP loopback (`--bind`) using the 20-byte `DKSV` v1 framing protocol with typed multi-stream binary tensor payloads (`comfy.LATENT.video` + `comfy.LATENT.audio`, `comfy.IMAGE`, `comfy.CONDITIONING`), content-addressed asset digest caching, automatic `ParkableStage` residency transitions (`park_to_host` / `resume_on_gpu`), and persistent `Qwen3-VL` prefix KV caching across requests.
- **Multi-Arch CUDA Fatbin (`DK_CUDA_FATBIN=1`) & Universal `py3-none-*` Wheel**: Single binary and PEP 427/517 `py3-none-{manylinux_2_28_x86_64, win_amd64}` wheel (`scripts/build_wheel.py` + `.github/workflows/release.yml`) embedding `sm_80`, `sm_86`, `sm_89`, `sm_90`, `sm_120`, and `sm_120a` cubin ELFs (`145` ELF objects) + forward-compatible PTX (`29` PTX modules) with zero `libpython` ABI coupling (compatible across Python `3.10+`).

| Acceptance Verification Check (`v10` from Isolated Extracted `py3-none-*` Wheel) | Measured Result | Target / Parity Verification |
| :--- | :---: | :---: |
| Universal `py3-none-manylinux_2_28_x86_64.whl` (`dinkster-cli` + `libdinkster_ffi.so` + tokenizers) | `133.12 MiB` (`145` cubin ELFs, `29` PTX) | `sm_80, sm_86, sm_89, sm_90, sm_120, sm_120a` + `13/13` SHA-256 `RECORD` entries verified |
| `dinkster-cli serve` Cold-Boot to Bound Socket + `--ready-file` + `ping` RTT | `67.04 ms` cold-boot / `0.178 ms` `ping` | `< 100 ms` cold-boot target passed |
| Persistent `Qwen3-VL-32B NVFP4-AWQ` Prefix KV Cache Across Daemon Requests (`24 GiB` cap) | `376.18 ms` full -> `72.15 ms` prefix hit | `5.21x` speedup across dynamic suffixes, `cos = 0.999998` vs full encode |
| Multi-Stream `MiniMax-H3` Joint AV RPC (`comfy.LATENT.video` `[24,3,8,8]` + `audio` `[32,2,16]`) | `1,438.82 ms` (auto-parked `13.94 GB` `Qwen3-VL`) | Simultaneous video + audio binary streams in 1 `DKSV` frame |
| 6-Stage Co-Hosted Residency (`Qwen3-VL` + `H3` + `CLIP` + `UNet` + `2D VAE` + `Wan 3D VAE` in `24 GiB`) | Warm prompt->RGB `173.92 ms`; `Wan 2.1 3D VAE` `26.08 ms` enc / `39.20 ms` dec | `0 B` model VMM between stages & `0 B` residual model VMM after `park_all()` |

### 14. Foundational Shared-Primitive Optimization Pass (`v11` vs Upstream ComfyUI `237920d` on `RTX PRO 6000 Blackwell`)

Engine-wide shared primitives benefiting all current and future UNet, DiT, MMDiT, and 2D/3D VAE architectures (`benches/run_v11_optimization_pass.py`, raw summary in `benches/results/v11_opt_pass/v11_summary.json`):
- **`dinkster-hal` Top-16 `cuBLASLt` Autotuning + Dynamic CUDA 13 `libcublasLt` Auto-Upgrade**: Benchmarks up to 16 `cublasLtMatmulAlgoGetHeuristic` candidates per `(M, N, K, dtype, bias)` signature on first eager execution before `CudaGraph` capture, and dynamically upgrades to `libcublasLt.so.13` / `cublasLt64_13.dll` whenever present in the host process or Python `nvidia.cu13` environment.
- **Bandwidth- vs Compute-Aware Zero-`im2col` Tensor Core `mma.m16n8k16` Implicit-GEMM Convolutions (`implicit_conv.cu`)**: Double-buffered `cp.async` implicit-GEMM 2D (`NHWC`) & causal 3D (`NTHWC`) convolution with fused `FP32` bias + residual add eliminates `27x` 3D and large-batch `N=32` video 2D `im2col` HBM spills while keeping L2-resident low-M tiles on Split-K `cuBLASLt`.
- **4-Warp Fused In-Place & Dual-Stream `QKV` `QK-RMSNorm` + `2x2` RoPE + Inter-Block Residual/Modulate Fusion**: Single-launch `dk_fused_qk_rms_rope_2x2_inplace_bf16`, `dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16` (`6 -> 1` kernel launch per `Flux`/`Chroma`/`Qwen-Image` double-stream block), `smem`-cached `dk_rms_tanh_resid_rms_modulate_bf16` across both mid-block and inter-block `NextDiT` boundaries, whole-step `NextDiT` `CudaGraph` replay, and occupancy-aware `64x64` vs `128x32` `CuTe FlashAttention-2` tile dispatch.
- **Vectorized `uint4` (`128`-bit) `AnimateDiff` & `ConvUNet` Kernels**: Fused `dk_ad_ln_bfsc_to_bsfc_pe_bf16` + `dk_ad_bsfc_to_bfsc_add_bf16`, bank-conflict-free `uint4` `fa2_short_seq_wmma_bf16_kernel`, 2-HBM-pass `FP64`-accumulated vectorized `GroupNorm`, and `uint4` `upsample2x`/`avgpool2x`/`concat`/`SwiGLU`/`AdaLN`.

| Workload & Real Checkpoint | Before (`v9`/`v6`) | After (`v11` Rust) | ComfyUI (`237920d`) | Speedup (`Before -> After`) | Numerical Parity (`cos`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Wan 2.1` 3D VAE `decode` (`9x128x128` RGB) | `30.67 ms` | `14.85 ms` | `25.50 ms` | `0.85x -> 1.72x` | `0.999978` |
| `Wan 2.1` 3D VAE `encode` (`9x128x128` RGB) | `18.04 ms` | `7.91 ms` | `18.41 ms` | `0.99x -> 2.33x` | `0.999992` |
| `Wan 2.2` 3D VAE `decode` (`patch=2`, `z=48`) | `27.57 ms` | `20.15 ms` | `26.47 ms` | `0.94x -> 1.31x` | `0.999973` |
| `Wan 2.2` 3D VAE `encode` (`patch=2`, `z=48`) | `8.96 ms` | `5.08 ms` | `18.66 ms` | `2.41x -> 3.68x` | `0.996638` |
| `NextDiT` `OmniGen2` (`512x512` step) | `30.37 ms` | `22.92 ms` | `28.16 ms` | `0.94x -> 1.23x` | `0.999835` |
| `NextDiT` `Z-Image` (`512x512` step) | `42.33 ms` | `36.18 ms` | `38.84 ms` | `0.92x -> 1.07x` | `0.999626` |
| `Chroma1-HD` (`512x512` step) | `56.50 ms` | `51.14 ms` | `55.74 ms` | `0.99x -> 1.09x` | `0.999903` |
| `AnimateDiff-Evolved v2` (`24f` Looped `384x384`, 6s CFG) | `1.473s` | `1.198s` | `1.251s` | `0.85x -> 1.045x` | `0.999229` (`1-step`) |
| `AnimateDiff-Evolved v2` (`16f` `512x512` warm CFG step) | `218.90 ms` | `195.99 ms` | `199.59 ms` | `0.92x -> 1.018x` | `0.999755` (`1-step`) |
| `Qwen-Image` 20B `FP8 E4M3` (`512x512` step) | `53.87 ms` | `48.59 ms` | `120.41 ms` | `2.24x -> 2.48x` | `0.995753` |
| `SD1.5 ConvUNet` + `ControlNet v1.1` (`512x512` step) | `14.88 ms` | `10.66 ms` | `33.60 ms` | `2.61x -> 3.15x` | `0.999994` |

### 15. Unified Shared Seams: Native `.gguf`, Blackwell `MXFP8`, `FP8+SVD` / `MixedSiblings`, Blanket Multi-GPU, & Zero-Copy `CUDA IPC` (`v12`)

Closing both shared architecture seams (`benches/run_v12_unified_seams.py`, raw summary in `benches/results/v12_unified_seams/v12_summary.json`) so every current and future model family inherits new archive/quantization formats, Multi-GPU execution, generic daemon RPC (`diffusion_step` & `diffusion_sample`), and zero-copy cross-process `CUDA IPC` by construction with zero per-family glue code:

| Unified Seam & Real Checkpoint (`RTX PRO 6000 Blackwell`) | Baseline / Reference | `dinkster-runtime` (`v12`) | Speedup / Savings | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: |
| Zero-Copy `CUDA IPC` (`z_image_turbo_nvfp4` via `diffusion_step`) | In-band `DKSV` wire copy | `0 B` req / `0 B` resp (`1` handle deduped across same-slab slices), `38.83 ms` (`39.57 ms` RTT), `5.30 GiB` VMM (`12.38 GiB` BF16) | `2.34x` VMM savings, `0 B` socket copy | `max_abs_diff = 0.0` vs in-band (`cos = 1.000000`) |
| Native `.gguf` v3 (`flux1-dev-Q8_0.gguf`, zero Python/llama.cpp) | `flux1-dev.safetensors` (`23.22 GiB` VMM) | `1.60s` cold mmap+step, `77.92 ms` warm step, `13.05 GiB` VMM | `1.78x` VMM savings (`-10.17 GiB`) | `cos = 0.999851` vs `BF16` |
| Blackwell `MXFP8` (`Wan22_Bernini_HIGH_mxfp8.safetensors`, `VEC32_UE8M0`) | ComfyUI `comfy_kitchen` `MXFP8`: `106.15 ms` | `54.51 ms` warm step (`15.74 GiB` VMM, fused `GeluTanh` + `VEC32_UE8M0` Tensor Core) | `1.95x` faster than ComfyUI | `cos = 0.998883` vs `comfy_kitchen` |
| `.scale_weight` `FP8` & `MixedSiblings` (`Chroma1-HD` & `Qwen-Image 20B`) | `BF16`: `17.63 GiB` (`Chroma`) / `39.02 GiB` (`Qwen-Image`) | `Chroma .scale_weight`: `9.56 GiB`; `Chroma fp8mixed`: `9.83 GiB`; `Qwen-Image fp8mixed`: `20.19 GiB` (`93.61 ms`) | `1.79x - 1.93x` VMM savings (`0` `BF16` inflation) | `Chroma`: `cos = 0.997018` / `0.999851`; `Qwen`: `cos = 0.999289` |
| Blanket 2-GPU `UniversalMultiGpuEngine` (`NextDiT` `Z-Image`, `0` family MGPU code) | 1-GPU: `1,191.37 ms` (`CFG=4`, 4s) / `996.15 ms` (`1280x1280` 4-tile MD, 3s) | 2-GPU `Guidance`: `629.13 ms`; 2-GPU `Window`: `536.96 ms` | `1.89x` (`Guidance`) / `1.86x` (`Window`) | `Guidance`: `cos = 1.000000` (`diff = 4.77e-7`); `Window`: `cos = 0.999995` |

### 16. Universal Per-Layer Mixed Precision, Unsloth Dynamic GGUF (`Q2_K`/`Q3_K`/`IQ4_NL`/`IQ4_XS`), Standalone T5 GGUF, & Head-to-Head `ComfyUI-GGUF` Benchmarks (`v13`)

Universal per-layer mixed-precision execution (`FP32` + `BF16` + `FP16` + `FP8` + `FP8+SVD` + `MXFP8` + `INT8` + `W4A8` + `NVFP4` + `GGUF` inside the same checkpoint and same fused `MixedSiblings`, honoring explicit `F32` layers inside mixed checkpoints with true IEEE `FP32` GEMM compute while keeping legacy pure-`F32` archives on `BF16` Tensor Cores), exact per-block variable-arena (`VarArena`) sizing across 100% of models (`LTX-2.5`, `MiniMax-H3`, `MiniMaxVideoVae`, `LLM`), standalone `T5EncoderEngine` GGUF support (embedded `tokenizer.ggml.*` SentencePiece Unigram vocab + `T5_SD_MAP` + `0`-VRAM on-the-fly row dequantization), and native GPU `Q2_K` / `Q3_K` / `IQ4_NL` / `IQ4_XS` kernels for Unsloth Dynamic 2.0 GGUF (`benches/run_v13_mixed_and_gguf_vs_comfy.py`, raw summary in `benches/results/v13_mixed_and_gguf/v13_summary.json`):

| Workload & Checkpoint (`RTX PRO 6000 Blackwell`) | `city96/ComfyUI-GGUF@1.1.4` / Ref | `dinkster-runtime` (`v13`) | Speedup / Savings | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: |
| 8-Encoding Mixed DiT Torture (`FP32+BF16+FP16+FP8+FP8_SVD+MXFP8+INT8+NVFP4` in 1 `NextDiT` ckpt, incl. `[MXFP8, FP8]` & `[FP32, NVFP4]` `MixedSiblings`) | Exact `BF16` reference | `5.77 ms` warm step (`2,195 MiB` VMM) | All 8 formats + `FP32` GEMM in 1 model | `cos = 0.996967` vs `BF16` |
| Real `flux1-dev-Q8_0.gguf` (`12.7 GB`, `512x512` step) | `126.26 ms` (`ComfyUI-GGUF`) | `82.72 ms` (`84.22 ms` IPC wall) | `1.53x` faster (`1.50x` IPC wall) | `cos = 0.999938` |
| Real `flux1-dev-Q8_0.gguf` (`12.7 GB`, `1024x1024` step) | `282.36 ms` (`ComfyUI-GGUF`) | `233.62 ms` (`235.19 ms` IPC wall) | `1.21x` faster (`1.20x` IPC wall) | `cos = 0.999895` |
| Real `umt5-xxl-encoder-Q8_0.gguf` (`6.04 GB`, `[1, 512, 4096]` prompt encode) | `3.79s` cold, `111.71 ms` warm, `7.07 GiB` VRAM (`ComfyUI-GGUF`) | `1.15s` cold, `37.44 ms` warm (`44.08 ms` RPC), `5.53 GiB` VMM (`0` embed VRAM) | `3.30x` cold, `2.98x` warm (`2.53x` RPC), `-1.53 GiB` VRAM | `cos = 0.999658` vs `ComfyUI-GGUF` (`0.999632` vs `FP16`) |
| Unsloth Dynamic K-Quant Mix `.gguf` (`F32+F16+Q8_0+Q6_K+Q4_K+Q3_K+Q2_K`, `1024x1024`) | `38.48 ms` (`ComfyUI-GGUF` GPU ATen) | `23.26 ms` (`24.90 ms` IPC wall) | `1.65x` faster (`1.55x` IPC wall) | `cos = 0.999963` |
| Unsloth `UD-Q4_K_XL`-Style Mix `.gguf` (`+ IQ4_XS & IQ4_NL` i-quants, `1024x1024`) | `818.79 ms` (`ComfyUI-GGUF` CPU NumPy fallback) | `23.81 ms` (`25.35 ms` IPC wall, 100% GPU) | `34.38x` faster (`32.30x` IPC wall) | `cos = 0.999965` |

### 17. Unified Control & Conditioning System (`control_slots` & `encode_vision`) Across UNet, MMDiT, Video DiT, Rescued `MODEL_PATCH`es, Structural Concat, & Vision/Style (`v14`)

Generalizes Advanced-ControlNet's 2D `(TimestepKeyframe x LatentKeyframe)` schedule grid, `SoftControlNetWeights` (`0.825^(12 - i)` & universal exponential curves), per-lane `ConditioningScope` (`AllConditioning` vs `PositiveOnly` / `uncond_multiplier`), spatial/temporal `ControlMaskVolume` soft weighting, and `CompositeWindowPlan` coordinate slicing into a single declarative `control_slots` interface across every control mechanism (`benches/run_v14_unified_control_and_conditioning.py`, raw summary in `benches/results/v14_unified_control/v14_summary.json`) -- including rescuing ComfyUI's unscheduled `"MODEL_PATCH"` DiT ControlNets (`Z-Image Fun 2.1-lite` & `2.1 broken=True`, `Qwen-Image DiffSynth BlockWise`, `Qwen-Image-2512 Fun`, `MiniMax-H3 Fun INT8 ConvRot`, `Wan Uni3C`, `Flux.1-USO Style`), Wan/Flux structural channel-concat & `4x` causal sub-frame masking, IEEE `FP32` `VisionEncoderEngine` (`CLIP-ViT-H/bigG/L`, `SigLIP-So400M`), `Flux.1-Redux`, `IP-Adapter` (Standard/Plus/Full), `T2I-Adapter`, `ControlLLLite`, `SparseCtrl`, and `Reference-Only` (`attn+adain` + `style_fidelity`):

| Workload & Real Checkpoint (`RTX PRO 6000 Blackwell`) | ComfyUI / Custom Node Ref | `dinkster-runtime` (`v14`) | Speedup | Numerical Parity |
| :--- | :---: | :---: | :---: | :---: |
| `CLIP-ViT-H-14` (`encode_vision`, IEEE `FP32` GPU ViT) | `47.13 ms` (`comfy.clip_vision`) | `17.19 ms` | `2.74x` | `cos = 1.00000` vs `FP64` (`max_abs = 9.6e-4`); `embeds cos = 0.999997` |
| `SigLIP-So400M-384` (`encode_vision` + `USO` `[-20,-11,-2]` layers) | `60.35 ms` (`comfy.clip_vision`) | `37.94 ms` | `1.59x` | `last cos = 0.99976`, `layer -20/-11 cos = 1.00000 / 0.99984` |
| `Flux.1-Dev` + `Flux.1-Redux` (`PositiveOnly` `control_slots`) | `57.79 ms` | `55.16 ms` | `1.05x` | `cos = 0.999992` |
| `Flux.1-Dev` + Rescued `USO Style Reference` (`uso-flux1-projector-v1`) | `49.40 ms` (`MODEL_PATCH`) | `29.43 ms` | `1.68x` | `cos = 0.999992` (`PositiveOnly` uncond exact `0.0` diff) |
| `SD1.5` + `ControlNet v1.1` (Standard & ACN `0.825^(12-i)` + Spatial Mask) | `34.79 ms` / `43.25 ms` (ACN) | `13.44 ms` / `13.43 ms` | `2.59x` / `3.22x` | `cos = 0.999992` (`PositiveOnly` `B=2` lanes `cos = 1.00000`) |
| `SD1.5` + `T2I-Adapter` (`t2iadapter_depth_sd15v2`) | `84.27 ms` | `9.73 ms` | `8.66x` | `cos = 0.999991` |
| `SD1.5` + `IP-Adapter` Standard & `IP-Adapter-Plus` (`PerceiverResampler`) | `29.69 ms` / `31.20 ms` | `9.80 ms` / `9.77 ms` | `3.03x` / `3.19x` | `cos = 0.999992` / `0.999992` |
| `SDXL` + `ControlNet-Union` (`type=1`), `T2I-Adapter`, & `ControlLLLite` | `84.09 ms` / `79.93 ms` / `104.62 ms` | `15.99 ms` / `10.97 ms` / `13.45 ms` | `5.26x` / `7.29x` / `7.78x` | `cos = 0.999990` / `0.999991` / `0.999593` |
| Rescued `Z-Image-Turbo` + `Z-Image Fun ControlNet 2.1-lite` (`3L`) & `2.1` (`15L broken`) | `33.46 ms` / `43.94 ms` (`MODEL_PATCH`) | `13.86 ms` / `18.22 ms` | `2.41x` / `2.41x` | `cos = 0.999750` / `0.999837` |
| Rescued `Qwen-Image 20B` + `DiffSynth BlockWise` (`60L`) & `Qwen-2512 Fun` | `91.69 ms` / `80.45 ms` (`MODEL_PATCH`) | `37.40 ms` / `37.08 ms` | `2.45x` / `2.17x` | `cos = 0.997121` / `0.999905` |
| Rescued `MiniMax-H3 INT8` + `MiniMax-H3 Fun ControlNet Union INT8 ConvRot` | `86.90 ms` (`MODEL_PATCH`) | `26.36 ms` | `3.30x` | `cos = 0.999305` |
| `Wan 2.1 Fun Control 1.3B` (`Zero-VAE` `[control(16), start(16)]` concat) | `34.77 ms` | `3.86 ms` | `9.01x` | `slot_vs_direct max_abs = 0.0` (`cos = 0.998476` vs `FP16`) |
| `Wan 2.1 Fun Inpaint 1.3B` (`FLF2V` `4x` causal sub-frame mask + cutoff) | `35.58 ms` | `3.84 ms` | `9.27x` | `slot_vs_direct max_abs = 0.0` (`cos = 0.998684` vs `FP16`) |

### 18. Production Unification (`MiniMax-H3` & `LTX-2.5` in `unified.rs`), `CodecOPSD` & `Geiru`, Unified `RES4LYF` + `MVEx`, & Multi-Workflow Multi-GPU `DaemonCluster` (`v15`)

Eliminates all remaining family fragmentation (`MiniMax-H3` AV/Image + `LTX-2.5 22B` AV now run through `load_any_diffusion_model`, `diffusion_step`, `diffusion_sample`, `control_slots`, `adapter_hooks`, and Multi-GPU gang sampling), integrates `CodecOPSD` 3D-RoPE-preserving sparse `Ref2VA` reference pruning + `Geiru` long-video anti-drift windowing + native `RES4LYF` exponential-integrator solvers/schedulers/`bongmath` SDE inside `CFGGuider` + `MVEx` soft differential diffusion, and upgrades `dinkster-cli serve` into a concurrent Multi-Workflow Multi-GPU `DaemonCluster` with `CUgraph`-safe inter-step and intra-step cancellation (`benches/run_v15_production_unification.py`, raw summary in `benches/results/v15_production_unification/v15_summary.json`):

| Verification Suite & Workload (`2x RTX PRO 6000 Blackwell`) | Baseline / Configuration | `dinkster-runtime` (`v15`) | Speedup / Concurrency Result | Numerical Parity / Invariant |
| :--- | :---: | :---: | :---: | :---: |
| Unified `MiniMax-H3 Image INT8` + `Fun ControlNet Union INT8` (`22 GiB` cap) | Legacy `forward_diffusion` | `50.11 ms` warm `diffusion_step` (park-aware `TokenRefiner`) | Zero fragmentation, `< 22.0 GiB` VMM | `max_abs = 0.0`, `rmse = 0.0` (`cos = 1.000000`) |
| Unified `MiniMax-H3 Ref2VA AV INT8` + `4s Turbo LoRA` + `LTX-2.5 22B AV INT8` (`22 GiB`) | Dual-stream Video+Audio `diffusion_sample` | `H3 AV`: `res_2m + beta57`; `LTX-2.5 22B AV`: `2,590.67 ms` (cached 8L text connector) | Both 20B-22B AV DiTs unified in `22 GiB` | Exact `ShiftedCarry(12.0, 3.0, 4.0)` & `LTX-2.5` dual latents |
| `CodecOPSD` `70%` Sparse `Ref2VA` (`12,288 -> 3,686` `RefImg` tokens, 4 steps) | Dense `12,288`-token `Ref2VA`: `5,690.95 ms` | `1,295.81 ms` (spatial-AC + temporal-SAD scorer, exact 3D `(t,h,w)` RoPE) | `4.39x` faster 4-step `Ref2VA` | `cos = 0.8137` across `200` DiT layers at `70%` prune |
| `Geiru` Anti-Drift Long-Video Windows (`Keystone` + `Capstone` + `Late Lock` + `Context Noise`) | `12f` AV + `res_2m` + `bong_tangent` (`22 GiB`) | `3,578.14 ms` (`keystone=[0]`, `capstone=[11]`, `late_lock=0.25..1.0`, `aug=[0.85,0.97]`) | Single-pass dual-stream AV window fusion | `100%` finite `[1,24,12,8,8]` + `[1,32,2,64]` |
| Unified `RES4LYF` (`res_2s/2m`, `deis_2m`, `bongmath` SDE) + `UniPC` + `MVEx` Soft Diff | `Z-Image-Turbo BF16` (4-6 steps + progress stream) | `res_2m`: `50.48 ms`, `deis_2m`: `50.35 ms`, `uni_pc`: `50.51 ms`, `res_2s`: `85.18 ms` | `0` separate sampler path; `4/4` progress frames | `MVEx` `mask=0` `max_abs = 0.0`, soft ramp `mae = 0.00111` |
| Scenario 1: `1 GPU` x `2` Concurrent Workflows (`SD1.5` + `Z-Image` on `device=0`) | Budget-aware LRU co-residency (`22 GiB`) | `2` hot co-resident models (`SD1.5`: `27.35 ms`, `Z-Image`: `83.42 ms`) | `0 B` parked on workflow switch (`100%` hot hits) | Both models hot simultaneously in VMM |
| Scenario 2: `2 GPUs` x `2` Simultaneous Workflows (`Z-Image` GPU 0 `\|\|` `SDXL` GPU 1) | Sequential sum: `1,480.81 ms` (`device=None` auto) | `964.18 ms` concurrent wall (`99.8%` overlap of shorter workflow) | `1.54x` wall speedup + cache-affinity routing | Auto-routed `Z-Image -> GPU 0`, `SDXL -> GPU 1` |
| Scenario 3: `2-GPU` Gang (`Guidance` `res_2s`) -> `2x` Concurrent `1-GPU` Solo Reuse | Shared per-GPU `DeviceSlot`s + `SharedArchiveRegistry` | `94.71 ms` 2-GPU Gang -> immediate `[GPU 0, GPU 1]` concurrent Solo `[true, true]` hits | `0` siloed Multi-GPU VRAM duplicates (`2` total instances) | 2-GPU Gang vs 1-GPU `cos = 1.000000` |
| `CUgraph`-Safe Intra-Step `op='cancel'` + Dynamic `set_vram_budget` Lifecycle | Mid-step abort inside multi-tile `res_2s` `CFG=3.0` | `53.49 ms` cancel unwind; `set_vram_budget(1 GiB)` freed `12.51 GiB` (`12,505,317,376 B`) | Sub-step abort (`8`-block `CUgraph` chunks) | Post-cancel `CUgraph` replay healthy; `0 B` final VMM |

Raw benchmark and parity JSON records are stored in `benches/results/`.

## Building, Packaging, & Running

```bash
# Fast single-arch build (defaults to DK_CUDA_ARCH=sm_120) or full multi-arch fatbin (sm_80..sm_120a + PTX):
cargo build --release --workspace
DK_CUDA_FATBIN=1 cargo build --release -p dinkster-ffi -p dinkster-cli
cargo test --release --workspace

# Package universal ABI-stable py3-none-* Python wheel:
python3 scripts/build_wheel.py --out-dir dist --no-cargo-build

# Launch persistent binary-framed inference daemon:
./target/release/dinkster-cli serve --unix-socket /tmp/dinkster.sock --budget-gib 24

# Run with stacked comfy_kitchen_int8 + sol_attn + EasyCache on any VRAM budget:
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
