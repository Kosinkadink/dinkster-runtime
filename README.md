# dinkster-runtime

`dinkster-runtime` is a native, PyTorch-free Rust inference and training-ready execution runtime designed for ComfyUI-compatible checkpoints (`.safetensors`, `comfy_quant`, LoRAs) across `8 GiB` to `96 GiB` GPUs.

## Workspace Crates

- `crates/dinkster-hal` -- Multi-backend Hardware Abstraction Layer (`ComputeBackend`), zero-`cudaMalloc` CUDA Driver VMM physical page allocator (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`), Windows WDDM (`IDXGIAdapter3`) `Local` vs `NonLocal` Shared GPU Memory anti-spillover governor, page-locked DMA staging buffers, `CUgraph` capture/replay, `cuBLASLt` matrix primitives, and CPU-stub CI fallback (`dk_no_cuda`).
- `crates/dinkster-kernels` -- Fused CUDA kernels: vendored CUTLASS CuTe FlashAttention-2 (`dk_fa2_fwd` with zero-LSE inference elision & 2-CTA/SM Blackwell `sm_120` scheduling) + GQA Split-KV FlashDecoding (`dk_fa2_splitkv_decode`), CUTLASS fused INT8 dequantization GEMM (`cutlass_int8_dequant` & `cutlass_int8_dequant_residual`), fused `convrot64` Hadamard rowwise quantizer, fused `M=1` `BF16` & `INT8 ConvRot` GEMVs (`dk_bf16_gemv_fused`, `dk_int8_gemv_convrot_fused`), on-device parallel LLM token sampler (`dk_llm_sample_token_bf16`), zero-transpose strided `comfy_kitchen_int8` Tensor-Core attention (`ck_int8_sdpa_strided`), block-sparse `sol_attn` (`launch_sol_attn`), strided `RMSNorm + Split-RoPE` (`dk_strided_rms_split_rope_bf16`), segmented `RMS-AdaLN`, `SwiGLU`, causal 3D convolutions, and `BigVGAN` `SnakeBeta` / Kaiser-sinc filters.
- `crates/dinkster-safetensors` -- Zero-copy `mmap` `.safetensors` reader/writer, `comfy_quant` layout metadata parser, and ComfyUI LoRA archive loader with deterministic CRC32 layer seeding.
- `crates/dinkster-nn` -- Composable neural & compiler primitives (`LinearSpec`, `BlobSink`, `SliceBlobWriter`), declarative `SequenceLayout` & `DiTBlockRecipe`, stackable `AttentionConfig` (`FlashBf16`, `ComfyKitchenInt8`, `SolSparseConfig`), orthogonal step caches (`EasyCache` and `LazyCache` across both `BF16` and `INT8`), multimodal `ContextWindowScheduler`, native Rust training interfaces (`TrainableBlock`, `AdapterGradSlot`, `ActivationCheckpointRing`), GPU-direct LoRA weight merger (`GpuLoraMerger`), `ScheduleHoister`, `SequenceTiler`, and hybrid VMM + double-buffered async DMA `BlockStreamer` with 8-bucket LRU `CUgraph` replay and single-pass `run_windows` context-window streaming.
- `crates/dinkster-samplers` -- Model-agnostic diffusion ODE solvers & CFG guidance (`DiffusionVelocityModel` GAT trait, `CFGGuider`, `SamplerKind::{Euler, Heun, ResMultistep, Dpmpp2m}`, `time_shift_sigma` / `ltx2_distilled_sigmas`, and `SecondaryStreamMapping`), cleanly decoupling conditioning and sampling from neural predictors.
- `crates/dinkster-models` -- Native multi-family pipelines for **MiniMax H3** (`Qwen3-VL-32B`, `MiniMaxH3Model` 50-layer Joint Audio-Video DiT supporting `T2VA`, `I2VA`/`FL2VA` + `AddGuide`, `Ref2VA`, and Window-Fused `Context Windows`, plus `MiniMaxH3VideoVAE` & `MiniMaxH3AudioVAE`), **LTX-2.5 22B** (`Ltx2AvModel` 48-layer Joint Audio-Video DiT with 8-layer dual `Embeddings1DConnector`s, 8 `AdaLayerNormSingle` modules, per-head gated attention, and 3D split-half RoPE), and **Autoregressive LLM / VLM Decode** (`Qwen3LlmModel` supporting `Qwen3` `0.6B`-`32B` and `Qwen3-VL` `2B`-`32B` in both `BF16` and `INT8 ConvRot` with single whole-model `CUgraph` decode).
- `crates/dinkster-ffi` & `python/dinkster_runtime` -- Zero-dependency `ctypes` C-ABI zero-copy GPU device-pointer `ModelPatcher` bridge (`patch_dinkster_model` + `DinksterLlmEngine`) passing PyTorch CUDA `data_ptr()` + `cuda_stream` directly into Rust with ~0 MB PyTorch DiT GPU residency (`28.6 - 48.3 MiB`).
- `crates/dinkster-cli` -- Seam-by-seam parity verifier (`verify-parity`) and isolated multi-budget & orthogonal feature matrix benchmark runner (`bench-worker`, `bench-sweep`, `bench-ltx2`, `bench-llm`).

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

Raw benchmark and parity JSON records are stored in `benches/results/`.

## Building & Running

```bash
cargo build --release -p dinkster-cli
cargo test --release --workspace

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
