# dinkster-runtime

`dinkster-runtime` is a native, PyTorch-free Rust inference and training-ready execution runtime designed for ComfyUI-compatible checkpoints (`.safetensors`, `comfy_quant`, LoRAs) across `8 GiB` to `96 GiB` GPUs.

## Workspace Crates

- `crates/dinkster-hal` -- Multi-backend Hardware Abstraction Layer (`ComputeBackend`), zero-`cudaMalloc` CUDA Driver VMM physical page allocator (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`), Windows WDDM (`IDXGIAdapter3`) `Local` vs `NonLocal` Shared GPU Memory anti-spillover governor, page-locked DMA staging buffers, `CUgraph` capture/replay, `cuBLASLt` matrix primitives, and CPU-stub CI fallback (`dk_no_cuda`).
- `crates/dinkster-kernels` -- Fused CUDA kernels: CUTLASS fused INT8 dequantization GEMM (`cutlass_int8_dequant`), fused `convrot64` Hadamard rowwise quantizer, zero-transpose strided `comfy_kitchen_int8` Tensor-Core attention (`ck_int8_sdpa_strided`), block-sparse `sol_attn` (`launch_sol_attn`), zero-spill PTX FlashAttention-2, segmented `RMS-AdaLN`, in-place `QK-RMS-RoPE`, `SwiGLU`, causal 3D convolutions, and `BigVGAN` `SnakeBeta` / Kaiser-sinc filters.
- `crates/dinkster-safetensors` -- Zero-copy `mmap` `.safetensors` reader/writer, `comfy_quant` layout metadata parser, and ComfyUI LoRA archive loader with deterministic CRC32 layer seeding.
- `crates/dinkster-nn` -- Composable neural & compiler primitives (`LinearSpec`, `BlobSink`), declarative `SequenceLayout` & `DiTBlockRecipe`, stackable `AttentionConfig` (`FlashBf16`, `ComfyKitchenInt8`, `SolSparseConfig`), orthogonal step caches (`EasyCache` and `LazyCache` across both `BF16` and `INT8`), multimodal `ContextWindowScheduler`, native Rust training interfaces (`TrainableBlock`, `AdapterGradSlot`, `ActivationCheckpointRing`), GPU-direct LoRA weight merger (`GpuLoraMerger`), `ScheduleHoister`, `SequenceTiler`, and hybrid VMM + double-buffered async DMA `BlockStreamer` with 8-bucket LRU `CUgraph` replay and single-pass `run_windows` context-window streaming.
- `crates/dinkster-models` -- Native multi-family pipelines for **MiniMax H3** (`Qwen3-VL-32B`, `MiniMaxH3Engine` 50-layer Joint Audio-Video DiT supporting `T2VA`, `I2VA`/`FL2VA` + `AddGuide`, `Ref2VA`, and Window-Fused `Context Windows`, plus `MiniMaxH3VideoVAE` & `MiniMaxH3AudioVAE`) and **LTX-2.5 22B** (`Ltx2AvEngine` 48-layer Joint Audio-Video DiT with 8-layer dual `Embeddings1DConnector`s, 8 `AdaLayerNormSingle` modules, per-head gated attention, and 3D split-half RoPE).
- `crates/dinkster-ffi` & `python/dinkster_runtime` -- Zero-dependency `ctypes` C-ABI `ModelPatcher` bridge (`patch_dinkster_model`) enabling unmodified `dinkster-inference` and `dinkster-nodes` workflows (`CFGGuider`, `KSampler`, `EasyCache`, `LazyCache`, `BlockSparseAttention`, `ContextWindowsManual`, `MiniMaxH3ImageToVideo`, `MiniMaxH3AddGuide`, `MiniMaxH3ReferenceToVideo`, `LTXAVModel`) to execute on `dinkster-runtime` with ~0 MB PyTorch DiT GPU residency.
- `crates/dinkster-cli` -- Seam-by-seam parity verifier (`verify-parity`) and isolated multi-budget & orthogonal feature matrix benchmark runner (`bench-worker`, `bench-sweep`, `bench-ltx2`).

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

### 5. Second Model Family: `LTX-2.5 22B` Joint Audio-Video DiT (`768x512`, 129 Frames + Stereo Audio, 8 Distilled Steps)

| VRAM Budget | Attention | Python DiT Sample (`load+sample`) | `dinkster-runtime` DiT Sample (`load+sample`) | DiT Speedup | Parity / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `96 GiB` | `SDPA` / `FlashBf16` | `11.29s` (`13.20s`) | `4.43s` (`8.66s`) | `2.55x` (`1.52x` total) | `0.9965` step-0 video cos, `0.9995` audio cos |
| `96 GiB` | `ck_int8` | `6.72s` (`7.28s`) | `3.92s` (`8.56s`) | `1.72x` | `26.63 dB` pixel PSNR (`0.9952` pixel cos) |
| `24 GiB` | `ck_int8` | `6.71s` (`7.28s`) | `3.91s` (`8.43s`) | `1.71x` | `48/48` blocks resident; Bridge Torch VRAM `48.3 MiB` |
| `8 GiB` | `ck_int8` | `19.18s` (`19.76s`) | `6.52s` (`10.29s` CLI / `10.95s` Bridge) | `2.94x` (`1.92x` total) | `13/48` resident, zero low-VRAM offload drift |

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
