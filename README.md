# dinkster-runtime

`dinkster-runtime` is a native, PyTorch-free Rust inference and training-ready execution runtime designed for ComfyUI-compatible checkpoints (`.safetensors`, `comfy_quant`, LoRAs) across `8 GiB` to `96 GiB` GPUs.

## Workspace Crates

- `crates/dinkster-hal` -- Multi-backend Hardware Abstraction Layer (`ComputeBackend`), zero-`cudaMalloc` CUDA Driver VMM physical page allocator (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`), Windows WDDM (`IDXGIAdapter3`) `Local` vs `NonLocal` Shared GPU Memory anti-spillover governor, page-locked DMA staging buffers, `CUgraph` capture/replay, `cuBLASLt` matrix primitives, and CPU-stub CI fallback (`dk_no_cuda`).
- `crates/dinkster-kernels` -- Fused CUDA kernels: CUTLASS fused INT8 dequantization GEMM (`cutlass_int8_dequant`), fused `convrot64` Hadamard rowwise quantizer, zero-transpose strided `comfy_kitchen_int8` Tensor-Core attention (`ck_int8_sdpa_strided`), block-sparse `sol_attn` (`launch_sol_attn`), zero-spill PTX FlashAttention-2, segmented `RMS-AdaLN`, in-place `QK-RMS-RoPE`, `SwiGLU`, causal 3D convolutions, and `BigVGAN` `SnakeBeta` / Kaiser-sinc filters.
- `crates/dinkster-safetensors` -- Zero-copy `mmap` `.safetensors` reader/writer, `comfy_quant` layout metadata parser, and ComfyUI LoRA archive loader with deterministic CRC32 layer seeding.
- `crates/dinkster-nn` -- Composable neural & compiler primitives (`LinearSpec`, `BlobSink`), declarative `SequenceLayout` & `DiTBlockRecipe`, stackable `AttentionConfig` (`FlashBf16`, `ComfyKitchenInt8`, `SolSparseConfig`), orthogonal step caches (`EasyCache` and `LazyCache` across both `BF16` and `INT8`), native Rust training interfaces (`TrainableBlock`, `AdapterGradSlot`, `ActivationCheckpointRing`), GPU-direct LoRA weight merger (`GpuLoraMerger`), `ScheduleHoister`, `SequenceTiler`, and hybrid VMM + double-buffered async DMA `BlockStreamer` with universal `CUgraph` replay.
- `crates/dinkster-models` -- End-to-end reference pipeline for **MiniMax H3** (`Qwen3-VL-32B` 50-layer VLM conditioner in `BF16`/`INT8`, `MiniMaxH3Model` 50-layer Joint Audio-Video DiT in `BF16`/`INT8` + 8-step LoRA, `MiniMaxH3VideoVAE` 36-layer ViT3D + `EncoderFCN3D`, and `MiniMaxH3AudioVAE` BigVGAN).
- `crates/dinkster-cli` -- Seam-by-seam parity verifier (`verify-parity`) and isolated multi-budget & orthogonal feature matrix benchmark runner (`bench-worker`, `bench-sweep`).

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
