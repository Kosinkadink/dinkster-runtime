# dinkster-runtime

`dinkster-runtime` is a native, PyTorch-free Rust inference and model execution runtime designed for ComfyUI-compatible checkpoints (`.safetensors`, `comfy_quant`, LoRAs) across `8 GiB` to `96 GiB` GPUs.

## Workspace Crates

- `crates/dinkster-hal` -- Hardware abstraction layer (`ComputeBackend`), CUDA Driver VMM physical page allocator (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`), page-locked DMA staging buffers, CUDA Graph capture/replay (`CUgraph`), and `cuBLASLt` matrix primitives.
- `crates/dinkster-kernels` -- Fused CUDA kernels: zero-spill PTX `cp.async` + `ldmatrix` + `mma.sync` FlashAttention-2, warp-shuffle Hadamard `ConvRot256` INT8 quantizers/dequantizers, segmented `RMS-AdaLN`, in-place `QK-RMS-RoPE`, `SwiGLU`, causal 3D convolutions, and `BigVGAN` `SnakeBeta` / Kaiser-sinc filters.
- `crates/dinkster-safetensors` -- Zero-copy `mmap` `.safetensors` reader/writer, `comfy_quant` layout metadata parser, and ComfyUI LoRA archive loader with deterministic CRC32 layer seeding.
- `crates/dinkster-nn` -- Composable neural primitives (`LinearSpec`, `BlobSink`), GPU-direct LoRA weight merger (`GpuLoraMerger`), schedule precomputation (`ScheduleHoister`), sequence tiling, and hardware-policed hybrid VMM + double-buffered async DMA `BlockStreamer` with universal `CUgraph` replay.
- `crates/dinkster-models` -- End-to-end reference pipeline for **MiniMax H3** (`Qwen3-VL-32B` 50-layer VLM conditioner, `MiniMaxH3Model` 50-layer Joint Audio-Video DiT + 8-step LoRA, `MiniMaxH3VideoVAE` 36-layer ViT3D + `EncoderFCN3D`, and `MiniMaxH3AudioVAE` BigVGAN).
- `crates/dinkster-cli` -- Seam-by-seam parity verifier (`verify-parity`) and isolated multi-budget benchmark runner (`bench-worker`, `bench-sweep`).

## Measured MiniMax H3 Results (RTX PRO 6000 Blackwell, 8 GiB -> 96 GiB)

Flagship `pruned_int8` DiT + 8-step Turbo LoRA + FP16 Video VAE + FP32 Audio VAE (`832x480`, 56 frames + stereo 24 kHz audio):

| VRAM Budget | `dinkster-inference` + `comfy-aimdo` + `comfy-kitchen` | `dinkster-runtime` (Rust + CUDA) | Speedup | Peak NVML VRAM (Base -> Rust) |
| :--- | :---: | :---: | :---: | :---: |
| `96 GiB` | `17.12s` | `14.51s` | `1.18x` | `36,438 MiB` -> `24,052 MiB` (`-34.0%`) |
| `48 GiB` | `14.70s` | `14.57s` | `1.01x` | `36,438 MiB` -> `24,052 MiB` (`-34.0%`) |
| `24 GiB` | `27.79s` | `14.68s` | `1.89x` | `24,034 MiB` -> `24,052 MiB` (`50/50` resident) |
| `16 GiB` | `36.27s` | `17.53s` | `2.07x` | `15,438 MiB` -> `16,096 MiB` (`33/50` resident) |
| `12 GiB` | `38.31s` | `18.67s` | `2.05x` | `11,310 MiB` -> `12,008 MiB` (`22/50` resident) |
| `8 GiB` | `39.24s` | `19.81s` | `1.98x` | `6,872 MiB` -> `7,886 MiB` (`13/50` resident) |

Raw benchmark and parity JSON records are stored in `benches/results/`.

## Building & Running

```bash
cargo build --release -p dinkster-cli

# Verify seam-by-seam and end-to-end parity against PyTorch reference goldens:
./target/release/dinkster-cli verify-parity \
  --budget-gib 48 \
  --dit-variant pruned_int8 \
  --use-lora \
  --steps 8 \
  --golden-path /path/to/goldens_pruned_int8_lora1_fp16.safetensors

# Run full 8 GiB -> 96 GiB VRAM sweep:
./target/release/dinkster-cli bench-sweep --out-dir ./benches/results/run
```
