# Dinkster's experimental Rust runtime

For the editor and released Python/PyTorch inference path, follow
[Dinkster](https://github.com/Kosinkadink/Dinkster). You do not need to compile
this repository to run Dinkster.

Use this workspace to develop native kernels, run a standalone inference
daemon or reproduce a Rust benchmark. The native engine runs without PyTorch.
Some integrations use PyTorch tensors through the [Python bridge](python/dinkster_runtime/).
The [benchmark tables](docs/benchmarks.md) describe specific builds, weights
and hardware. They do not predict performance in the released application.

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

## Find the implementation

`dinkster-hal` manages device memory and streams. `dinkster-kernels` implements
GPU operations, `dinkster-nn` streams layers under the memory budget, and
`dinkster-models` implements each model family. See the [runtime reference](docs/reference.md)
for formats and kernels and the [backend interface](docs/backend_vtable_architecture.md)
for how the crates call the driver.

Open [issues](https://github.com/Kosinkadink/dinkster-runtime/issues) and pull
requests here. For performance changes, include the checkpoint, GPU, build,
precision, step count and reference inputs. Compare like workloads against
the [retained results](benches/results/).

The kernel implementations build on work from [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen),
[FlashAttention](https://github.com/Dao-AILab/flash-attention) and
[SageAttention](https://github.com/thu-ml/SageAttention).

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
