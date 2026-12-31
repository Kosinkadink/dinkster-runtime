# Intel XPU end-to-end parity

This is an experimental [Rust runtime](../../README.md) benchmark. For normal
Python inference, follow [Dinkster](https://github.com/Kosinkadink/Dinkster).
To inspect the [saved results](../results/xpu/parity_and_perf.json) you do not
need the test hardware. From the repository root, check the replay arguments
with `python3 benches/xpu/e2e_replay.py --help`.

`e2e_replay.py` scores the `--no-default-features --features xpu` build of `dinkster-cli`
against FP32 ComfyUI and against CUDA on identical inputs.
The result is `benches/results/xpu/parity_and_perf.json`.

## Inputs

Use the same captures for every backend.
ComfyUI `40a0d32` ran each family once on the CPU in FP32 (seed 42, 4 Euler steps) and
recorded the start latent, the conditioning the model received, the sigmas and every step's
denoised latent into `<refs>/<family>/ref.safetensors` and `ref_meta.json`. The CUDA side is
the same replay on an RTX PRO 6000 (RipperPC), so XPU, CUDA and ComfyUI see the same tensors.

| Family | Checkpoint | Latent | CFG |
|---|---|---|---|
| `sd15` | `v1-5-pruned-emaonly-fp16.safetensors` | 512x512 | 7 |
| `sdxl` | `sd_xl_base_1.0.safetensors` | 1024x1024 | 7 |
| `zimage` | `z_image_turbo_bf16.safetensors` | 512x512 | 1 |
| `flux` | `flux1-dev-fp8.safetensors` | 512x512, guidance 3.5 | 1 |
| `wan` | `wan2.1_t2v_1.3B_bf16.safetensors` | 9 frames at 832x480 | 5 |

## What is scored

- Measure 1, one model evaluation (`--first-step`): Euler from the first sigma straight to 0,
  scored on the model output `(x_init - denoised) / sigma_0` against the FP32 ComfyUI output for
  the same input. Gate: cosine >= 0.9995 for exact BF16 / FP16 models and >= 0.995 for FP8
  weights (Flux). Where CUDA itself misses the bound for a family, XPU passes at or above CUDA's
  value minus 0.0005 on the same input
  ([ruling](https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7589041753)),
  and the receipt's `cuda_floor_cases` lists each such case with both numbers. The cosine against
  CUDA's output is otherwise information.
- Measure 2, the 4-step trajectory from 8 start latents (`--starts 8`): start 0 is the captured
  latent, starts 1-7 are `x_init * (1 + 2^-9 * N(0, 1))` with float32 noise from numpy
  `default_rng(start)`. Each final latent is scored against the FP32 ComfyUI final latent and
  compared with CUDA's mean over the same 8 starts. This is reported, not gated.
- Measure 3, a gate, Qwen3-4B Q8_0 GGUF: greedy decode of a fixed prompt with
  `dinkster-cli bench-llm`, token ids equal to CUDA's. The GGUF is the Qwen release renamed to
  Hugging Face tensor names by `benches/metal/qwen3_gguf_hf_names.py`; every linear stays
  byte-identical.
- Information only: the captured-start 4-step cosine against FP32 (the issue's literal 0.9995),
  XPU against CUDA on the 4-step latent, and execution times.

## Reproduce

The commands below are templates from the original test machine. Replace
angle-bracket placeholders before running them. Use the Intel GPU toolchain
and driver, Rust, Python with NumPy and safetensors, and matching captures.
`tools/gpu-claim` belongs to the original shared host, not this checkout. On a
dedicated machine omit the `G=` line and `$G` prefix. Put `target/release` on
your `PATH` for commands that invoke `dinkster-cli` by name.

```bash
cargo build --release -p dinkster-cli --no-default-features --features xpu
G="tools/gpu-claim run --vendor intel --"
for fam in sd15 sdxl zimage flux wan; do
  $G python benches/xpu/e2e_replay.py --ref-dir <refs>/$fam --ckpt <checkpoint> --budget-gib 9 \
      --out-dir <out>/$fam --first-step --compare-to <cuda>/$fam/dk_first_<stamp>.safetensors
  $G python benches/xpu/e2e_replay.py --ref-dir <refs>/$fam --ckpt <checkpoint> --budget-gib 9 \
      --out-dir <out>/$fam --starts 8 --compare-to <cuda>/$fam/dk_<stamp>.safetensors
done
$G dinkster-cli bench-llm --ckpt-path Qwen3-4B-Q8_0-hf.gguf --budget-gib 9 \
    --prompt-ids-json prompt_ids.json --max-new-tokens 64 --out-json decode.json
```

The B570 has 10 GiB; at a 9 GiB budget SD1.5, SDXL, Wan 2.1 and Qwen3 stay resident, and
Z-Image and Flux stream their blocks. The replay needs `numpy` and `safetensors`.

## Attention policies

`benches/results/xpu/attention_policies.json` scores `ck_int8` (INT8 SageAttention on XMX),
`spark_top25` (SparkSparse with top-25% routing) and `spark_sparse` (adaptive routing) on Flux,
Wan 2.1 and Z-Image. Each policy runs the same captured input as above and is scored against
XPU's own exact-attention run of the same build and against FP32 ComfyUI. The gate
([ruling](https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7588907549))
is the single evaluation: `ck_int8`, a dense quantized mode, needs cosine >= 0.995 against FP32,
and sparse attention needs cosine >= 0.985 against exact BF16 attention. Both sides score the
model output, `(x_init - out) / sigmas[0]` (`model_output_vs_compare_to`), not the one-step
latent. Where CUDA's own policy run misses the bound, XPU passes at or above CUDA's value minus
0.0005, listed in `cuda_floor_cases`. CUDA's values are its saved `--first-step` runs against
its own exact attention
([source](https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7589839984)).
The 8-start 4-step means are information.

```bash
for fam in flux wan zimage; do
  for pol in ck_int8 spark_top25 spark_sparse; do
    $G python benches/xpu/e2e_replay.py --ref-dir <refs>/$fam --ckpt <checkpoint> --budget-gib 9 \
        --attention-policy $pol --out-dir <out>/$pol/$fam --first-step \
        --compare-to <exact>/$fam/dk_first_<stamp>.safetensors
    $G python benches/xpu/e2e_replay.py --ref-dir <refs>/$fam --ckpt <checkpoint> --budget-gib 9 \
        --attention-policy $pol --out-dir <out>/$pol/$fam --starts 8 \
        --compare-to <exact>/$fam/dk_<stamp>.safetensors
  done
done
```

`<exact>` is the output directory of the exact-attention runs above (no `--attention-policy`).

## Zero spill under VRAM pressure

`benches/results/xpu/zero_spill.json` has two parts. First, Wan 2.1 streams at a 2 GiB budget
(1.32x the model), and its final latent must be byte-identical to the fully resident run at
9 GiB (`streaming_vs_resident`). Then `zero_spill/` holds resident blocks in a block streamer
while `vram_hog` (another process) fills the GPU (`external_pressure`). The streamer must demote
blocks rather than let the driver evict its buffers: the xe DRM fdinfo of the process must show
resident VRAM equal to total VRAM at every stage. Once the pressure clears, the demoted blocks
must re-promote and compare bit-exact.

```bash
for b in 2 9; do
  $G python benches/xpu/e2e_replay.py --ref-dir <refs>/wan --ckpt <checkpoint> --budget-gib $b \
      --out-dir <out>/b$b
done
cd benches/xpu/zero_spill
cc -O2 vram_hog.c -lze_loader -o vram_hog
$G cargo run --release -- ./vram_hog > stages.json
```

## Latency against PyTorch XPU

`latency_vs_torch.py` times warm 4-step sampling of the same captured input in ComfyUI on
PyTorch XPU (`comfy_ref.py`) and in `dinkster-cli serve`, each under its own GPU claim, and
writes `benches/results/xpu/latency_vs_torch.json`. Only the sampler is timed: no model load,
text encoding or VAE decode.

```bash
DK_COMFYUI=<ComfyUI checkout> DK_MODELS=<ComfyUI models dir> \
python benches/xpu/latency_vs_torch.py --work-dir <dir> --repeat 3 \
    --torch-python <python with PyTorch XPU> --claim "tools/gpu-claim run --vendor intel --"
```
