# Intel XPU end-to-end parity

`e2e_replay.py` scores the `--no-default-features --features xpu` build of `dinkster-cli`
against CUDA and against FP32 ComfyUI on identical inputs, as the end-to-end gate of
comfy-vibe-station#2332 reads
([ruling](https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7559355477),
[measure 2](https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7562158359)).
The result is `benches/results/xpu/parity_and_perf.json`.

## Inputs

The inputs are the captures every backend of #2332 scores against
([method](https://github.com/Kosinkadink/comfy-vibe-station/issues/2332#issuecomment-7559334139)).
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
  scored on the model output `(x_init - denoised) / sigma_0` against CUDA's output for the same
  input. Gate: cosine >= 0.9995.
- Measure 2, the 4-step trajectory from 8 start latents (`--starts 8`): start 0 is the captured
  latent, starts 1-7 are `x_init * (1 + 2^-9 * N(0, 1))` with float32 noise from numpy
  `default_rng(start)`. Each final latent is scored against the FP32 ComfyUI final latent. Gate:
  the XPU mean is at most 0.005 below CUDA's mean over the same 8 starts.
- Measure 3, Qwen3-4B Q8_0 GGUF: greedy decode of a fixed prompt with `dinkster-cli bench-llm`,
  token ids equal to CUDA's. The GGUF is the Qwen release renamed to Hugging Face tensor names
  by `benches/metal/qwen3_gguf_hf_names.py`; every linear stays byte-identical.
- Information only: the captured-start 4-step cosine against FP32 (the issue's literal 0.9995),
  XPU against CUDA on the 4-step latent, and execution times.

## Reproduce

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
