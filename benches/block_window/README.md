# Block window pipeline on two GPUs

Measures a forward whose blocks are split over two GPUs in order
(`dinkster_nn::block_pipeline`) against the same model on one GPU, for MiniMax-H3 and
Flux.1. Nothing in the runtime selects a block window; the example
`crates/dinkster-models/examples/block_window_two_gpus.rs` sets the windows itself.

## What a row is

Every row is one `--case` in its own process, under per-device memory limits given to the
backends. A first sample places weights and captures graphs; the median is over the three
samples after it. The sampler is plain Euler over the model's schedule with fixed noise, the
same for every row, so rows compare with each other and not with a workflow.

| row | what runs |
|---|---|
| `reference` | one device, no limit: the model resident whole |
| `aggregate` | one device with the two devices' limits added |
| `streaming` | one device under one device's limit: the weight arena streams what does not fit |
| `pipeline` | two devices, each under the limit, each holding a block window whole; hidden state crosses over a peer clique |
| `pipeline_host` | the same with the hidden state copied through host memory, which is the route two devices without peer access take |
| `pipeline_small_first`, `pipeline_small_last` | uneven limits with the same sum, either way round |
| `moving` | the cut moves four blocks between samples and back |
| `refusal` | windows the first device cannot hold; the pass fails with `BlockWindowDoesNotFit`, the windows are lifted and the model runs on one device |
| `controls` | a control attached before or after a window is refused |
| `*_hooks` | the same rows with an adapter attached as runtime hooks |
| `*_cfg` | two predictions a step |
| `overlapped_cfg` | a pipeline whose second device runs one prediction while the first runs the other; the overlap is the example's, not the shared runner's |
| `guidance_cfg` | one whole model per device, one prediction each, under the same limits; `_roomy` without limits |
| `ring`, `ring_fp8` | MiniMax-H3 sequence split over the two devices, each holding the whole model |

`output against` compares the row's final latents with the named row's, byte for byte.

## Running it

```text
cargo build --release -p dinkster-models --example block_window_two_gpus
CUDA_VISIBLE_DEVICES=<a>,<b> BIN=target/release/examples/block_window_two_gpus \
  MODELS=<models> CONDITIONING=<dir> HOOKS_GIB=0.5 \
  benches/block_window/matrix.sh <out> flux 13 1.5 10 16 2.0 <adapter>
CUDA_VISIBLE_DEVICES=<a>,<b> BIN=... MODELS=... CONDITIONING=... HOOKS_GIB=2 \
  benches/block_window/matrix.sh <out> minimax 13 3.5 11 15 3.0 <adapter>
python benches/block_window/table.py <out>
```

`CONDITIONING` holds raw float32 files. `plain.raw` is `[tokens, 5120]` MiniMax-H3 prompt
rows of a text-only prompt, as `benches/rank_selection_two_gpus.py` reads them; the second
prompt of a `--cfg` row is the first half of those rows. `save_flux_conditioning.py` writes
the Flux.1 files with the runtime's own text encoder.

`--reserve` is what a device keeps beside its blocks: the workspace, the weights every
stage holds, and captured graphs. The `probe` case reports what one device holds beside the
blocks at its peak.

## Results

`results/` holds the records and tables of one run on two RTX PRO 6000 Blackwell cards
with peer access (see `results/README.md`).
