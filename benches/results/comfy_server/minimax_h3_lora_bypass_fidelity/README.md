# MiniMax-H3 LoRA fidelity: adapter row count and the token refiner

One step, int8 checkpoint, whole card, seed 1064. Each receipt is `fidelity.py` against stock
ComfyUI on the bf16 checkpoint started with `--fp32-unet`, the reference the owner set for
anything with a LoRA. Values are cosine similarity of the video / audio latents.

| LoRA | Adapter rows per product | Token refiner's pairs | Library built from | Runtime |
| --- | --- | --- | --- | --- |
| turbo 8-step, strength 1.0 | 1024 | merged into bf16 weights | deb9027 | 0.99087 / 0.98504 |
| turbo 8-step, strength 1.0 | whole sequence | merged into bf16 weights | deb9027, row count switched | 0.99201 / 0.98700 |
| turbo 8-step, strength 1.0 | 1024 | beside the weights | ae4e6de | 0.99435 / 0.97861 |
| turbo 8-step, strength 1.0 | whole sequence | beside the weights | ae4e6de, row count switched | 0.99350 / 0.98777 |
| random rank 16 (blocks only) | 1024 | none | deb9027 | 0.99929 / 0.98894 |
| random rank 16 (blocks only) | whole sequence | none | deb9027 and ae4e6de, row count switched | 0.99955 / 0.98729 |

Stock ComfyUI on the int8 checkpoint scores 0.79794 / 0.83637 with the turbo LoRA and
0.99775 / 0.93821 with the random one. `rand_rows1024_refiner_merged.json` also holds the
runtime at 8 GiB and 2.81 GiB left: equal to the whole card's output value for value.

"Row count switched" means `HOOK_ROW_CHUNK` in `crates/dinkster-nn/src/adapter_hooks.rs` was
set to `usize::MAX` for that build only; the committed value is 1024, which makes a site's
output the same however the model tiles its rows.

## What the row count does

The row count changes which algorithm the matrix library picks, so it changes roundings, not
accuracy. Measured directly on the device (random bf16 inputs, 8192 rows, 5120 in and out,
against an f64 host reference), the relative error of the rank-space product and of the
adapter's output is the same at whole, 1024 and 3072 rows: 1.67e-3 and 2.36e-3 at rank 16
and 128, 1.65e-3 and 2.34e-3 at rank 384. In the model the effect moves video by about 1e-3
and audio by up to 0.009, in both directions: the turbo LoRA's video is higher at 1024 rows on
this head and the random LoRA's at the whole sequence.
