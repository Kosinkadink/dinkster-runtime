# MiniMax-H3 against stock ComfyUI with the whole model resident

One 20-step MiniMax-H3 workflow without a LoRA, run on one 96 GiB GPU by stock ComfyUI
and by a managed Dinkster installation, three times each in strict alternation. Each
run is a fresh server with the cold job and a second job whose prompt and seed changed.
The files here are the ones that ran on RipperPC GPU 1 for comfy-vibe-station#2374;
their paths name that lane.

## Workload

`inputs/` is the workload of the retained X570 series, byte for byte: 1344x768, 56
frames, 20 steps, res_multistep with the simple schedule, CFG 1, seeds 1064 and 1065,
the unpruned int8 DiT, the int8 Qwen3-VL text encoder, the int8 video VAE and the fp32
audio VAE. `workflow.json` is the ComfyUI prompt graph and `native-jobs.json` the two
Dinkster job requests with the model files named by BLAKE3 digest. `artifacts.json`
names the four model files by path and SHA-256; `digests.py` computed both digests of
the local copies.

## Revisions

| part | revision |
| --- | --- |
| stock ComfyUI | 3c786618c44d24ee483cc5a5ca9f943e10a8ee3a |
| dinkster-runtime | 0abbbd4d6aab3619ee4afdbb0e1d1d674733ef30 |
| dinkster-nodes | a4d4664d9d30a701eeb087e75fa65d6a68158cc2 |
| Dinkster engine | a1ff09e066f74b73a5275f55ef92676b1a81aa5a |
| workflow benchmark (a second Dinkster checkout) | d2f644c108bbd7c05e9ab4c623edaea0392416e8 |

## Order of work

1. Clone the four checkouts under `$R` as `Dinkster`, `harness`, `dinkster-nodes` and
   `dinkster-runtime`; `environment.sh` names every path.
2. Build the runtime: `cargo build --release` of the FFI library with
   `CARGO_TARGET_DIR=$R/target`, then
   `python3 scripts/build_wheel.py --out-dir $R/wheels --no-cargo-build`.
3. Build the managed pack source from the nodes checkout:
   `uv run --script scripts/build_native_worker.py $R/managed/minimax --managed-source --pack minimax`.
4. Stock interpreter: `python3.12 -m venv --without-pip $R/stock/venv` with one `.pth`
   file that puts comfy-kitchen 0.2.44 ahead of an existing ComfyUI environment.
5. `develop.sh --plan`, then `develop.sh --approve sha256:... --yes` with every GPU
   hidden. Stop the engine it starts (`dkenv stop --yes`).
6. `configure_mounts.py` with the installation's interpreter registers the model and
   output folders.
7. `run.sh comfyui NAME --offline-check` and `run.sh dinkster NAME --offline-check`
   validate both routes without a GPU.
8. `run_series.sh` under one exclusive claim of the GPU runs the six invocations.
9. `summarize.py $R/evidence 3` writes the tables; the harness's
   `tools.workflow_benchmark_series` validates the six reports as one alternating series;
   `compare_outputs.py` compares the saved videos.

## Results

`results/` holds the tables, the harness's series summary, memory by job with the device
each Dinkster job sampled on, the comparison of the saved videos and the log of the
series with host readings between invocations. The reports themselves stay in the lane.
