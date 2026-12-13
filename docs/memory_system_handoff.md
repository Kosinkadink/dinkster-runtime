# Memory System Handoff: State, Remaining Work, and Rules

This is the entry point for whoever continues the CUDA memory system work in dinkster-runtime. The memory system (one device memory pool per GPU, a weight arena per model, and workspaces for scratch memory, all on the pool) is built and passes its test on MiniMax-H3 at every memory level. What remains before it can land is listed under "Before the landing", in order. Every rule here is the repository owner's (Kosinkadink) unless marked otherwise.

The plan itself, with its reasoning, is "Plan: the Memory System, Proven on `MiniMax-H3`" in [remaining_execution_roadmap.md](remaining_execution_roadmap.md). This file says where things stand and how to work; the roadmap says what is built and why.

## Where everything is

- Code: branch `memory-system-minimax-h3-2374` (head `a7a3492`), draft PR [#25](https://github.com/Kosinkadink/dinkster-runtime/pull/25) ("One memory system for CUDA: a pool per device, weights and workspaces on it, proven on MiniMax-H3"). It starts from `d34f8e8`, the head of draft PR [#24](https://github.com/Kosinkadink/dinkster-runtime/pull/24), which holds the weight arena and the ComfyUI server harness.
- Stacked branch: `minimax-h3-text-encoder-vae-2374` (head `d0be05c`), the MiniMax-H3 text encoder and video and audio VAEs on the system. Not offered for landing. It merges the memory branch in as that branch moves. The merge at `d0be05c` applied cleanly but has not been compiled; build it first.
- Experiment branch: `memory-system-adapter-f32-mid-experiment` (head `f168bd6`, not for landing). An f32 rank-space product for adapters; it changed nothing measurable.
- Results and reports: every measurement, failure, and ruling is a comment on [comfy-vibe-station#2374](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374). The [handover comment](https://github.com/Kosinkadink/comfy-vibe-station/issues/2374#issuecomment-7675459221) describes every commit since `20c65f8` and the latest findings in detail.
- Receipts: committed JSON and server logs under `benches/results/comfy_server/` on the memory branch. The test receipt is `minimax_h3_memory_system_test.json`; the LoRA cost receipts are in `minimax_h3_lora_cost/` and the LoRA fidelity receipts in `minimax_h3_lora_bypass_fidelity/` (each with a README table).
- Harness: `benches/comfy_server/` (`memory_system_test.py`, `client.py`, `fidelity.py`, `scoreboard.py`, `render.py`, `lora_merge_rounding.py`, `make_lora.py`).
- Untouched drafts: PR [#20](https://github.com/Kosinkadink/dinkster-runtime/pull/20) (cross-process memory ledger), [#22](https://github.com/Kosinkadink/dinkster-runtime/pull/22) (PyTorch fallback streamer), [#23](https://github.com/Kosinkadink/dinkster-runtime/pull/23) (block-graph builder, needed for Ideogram 4 later).
- Machine: RipperPC (Linux, three RTX PRO 6000 Blackwell, 96 GiB each).
  - Working checkout of the memory branch: `/mnt/data2/agent-lanes/memory-system-minimax-h3-2374-20261212` (its `ComfyUI`, `venv`, and built libraries under `libs/`). Check `git status` there for uncommitted work before building on it.
  - Stock ComfyUI used for comparison: commit `9088485`.
  - Models: `/home/kosin/Dinkster/Models`. The released turbo LoRA: `/mnt/data3/models/loras/` (`minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors`).

## State: the test passes

The memory system test passed at `13ad1ba` (receipts in `e50229b`), one run per level on both sides, MiniMax-H3 int8, stock template workflow, steady step median:

| Device memory left | Stock ComfyUI | Runtime |
| --- | --- | --- |
| Whole card | 2616 ms | 2509 ms |
| 31 GiB | 2624 ms | 2513 ms |
| 15 GiB | 2628 ms | 2519 ms |
| 8 GiB | 2568 ms | 2524 ms |
| 3.1 GiB (lowest level stock finishes; it fails at 3.0) | 2615 ms | 2553 ms |
| 2.81 GiB (one block larger than the memory left) | does not run | 4231 ms |

The test (`benches/comfy_server/memory_system_test.py`; the full command is in the receipt's `command` key) requires, at each level: two prompts in a row finish with the VAE decode and `0` refused allocations; single-step fidelity no lower than before, with and without a LoRA; step time equal to or faster than stock ComfyUI and not slower than PR #24; at the further level, the step time reported; and zero memory grabs of its own in `minimax_h3.rs` (`VmmAllocation::alloc` calls and free-memory arithmetic), counted by the command. Output at 8 GiB and 2.81 GiB equals the whole-card output value for value.

## Before the landing, in order

Already done on the memory branch: a LoRA adapter's product is added before the layer output is rounded to bf16 (`deb9027`), the test's LoRA reference is stock ComfyUI with `--fp32-unet` (`d1bdf16`), and the text refiner applies a LoRA through bypass like the main blocks (`ae4e6de`; turbo LoRA 0.99435 / 0.97861 against 0.99087 / 0.98504 merged; the audio drop is within the 0.009 that rounding-only changes move it). Running adapter products in fixed 1024-row runs loses no accuracy against the whole sequence, so no row-count fix is needed. The pass table above predates these commits.

1. **Fix the doubled LoRA copy and the slow first step.** With the turbo LoRA, the first step comes 4.39 s later (8.79 against 4.41 s at the whole card); 1.56 s of it is `_serialize_tensors_to_cached_safetensors` in `python/dinkster_runtime/patcher.py` writing ComfyUI's LoRA tensors to a temporary `.safetensors` file, and most of the rest is the engine re-reading and packing that file on one thread (`AdapterHookRuntime::compile_as`, `blob_vec`). Host memory holds the LoRA twice: +1.93 GiB anonymous (the adapter arena's pinned copy, which paging needs) and +1.82 GiB file-backed (ComfyUI's mapped LoRA). The owner requires this fixed. Planned fix: hand the engine ComfyUI's tensors in memory through `AdapterHookSpec` instead of a file path, pack each site straight into the arena's pinned writer in parallel with no `blob_vec`, then release ComfyUI's file-backed LoRA pages (`MADV_DONTNEED` only on ranges `/proc/self/maps` shows are file mappings, never anonymous memory). Report `sampler_start_to_first_step_s` and host RSS with and without the LoRA.
2. **Rerun the turbo LoRA timing row at 3.2 GiB left.** `641db48` fixes the failure (the freed bytes now count when hardware free memory is below the driver reserve); a diagnostic run gave 2815 ms per step, but the row in `minimax_h3_lora_cost/` (runtime and stock, one run each) is not rerun. Known waste, not fixed: the model arena gives up 88 MiB twice because the pool asks its holders again.
3. **Byte-count failure in one device test** (3271700480 against 2718027776). Not recurred in 65 rounds since one pool cause was fixed in `13ad1ba`; still open until explained or caught.
4. **Rerun the full memory system test once on the final library**, then freeze a head and get one independent review of the full diff against `main`.
5. **Rerun the scoreboard rows that exist on PR #24 once, unattended** (`scoreboard.py`). A row that is worse is listed for the owner and not fixed.
6. **Windows x64 CI on the frozen head.** On `20c65f8` every check passed except "Windows MSVC CUDA 13 (x64)", which was cancelled after 72 minutes, not failed.
7. **The owner decides the landing.** Nothing goes to `main` without his explicit word, and a change outside the memory system's own files is raised with him first.

Known and left alone: the CLI sample path (`sample_minimax_h3_with_options` in `minimax_h3.rs`) still merges main-block LoRAs into the weights at load; the ComfyUI route uses bypass. `fidelity.py --runtime-only` discards the latents when there is no reference run, so run it without that flag.

## Stacked branch: MiniMax-H3 text encoder and VAEs

Head `d0be05c` (uncompiled merge, see above). Against ComfyUI's own pieces, one step, stock template: text encoder 0.99998 without keyframes; video and audio VAE decode 1.000000 and 0.999999; keyframe latents 0.99998. Open:

- **Pieces routed to the runtime keep ComfyUI or torch from getting memory at 3.1 GiB left**, because they hold device memory between calls and only ComfyUI's `free_memory` makes them give it back. Intended fix: a routed piece holds no device memory until it runs and gives it back after, unless every piece of the workflow is the runtime's.
- **The text encoder does not fit at 3.1 GiB left**: the language model's workspace holds whole-sequence activation buffers (about 430 to 540 MiB). Fix: run the large layers in fixed-size token chunks, the same at every level so values do not depend on memory. Marking the combined q/k/v and gate/up layers as operations is done (`776682b`); the token chunking in `qwen3_vl.rs`, whose workspace sizes buffers by the whole `seq_len`, is not started.
- **The video decoder's frames at 8 GiB differ from the whole card's** (largest difference 0.00635), because it picks its tile batch from free memory. Fix the same way as the frame encoder: fixed tile batch (`minimax_video_vae.rs`, `ManagedWorkspace::pick`). Not started.
- **The text encoder's keyframe gap is ComfyUI's**: the runtime's vision tower matches a float64 CPU reference to 1e-4, while ComfyUI's live run is 2% off. The exact reference is ComfyUI with `--fp32-text-enc`; ask the owner before making it the test's reference.
- Not done: the workflow-level memory system test (nothing unclassified, nothing refused, no ComfyUI module holding device memory outside the pool).

## After the landing, in order

1. The rest of the MiniMax-H3 pipeline on the system: the text encoder and the video and audio VAEs, routed into ComfyUI in place of its own (the stacked branch).
2. Ideogram 4 through the third-party method (PR #23): a model described in Python, no Rust, running on the system.
3. The LoRA merge option (see "LoRAs" below), with both storage modes and the choice per LoRA.
4. One run of MiniMax-H3 through `dinkster-inference` (the Dinkster product's fork of ComfyUI), to check that the route works there. `patcher.py` already picks `dinkster_inference` modules when the model comes from it; no run has exercised that yet. This is a check that it works, not a speed comparison.
5. Every other model, one small job each, on the finished system.

## LoRAs (owner's rulings, 2026-12-13)

- **Default: bypass.** The weight stays as it is and the adapter's product is computed beside it, so the whole LoRA reaches the output. Scheduled LoRAs always use bypass.
- **Option, off by default: merge like stock ComfyUI**, for LoRAs that are not scheduled. ComfyUI (default dynamic VRAM path, `resolve_cast_module_with_vbar` in `comfy/ops.py`) dequantizes an int8 weight to bf16, adds the LoRA in bf16, and requantizes to int8 with a recalculated scale and stochastic rounding; a bf16 weight keeps the bf16 sum. The model stays the checkpoint's size. It keeps the unmerged weights and the LoRA on the host and merges again each time a weight arrives on the device, which is why it pays the merge every step when weights stream.
- **The merge has two storage modes, both built.** ComfyUI's way (unmerged host weights and the LoRA kept, merged on arrival, a LoRA change reads nothing from disk; the mode compared with stock ComfyUI), and merged host copy (the arena's host copy holds merged weights, the LoRA is freed after merging, a LoRA change re-reads the affected weights from the checkpoint).
- **The choice is per LoRA, by ComfyUI's existing nodes**: the normal LoRA loader follows the merge setting, "Load LoRA (Bypass)" always bypasses, hooks always bypass. The common case is a 4- or 8-step turbo LoRA merged and the user's other LoRAs bypassed. Note for users: the turbo LoRA's updates are smaller than bf16 and int8 rounding steps, so merging it loses part of its effect (stock ComfyUI int8 scores 0.80 against the 32-bit reference; the runtime's bypass 0.99).
- **Fidelity reference for anything with a LoRA**: stock ComfyUI on the bf16 checkpoint started with `--fp32-unet`.
- **Measured cost of bypass** (turbo LoRA, 20 steps): +232 ms per step at the whole card, where stock ComfyUI's merge costs nothing per step; +262 ms at 8 GiB against stock's +270 ms. Peak device memory at the whole card grows by about 1.9 GiB (the adapters stay on the device); at 8 GiB both sides stay within the limit.

## Standing rules

- **One model until the landing.** Only the MiniMax-H3 diffusion model is built on the system, run, or measured. Other families must compile and pass the existing tests; nothing else is done for them. A problem found elsewhere gets one line on #2374 and is left, unless it stops the test from passing.
- **No shortcuts.** Every device byte the H3 model uses comes from the pool, through its arena or a workspace: no switch around them, no allocation left out of the count. A failing level or condition is fixed in the system, not removed, narrowed, or written off. A condition that cannot be met goes to the owner with the measurement that shows why.
- **Speed is measured only in the real ComfyUI server** (`benches/comfy_server/`), against stock ComfyUI. One run per level on both sides; medians within 1% count as equal.
- **Results over process.** Do not wait on CI to keep working; branch commits need no passing checks. Gates apply only to a head offered for review or landing.
- **No disk cache of converted weights** unless the owner decides #2474. Decisions open, no default applied: [#2434](https://github.com/Kosinkadink/comfy-vibe-station/issues/2434) (the comfy-aimdo workaround for VAE speed after a Rust engine) and [#2474](https://github.com/Kosinkadink/comfy-vibe-station/issues/2474) (saving converted weights to disk).
- **Questions go to the owner and work continues meanwhile** on what does not depend on the answer. No decision is applied by default.
- **Never report done without the committed receipt.** Check claims against the receipt JSON, not a summary.

## GPUs on RipperPC

- GPU 1 and GPU 2 are reserved for the memory system work (owner ruling 2026-12-13). No other work claims either card. GPU 0 is the owner's and is never used.
- Claim a card with `tools/gpu-claim` from `/home/kosin/comfy-vibe-station` before a GPU run, and release it after (`tools/gpu-claim status` shows holders).
- Never stop another process. If a card is held by something else, raise it with the owner.

## How to check a receipt

```bash
git fetch origin
git show origin/memory-system-minimax-h3-2374:benches/results/comfy_server/minimax_h3_memory_system_test.json
```

Keys: `levels` (step medians per side and level), `lowest_level_stock_comfyui_finishes`, `fidelity`, `fidelity_with_a_lora` (cosine and relative error per latent tensor, video then audio, plus equality against the whole card), `source_counts` (must be all `0`), `failures`, `passed`, and `dinkster_runtime_commit` (the code the library was built from). Step-time receipts from `client.py` have `summary.<side>.steady_step_ms_median`, `peak_device_gib`, `peak_host_rss_gib`, and per prompt `sampler_start_to_first_step_s`.
