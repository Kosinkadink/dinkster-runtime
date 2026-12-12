# Execution Roadmap: Unified Memory Governance, CUDA PyTorch Fallback Streaming, CPU Execution, Cross-Generation CUDA Kernels, AMD RDNA4 WMMA, and Declarative Block Graphs

- **Baseline Commit on `main`**: `73650835ef4e48862a4ebb1e86fc454eb55f6d2f`. Line anchors in this document point at this commit.
- **Backend Vtable Reference**: [backend_vtable_architecture.md](backend_vtable_architecture.md)

---

## Guardrails and Architectural Invariants

> [!CAUTION]
> Every rule below prevents regressions encountered in prior pull requests:
> 1. **Never hijack crate-root symbols or shadow `cpu_stubs::*`**:
>    - All backends (`cuda`, `rocm`, `xpu`, `metal`, `vulkan`, and `cpu`) must coexist in one `--all-features` binary via `HalDriverVtable` ([crates/dinkster-hal/src/vtable.rs](../crates/dinkster-hal/src/vtable.rs)) and `KernelVtable` ([crates/dinkster-kernels/src/vtable.rs](../crates/dinkster-kernels/src/vtable.rs)).
>    - Never add `#[cfg(feature = "...")] pub use my_backend::*;` in [crates/dinkster-hal/src/lib.rs](../crates/dinkster-hal/src/lib.rs) or [crates/dinkster-kernels/src/lib.rs](../crates/dinkster-kernels/src/lib.rs).
>    - Never use `#[path = "../dinkster-hal/..."]` across Cargo crate roots.
>    - Any new C, Objective-C, or HIP kernel entry point must add a `#define` in [crates/dinkster-hal/metal/dk_hal_metal_prefix.h](../crates/dinkster-hal/metal/dk_hal_metal_prefix.h), [crates/dinkster-kernels/metal/dk_metal_kernel_prefix.h](../crates/dinkster-kernels/metal/dk_metal_kernel_prefix.h), or [crates/dinkster-kernels/rocm/include/dk_rocm_kernel_prefix.h](../crates/dinkster-kernels/rocm/include/dk_rocm_kernel_prefix.h) so symbols never collide when static libraries link together.
> 2. **Never store per-device or per-stream mutable state in unguarded process globals**:
>    - Workspaces, stream bindings, and allocator locks must be thread-local (`_Thread_local` / `thread_local!`) or owned per device context.
> 3. **Always chunk large arenas against `backend.max_single_alloc_bytes()`**:
>    - Vulkan (`maxStorageBufferRange` / `maxBufferSize`), Intel XPU (`max_mem_alloc_size`), and Apple Metal (`maxBufferLength`) reject oversized single allocations. Use `plan_arena_chunks(..., backend.max_single_alloc_bytes())` in [crates/dinkster-nn/src/streamer.rs](../crates/dinkster-nn/src/streamer.rs).
> 4. **Never hold duplicate RAM mirrors on Unified-Memory (`UMA`) backends**:
>    - When `backend.capabilities().is_unified_memory` (or `memory_telemetry().is_integrated`) is `true` (Apple Silicon Metal, AMD APU, Intel iGPU, NVIDIA DGX Spark / RTX Spark, and `BackendKind::Cpu`), device memory and system RAM share the same physical DRAM. Keep weights in a single allocation without a duplicate `PinnedHostBuffer`.
> 5. **Keep `dinkster-ffi` free of `pyo3` and `libpython` link dependencies**:
>    - `libdinkster_ffi` ([crates/dinkster-ffi/src/lib.rs](../crates/dinkster-ffi/src/lib.rs)) is a pure C-ABI `cdylib` loaded via `ctypes` so one binary serves Python 3.10 through 3.14. Wrap raw `DLManagedTensor*` pointers into `PyCapsule("dltensor")` in Python via `ctypes.pythonapi.PyCapsule_New`.
> 6. **Verification and Source Hygiene**:
>    - Claim GPUs through `tools/gpu-claim` on shared hosts (never touch unclaimed GPUs directly).
>    - Keep all source, comments, commits, and documentation strictly ASCII (`< 0x80`), free of temporary planning codes, and passing `RUSTFLAGS="-D warnings" cargo check --workspace --tests --all-features`.

---

## Current State of `main` and Open Pull Requests

### Open Pull Requests on `Kosinkadink/dinkster-runtime`
PR `#14` (ROCm single-op parity suite, `benches/rocm`), PR `#15` (Intel XPU conv and layout kernels), PR `#17` (Intel XPU INT8 matrix kernels and sparse attention), and PR `#18` (deterministic `cuBLASLt` plan selection by default in `dk_cuda_init_device`, [crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu)) are on `main` at the baseline commit. PR `#19` (fused INT8 GEMM with dequant epilogue on RDNA4 matrix cores) merged after it, in `af95ed2`; it changes no file this document anchors a line in. Six pull requests are open, all drafts:
- **PR `#20` (`shared-memory-ledger-2374`), CUDA and backend-neutral**: the cross-process ledger, reclaim handshake, and disk eviction. It also changes [crates/dinkster-nn/src/streamer.rs](../crates/dinkster-nn/src/streamer.rs) by `952` lines and edits `16` model files. See "Unified CUDA Memory System" below for which part of it stands.
- **PR `#22` (`pytorch-fallback-streamer-2374`), stacked on `#20`, and PR `#23` (`block-graph-builder-2374`)**: held until the unified CUDA memory system has passed its gates.
- **PR `#21` (`amd-rocm`), AMD ROCm, paused by the repository owner on `2026-12-11` until step 2 has passed its gates, so that no backend work is built on memory plumbing that step 2 replaces**: the AMD long-lived branch. Outside ROCm files it changes only the ROCm module of the kernel table.
- **PR `#12` (`metal-tier23-2332`), Apple Metal, paused on the same terms as `#21`**: the Metal long-lived branch. Its audit of `fastMathEnabled = YES` integer bit-pattern NaN/Inf checks and `alignas(16)` threadgroup casts is still open.
- **PR `#6` (`vulkan-kernels-2332`), Vulkan, paused by the repository owner on `2026-12-10`**: its three HAL/TDR audit items stay open and its branch stays as it is until the repository owner resumes it. The owner placed the AMD and Intel work ahead of it.

A CUDA or backend-neutral change edits the files it shares with these branches without waiting, and each branch catches up by merging `main` into itself:
- **`KernelVtable`** ([crates/dinkster-kernels/src/vtable.rs](../crates/dinkster-kernels/src/vtable.rs)): the ROCm, Metal, Intel XPU, and Vulkan tables on `main` end in `..CPU_STUB_KERNEL_VTABLE`, and the tables in `#6`, `#12`, and `#21` keep that ending. A new field needs an entry only in `CPU_STUB_KERNEL_VTABLE` and in the CUDA table, which lists every field; the other backends inherit the stub. Each of the three branches edits only its own backend module in that file.
- **`HalDriverVtable`** ([crates/dinkster-hal/src/vtable.rs](../crates/dinkster-hal/src/vtable.rs)): all six tables list every field, so a new field needs an entry in each table on `main`, using the `cpu_stubs` function for a backend the change does not implement. `#6` replaces `cpu_stubs` entries in the Vulkan table, so its branch resolves that conflict when it resumes.
- **Build scripts and dispatch wrappers**: `#6` also edits [crates/dinkster-hal/build.rs](../crates/dinkster-hal/build.rs), [crates/dinkster-kernels/build.rs](../crates/dinkster-kernels/build.rs), and [crates/dinkster-kernels/src/lib.rs](../crates/dinkster-kernels/src/lib.rs). The Linux `cuBLASLt` `dlopen` switch, the Windows CUDA build caching, and the CPU kernel trace edit those files and do not wait for it.

### Model Family Audit on `main`
Model implementations in [crates/dinkster-models/src/](../crates/dinkster-models/src/) divide into two categories based on committed parity receipts under [benches/results/](../benches/results/). The receipts in the first category were measured on CUDA; `SD1.5`, `SDXL`, `Z-Image`, `Flux`, `Wan`, and `Qwen3-4B` (`GGUF Q8_0`) also have ROCm and Intel XPU receipts in [benches/results/rocm/parity_and_perf.json](../benches/results/rocm/parity_and_perf.json) and [benches/results/xpu/parity_and_perf.json](../benches/results/xpu/parity_and_perf.json).

1. **Parity-Checked on Real Checkpoints (Committed JSON Receipts in `benches/results/`)**:
   - **SD1.5 & SDXL UNet + AutoencoderKL + AnimateDiff** ([crates/dinkster-models/src/unet.rs](../crates/dinkster-models/src/unet.rs), [crates/dinkster-models/src/autoencoder_kl.rs](../crates/dinkster-models/src/autoencoder_kl.rs)): [v5_parity_report.json](../benches/results/v5_unet_dit/v5_parity_report.json), [1b_sd15_per_lane_locon.json](../benches/results/v6_unified_stage1/1b_sd15_per_lane_locon.json), [2_composite_window_plan_suite.json](../benches/results/v6_unified_stage1/2_composite_window_plan_suite.json).
   - **UNet & DiT Control / Adapter Conditioning** (SD1.5/SDXL ControlNet, ACN, T2I-Adapter, Control-LLLite, IP-Adapter, Reference-Only; Flux ControlNet & Redux/USO; Qwen-Image & Z-Image & MiniMax-H3 Fun-ControlNet; Wan VACE, Fun-Control, FLF2V): [v9_summary.json](../benches/results/v9_models_te_vae/v9_summary.json), [v14_summary.json](../benches/results/v14_unified_control/v14_summary.json).
   - **Flux.1 (`dev`, `schnell`), Flux.2 (`dev-32B`, `klein-4B`), and Chroma** (`BF16`, `NVFP4`, `GGUF Q8_0`, scheduled LoRA) ([crates/dinkster-models/src/flux.rs](../crates/dinkster-models/src/flux.rs)): [v5_parity_report.json](../benches/results/v5_unet_dit/v5_parity_report.json), [v6_stage1_summary.json](../benches/results/v6_unified_stage1/v6_stage1_summary.json), [v8_stage3_summary.json](../benches/results/v8_stage3_quant4/v8_stage3_summary.json), [v9_summary.json](../benches/results/v9_models_te_vae/v9_summary.json), [v13_summary.json](../benches/results/v13_mixed_and_gguf/v13_summary.json).
   - **NextDiT / Lumina2 (`Z-Image`, `OmniGen2`)** ([crates/dinkster-models/src/nextdit.rs](../crates/dinkster-models/src/nextdit.rs)): [v9_summary.json](../benches/results/v9_models_te_vae/v9_summary.json), [v11_summary.json](../benches/results/v11_opt_pass/v11_summary.json), [v12_summary.json](../benches/results/v12_unified_seams/v12_summary.json), [v13_summary.json](../benches/results/v13_mixed_and_gguf/v13_summary.json).
   - **Qwen-Image** ([crates/dinkster-models/src/qwen_image.rs](../crates/dinkster-models/src/qwen_image.rs)): [v9_summary.json](../benches/results/v9_models_te_vae/v9_summary.json), [v11_summary.json](../benches/results/v11_opt_pass/v11_summary.json), [v14_summary.json](../benches/results/v14_unified_control/v14_summary.json).
   - **Qwen3 (`0.6B`, `4B`) and Qwen3-VL (`8B`) LLMs** ([crates/dinkster-models/src/llm.rs](../crates/dinkster-models/src/llm.rs), [crates/dinkster-models/src/qwen3_vl.rs](../crates/dinkster-models/src/qwen3_vl.rs)): `benches/results/matrix_v4/llm_qwen3*.json`.
   - **Text & Vision Encoders (`CLIP-L`, `CLIP-G`, `T5-XXL`, `UMT5-XXL`, `CLIP-ViT-H-14`)** ([crates/dinkster-models/src/text_encoders.rs](../crates/dinkster-models/src/text_encoders.rs), [crates/dinkster-models/src/vision_encoders.rs](../crates/dinkster-models/src/vision_encoders.rs)): [v9_summary.json](../benches/results/v9_models_te_vae/v9_summary.json), [v13_summary.json](../benches/results/v13_mixed_and_gguf/v13_summary.json), [v14_summary.json](../benches/results/v14_unified_control/v14_summary.json).
   - **Wan 2.1 (`1.3B`, `14B`), Wan 2.2 (`5B`, `14B`), and Wan 2.1/2.2 3D VAE** ([crates/dinkster-models/src/wan.rs](../crates/dinkster-models/src/wan.rs), [crates/dinkster-models/src/wan_vae.rs](../crates/dinkster-models/src/wan_vae.rs)): [v5_parity_report.json](../benches/results/v5_unet_dit/v5_parity_report.json), [v6_stage1_summary.json](../benches/results/v6_unified_stage1/v6_stage1_summary.json), [v9_summary.json](../benches/results/v9_models_te_vae/v9_summary.json).
   - **MiniMax-H3 Audio-Video DiT & Video/Audio VAEs** ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs), [crates/dinkster-models/src/minimax_video_vae.rs](../crates/dinkster-models/src/minimax_video_vae.rs), [crates/dinkster-models/src/minimax_audio_vae.rs](../crates/dinkster-models/src/minimax_audio_vae.rs)): `benches/results/matrix_v2..v4/*`, [v15_summary.json](../benches/results/v15_production_unification/v15_summary.json).
   - **LTX-2.5 22B Audio-Video DiT, Video/Audio VAE, and Vocoder** ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs), [crates/dinkster-models/src/ltx_media.rs](../crates/dinkster-models/src/ltx_media.rs)): `benches/results/matrix_v3..v4/ltx2_*`, [v15_summary.json](../benches/results/v15_production_unification/v15_summary.json).

2. **Ported in Rust on `main` (Compiles; Never Run Against a Reference)**: the files below contain no `#[test]` functions and have no committed parity receipt, so each family here needs a real-checkpoint parity run before other work builds on it.
   - **SD3.5 & HiDream-I1** ([crates/dinkster-models/src/sd3_hidream.rs](../crates/dinkster-models/src/sd3_hidream.rs)).
   - **Stable Cascade, AuraFlow, Sana, GLIGEN, and PhotoMaker** ([crates/dinkster-models/src/image_backbones_ext.rs](../crates/dinkster-models/src/image_backbones_ext.rs)). *(Note: `PixArt`, `HunyuanDiT`, `Kandinsky`, and `Playground` are not ported in `dinkster-runtime`.)*
   - **HunyuanVideo (+ FramePack), Cosmos, Mochi-1, CogVideoX, Wan-Move/Sound** ([crates/dinkster-models/src/video_backbones_ext.rs](../crates/dinkster-models/src/video_backbones_ext.rs), [crates/dinkster-models/src/video_vae_ext.rs](../crates/dinkster-models/src/video_vae_ext.rs), [crates/dinkster-models/src/wan_ext.rs](../crates/dinkster-models/src/wan_ext.rs)).
   - **AudioOobleckVae, MusicDcaeVocoder, StableAudioOpen, ACE-Step v1, ACE-Step v1.5** ([crates/dinkster-models/src/audio_music.rs](../crates/dinkster-models/src/audio_music.rs)). *(Note: `MMAudio` is not ported in `dinkster-runtime`.)*
   - **TRELLIS, Hunyuan3D-2.1, TripoSplat** ([crates/dinkster-models/src/three_d.rs](../crates/dinkster-models/src/three_d.rs)).
   - **DepthAnything, SAM3, MoGe, RT-DETR, BiRefNet** ([crates/dinkster-models/src/vision_preprocessors.rs](../crates/dinkster-models/src/vision_preprocessors.rs)) and **SigLIP / DINOv2** ([crates/dinkster-models/src/vision_encoders.rs](../crates/dinkster-models/src/vision_encoders.rs)).
   - **ESRGAN, SwinIR, HAT, SeedVR2** ([crates/dinkster-models/src/upscale.rs](../crates/dinkster-models/src/upscale.rs)) and **TAESD / TAEF1 / TAEHV** ([crates/dinkster-models/src/tae.rs](../crates/dinkster-models/src/tae.rs)).

---

## Order of Work

CUDA is the main purpose of this roadmap. One thread works the CUDA and backend-neutral steps in order and lands them on `main`. Every other backend has its own long-lived branch, is paused until step 2 has passed its gates, and merges into `main` only after step 5 has passed its gate, so no review or merge for another backend interrupts the CUDA steps. The sections below follow the layout of the code, not this order.

**CUDA and backend-neutral steps (one thread, landing on `main`)**

Each step starts after the step before it has passed its acceptance gate.

1. The defects below that need no new memory system: the two `MiniMax-H3` unpruned BF16 defects, and the batch defect that makes `MiniMax-H3` and `LTX-2` return unwritten output for every batch lane after the first. A rerun of the `MiniMax-H3` pressure table follows. The rerun is what confirms or refutes the stated causes, so it comes before any larger memory work.
2. Unified CUDA memory system (`PhysicalVmmPool` + `WeightArena`), with the cross-process shared memory ledger, reclaim handshake, and disk-backed host-RAM eviction built into it, and with the remaining `LTX-2` defects fixed as `LTX-2` moves onto it. Text encoders and LLMs move onto it with the image and video models, after their comparison numbers against ComfyUI, `llama.cpp`, and `vLLM` are recorded. Idle GPU-worker recycling in `Kosinkadink/dinkster` follows.
3. CUDA PyTorch fallback streamer, on the memory system of step 2.
4. Declarative block-graph builder, then the newly added upstream models (the `Ideogram 4 / 4.6` dogfood gate needs the builder; `Direct3D-V3` and `BiRefNet-v2` do not).
5. Windows CUDA build caching and cold-compile sharding.
6. Cross-generation CUDA packaging and kernels, one architecture at a time as its test card or RunPod instance is available. The repository owner placed this step last. Because it follows step 5, it decides how the `cu129` build uses the Windows object cache, whose manifest records one set of `NvccCaps`, and the cold-build time in the step 5 gate is measured again once this step's translation units exist.

**Other backends (one long-lived branch each, paused until step 2 has passed its gates)**

- **AMD ROCm**: the RDNA4 native WMMA kernels on the `RX 9070 XT`. The ROCm follow-up for the PyTorch fallback streamer and the ROCm pinned-quota refusal of the ledger start once step 3 is on `main` and the branch has caught up. The ROCm `Vsa2` receipt follows once step 4 is on `main`.
- **CPU**: the CPU backend. It has not started, and it starts after step 2 for the same reason the others are paused: its HAL table implements the allocation interface step 2 changes. Its kernel trace runs on CUDA and delays no CUDA step.
- **Apple Metal**: PR `#12`, paused.
- **Intel XPU**: `#15` and `#17` are on `main`. No section of this roadmap covers further Intel work; the receipt cited below shows what is left.
- **Vulkan**: PR `#6`, paused.

How a backend branch is worked once it resumes:

- It keeps one draft pull request open from its first commit. The CI workflows run on pull requests and on pushes to `main`, not on pushes to other branches, so the draft pull request is what gives each push a CI run. It is not a request to merge.
- It catches up by merging `main` into itself when a CUDA step lands, and resolves the conflicts there. Nothing goes from the branch to `main` before step 5 has passed its gate.
- It may change shared code when its result needs that, for example the weight-tiling hook in `exec_linear` ([crates/dinkster-nn/src/linear_exec.rs](../crates/dinkster-nn/src/linear_exec.rs#L508)) that the fastest AMD INT8 path needs. Each change outside the backend's own directories and its own module of the kernel and HAL tables is listed in the draft pull request. Before the branch merges, the repository owner is told of every change on that list, and the merge waits until the owner has discussed them.
- A piece of work on it is finished when its measured result is committed on the branch, not when it is merged.
- The pause covers new work on a branch. A branch may still merge `main` into itself to stay current.
- After step 5, the branches merge into `main` one at a time, each as one pull request with its conflicts resolved against `main` as it stands then, and only after the discussion of its shared-code changes described above.

### Result Every Backend Reports: Step Time Against PyTorch

The result that counts for a backend is how it compares with PyTorch on the same hardware: step time for each parity-checked model family it runs, against ComfyUI on PyTorch, on the same card, checkpoint, and captured inputs, with peak device memory reported beside it. The bar is PyTorch's own number, equal or better. A family that is behind is reported with its ratio, and that backend's work is not finished while one is.

- [benches/xpu/latency_vs_torch.py](../benches/xpu/latency_vs_torch.py) is the model for this measurement, and [benches/results/xpu/latency_vs_torch.json](../benches/results/xpu/latency_vs_torch.json) is the only such receipt on `main`. It records an `Intel Arc B570` taking `1.05x` (`Z-Image`) to `1.59x` (`SDXL`) of PyTorch's time across the five families it measures, so Intel XPU is behind PyTorch on all five.
- ROCm and Metal have no such receipt on `main`. Their branches add one before any other result is claimed.
- The acceptance gates in the sections below were written before this rule and measure parity and throughput. Each backend's gate also includes this comparison.

### How a Comparison Against ComfyUI Is Run

A number is a result only when every item below holds. A number that misses one is reported as provisional, with the missing item named.

1. **Speed is measured in the ComfyUI server, for both sides.** ComfyUI at the reference commit is started with `python main.py` and no flag that changes memory management, precision, or attention. A client submits a workflow over the HTTP API. The ComfyUI side is the stock workflow. The runtime side is the same workflow with one added node, MODEL in and MODEL out, that calls `patch_dinkster_model`. No script calls ComfyUI's loader or sampler to produce a speed number, so there is no hand-built setup to get wrong.
   - **Step times come from the server's own progress events.** ComfyUI sends one `progress` event per sampler step over its websocket; the client stamps each on arrival. Nothing is added to ComfyUI to time it, so nothing we add can slow it.
   - **Total time is from prompt submitted to the `executing` event that ends the prompt**, with text encoding, every model load and swap, sampling, VAE decode, and saving inside it.
   - **Memory is read from NVML by the client**, by process, every `100 ms`, for the server process.
   - **Each measurement is a fresh server**, with the first prompt and the second prompt reported separately.
2. **Same inputs, same precision, same work.** The card by UUID, the checkpoint by SHA-256, and the same sampler, scheduler, steps, CFG, seed, latent size, and batch. Conditioning is captured once and loaded by both sides. The headline row for a model has both sides running the weights at the same precision and doing the same work inside the timer. A row where they differ, such as a LoRA on quantized weights that each side applies its own way, or a smaller quantization on one side, is labeled with what each side ran, carries the fidelity of both, and is never the headline.
3. **Same memory.** A memory level is produced by a separate process that holds the rest of the card. "Device memory left" is the free reading from NVML before either side loads, equal for both sides within `128 MiB`. Everything a side holds counts against it, including headroom it reserves and does not use.
4. **Same session.** Both sides run back to back in the order A, B, B, A, on a card claimed through `tools/gpu-claim` that no other job uses.
5. **What is measured.** The steady step is the median of the steps after the first, over at least `8` timed steps and `3` runs, reported with its minimum and maximum. Beside it: load plus first step, peak device memory of the process from NVML, and peak host resident memory. A gate that names total time measures prompt to output.
6. **Fidelity before speed.** Every speed number is reported with a fidelity number from the same build: one step on captured inputs (latent, sigma, conditioning) against full-precision math on the same weights, for both sides. With a LoRA attached, the reference has the LoRA added to the full-precision weights in float. The runtime's `cosine_sim` is at least the gate's bound and at least ComfyUI's less `0.0005`. Every batch lane of the output is checked for NaN and Inf. Cosine against ComfyUI after several steps is reported and not gated, because close trajectories part: two outputs that differ say nothing about which is right until each is measured against the reference.
7. **What may be claimed.** "Faster" or "slower" only when the two medians differ by more than the larger of the two min-to-max spreads. Otherwise the result is "equal".
8. **Scripts are for accuracy, not speed.** The single-step fidelity test of item 6 calls the model directly on captured inputs, because it compares numbers and not time. A script may also time the runtime alone while building. Neither is a comparison against ComfyUI and neither is reported as one.
9. **Where it lives.** The client, the workflows, the routing node, and the fidelity scripts are under `benches/` and take every path by argument or environment variable. A receipt is JSON under `benches/results/` with both commits, the PyTorch and driver versions, the command line, and every number above. `benches/results/scoreboard.md` is generated from the receipts, one row per model family and memory level, and is regenerated in the change that alters a number.

### Work Queue for Steps 1 and 2

The owning thread works this queue from the top and does not wait to be told which item is next. When an item's done-condition holds, the result goes on the issue and the next item starts. A choice between two ways of doing an item is settled by the measurement the item names. A question only the repository owner can answer becomes a decision issue with a default; the default is applied and the queue continues. A turn that ends with items left schedules its own resumption.

No item waits for CI, for a verifier, or for a landing. The work of step 2 stacks on one branch of the owning thread, each item on the one before it. A CI failure is fixed when its result arrives, in the turn that receives it, and does not pause the item under way. Verification and landing are asked for where the queue says so and run beside the next item.

No item waits for a GPU. When `tools/gpu-claim` reports no free card, the thread takes the nearest item or part of an item that needs none, and returns to the measurement when a card frees.

Nothing lands slower than it was. The rows frozen by item 6 are the "before" of every later comparison. An increment that makes a row slower than its before row, lowers its fidelity, or raises its peak device memory is fixed before the next increment starts. The owning thread does not waive a regression; a trade it believes is worth making goes to the repository owner as a decision issue, and the default is to keep the faster row.

Finish step 1:

1. **The measuring harness.** Under `benches/`: the routing node, a client that starts a ComfyUI server, holds the rest of the card with a separate process, submits a workflow, and writes the receipt from the progress events and NVML; and workflows for `MiniMax-H3` and `Flux`. *Done when* one command produces a receipt with both sides for `MiniMax-H3` at whole card.
2. **`MiniMax-H3` receipt.** The four-level table and the batch of two from the harness, and the single-step fidelity number. Then the LoRA row, which no receipt settles yet: the INT8 checkpoint with one LoRA at strength `1.0` and at `0.25`, one step, both sides against the BF16 checkpoint with the LoRA added in float, with each side's device memory. *Done when* the receipt and the scoreboard rows are committed.
3. **`LTX-2.5` 22B on a real checkpoint, through the harness**, at `CFG = 1.0` and at `CFG = 3.0` with the lanes batched, at whole card, `31 GiB`, `15 GiB`, and `8 GiB` left. This verifies the batch and free-memory fixes and records the first ComfyUI figures for the `LTX-2.5` gate. A failure that needs `WeightArena` (defects 2 to 6) is recorded and not fixed here. *Done when* the receipt exists and no lane holds NaN.
   *Measured 2026-12-11 in the ComfyUI server (receipts under `benches/results/comfy_server/` on PR `#24`).* Items 1 to 3 produced their receipts, and the server runs found four losses that the scripts could not, because the scripts never ran an upsampler or a VAE after sampling. Each is fixed before item 4:
   - **An engine gave no memory back to ComfyUI**, so the VAE decode after sampling failed at `15 GiB` and `8 GiB`. Fixed for every engine in the shared wrapper: the engine has an entry in ComfyUI's `current_loaded_models` and parks when ComfyUI unloads it. `LTX-2` had no park call across the C interface; added.
   - **Parking is whole-model**, so `MiniMax-H3` at `15 GiB` has a faster step (`2549 ms` against `2643 ms`) and a slower first prompt (`74.9 s` against `65.2 s`). `WeightArena` gives back only the pages asked for, without a copy; this row is its first target.
   - **Batched lanes run one after the other.** `LTX-2` and `MiniMax-H3` compute one sample per call, so at `CFG = 3.0` the `LTX-2.5` step doubles at every level and streamed weights cross twice: `792 ms` against ComfyUI's `620 ms` at `15 GiB`, and `1146 ms` against `657 ms` at `8 GiB`. At `CFG = 1.0` the runtime wins every level (`238 ms` against `429 ms` on the whole card). The fix is one pass over the blocks for all lanes, each streamed block run for every lane before it is released, which `BlockStreamer::run_windows` already does for context windows.
   - **`MiniMax-H3` at `8 GiB` fails on the second prompt**: with `7189 MiB` free, mapping the engine again leaves `483 MiB` after its `6.2 GiB` workspace and two `368 MiB` staging slots do not fit. The first prompt fitted with `122 MiB` more.
   - *Fixed since, same day (PR `#24`):* batched `LTX-2` lanes go through each block together and the wrapper keeps ComfyUI from splitting the conds of a step, so `LTX-2.5` at `CFG = 3.0` is `552 ms` against ComfyUI's `677 ms` at `15 GiB` and `636 ms` against `701 ms` at `8 GiB`; the wrapper asks ComfyUI only for the memory the engine lacks, so the upsampler and VAEs are no longer reloaded on every prompt and the second prompt is faster than ComfyUI's at whole card and `15 GiB`; a parked engine maps itself again with activation headroom (`Flux.1 Dev` failed its second sampling run at `15 GiB` and `8 GiB` without it; rerun pending).
   - *`Flux.1 Dev` in the server (20 steps, 1024x1024):* whole card `226 ms` against ComfyUI's `244 ms`; `15 GiB` left `462 ms` against `446 ms`; `8 GiB` left `707 ms` against `644 ms`. Both pressure rows lose, which is the staging-slot loss item 9 exists to remove, now with server figures to beat.
   - *Tried and dropped:* packing resident blocks several at a time on the thread pool made the `LTX-2.5` load slower (`6.5 s` against `4.4 s` to the end of the first step), so the load is not bound by packing on one thread.
   - *Still open:* the first prompt on `LTX-2.5` is `1.7 s` to `3.3 s` slower than ComfyUI's. The receipts split it: the first step costs `5.1 s` against `3.1 s` (the engine reads and packs the checkpoint after ComfyUI's loader has already run; resident blocks are packed one at a time on one thread), and the second sampling stage costs about `1 s` more on the first prompt only (workspace regrow and warm-up for the new shape). `MiniMax-H3` still runs batched lanes one after the other; its stock template has no CFG, so no measured row loses to it. Keeping the other models loaded raises the runtime's whole-card peak from `27.9 GiB` to `43.1 GiB` against ComfyUI's `41.8 GiB`.
4. **The step 1 pull request is offered for verification and landing** once items 1 to 3 hold. Item 5 starts at once.

Measure before building step 2:

5. **Time the driver calls.** *Done 2026-12-11: the lock measurement and the WDDM table are under "What the CUDA Documentation and `comfy-aimdo` Source Add"; neither reverses the design. One figure remains, the first touch after a remap under WDDM.* Linux is done: the table under "What the CUDA Documentation and `comfy-aimdo` Source Add" has `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, and `cuMemRelease` on the `RTX PRO 6000`. Two measurements remain. First, whether these calls on one thread delay kernel launches on another through the driver's lock: the step time of a resident model while a second thread maps and unmaps `32 MiB` pages without pause, against the same step with that thread idle. Second, the same table on a Windows WDDM card with `cuMemSetAccess` for one peer added, through a machine worker, which does not hold up the queue. *Done when* the lock measurement is in the roadmap and the WDDM worker is commissioned.
6. **Reference scoreboard at `main`.** `Flux`, `Wan`, `SDXL`, and `Z-Image` at whole card and under pressure from the harness, and the `Qwen3` decode and prefill rows, resident and at `8 GiB`. With the `MiniMax-H3` and `LTX-2.5` rows of items 2 and 3, these are frozen as the "before" rows. This is what gates 4 and 7 and every later item compare with. *Done when* the scoreboard is committed.

Build step 2, one increment at a time, with the scoreboard rerun after each:

7. **Check the design against the code and the timings.** Read the section below against PR `#20` and correct it where they disagree. The Linux timings settle how streamed pages arrive: a pooled page-in costs `6%` of the copy it precedes at `32 MiB` and `3%` at `64 MiB`, so streamed pages are remapped as designed, on a thread of their own that runs ahead of the copies. The page size is `32 MiB` or `64 MiB`, whichever gives the faster `Flux` pressure rows in item 9. One result reverses this: if the lock measurement of item 5 shows the calls slow a resident step by more than the step's run-to-run spread, or the WDDM page-in costs more than `10%` of its copy, the streamed tail is copied into buffers that stay mapped and are sized to one operation's weights, while resident pages keep fixed addresses. Either form sits behind the `WeightArena` interface, so the choice changes no model file. *Done when* the section below matches the code and names the form chosen. *Settled 2026-12-11 by measurement in the ComfyUI server (`Flux.1 Dev`, `15 GiB` left): the reversed form.* Remapping pages inside the pass was built first and lost: `482 ms` a step at `32 MiB` pages and `455 ms` at `64 MiB`, against `462 ms` for the staging slots. Traced per pass, `325` page cycles cost the host `143 ms` in `cuMemUnmap` and `135 ms` in `cuMemMap` plus `cuMemSetAccess`: about `0.43 ms` a call, ten times the idle figures in the table below, because each call waits behind the copy in flight. The lock measurement of item 5 timed these calls against compute kernels only and missed it. So streamed blocks are copied into device memory that stays mapped, and no driver call runs in a pass.
8. **`PhysicalVmmPool` and `ManagedWorkspace`, with `VmmAllocation::alloc` routed through the pool.** Read against the code on 2026-12-11: each model owns its `BlockStreamer` through `&mut self`, so an allocation cannot take weight pages back from a streamer while that model runs, and the pool has nothing to reclaim from until `WeightArena` exists. Items 8 and 9 are therefore built together, with `Flux` as the first arena. All `251` existing call sites are then counted and a short allocation reclaims weight pages, before any model file changes. Many of those sites ask for a few MiB, so the pool serves sizes below a page without rounding each to `32 MiB`. *Done when* the test suite passes, the scoreboard shows no row slower, and the unaccounted-memory check of gate 3 holds at whole card.
9. **`WeightArena` on `Flux` first.** Its remaining loss to ComfyUI has one known cause, two staging slots the size of its largest block (`2 x 652 MiB`), and it does not load at `2.65 GiB`. *Done when* every `Flux` pressure row is equal to or faster than ComfyUI, it loads at `2.65 GiB`, and the whole-card step is within `1%`. *Built 2026-12-11 on PR `#24` (`crates/dinkster-nn/src/weight_arena.rs`), behind `BlockStreamer::build_streaming_with_caps`, which all `21` model call sites use, so no model file changed.* What the traces showed, and what the arena does about each:
   - **The link idled while resident blocks computed.** With the resident blocks at the start of the model, a `441 ms` step at `15 GiB` was `80 ms` of resident blocks, during which only the first streamed block was loading, then `9722 MiB` streamed in `359 ms` at the link's full `26.5 GiB/s` (PCIe 4 x16 on this host). Under pressure a step costs at least the bytes not on the device divided by the link rate, and exactly that when the link never idles. Resident blocks are therefore spread evenly through the model by size. The same step is `384 ms`, within `10 ms` of what the link alone needs.
   - **Staging slots held two or three times the largest block.** One ring of the largest streamed block plus a `128 MiB` lookahead replaces them. It is mapped twice back to back (`cuMemMap` accepts a second mapping of a handle on Linux, measured; WDDM not yet), so a block that wraps past its end is still contiguous. A copy that would overwrite a block still in use is queued behind that block's completion event, so nothing in a pass waits on the host. A lookahead of `64 MiB` lost `10 ms` at `8 GiB` and `196 MiB` or more gained nothing.
   - **The activation allowance was a guess.** `Flux` reserved `1280 MiB` and needed none beyond what it had already allocated. After a pass the arena grows into the memory the pass did not use, and it gives blocks back when another allocation on the backend is refused (`VmmAllocation::alloc` asks registered holders before it fails).
   - **Parking was whole-model.** ComfyUI asking for `4.8 GiB` for the VAE now moves that many blocks off the device and the engine stays loaded (`dk_backend_reclaim_vram`); every block keeps its address, so nothing else is reloaded.
   - *First figures, one run a side, same build with `DK_WEIGHT_ARENA=0` for the old streamer:* `15 GiB` left `384 ms` against `462 ms` before and ComfyUI's `447 ms`; `8 GiB` left `652 ms` against `707 ms` before and ComfyUI's `644 ms`; whole card `221 ms` against `222 ms`. The first prompt at `15 GiB` fell from `24.7 s` to `13.8 s` (ComfyUI `16.4 s`) and at `8 GiB` from `24.8 s` to `19.4 s` (ComfyUI `21.0 s`), because the host copy is packed once at load and a park copies nothing back. Three-run receipts follow from the scoreboard rerun.
   - **Whole blocks were too coarse a unit.** At `8 GiB` the arena was `1%` behind ComfyUI: its ring had to hold a whole `Flux` double block (`652 MiB`) and memory smaller than a block stayed unused, where ComfyUI moves one weight tensor at a time. *Built 2026-12-12:* a block is resident from its start up to a `32 MiB` page boundary and only its tail goes through the ring, whose pages are mapped a further time at the tail's place in the block (`VmmSpanRange::map_ring_pages`; `cuMemMap` accepts further mappings of a handle in another reserved range on Linux, measured; WDDM not yet). No tail is longer than a common limit, so the ring is that limit plus the lookahead, and the pages left over go to blocks spread through the model. A block is read at one address for the model's life, so graphs captured over a block survive a change of what is resident. This needs no knowledge of the order a block reads its weights in, which a per-operation form would, and no model file changed. Remapping costs `20` to `40 ms` a change of residency, outside the pass. *Single runs:* `Flux` at `8 GiB` `636 ms` (was `652`, ComfyUI `644`), at `15 GiB` `359 ms` (was `384`, ComfyUI `443`), whole card unchanged.
   - **The lookahead depends on what binds the pass.** `MiniMax-H3` is bound by compute (`2.4 s` a step against `0.68 s` of link time at `8 GiB`), so resident weights save it nothing, but with `128 MiB` of lookahead each block waited for the `240 MiB` of its copy that the ring could not take while the block before was in use, about `360 ms` a step. The arena times a copy into the ring once and the time between passes; a pass at least twice as long as the link needs gets room in the ring for a whole further tail, and a pass within `1.25` times the link's time keeps the short lookahead.
   - **The driver needs memory the backend does not count.** With the device full, `cudaGraphLaunch` failed with `cudaErrorMemoryAllocation` on `MiniMax-H3`'s third step. The arena leaves `64 MiB` free when it grows and gives memory back when less than `32 MiB` is free.
   - **`MiniMax-H3` chose its workspace by the backend's budget**, which is the whole card when another user holds most of it: at `8 GiB` it took the untiled `6.2 GiB` layout and left the arena `480 MiB`. Both checks now use what the backend holds plus what it can still take. Three runs a side at `8 GiB` after this and the two points above: `2525 ms` against ComfyUI's `2614 ms` (was `2759 ms`).
   - *Still open:* host memory at `8 GiB` is `24.4 GiB` against ComfyUI's `19.9 GiB` (was `46.5 GiB`; a host copy is kept only of what has been off the device). The first time resident weights leave the device for another model, copying them to new page-locked host buffers takes about `2 s`. `MiniMax-H3` steps drift up by `4%` to `8%` over a prompt as the card heats, on both sides, so its rows are compared only from runs on one card back to back.
10. **`MiniMax-H3`, with `adaln_proj` as a side stage of its arena, then `LTX-2` with its defects 2 to 6.** *Done when* gates 1 and 5 pass.
11. **UNet with attachments, the block larger than free memory, then `Wan`, `Z-Image`, `Qwen-Image`, and the VAEs.** *Done when* gates 2 and 3 pass.
12. **Text engines.** Before they move: the `Qwen3` rows and the text encoders against ComfyUI, and `Qwen3` against `llama.cpp` and `vLLM`, added to the scoreboard. Then the move. *Done when* gates 6 and 7 pass.
13. **The remaining families, the ledger from PR `#20`, and the multi-GPU check.** *Done when* gates 4 and 8 pass and the counts of review invariant 5 are `0`.
14. **Regression check on the finished branch.** Every scoreboard row is rerun at the head that will land, in one session per model. *Done when* no row is slower than its before row by item 7 of the standard, no fidelity number is lower, no peak device memory is higher by more than `128 MiB`, and the landing report carries one table with before, after, and ComfyUI for every row.
15. **Step 2 is offered for landing.** Steps 3 and 4 resume from PR `#22` and PR `#23`.

Wiring the Rust engines into the Dinkster app is not in this queue. The routing node that item 1 adds lives under `benches/` and is not a product node.

---

## Unified CUDA Memory System (`PhysicalVmmPool` + `WeightArena`)

One mechanism in `crates/dinkster-hal` and `crates/dinkster-nn` owns weight residency, paging inside a block, workspace growth, and stage parking, so that model code holds no memory-management logic. None of `PhysicalVmmPool`, `WeightArena`, `ManagedWorkspace`, or `OpPageTape` exists on `main` or on any open branch; all four are new.

What `main` does instead, counted at the baseline commit:

- [crates/dinkster-models/src/](../crates/dinkster-models/src/) calls `VmmAllocation::alloc` directly `251` times in `31` files, defines `park_to_host` `77` times, and in `8` places computes free memory as `vram_budget_bytes() - allocated_vram_bytes()`. One line in the crate consults `free_hardware_vram_bytes()`. Each model decides when to park, so each can decide wrongly.
- `dk_vmm_alloc` ([crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L1285-L1334)) reserves an address range, creates one handle, maps it, and sets access for every allocation, and `dk_vmm_free` unmaps, releases, and frees the range.

### Measured Failure: `MiniMax-H3` Unpruned BF16 Through `patch_dinkster_model`

Measured on an `RTX PRO 6000 Blackwell` (RipperPC), checkpoint `minimax_h3_fl2va_bf16.safetensors` (`66280487368` bytes, `61.73 GiB`), 5 `euler` steps, `budget_gib=90.0`, against ComfyUI `9088485` with `comfy-aimdo` enabled. Another process held the rest of the card. The script was new and this was its first run.

| Device memory left | ComfyUI steady step | `dinkster-runtime` steady step |
| --- | --- | --- |
| whole card (`89.45 GiB`) | `1008 ms` | `3496 ms` |
| `47.45 GiB` | `1027 ms` | `3469 ms` |
| `31.45 GiB` | `1288 ms` | fails: `VMM alloc of 506.00 MiB refused (rc=-102)` in `dk_h3_prehoist_sigmas` |
| `15.45 GiB` | `1910 ms` | fails the same way |

Two causes, read from the source and not yet confirmed by a rerun:

1. **The Python wrapper warms the AdaLN cache under the wrong key, so every step misses.**
   - The engine keys its cache on `t = 1 - sigma`: `build_step_seg_ids_and_unique_t` ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L1167-L1176)) computes `t_v = 1.0 - sigma_v` and `t_a = 1.0 - sigma_a`, and the native sampler prehoists `tv`, `ta`, and their `cond_noise_aug` clamps ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L5257-L5269)).
   - `_diffusion_model_wrapper` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L3306-L3315)) passes the raw sigmas plus `0.0`, `0.999`, `1.0`, and the current sigma, and `dk_h3_prehoist_sigmas` ([crates/dinkster-ffi/src/lib.rs](../crates/dinkster-ffi/src/lib.rs#L594-L616)) forwards them unchanged as timesteps. The audio timestep `1 - time_shift_sigma(sigma, 12.0, 3.0)` is never sent.
   - On each step `AdalnBackend::eval_step_mods` ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L1868-L1873)) therefore finds its timesteps missing and calls `prehoist`, which reads, packs, and uploads the `adaln_proj` weights of all `50` layers again ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L1579-L1740)): `50 x 496.5 MiB = 24.24 GiB` per step.
   - Two observations fit this: the gap to ComfyUI is `3496 - 1008 = 2488 ms`, and the runtime used `42.47 GiB` of device memory where ComfyUI used `63.06 GiB` for the same checkpoint, which is what leaving `24.24 GiB` of weights off the device looks like.
   - *Fix*: send the exact `1.0 - sv` and `1.0 - sa` set with the same clamps the native sampler uses, key `last_h3_prehoist` on `sample_sigmas` and not on the current sigma, and collect the `50` per-layer outputs in one device buffer with one `download_vec` in place of the `50` downloads at [crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L1735). `budget_gib` in `patch_dinkster_model` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L2686)) defaults to the device's physical memory in place of `24.0`.
2. **The park decision ignores memory other processes hold, so a `506 MiB` allocation is refused.**
   - `prehoist_timesteps` ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L2941-L2948)) parks the model first only when `vram_budget_bytes() - allocated_vram_bytes()` is under `1280 MiB`. With a `90 GiB` budget and another process on the card, that difference is tens of GiB while the device has under `506 MiB` free, so it does not park, and `VmmAllocation::alloc` of `adaln_slot_bytes` ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L1658-L1663)) is refused.
   - The same arithmetic is at [crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L2566), [crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L2912), [crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L4443), and [crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L1492-L1495).
   - *Fix*: take the minimum with `free_hardware_vram_bytes()` at each of those places. Step 2 then removes the places.

**Rerun, 2026-12-10, branch `h3-step-defects-2374`.** Same card, checkpoint, script, and ComfyUI commit as the table above. Both causes are confirmed, and two more defects stood between the fixes and a result:

| Device memory left | ComfyUI steady step | `dinkster-runtime` before | `dinkster-runtime` after | Blocks on the device |
| --- | --- | --- | --- | --- |
| whole card | `1008 ms` | `3496 ms` | `974 ms` | `50` of `50` |
| `47.45 GiB` | `1027 ms` | `3469 ms` | `979 ms` | `50` |
| `31.45 GiB` | `1288 ms` | fails | `1109 ms` | `32` |
| `15.45 GiB` | `1910 ms` | fails | `1295 ms` | `10` |

- Cause 1 alone moved the whole-card step from `3496 ms` to `974 ms`. `dk_h3_prehoist_sigmas` now converts sigmas to the timesteps the engine keys on, in Rust, so Python and Rust cannot round differently, and the wrapper keys its call on the schedule alone. The `50` per-layer downloads were left as they are: they run once per sampling run now.
- Cause 2 was necessary and not sufficient. With the park decision corrected, the park itself failed with `dma stream sync failed: -1`: on `main` the block streamer frees each resident block before its queued device-to-host copy has run. That fix existed only on `#20` (`9b38f89`) and is cherry-picked onto this branch.
- A third defect then refused a `6242 MiB` allocation in `dk_h3_forward_velocity_device`: `ensure_workspace_capacity` ([crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs#L2973-L3015)) grows the workspace after the blocks were placed with `32 MiB` of headroom and makes no room for it. It now takes the blocks off, maps the workspace, and maps again as many blocks as fit. This is the same shape as the `LTX-2` workspace regrow listed below, and `ManagedWorkspace` in step 2 replaces both.
- The runtime holds `42.5 GiB` on the whole card where ComfyUI holds `63.1 GiB`, with every block resident: the `adaln_proj` weights (`24.24 GiB`) are evaluated once per schedule and never kept on the device. That is why it still has all `50` blocks resident at `47 GiB`.
- Output against ComfyUI after `2` steps: cosine `0.99971` (video) and `0.99964` (audio). After `5` steps the cosine is `0.991`, and two runs of the runtime that differ only in how many timesteps one AdaLN call evaluates agree with each other to `0.994`, so the 5-step figure measures how fast two close trajectories part and not an error in either. A single-step gate against captured inputs is what the acceptance gates below should use.
- A batch of two identical samples returned `NaN` in the second lane before the batch fix and bit-identical lanes after it (`MiniMax-H3`; the same wrapper change is applied to `LTX-2` and has not been run there).

### `LTX-2` / `LTX-2.5` Defects Fixed in the Same Pass

`LTX-2` ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs), [crates/dinkster-models/src/ltx_media.rs](../crates/dinkster-models/src/ltx_media.rs), and `DinksterLtx2Engine` in [python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py)) predates the shared engine plumbing as `MiniMax-H3` does: `DinksterLtx2Engine` does not derive from `_DinksterUnifiedEngineMixin`, which the `MiniMax-H3`, UNet, `Flux`, and `Wan` engines do. Six defects follow. Each was read in the source at the baseline commit unless it says otherwise.

1. **A batch larger than one returns unwritten output (`LTX-2` and `MiniMax-H3`).**
   - `DinksterLtx2Engine.forward_velocity` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L1607-L1687)) and `DinksterH3Engine.forward_velocity` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L1242-L1436)) discard the batch dimension (`_, _, vid_f, vid_h, vid_w = video_x.shape`), take `ctx_cpu[0]`, pass no batch count to the C entry point, and return `torch.empty_like(vx_dev)`.
   - Nothing splits the batch first: the lane wrapper for `calc_cond_batch` is registered only for UNet, `Flux`, and `Wan` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L3425-L3430)).
   - When ComfyUI batches `[cond, uncond]` for `CFG > 1.0`, lane `0` is computed and every other lane is returned as uninitialized memory. This is wrong output and not a speed problem, so it is fixed in step 1, by looping lanes over device pointers or by batching in Rust.
2. **`Ltx2AvModel` and `Embeddings1DConnector` allocate for themselves.** Moving them onto `WeightArena` and `ManagedWorkspace` removes:
   - the two standalone allocations in `run_single_connector` ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L330), [crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L368));
   - the `vram_budget_bytes() - allocated_vram_bytes()` check in `preprocess_text_park_aware` ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L1492-L1495));
   - the workspace regrow in `ensure_capacity` ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L1508-L1536)), which unmaps `ws` and allocates a larger one after `BlockStreamer` was built with `32 MiB` of headroom ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L1310-L1314)), with `req_ctx_tok=1024` requested from [python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L3168).
3. **LoRAs are switched off for `LTX-2`.** `Ltx2AvModel` implements `attach_adapter_hooks`, `clear_adapter_hooks`, and `update_hook_step_scales` ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L1436-L1470)), but `dinkster-ffi` exports no `dk_ltx2_*` entry point for them (its eight `dk_ltx2_*` functions are at [crates/dinkster-ffi/src/lib.rs](../crates/dinkster-ffi/src/lib.rs#L991-L1198)), and `patch_dinkster_model` sets `supports_unified_hooks = not is_ltx2` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L2784)). Export the entry points and drop the exclusion, so static and scheduled LoRAs work as they do for `Flux`, `Wan`, UNet, and `MiniMax-H3`.
4. **Image-to-video, keyframes, masks, and reference audio fall back to PyTorch.** The wrapper returns `executor(...)` whenever `keyframe_idxs`, `denoise_mask`, `ref_audio`, or a `dit` patch replacement is present ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L3350-L3366)). Reported and not checked here: at that point PyTorch's `diffusion_model` is unloaded while `Ltx2AvModel` holds the device memory. Either run `denoise_mask` and `keyframe_idxs` in `Ltx2AvModel`, which already loads `keyframes_abs_pos_embedding` ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L1278)), or park `Ltx2AvModel` and load the PyTorch model through `load_models_gpu` before delegating.
5. **Context windows are not fused for `LTX-2`.** `supports_gpu_window_plan = is_unet or is_flux or is_wan` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L2785)), and the window-handler branch excludes `is_ltx2` ([python/dinkster_runtime/patcher.py](../python/dinkster_runtime/patcher.py#L3087)), although the Rust forward already takes `win_offsets` ([crates/dinkster-models/src/ltx2.rs](../crates/dinkster-models/src/ltx2.rs#L2984)). Route windowed `LTX-2` through `WeightArena` window-fused execution, so offloaded pages stream once per step and not once per window.
6. **The video VAE leaves the device between layers.** `Ltx2VideoVae` ([crates/dinkster-models/src/ltx_media.rs](../crates/dinkster-models/src/ltx_media.rs#L1658-L1760)) allocates one `out_vmm` sized for the largest untiled output and runs depth-to-space in host loops; [crates/dinkster-models/src/video_vae_ext.rs](../crates/dinkster-models/src/video_vae_ext.rs#L455-L490) follows the same form. Keep the 3D feature maps on the device across `pixel_norm_silu`, the residual add, and depth-to-space, inside the spatiotemporal tiles of [crates/dinkster-models/src/tiled_nd.rs](../crates/dinkster-models/src/tiled_nd.rs). Not every layer of the decode was traced here.

### Text Encoders and LLMs on the Same Memory System

The point of one memory system is that image, video, and text models share it: a text encoder, a diffusion model, and a VAE in one workflow give memory to each other through `PhysicalVmmPool` with no model deciding when to park. [crates/dinkster-models/src/llm.rs](../crates/dinkster-models/src/llm.rs), [crates/dinkster-models/src/qwen3_vl.rs](../crates/dinkster-models/src/qwen3_vl.rs), and [crates/dinkster-models/src/text_encoders.rs](../crates/dinkster-models/src/text_encoders.rs) hold `19`, `6`, and `10` of today's direct allocation, streamer, and park sites, and move onto `WeightArena` with the other families.

What is measured today, from the receipts committed on `2026-12-07` under [benches/results/matrix_v4/](../benches/results/matrix_v4/) (`128` prompt tokens, `256` generated, greedy, one sequence; `python` is `dinkster-inference` on PyTorch):

| Model | Device budget | PyTorch decode | Runtime decode | Runtime prefill |
| --- | --- | --- | --- | --- |
| `Qwen3-0.6B` BF16 | `24 GiB` | `56.7 tok/s` | `731.5 tok/s` | `60492 tok/s` |
| `Qwen3-4B` BF16 | `24 GiB` | `43.7 tok/s` | `161.2 tok/s` | `17049 tok/s` |
| `Qwen3-4B` BF16 | `8 GiB` | `9.6 tok/s` | `13.6 tok/s` | `1723 tok/s` |
| `Qwen3-VL-8B` INT8 | `24 GiB` | `22.4 tok/s` | `155.3 tok/s` | `17221 tok/s` |
| `Qwen3-VL-8B` INT8 | `8 GiB` | `8.4 tok/s` | `12.5 tok/s` | `1641 tok/s` |

- With the model resident the runtime decodes `3.7x` to `12.9x` faster than PyTorch. When the model does not fit (`8 GiB`), decode falls by a factor of `12` and the lead over PyTorch shrinks to `1.4x` to `1.5x`. That row is the one a shared memory system is for.
- No receipt compares the runtime with `llama.cpp` or `vLLM`, and none times `CLIP-L`, `CLIP-G`, `T5-XXL`, or `UMT5-XXL` against ComfyUI as a text encoder in a workflow.

Numbers to produce, before the text engines move onto `WeightArena` (so the move has a reference) and again after:

1. The table above rerun on the current head against ComfyUI at the reference commit, with the encoder families added: `CLIP-L`, `CLIP-G`, `T5-XXL`, `UMT5-XXL`, and `Qwen3-VL` as used for conditioning (encode time for a `77`-token and a `512`-token prompt, cold and warm).
2. `Qwen3-0.6B`, `Qwen3-4B`, and `Qwen3-VL-8B` against `llama.cpp` and `vLLM` on the same card: the same GGUF file for `llama.cpp` (`Q8_0` and `Q4_K_M`), the same BF16 weights for `vLLM`, `128` prompt and `256` generated tokens, greedy, one sequence. Report prefill and decode tokens per second, time to first token, and peak device memory for each, with the version of each engine. The comparison is single-sequence; batched serving throughput is not claimed.

### Design

1. **One `PhysicalVmmPool` per GPU.**
   - It owns the device's physical memory as `32 MiB` handles (`16 x 2 MiB`, the size `comfy-aimdo` pages at) and is the only caller of `cuMemCreate` and `cuMemRelease`.
   - Every device allocation in `dinkster-runtime` goes through it: weights, `AnimateDiff`, `ControlNet`, `AdapterHookRuntime`, step caches, `MultiGpuCommClique`, and activation workspaces (`ManagedWorkspace`). Its free figure is the minimum of the budget, live `free_hardware_vram_bytes()`, the WDDM `D3DKMT` local budget, and the cross-process ledger.
   - When a workspace, adapter, peer buffer, or another process needs `X` bytes that are not free, the pool reclaims `ceil(X / 32 MiB)` clean weight pages from `WeightArena`s by unmapping them, with no device-to-host copy, because the host mirror already holds them. An allocation is refused only when the workspace plus one operation's slice of weights does not fit the device.
2. **One `WeightArena` per model, for every model.**
   - A model packs all its weights into one reserved address range (`cuMemAddressReserve`, no physical memory up front) backed by one host mirror or file mapping: stem, repeated blocks, head, and side stages such as `adaln_proj`, `TokenRefiner`, and `TextConnector`. Every `LinearSpec`, `ConvSpec`, and norm offset stays `(base_va + offset, byte_len)`.
   - `watermark_pages` against `total_pages` selects how it runs:
     - *Full residency* (`watermark == total_pages`): no per-operation lock or driver call, and multi-block CUDA Graph capture and replay as today.
     - *Partial residency*: resident blocks stay mapped at fixed addresses and are spread evenly through the model; the others are copied each pass on `dma_stream`, in order, through one ring that stays mapped. (Measured 2026-12-11: remapping pages in the pass, as first written here, costs about `0.43 ms` a driver call under load; see item 7 of the work queue.)
     - *One block larger than free memory*: `exec_linear` and `exec_conv` map only the pages of the operation they run, and a single matrix larger than the free pages is run in output-channel tiles through the `tile_n` path `exec_linear` already has ([crates/dinkster-nn/src/linear_exec.rs](../crates/dinkster-nn/src/linear_exec.rs)).
3. **Behaviour that must not regress**: multi-GPU peer access on pooled pages (`UlyssesAttentionContext`); window-fused context windows, where each streamed region runs across all `K` windows before its pages are released, so offloaded weights cross PCIe once per step and not `K` times; per-lane LoRAs through `AdapterHookRuntime` with no repacking of base weights on page-in; cancellation checked at every graph chunk and page burst; and `NonLocal` spill of `0 MiB` under WDDM, WSL2, and RDP.
4. **Other backends later**: `hipMemAddressReserve` on ROCm and sparse buffer binding on Vulkan mirror the CUDA calls. Backends that cannot remap device memory (Metal, Intel XPU) implement the same `WeightArena` interface with a staging ring inside `exec_linear` and `exec_conv`. A CUDA device that reports `vmm_supported == 0` ([crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L867-L870)) needs that same staging form, so it is part of this step and not deferred.

### What the CUDA Documentation and `comfy-aimdo` Source Add

- **Access is set per mapping, not per handle.** `cuMemSetAccess` takes an address range, and the driver documentation says of `cuMemUnmap`: "Any new mapping to this virtual address will need to have access granted through cuMemSetAccess, as all mappings start with no accessibility setup." A pooled handle saves `cuMemCreate`; each page-in still costs `cuMemMap` plus `cuMemSetAccess` for the device and every peer. Both are timed on Linux and on WDDM before the page size is fixed. *Timed on Linux, 2026-12-11, `RTX PRO 6000 Blackwell`, driver API called directly, `8 GiB` per page size, median per call:*

  | Page size | `cuMemCreate` | `cuMemMap` | `cuMemSetAccess` | `cuMemUnmap` | `cuMemRelease` | Page in, pooled handle | Page in and out, fresh handle |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | `2 MiB` | `16 us` | `0.9 us` | `55 us` | `31 us` | `29 us` | `88 us` = `44.8 ms/GiB` | `133 us` = `68.0 ms/GiB` |
  | `32 MiB` | `16 us` | `0.9 us` | `54 us` | `32 us` | `70 us` | `88 us` = `2.8 ms/GiB` | `173 us` = `5.5 ms/GiB` |
  | `64 MiB` | `16 us` | `0.9 us` | `56 us` | `32 us` | `75 us` | `88 us` = `1.4 ms/GiB` | `180 us` = `2.9 ms/GiB` |
  | `256 MiB` | `17 us` | `0.9 us` | `81 us` | `32 us` | `148 us` | `94 us` = `0.4 ms/GiB` | `278 us` = `1.1 ms/GiB` |

  *Timed under Windows WDDM, 2026-12-11, `RTX 4090`, driver `610.88`, Windows 11 26H2, display attached, same program (`benches/vmm_calls/vmm_calls.cpp` at `b8592fa`), three runs:* a pooled page-in costs `75` to `85 us` at `32 MiB` (`2.4` to `2.7 ms/GiB`) and `84` to `88 us` at `64 MiB` (`1.3` to `1.4 ms/GiB`), against a copy of `42.6 ms/GiB`: `6%` and `3%` of the copy, the same as Linux and under the `10%` limit of item 7. Under WDDM the cost is almost all `cuMemUnmap` (`70` to `83 us`); `cuMemSetAccess` is `2.3` to `2.8 us`. A fresh page at `32 MiB` costs `6.2` to `6.7 ms/GiB`. Two limits: the program does not touch a page after remapping it, so a cost WDDM defers to first use is not in these figures, and the machine has one card, so access for a second device was not timed.

  *Driver lock, measured 2026-12-11 on the `RTX PRO 6000`:* a resident `LTX-2.5` step (`48` of `48` blocks on the device) was timed while a second thread in the same context mapped, granted access to, and unmapped `32 MiB` pages without pause (about `11000` cycles a second), alternated three times with that thread idle. The step was `448`, `449`, and `449 ms` with the thread running and `447`, `448`, and `449 ms` with it idle. The calls do not delay kernel launches on another thread, so streamed pages are remapped on a thread of their own as designed. The same program on Linux, with a first use of every page timed after the remap, shows no deferred cost: the first and second touch of `8 GiB` both take `5.2 ms` at `32 MiB` and `64 MiB`. The first-touch figure has not been taken under WDDM.

  A pinned-host-to-device copy in the same program took `44.7 ms/GiB`. So: the cost of a page-in does not depend on the page size up to `64 MiB` and is almost all `cuMemSetAccess` and `cuMemUnmap`; `2 MiB` pages cost as much to map as to copy and are ruled out; at `32 MiB` a pooled page-in adds `6%` to the copy it precedes and pooling saves half of what `comfy-aimdo` pays (`2.8` against `5.5 ms/GiB`); at `64 MiB` it adds `3%`. For `Flux.1` streaming `17 GiB` a step at `6.45 GiB` left that is `48 ms` of host time a step at `32 MiB`, as much as its whole gap to ComfyUI, so these calls must run ahead of the copies on their own thread and not in line with them, and the gates measure the step with them in place. Whether they slow kernel launches on other threads through the driver's lock was not measured. WDDM was not timed.
- **One handle is one page.** `cuMemMap` requires offset `0`, and `cuMemUnmap` must cover the whole range that was mapped, so a page is mapped and unmapped whole and cannot be carved from a larger handle.
- **`comfy-aimdo` does not pool model pages.** At `8d6077b` its `vbar_fault` (`src/model-vbar.c`) calls `cuMemCreate`, `cuMemMap`, and `cuMemSetAccess` for each `32 MiB` page it brings in, and eviction synchronizes the context once with `cuCtxSynchronize`, then calls `cuMemUnmap` and `cuMemRelease` for each page. The ComfyUI times in the table above include that cost. Pooling handles is therefore an optimisation to measure, not something parity requires.
- **A pooled handle that is not mapped still holds physical memory.** It is counted in the ledger as held by this process, and the pool releases such handles to the driver when another process or PyTorch needs the memory.
- **Three allocation paths bypass VMM today** and need a home in the pool or a stated exemption: `cudaMalloc` at [crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L1506), the `cudaMallocAsync` CUTLASS workspace at [crates/dinkster-kernels/cuda/ck/ops/cutlass_gemm_common.cuh](../crates/dinkster-kernels/cuda/ck/ops/cutlass_gemm_common.cuh#L279) (taken when the preset workspace is too small), and whatever cuBLASLt and the CUDA context allocate internally.
- **`comfy-aimdo`'s ROCm build remaps the range `PROT_NONE` after every unmap** (`unmap_workaround` in `src/plat.h`) to work around ROCm unmap behaviour. The ROCm `WeightArena` needs the same check.

### Review Invariants

A change that implements this section is checked against these five before anything else:

1. **No page is unmapped while a stream still has work queued against it.** `cuMemUnmap` takes effect at once on the host side. Each mapped page records the stream and event of its last use, and the pool waits on that event before unmapping. `cuCtxSynchronize` before unmapping, as `comfy-aimdo` does, is the correct slow form and the reference the fenced form is tested against.
2. **No driver memory call in the step loop.** Steady-state streaming calls none of `cuMemCreate`, `cuMemRelease`, `cuMemMap`, `cuMemUnmap`, or `cuMemSetAccess`: under load each waits behind the copy in flight (measured, item 7 of the work queue). A counter of these calls is asserted `0` across steps `1..N` in the gates.
3. **A captured CUDA Graph never outlives the address it reads.** A resident block's address is fixed for the life of the model. A streamed block's address in the ring is fixed until the set of resident blocks changes, and every graph is dropped when it does: the arena counts such changes and `BlockStreamer` compares the count at the start of each pass.
4. **The host mirror respects the pinned quota.** `compute_pinned_host_quota_bytes` ([crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L489-L516)) allows `35%` of RAM under WDDM and WSL2 (and `45%` of the `NonLocal` budget) and `75%` on bare-metal Linux, so a `61.73 GiB` checkpoint cannot be pinned whole on a `64 GiB` machine under either. `WeightArena` pins up to the quota and streams the unpinned tail through the existing `2 x 32 MiB` staging ring, which is where `dk_host_register_pinned` already sends callers when it returns `-106` ([crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L1603-L1608)).
5. **Model code allocates nothing itself.** After migration, [crates/dinkster-models/src/](../crates/dinkster-models/src/) contains no `VmmAllocation::alloc` outside `WeightArena` and `ManagedWorkspace` and no `vram_budget_bytes() - allocated_vram_bytes()`. The counts start at `251` and `8`; CI fails when either is above `0` once the last family has moved, and the counts are reported per family as each moves.

### Acceptance Gates (CUDA)

1. **`MiniMax-H3` unpruned BF16 (`61.73 GiB`) through `patch_dinkster_model`** at whole card, `47 GiB`, `31 GiB`, and `15 GiB` of device memory left: `0` refused allocations, single-step `cosine_sim >= 0.9995`, and a steady step equal to or faster than ComfyUI with `comfy-aimdo` at every point, with both sides measured in the same session. The ComfyUI figures to beat from the first run are `1008 ms`, `1027 ms`, `1288 ms`, and `1910 ms`.
2. **Block larger than free memory**: a synthetic or mixture-of-experts block whose bytes exceed `60%` of free physical memory runs with `0` out-of-memory errors through per-operation paging.
3. **UNet with attachments**: `ConvUNetEngine` with `SDXL`, `ControlNet`, `AnimateDiff`, and a bypass LoRA runs with free physical memory capped below the total weight size (for example `4.5 GiB` free), and the process's device memory reported by NVML, less the pool's mapped and pooled bytes, stays within the CUDA context baseline measured before any model loads.
4. **No regression when everything fits**: `Flux`, `Wan`, `SDXL`, and `Z-Image` full-residency steady steps within `1%` of `main` at the baseline commit, and the 2-GPU Ulysses parity and speedup test passes.
5. **`LTX-2.5` 22B through `patch_dinkster_model`**, at `CFG = 1.0` distilled and at `CFG = 3.0` with the two lanes batched, with one LoRA attached and a full `Ltx2VideoVae` decode, at whole card, `31 GiB`, `15 GiB`, and `8 GiB` of device memory left: `0` refused allocations, `cosine_sim >= 0.9995` on each lane of the batch, and both the DiT steady step and the VAE decode equal to or faster than ComfyUI with `comfy-aimdo`, measured in the same session. No ComfyUI figures exist for this gate yet; its first run records them.
6. **Text, image, and video in one workflow**: a text encoder (`Qwen3-VL-8B` or `T5-XXL`), a diffusion model (`Flux.1-dev` and `MiniMax-H3`), and its VAE run as one prompt-to-pixels job with device memory left set below the sum of the three: `0` refused allocations, no `park_to_host` called from model code, the encoder's pages reclaimed by the pool when the diffusion model needs them, and total time equal to or faster than ComfyUI with `comfy-aimdo` in the same session. A second job with the same prompt does not reload the encoder from disk.
7. **Text engines do not regress**: resident decode and prefill for the three `Qwen3` rows within `1%` of the reference measured before the move, and the `8 GiB` rows faster than that reference.
8. **Review invariants 2 and 5** hold by their counters.

### What Stands of the Open CUDA Pull Requests

- **PR `#20`**, read piece by piece by its owner against this section (head `d64304f`, `30` files, `+3550 -247`):
  - *Stands unchanged*: `crates/dinkster-hal/src/ledger.rs` (on the step 1 branch, not on main) and its C entry points; the per-process NVML accounting and the pinned-quota refusal in `hal.cu`; the request and reply between processes; `DeviceMemoryShort`; the per-engine use lock in `dinkster-ffi` that keeps a request from touching an engine that is running; the `dinkster-cli serve` idle holder; the checkpoint fingerprint in `dinkster-safetensors`; `install_governor` in Python. None of these depends on how weights are made resident.
  - *Already moved*: the fix that keeps a parked streamer's blocks mapped until their copies finish (`9b38f89`) is on PR `#24`, because parking fails on `main` without it.
  - *Replaced by `WeightArena` and the pool, dropped with their measurements kept below*: `run_spread` and the spread planner; spreading at first load; mapping more blocks into memory a step left free; `ParkableStage::release_vram` giving up whole blocks; `step_with_shrink`; the `*_cap = 0` resets in `18` model files (a workspace size left stale after a failed allocation, which `ManagedWorkspace` owns); `transient_device_bytes`.
  - *Idea stands, code moves*: disk-backed eviction. `BlockSource` and `FluxBlockSource` repack one model's blocks from its checkpoint; with every model packing through one `WeightArena`, the arena's own pack routine is the source and no model implements one.
  - *Policy the section above does not state and the pool needs*: who gets memory when two engines both want the card. Measured on `#20` with two `Flux` engines sharing `30.6 GiB` (`45.9 GiB` wanted): with no policy every step reloaded, `1130 ms` a step; with "an engine that ran only briefly asks for what it needs to run, one whose slow steps have cost more than a swap asks for the rest" they settle at `641` and `203 ms` with no reload.
- **Three measurements from `#20` and `#23` that the design above must meet or it regresses them**:
  1. *The resident pages must be spread through the order of use, not a prefix.* The design keeps pages `0..W` mapped and streams `W..N`. That is the tail layout `BlockStreamer` used, and it makes every streamed copy wait behind the one before it while nothing else runs. Keeping the same number of bytes resident but spaced through the sequence, so each copy overlaps the compute of the resident weights before it, measured on an `RTX PRO 6000` with outputs bit-identical: `Ideogram 4` at `8 GiB` left `208 -> 173 ms` a step (ComfyUI `209`), at `6 GiB` `246 -> 196 ms` (ComfyUI `262`); `Flux.1` at `20.75 GiB` left `300 -> 231 ms` (ComfyUI `232`). `watermark_pages` therefore becomes a resident set chosen along `OpPageTape`, and review invariant 3 reads "pages in the resident set" where it says "pages below the watermark".
  2. *Working memory is measured, not reserved by a constant.* Engines pass `20` different hand-picked headroom values (`32 MiB` to `2 GiB`). `Flux` reserved `1.25 GiB` and a `1024x1024` step left `1.07 GiB` of it unused, which cost `21 ms` a step at `14.65 GiB` left; `MiniMax-H3` reserved `32 MiB` and needed `6.2 GiB`, which refused the allocation. `ManagedWorkspace` sizes itself from the request and the pool takes the pages; no engine passes a headroom.
  3. *Staging memory is one page of lookahead, not two blocks.* `BlockStreamer` holds two slots the size of the largest block empty of resident weights (`1.3 GiB` for `Flux`), which is the whole of what `Flux` still loses to ComfyUI at `10 GiB` and below (`595` against `534 ms`) and why it refuses to load at `2.65 GiB` where ComfyUI runs. Pages mapped at their own address need no staging slot; the gate for this is `Flux.1` at `10.25`, `6.45`, and `2.65 GiB` left equal to or faster than ComfyUI (`534`, `680`, `833 ms`).
- **PR `#22`** is stacked on `#20` and streams PyTorch weights through the ring streamer. It is rebuilt on `WeightArena` pages once gate 1 passes.
- **PR `#23`** allocates per graph through `VmmAllocation`. It moves to `ManagedWorkspace` and `WeightArena` with the rest of the model code. Two parts of it do not depend on the memory system and can land on their own: the `FlashAttention` instance for head sizes `193..256` (`b8d9611`, `Ideogram 4` attention `76 -> 37 ms` a step), and the graph description, validator, and Python builder. Its `reserve` run shape, which sizes working memory before the blocks are placed, is the same idea as measurement 2 above and is replaced by it.

---

## Shared Memory Governance, Disk Eviction, CPU Execution, and CUDA PyTorch Fallback Streaming

### Cross-Process Shared Memory Ledger (`crates/dinkster-hal/src/ledger.rs`)

1. **Per-Process Slot Table + Physical PCI/UUID Device Keying (`16384` bytes exact, 4 OS pages)**:
   - Local ordinals are unsafe across processes (`CUDA_VISIBLE_DEVICES=GPU-<uuid>` maps different physical GPUs to local ordinal `0` in each worker, and Vulkan/CUDA enumerate adapters independently). Every physical GPU is keyed in `devices` by canonical **`pci_bdf: u32`** (`(domain << 16) | (bus << 8) | (dev << 3) | func`, queried via `cuDeviceGetPCIBusId` at [crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L777), `VkPhysicalDevicePCIBusInfoPropertiesEXT`, `hipDeviceGetPCIBusId`, or `zeDevicePciGetPropertiesExt`), falling back to `hw_uuid: [u8; 16]` on non-PCI UMA SoCs.
   - Each attached process claims one `DkProcessMemorySlot` (`0..32`) and writes **only its own absolute counters** into its slot (eliminating multi-worker overwrites and double-counting). Readers sum active slots (`32` cache-aligned slots, `< 40 ns`).
   ```rust
   pub const DK_LEDGER_MAGIC: u64 = 0x444b_4d45_4d4c_4447; // "DKMEMLDG"
   pub const DK_LEDGER_VERSION: u32 = 2;
   pub const DK_MAX_LEDGER_DEVICES: usize = 16;
   pub const DK_MAX_LEDGER_PROCS: usize = 32;

   #[repr(C, align(64))]
   pub struct DkLedgerHeader {
       pub magic: u64,
       pub version: u32,
       pub num_registered_devices: AtomicU32,
       pub reclaim_epoch: AtomicU64,
       pub reclaim_ack_count: AtomicU64,
       pub reclaim_dev_mask: AtomicU32, // bits 0..15 = dev_idx, bit 30 = pinned, bit 31 = host_ram
       pub _pad0: u32,
       pub reclaim_need_ram_bytes: AtomicU64,
       pub reclaim_need_vram_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES], // 128 B
       pub _reserved: [u8; 336],
   } // 512 bytes exact

   #[repr(C, align(64))]
   pub struct DkPhysicalDeviceIdentity {
       pub claimed: AtomicU32,
       pub pci_bdf: u32,       // canonical primary key; 0xFFFF_FFFF when non-PCI UMA
       pub hw_uuid: [u8; 16],  // secondary key when pci_bdf == 0xFFFF_FFFF
       pub _reserved: [u8; 40],
   } // 64 bytes exact (16 * 64 = 1024 bytes)

   #[repr(C, align(64))]
   pub struct DkProcessMemorySlot {
       pub pid: AtomicU32,
       pub worker_idle: AtomicU32,        // 1 when idle between steps/requests, 0 in active load/forward
       pub proc_start_id: AtomicU64,      // Linux /proc/<pid>/stat field 22, Win32 CreationTime, macOS p_starttime
       pub ack_epoch: AtomicU64,
       pub rust_pinned_bytes: AtomicU64,
       pub ext_pinned_bytes: AtomicU64,
       pub rust_parked_bytes: AtomicU64,
       pub ext_host_model_bytes: AtomicU64,
       pub _pad0: u64,                    // 64 B header
       pub rust_vram_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],         // 128 B
       pub ext_vram_alloc_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],    // 128 B
       pub ext_vram_reserved_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES], // 128 B
   } // 448 bytes exact (32 * 448 = 14336 bytes)

   #[repr(C, align(64))]
   pub struct DkUnifiedMemoryLedger {
       pub header: DkLedgerHeader,                                    //   512 B
       pub devices: [DkPhysicalDeviceIdentity; DK_MAX_LEDGER_DEVICES],//  1024 B
       pub slots: [DkProcessMemorySlot; DK_MAX_LEDGER_PROCS],         // 14336 B
       pub _tail_pad: [u8; 512],                                      //   512 B
   }
   const _: () = assert!(std::mem::size_of::<DkUnifiedMemoryLedger>() == 16384);
   ```
2. **Dead / OOM-Killed Process Detection & Cleanup**:
   - Every slot records `(pid, proc_start_id)` on claim.
   - Normal shutdown clears the slot via `Drop` / `atexit`.
   - Whenever any process sums the ledger under memory pressure (or when the last liveness scan is `> 50 ms` old; a scan measured about `15 us` per live peer on Linux, and at `250 ms` a polling reader could see a dead worker's bytes for the whole `<= 250 ms` gate bar), it verifies each non-zero `pid != self_pid`:
     - Linux: open `/proc/<pid>/stat` and verify field 22 (`starttime`) matches `slot.proc_start_id` and field 3 (`state`) is not `Z` or `X`, because a killed worker stays in `/proc` as a zombie with its start time unchanged until its parent reaps it.
     - Windows: `OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid)` + verify `GetExitCodeProcess == STILL_ACTIVE` and `GetProcessTimes` `CreationTime == slot.proc_start_id`.
     - macOS: `kill(pid, 0) == 0` + `sysctl` `KERN_PROC_PID` `p_starttime == slot.proc_start_id`.
   - If the process no longer exists or the OS recycled the PID (`proc_start_id` mismatch), the scanner zeroes all counters in that slot and releases `pid = 0`, immediately dropping all orphaned bytes from `SIGKILL` / OOM-killer crashes.
3. **Backing Store & WDDM Pinned-Aperture Guard**:
   - Defaults to a process-local `static LOCAL_LEDGER: DkUnifiedMemoryLedger`; when `DK_MEMORY_LEDGER_SHM` is set (`/dk_mem_<id>` via `shm_open` + `mmap` `16384`, or `Local\dk_mem_<id>` via `CreateFileMappingW`), swaps `ACTIVE_LEDGER_PTR` to the shared mapping.
   - In CUDA ([crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L324)), ROCm ([crates/dinkster-hal/src/rocm/wddm.rs](../crates/dinkster-hal/src/rocm/wddm.rs)), XPU ([crates/dinkster-hal/src/xpu/device.rs](../crates/dinkster-hal/src/xpu/device.rs)), and Vulkan ([crates/dinkster-hal/src/vulkan/wddm.rs](../crates/dinkster-hal/src/vulkan/wddm.rs)), refuse new pinned allocations (`return -106`, falling back to pageable memory + the staged DMA ring) whenever `total_ledger_pinned_bytes() + req > quota` **or** Windows `D3DKMTQueryVideoMemoryInfo` (`D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL`) reports `NonLocal.CurrentUsage + req > (NonLocal.Budget * 85) / 100`.
   - Only the CUDA edit is part of this step. The ROCm and Intel XPU edits belong to those backends' branches (the ROCm edit lands before the ROCm follow-up gate of the fallback streamer is measured), and the Vulkan edit waits with the rest of the paused Vulkan work. Until they land, only CUDA processes enforce the pinned quota.

### In-Process and Cross-Process Reclaim Handshake (`crates/dinkster-hal/src/ledger.rs` + `crates/dinkster-ffi/src/lib.rs`)

1. **C-ABI Entry Points**:
   - `dk_ledger_attach_shm(shm_name: *const c_char) -> i32` (claims this process's `DkProcessMemorySlot` and starts the cross-process reclaim listener thread).
   - `dk_ledger_report_external(backend_kind: i32, local_ordinal: i32, vram_alloc: usize, vram_reserved: usize, host_pinned: usize, host_models: usize)` (resolves `(backend_kind, local_ordinal)` -> physical `pci_bdf` / `hw_uuid` -> `global_dev_idx` and updates `slots[my_slot]`).
   - `dk_register_external_memory_reclaimer(cb: Option<DkExternalReclaimFn>, user_ctx: *mut c_void)`.
   - `dk_reclaim_for_external(backend: *mut DkBackendHandle, need_vram_bytes: usize, need_ram_bytes: usize, out_freed_vram: *mut usize, out_freed_ram: *mut usize) -> i32`.
2. **Cross-Process Wakeup Protocol (`reclaim_epoch`)**:
   - **Writer**: When a Rust engine or `dk_reclaim_for_external` still lacks VRAM/RAM after reclaiming in-process idle caches, it stores `reclaim_need_vram_bytes[g]`, `reclaim_need_ram_bytes`, and `reclaim_dev_mask`, bumps `header.reclaim_epoch.fetch_add(1, AcqRel)`, and signals the paired OS event:
     - Linux: `futex(&header.reclaim_epoch, FUTEX_WAKE, i32::MAX)` directly on the shared mapping.
     - Windows: `SetEvent` on `Local\dk_mem_ev_<id>`.
     - macOS: `sem_post` / `ulock_wake` on `/dk_mem_ev_<id>`.
   - **Readers**: Every attached process runs one sleeping daemon thread waiting on `reclaim_epoch != my_slot.ack_epoch`. On wakeup, it takes the bytes of the request that no other process has taken yet (an atomic swap of `reclaim_need_*` to zero), runs its local Rust idle holders and its local Python `DkExternalReclaimFn` for that share, adds back what it could not free so the requester can wake the next peer, updates `slots[my_slot]`, stores `my_slot.ack_epoch = observed_epoch`, increments `header.reclaim_ack_count`, and wakes waiters. The requester waits until either enough free hardware VRAM/RAM appears, all `worker_idle == 1` peers acknowledge `observed_epoch`, or a `10 s` bound elapses, then retries allocation once. The bound was `250 ms` before measurement; an idle Rust engine's first park copies its weights to host memory and took `1.7-4.8 s` for a `23 GiB` `Flux.1` engine on an `RTX PRO 6000`, so a `250 ms` wait ended before the memory was free. The disk-backed eviction below removes that copy for clean weights. A peer asked for less than an idle streamed engine holds keeps the engine on the device with fewer resident blocks instead of parking it: giving up `4.3 GiB` of a `22.95 GiB` `Flux.1` engine costs `1.45x` step time and `16.5 GiB` costs `3.25x`, and the engine maps itself fully again when the memory is free. Idle engines are found through a per-handle use lock in `dinkster-ffi`, not through the Python wrapper.
3. **Thread-Safety Against Concurrent `load_models_gpu` & Re-Entrancy**:
   - **Never invoke `DkExternalReclaimFn` while holding any Rust HAL or `BlockStreamer` mutex**, and short-circuit on `thread_local! { static IN_RECLAIM: Cell<bool> }` to block same-thread `Rust -> Python -> Rust` recursion.
   - To prevent a background/Rust reclaim thread from mutating `dinkster_inference.model_management.current_loaded_models` while a Python execution thread is inside `load_models_gpu()` or mid-forward, `python/dinkster_runtime/patcher.py` wraps `load_models_gpu`, `free_memory`, `cleanup_models_gc`, active streamer steps, and `DkExternalReclaimFn` with a process-wide **`_MODEL_MGMT_RLOCK = threading.RLock()`**:
     - `DkExternalReclaimFn` calls `_MODEL_MGMT_RLOCK.acquire(blocking=True, timeout=0.05)`. If another thread holds the lock inside `load_models_gpu()`, the reclaimer returns `0` immediately rather than racing or deadlocking.
     - Inside the lock, the Python reclaimer:
       1. Offloads only `LoadedModel` entries where `currently_used == False` and `in_flight == 0`. `LoadedModel` has no `in_flight` field today, and it defines `__eq__` without `__hash__`, so it cannot key a dictionary: `python/dinkster_runtime/patcher.py` keeps the counter as an attribute on the model's root `torch.nn.Module` (`loaded.model.model`), increments it in a forward pre-hook on that module, and decrements it in a forward hook registered with `always_call=True` so an exception in the forward still decrements. Both hooks are installed by `streamer_attach_fn` when the model loads, and both updates happen under `_MODEL_MGMT_RLOCK`.
       2. Calls `torch.cuda.empty_cache()` (and `torch.xpu.empty_cache()` / `torch.mps.empty_cache()` when present).
       3. If `trim_pinned != 0` or `sys.platform == "win32"`, calls `getattr(torch._C, "_host_emptyCache", lambda: None)()`.
       4. If `need_ram_bytes > 0`, calls `gc.collect()`.
       5. **Unconditionally** (in a `finally:` block on **every** reclaim call, regardless of `need_ram_bytes`) re-reports `memory_allocated()`, `memory_reserved()`, pinned bytes, and CPU model bytes via `dk_ledger_report_external`.

### Evictable Disk-Backed Host-RAM Cache (`crates/dinkster-nn/src/streamer.rs`)

1. **System-RAM Safety Floor**:
   - `host_ram_safety_floor_bytes(total_ram)` defaults to `(total_ram / 16).clamp(4 << 30, 8 << 30)` (overridable via `DK_HOST_RAM_HEADROOM_MIB`).
2. **Zero-Overhead `O(1)` File-Identity Check on Disk Reload (`BlockHostBacking::EvictedToDisk`)**:
   - Every clean block built from `.safetensors` / `.gguf` files carries a lightweight metadata fingerprint (`0` full-tensor hashing cost on load and `0` full-tensor hashing cost on reload):
     ```rust
     pub struct CheckpointSourceFingerprint {
         pub path: Arc<Path>,
         pub expected_file_len: u64,
         pub expected_mtime_ns: i128,
         pub header_fnv1a64: u64, // 64-bit FNV-1a over the first 4 KiB of the file, the same prefix the `.dkst` sidecar fingerprint in `crates/dinkster-safetensors/src/dkst.rs` hashes
     }
     ```
   - Dropping the `PinnedHostBuffer` closes all file handles so users on Windows can replace checkpoint files without `ERROR_SHARING_VIOLATION`.
   - **Sub-Millisecond (`< 0.02 ms`) Replacement Detection on Reload**: When an `EvictedToDisk` block is reloaded, the reload closure opens `path`, runs `fstat` (`~2 us`) to check `len == expected_file_len` and `mtime_ns == expected_mtime_ns`, and checks `fnv1a64(header_bytes) == header_fnv1a64` (`< 10 us`, zero extra reads or weight-byte scans). Any mismatch returns an immediate loud error (`"Checkpoint file '<path>' was modified or replaced while model weights were evicted; reload the model"`), catching replaced files without slowing normal loads or reloads.
   - **When a park skips the host copy (measured on `Flux.1 schnell`, `22.95 GiB`, `RTX PRO 6000`)**: a park that answers another process's memory request frees the device blocks at once and packs them again from the checkpoint at resume (`26 ms` to free the VRAM instead of `1730 ms` with the device-to-host copy; the next step then takes `3.9 s` instead of `1.1 s`; output bit-identical). A park for an ordinary stage switch keeps the host mirror unless it would push free host RAM under the safety floor. A parked streamer drops an existing mirror when a host RAM request arrives.
   - The streamer reaches the checkpoint through a `BlockSource` that the engine provides. `FluxEngine` provides one; engines that do not yet keep the mirror path.
   - Blocks without a deterministic `reload_fn` are marked `NonEvictable`. Attached `AdapterHook` LoRAs live in separate `AdapterHookRuntime` buffers, so base `BlockStreamer` blocks remain `Evictable`.

### Idle GPU-Worker Subprocess Recycling

- In `Kosinkadink/dinkster` (`packages/dinkster-workers`), tag worker subprocesses that have initialized a CUDA context (`torch.cuda.is_initialized()`, which pins driver context VRAM until process exit: `550 MiB` after `torch.cuda.mem_get_info` alone and `724 MiB` once cuDNN and cuBLAS have run, measured on an `RTX PRO 6000 Blackwell` with PyTorch `2.14.1+cu130` and `2.15.0+cu132`). If cross-process reclaim still leaves a VRAM deficit, shut down idle (`worker_idle == 1`, zero in-flight RPCs) GPU-attached worker subprocesses so they release their primary context and respawn lazily on next node execution.

### Multithreaded SIMD CPU Backend (`BackendKind::Cpu`)

`BackendKind::Cpu` already exists at [crates/dinkster-hal/src/lib.rs](../crates/dinkster-hal/src/lib.rs#L52), `BackendKind::from_name` already accepts `"cpu" | "stub"` at [crates/dinkster-hal/src/traits.rs](../crates/dinkster-hal/src/traits.rs#L32), and `BackendRegistry::resolve_default_kind()` already falls back to `BackendKind::Cpu` at [crates/dinkster-hal/src/traits.rs](../crates/dinkster-hal/src/traits.rs#L277-L290).

1. **UMA CPU HAL Table Semantics (a new `CPU_HAL_VTABLE` in [crates/dinkster-hal/src/vtable.rs](../crates/dinkster-hal/src/vtable.rs))**:
   - Leave `CPU_STUB_HAL_VTABLE` and the `cpu_stubs` functions unchanged. They are also the not-supported fallback of the other backends: the ROCm, Intel XPU, and Vulkan HAL tables point `18` entries between them at `cpu_stubs` functions, and every backend slot of `HAL_VTABLES` uses the stub table when its feature is not compiled in. Real CPU code behind those functions would run on device pointers.
   - Add `CPU_HAL_VTABLE`, point slot `5` (`Cpu`) of `HAL_VTABLES` at it, and back it with real 64-byte-aligned heap allocations (`std::alloc::Layout::from_size_align(bytes, 64)`): `dk_vmm_alloc`, `dk_vmm_free`, `dk_host_alloc_pinned`, `dk_memcpy_*`, `dk_memset_async`, in-order stream mutexes, and sequence-counter `GpuEvent`s.
   - Report `is_unified_memory: true`, `is_wddm: false`, `supports_vmm: false`, `supports_command_graph: false` so `BlockStreamer` keeps weights in a single 64-byte-aligned host allocation (`0` duplicate mirrors).
   - Size a dedicated `rayon::ThreadPool` to physical CPU cores (overridable via `DK_CPU_THREADS`).
2. **GEMM Dependency: `gemm` (Approved by the Repository Owner)**:
   - `gemm` (`0.19`, pure Rust, MIT) provides `f32` and `f16` AVX2/AVX-512/NEON tiled GEMM with `rayon` threading, plus a 20-line `#[cfg(target_os = "macos")]` FFI to `Accelerate.framework` `cblas_sgemm` (Apple AMX).
   - `gemm` has no `bf16` element type (its typed kernels are `f16`, `f32`, `f64`, `c32`, `c64`), so `BF16` operands are widened to `FP32` per tile before the call and narrowed after it.
   - `matrixmultiply` (`f32`/`f64` only) was the alternative and is not used.
3. **Initial Model Scope & `KernelVtable` Entry Set (Derived by Trace)**:
   - Target model families for initial CPU bring-up: **(1) `SD1.5` & `SDXL` full prompt-to-pixels** (`ClipTextEngine` + `ConvUNetEngine` + `AutoencoderKLEngine`), **(2) `Flux.1` / `Flux.2-klein`** (`T5EncoderEngine` + `FluxEngine`, also powering hybrid CPU-T5 + `< 8 GiB` GPU DiT placement), and **(3) `Qwen3` LLM** (`BF16`, `FP8`, `GGUF`).
   - **Trace first**: `KernelVtable` has `186` function pointers and `CPU_STUB_KERNEL_VTABLE` stubs all of them. Before any CPU kernel is written, run each target model family above once on CUDA with call recording switched on in the dispatch wrappers of [crates/dinkster-kernels/src/lib.rs](../crates/dinkster-kernels/src/lib.rs) (each wrapper forwards to `active_kernel_vtable()`), and commit the recorded entry names beside the gate receipt. The CPU backend implements exactly the recorded set in a new `CPU_KERNEL_VTABLE` that ends in `..CPU_STUB_KERNEL_VTABLE` and takes slot `5` of `KERNEL_VTABLES`, so every other entry keeps its stub. `CPU_STUB_KERNEL_VTABLE` itself stays unchanged, because the ROCm, Metal, Intel XPU, and Vulkan tables inherit their unimplemented entries from it.
   - **Provisional starting set** in `crates/dinkster-kernels/src/cpu/` (`48` entries chosen by reading the engines, alongside the HAL table's `gemm_float`; the trace replaces this list):
     - *Casts, Transpose & Copy (`9`)*: `dk_cast_f32_to_bf16`, `dk_cast_bf16_to_f32`, `dk_cast_f32_to_f16`, `dk_cast_f16_to_f32`, `dk_cast_f16_to_bf16`, `dk_transpose_to_bf16`, `dk_transpose_to_f32`, `dk_copy_2d_strided_bf16`, `dk_zero_masked_tail_bf16`.
     - *Pointwise & Activations (`11`)*: `dk_add_inplace_f32`, `dk_add_inplace_bf16`, `dk_add_inplace_f16`, `dk_scaled_add_bf16`, `dk_scale_bf16`, `dk_silu_bf16`, `dk_gelu_tanh_bf16`, `dk_quick_gelu_bf16`, `dk_geglu_bf16`, `dk_swiglu_bf16`, `dk_flux_mlp_act_strided_bf16`.
     - *Norms, Modulation, Embeddings & RoPE (`12`)*: `dk_rms_norm_bf16`, `dk_rms_modulate_bf16`, `dk_layernorm_adaln_bf16`, `dk_gated_residual_adaln_bf16`, `dk_uniform_gated_residual_bf16`, `dk_gated_residual_segmented_bf16`, `dk_groupnorm_silu_nhwc_bf16`, `dk_rms_rope_2x2_strided_bf16`, `dk_fused_qk_rms_rope_2x2_inplace_bf16`, `dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16`, `dk_llm_embed_gather_bf16`, `dk_t5_rel_pos_bias_f32`.
     - *Cache-Tiled Online-Softmax Attention (`4`)*: `dk_flash_attn_bf16`, `dk_masked_biased_sdpa_bf16`, `dk_softmax_rows_bf16`, `dk_set_attention_workspace` (no-op `0`).
     - *Conv2D / VAE / Patchify (`6`)*: `dk_nchw_to_nhwc_bf16`, `dk_nhwc_bf16_to_nchw`, `dk_im2col_2d_slice_nhwc_bf16`, `dk_upsample2x_nearest_nhwc_bf16`, `dk_patchify_3d_to_bf16`, `dk_unpatchify_3d_from_bf16` (`dk_implicit_gemm_conv2d_nhwc_bf16` stays `false`, automatically routing through `im2col + dk_gemm_float`).
     - *Quantized Dequant & `M=1` GEMVs (`6`)*: `dk_bf16_gemv_fused`, `dk_fp8_dequant_tile`, `dk_fp8_gemv_fused_bf16`, `dk_gguf_dequant_tile`, `dk_gguf_gemv_fused_bf16`, `dk_dequant_convrot_i8_to_f32`.
   - **Known gaps in the starting set** (entries the gate engines reference directly that the list above omits; the trace decides which are on the executed path):
     - *`Qwen3` ([crates/dinkster-models/src/llm.rs](../crates/dinkster-models/src/llm.rs))*: `dk_llm_embed_gather_fp8_bf16`, `dk_qk_rms_rope_decode_bf16`, `dk_qk_rms_rope_split_half_bf16`, `dk_kv_cache_write_prefill_bf16`, `dk_llm_sample_token_bf16`, `dk_gqa_decode_fallback_bf16`, `dk_fa2_splitkv_decode`, `dk_fa2_splitkv_scratch_bytes`, `dk_int8_gemv_convrot_fused`.
     - *`SD1.5` & `SDXL` ([crates/dinkster-models/src/unet.rs](../crates/dinkster-models/src/unet.rs), [crates/dinkster-models/src/autoencoder_kl.rs](../crates/dinkster-models/src/autoencoder_kl.rs), [crates/dinkster-models/src/text_encoders.rs](../crates/dinkster-models/src/text_encoders.rs))*: `dk_add_emb_nhwc_bf16`, `dk_concat_last_dim_bf16`, `dk_avgpool2x_nhwc_bf16`, `dk_bias_add_residual_bf16`, `dk_geglu_split_bf16`, `dk_gelu_exact_bf16`, `dk_fa2_fwd`.
4. **CPU Backend Acceptance Gate**:
   - On Linux x86-64 (`AVX2+FMA`, `DK_BACKEND=cpu`) and macOS arm64 (`DK_BACKEND=cpu`): run `SD1.5` 512x512 prompt-to-pixels (CLIP-L + 4 Euler steps + VAE decode) and `Qwen3-0.6B` (`BF16` & `GGUF Q4_K_M`, 16 tokens). Assert single-step `cosine_sim >= 0.9999` vs FP32 reference, peak RSS delta `<= 1.25x` raw checkpoint size (`0` duplicate mirrors), `4096^3` `FP32` GEMM `>= 50%` physical-core FMA peak, and `Qwen3-0.6B Q4_K_M` decode `>= 25 tok/s` on a 16-core x86-64 or Apple M-series CPU.

### CUDA PyTorch Fallback Streamer (`DinksterPyTorchStreamer`), With Post-CUDA ROCm Follow-Up

> [!NOTE]
> **Intentional Scope**: `DinksterPyTorchStreamer` lands **CUDA (`DLDeviceType::kDLCUDA = 2`) first**, followed by a **ROCm (`DLDeviceType::kDLROCM = 10`) follow-up** once CUDA is verified, with its own acceptance gate below (because ROCm PyTorch exposes `hipStream_t` through `torch.cuda.current_stream()`, `dinkster-hal` ROCm already allocates real 64-bit `hipMemAddressReserve` VMM pointers and `hipEvent_t`s, and stock PyTorch supports `kDLROCM` in `torch.from_dlpack`). **Vulkan, Metal, and Intel XPU stay out of scope on purpose**: fallback PyTorch models on those backends run `dinkster-inference` unchanged, and their hardware acceleration comes from native `dinkster-runtime` Rust engines.

1. **Repository & File Boundaries (What Replaces `comfy-aimdo` vs. What Stays)**:
   - Symbols in `Kosinkadink/dinkster-inference` and `Kosinkadink/dinkster` are named without line numbers, because both repositories change daily (dinkster-inference syncs with upstream ComfyUI) and a line number is stale within a day.
   - In `Kosinkadink/dinkster-inference`, `aimdo_enabled` in `dinkster_inference/memory_management.py` already defaults to `False`. When `Kosinkadink/dinkster` spawns workers (the `--aimdo-arm` argument in `packages/dinkster-workers/src/dinkster_workers/host.py` and the `aimdo_arm` parameter in `isolated.py`), `dinkster-workers` passes `--aimdo-arm off` whenever `dinkster-runtime` memory governance is active.
   - **`comfy-aimdo` stays installed and switched off; it is not made optional.** Five modules import `comfy_aimdo` at top level (`model_management.py`, `ops.py`, `memory_management.py`, `model_prefetch.py`, `pinned_memory.py`), and it is called outside any `aimdo_enabled` check in `memory_management.py` (`write_tensor_file_slice`, `read_tensor_file_slice_into`), `pinned_memory.py` (`pin_memory`), and `model_management.py` (`reset_cast_buffers`).
   - **What stays untouched in `dinkster-inference`**: `ModelPatcherDynamic` (`dinkster_inference/model_patcher.py`), `cast_modules_with_vbar` / `resolve_cast_module_with_vbar` (`dinkster_inference/ops.py`), and `dinkster_inference/model_prefetch.py` remain untouched behind `aimdo_enabled == False` so upstream ComfyUI syncs do not conflict.
   - **The one change in `Kosinkadink/dinkster-inference`**: add `register_external_cuda_governor(get_free_fn, free_memory_fn, streamer_attach_fn)` in `dinkster_inference/model_management.py`, consulted by `get_free_memory`, `free_memory`, and `LoadedModel.model_load` when `device.type == "cuda"` (which covers both NVIDIA CUDA and AMD ROCm HIP builds of PyTorch).
   - **Exact changes in `Kosinkadink/dinkster-runtime`**:
     - `crates/dinkster-ffi/src/dlpack.rs` (`kDLCPU = 1, kDLCUDA = 2`, plus `kDLROCM = 10` enabled in the post-CUDA ROCm follow-up when `backend.kind() == BackendKind::Rocm`) + ring streamer FFI in `crates/dinkster-ffi/src/lib.rs`, and `python/dinkster_runtime/pytorch_streamer.py`.
     - As built (dinkster-runtime#22): the ring is in `crates/dinkster-ffi/src/ring_streamer.rs`. Only the weights the patcher leaves off the device live in runtime memory; resident weights stay PyTorch's, so the permanent `VmmAllocation`s for resident groups and Group `0` below do not exist. LoRA matrices of streamed modules are kept on the device, because a blocking copy of them on every step waits behind the queued group copies (measured: 150 ms a step on Ideogram 4).
2. **Stem/Head Residency vs. Repeated Block Partitioning**:
   - **Group `0` (`AlwaysResidentStemHead`)**: All parameters and buffers outside repeated `nn.ModuleList` containers (`patch_embed` / `x_embedder`, `time_embed` / `t_embedder`, `y_embedder`, positional/RoPE buffers, `norm_out`, `final_layer`) plus any submodule `< 4 MiB` are packed into Group `0` and kept **permanently resident in VMM** while the model is loaded on GPU (only `nn.Embedding` tables `>= 256 MiB` under `< 4 GiB` budgets split into their own streamable group).
   - **Groups `1..num_groups`**: Repeated block modules (`blocks.*`, `double_blocks.*`, `single_blocks.*`, `layers.*`, `transformer_blocks.*`, `input_blocks.*`, `middle_block`, `output_blocks.*`), packing each group's clean tensors at 256-byte-aligned sub-offsets in one `PinnedHostBuffer` (with `O(1)`-verified `EvictedToDisk` backing).
   - **Nested matches belong to the outermost module**: when a matching module sits inside another matching module (SDXL `input_blocks.4` contains `transformer_blocks.0`), only the outermost one forms a group and carries the forward hooks; everything beneath it is packed into that group. Groups therefore never nest, and a forward that runs blocks one after another holds at most one group in use at a time.
   - Groups `0..num_resident` that fit in `free_hardware_vram_bytes() - ring_bytes - activation_headroom` live in permanent `VmmAllocation`s; only overflow groups `num_resident..num_groups` stream through the 3-slot VMM ring.
3. **`ModelPatcher`, Static & Step-Varying LoRAs, `ops.py`, and `gguf_ops.py` Integration**:
   - **Clean Host Pack + Static-Fast / Dynamic-Safe GPU Patch Application**:
     - Packed `PinnedHostBuffer` groups store **clean, unpatched checkpoint weights** (including raw FP8 `QuantizedTensor._qdata` + scale or raw `uint8` GGUF superblocks). Patches are **never** baked into the host pack.
     - **Common Case (Static LoRAs -- `patches_uuid` constant across steps)**: For permanently resident groups `0..num_resident`, patched weights are computed once on GPU when `patches_uuid` first binds and cached directly in VMM (`0` per-step LoRA overhead); for streamed ring groups `num_resident..num_groups`, `acquire_group(g, py_stream)` binds `torch.from_dlpack` views and attaches `LowVramPatch(key, patcher.patches)` (`LowVramPatch` in `dinkster_inference/model_patcher.py`) to `module.weight_function` / `bias_function` so `cast_bias_weight` (`dinkster_inference/ops.py`) applies the LoRA on GPU without any CPU->GPU `.to()` copy.
     - **Step-Varying / Scheduled LoRAs (Growing in Dinkster Workflows)**: When `patches_uuid` or per-step hook strength changes between steps, streamed blocks automatically pick up the updated strength in `LowVramPatch` with **zero** weight repacking or host re-upload, and resident blocks with scheduled keys either evaluate `LowVramPatch` from clean resident base weights or refresh from the clean host mirror on `patches_uuid` change.
     - **GGUF (`GGUFLayer` in `dinkster_inference/gguf_ops.py`)**: Raw `uint8` GGUF superblock bytes pack directly into the block group (`2-4x` less PCIe traffic). On `acquire_group`, the `from_dlpack` GPU `uint8` view is wrapped as a `GGUFWeightTensor` (the `torch.Tensor` subclass in `dinkster_inference/gguf.py` that `is_encoded_gguf_tensor` recognises, carrying `ggml_type` and `tensor_shape`); `GGUFLayer._gguf_weight` then sees a tensor already on `device` (its `.to()` moves no bytes), calls `decode_gguf_tensor(tensor, dtype=dtype)` on GPU, and runs the active `weight_function` entries (`LowVramPatch`).
4. **Dynamic-Slot 3-Buffer VMM Ring & Non-Sequential Execution (`SLG`, Step Caches, UNet Skips, Recurrent Blocks)**:
   - Each slot `s in 0..3` tracks:
     ```rust
     pub enum SlotState { Empty, Prefetching, InUse { depth: u32 }, Released }
     pub struct RingSlot {
         pub vmm: VmmAllocation,
         pub loaded_group: Option<usize>,
         pub state: SlotState,
         pub last_use_tick: u64,
         pub dma_done: GpuEvent,
         pub compute_done: GpuEvent,
         pub dma_armed: bool,
         pub compute_armed: bool,
     }
     ```
   - **`prefetch_group(g)` Dedup & Victim Selection Rule**:
     1. If `g < num_resident` or `g >= num_groups`, return immediately.
     2. **If any slot `s` already has `loaded_group == Some(g)` in `{Prefetching, InUse, Released}`, return immediately (`0` duplicate DMA -- prevents `g + 2` from being prefetched twice!)**.
     3. Otherwise select an `Empty` slot, or the least-recently-used `Released` slot (if none, an unconsumed `Prefetching` slot furthest ahead in predicted order after ordering `dma_stream`; never an `InUse` slot). **If all three slots are `InUse`** (a block whose forward calls two other streamed blocks before it returns), a lookahead `prefetch_group` call returns without loading, and `acquire_group` for a group that is in no slot allocates a temporary `VmmAllocation` for that group alone, copies it synchronously, frees it in the matching `release_group` after `compute_done` is recorded, and increments a `ring_overflow_acquires` counter. If that allocation fails, `acquire_group` returns an error that Python raises; it never waits on an `InUse` slot. If `compute_armed`, enqueue `compute_done.wait_on(dma_stream)` (GPU-side wait, zero CPU blocking); enqueue `dk_memcpy_h2d_async`; record `dma_done` on `dma_stream`; set `loaded_group = Some(g)`, `state = SlotState::Prefetching`, `dma_armed = true`.
   - **Observed-Trace Lookahead (`exec_trace: Vec<usize>`)**:
     - Pass 0 records the actual runtime sequence of `acquire_group(g)` calls (`exec_trace`, covering UNet `input_blocks -> middle_block -> output_blocks` skip order and blocks called twice in one forward).
     - `acquire_group(g, py_stream)`:
       - Finds `slot` with `loaded_group == Some(g)` (or calls `prefetch_group(g)` on a cache miss when SLG or a step cache skips ahead over prefetched blocks; unused `Prefetching` slots remain valid or evict cleanly without deadlock).
       - If `state == Prefetching`, enqueues `dma_done.wait_on(py_stream)` and sets `state = InUse { depth: 1 }`; if already `InUse { depth }`, increments `depth + 1` (re-entrant block call); if `Released`, sets `state = InUse { depth: 1 }` (`0` PCIe DMA hit for blocks called twice!).
       - Looks ahead in `exec_trace` (or registration order on pass 0) for the **next 2 distinct streamed groups not currently present in any slot** and calls `prefetch_group` on each.
     - `release_group(g, py_stream)` (forward post-hook):
       - Clears live Python tensor views (`_dk_live_views.clear()` under `torch.inference_mode()`), decrements `depth`, and when `depth == 0` records `compute_done.record(py_stream)`, `compute_armed = true`, `state = Released`.
   - **`PyCapsule` Lifetime & CUDA Graph Guard**:
     - Python's `_capsule_destructor` checks `PyCapsule_GetName(cap) == b"dltensor"` before freeing unconsumed metadata; `DLManagedTensor.deleter` frees only `Box<DlPackTensorBox>` (`shape`/`strides`), never `RingSlot.vmm`.
     - If `num_resident < num_groups` and `torch.cuda.is_current_stream_capturing()`, raise/disable PyTorch `CUDAGraph` capture for that streamed fallback model.
5. **Acceptance Gate (`Shared Ledger + DinksterPyTorchStreamer`)**:
   - The checkpoint is a model with no Rust engine in `dinkster-models`, so the test exercises the path users hit. `Ideogram 4` qualifies: it is in `dinkster-inference` (`dinkster_inference/ldm/ideogram4`) and not in `dinkster-runtime`. If no published LoRA exists for the chosen model, generate a rank-8 LoRA with random weights for its attention projections; parity against the full-VRAM run does not depend on the LoRA being meaningful.
   - Load that real multi-GB checkpoint through the `dinkster_inference.sd` loader its format needs -> `ModelPatcher` with an attached `.safetensors` LoRA (`load_lora_for_models`) whose `strength_model` changes mid-trajectory (`1.0` on steps `0..1`, `0.5` on steps `2..3`), under a VRAM budget forcing `<= 40%` resident blocks + `>= 60%` streamed blocks, **interleaved on the same CUDA GPU** with a Rust `FluxEngine` / `ConvUNetEngine` step in a second worker process attached to `DK_MEMORY_LEDGER_SHM` (plus a `SIGKILL` worker crash-recovery subtest):
     - Numerical parity, measured 2026-12-10 on Ideogram 4 fp8: every step is bit-identical (`max_abs_diff == 0`) to `dinkster-inference` copying the same offloaded weights itself. Against the full-VRAM run the streamed run reaches cosine `0.99980`, `dinkster-inference` alone `0.99983` and ComfyUI `0.99974`; `0.999999` is not reachable for an fp8 checkpoint with a LoRA, because a loaded weight has the LoRA folded in and stored as fp8 again while an offloaded one applies it in bfloat16. The gate is the bit-identical comparison,
     - `0` bytes of `torch.cuda.memory_allocated()` growth across steps `1..4`,
     - Dead `SIGKILL` worker's ledger slot drops to `0` bytes within `<= 250 ms`,
     - Peak hardware `NVML` / `D3DKMT` `Local.CurrentUsage <= vram_budget`, and `wddm_spill_bytes == 0`,
     - `ring_overflow_acquires == 0` (the tested model runs its blocks one after another).
6. **ROCm Follow-Up Acceptance Gate (`AMD Radeon RX 9070 XT` on `LesserRipperPC`, ROCm build of PyTorch)**:
   - Run the same test as the CUDA gate above, with `DLDeviceType::kDLROCM`, the same checkpoint and LoRA schedule, and the Rust engine step in the second worker process on `BackendKind::Rocm`:
     - Numerical parity vs. full-VRAM `dinkster-inference` on the same card: `cosine_sim >= 0.999999` (`max_abs_diff <= 1e-5`),
     - `0` bytes of `torch.cuda.memory_allocated()` growth across steps `1..4`,
     - Dead `SIGKILL` worker's ledger slot drops to `0` bytes within `<= 250 ms`,
     - Peak device memory reported by the ROCm HAL `<= vram_budget`, and `ring_overflow_acquires == 0`.

---

## Cross-Generation Consumer and Datacenter CUDA Kernels and Packaging

> [!IMPORTANT]
> **Hardware Testing Requirement**: Every kernel target below (`sm_89`, `sm_86`, `sm_75`, `sm_61`, `sm_80`, `sm_90a`, `sm_100a`) must be verified on real hardware (local `10`/`20`/`30`/`40`/`50`-series cards or RunPod datacenter instances) with the exact GPU card or RunPod instance type recorded in the test receipt. No kernel merges on a compile-only check.

### Binary Packaging Choices (`CUDA 13.2` + `CUDA 12.9` Split & Linux `dlopen` `cuBLASLt`)

1. **Separate `cu129` Build for Pascal (`sm_61`) & Volta (`sm_70`) (Chosen Over Embedded `cuModuleLoadData`)**:
   - `nvcc` 13.x removed `sm_61` and `sm_70` codegen. Driver branch R580 is the last branch that supports Pascal and Volta, and a CUDA 13 binary needs driver R580 or newer, so a CUDA 13 build could reach those cards on that one branch only; on R525-R575 drivers CUDA 13 `cudart_static` cannot initialize. Furthermore, all `227` CUDA `__global__` kernels launch via `<<<>>>`, so loading Pascal code through `cuModuleLoadData` would mean rewriting every launch site.
   - Therefore:
     - Primary **`cu132` binary/wheel** (`nvcc >= 13.0`) compiles `sm_75, sm_80, sm_86, sm_89, sm_90` (`sm_90a` for `Sm90Plus`), `sm_100f` (`sm_100a` for datacenter Blackwell TUs), `sm_120f`/`sm_120a` + PTX `compute_120` using existing `TuFatbinScope` variants (`FullAmperePlus` renamed/widened to `FullTuringPlus` once `sm_75` guards land, `HostOnly`, `Sm90Plus`, `Sm120BlockScaledOnly` in [crates/dinkster-kernels/build.rs](../crates/dinkster-kernels/build.rs#L539-L563)).
     - Legacy **`cu129` binary/wheel** (`nvcc 12.9`) compiles `sm_61, sm_70, sm_75, sm_80, sm_86, sm_89` against CUDA 12.9 `cudart_static` (`Driver >= 525`) with zero changes to `<<<>>>` launch sites.
2. **Linux `dlopen` for `libcublasLt` (Chosen Over `1.1+ GB` `libcublasLt_static.a`)**:
   - `libcublasLt_static.a` is `1.1 GB` in CUDA 12.9 (`> 1.3 GB` in CUDA 13), which would bloat Linux wheels from `133 MiB` to `650+ MiB`.
   - [crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L567-L668) already has `LtApi` dynamic symbol loading (`load_lt_from_lib`), but Linux still defaults `LtApi` function pointers to `&cublasLtCreate` (`L581-592`) and links `-lcublasLt` at [crates/dinkster-hal/build.rs](../crates/dinkster-hal/build.rs#L438).
   - Switch Linux `LtApi` to pure `dlopen` (`$DK_CUBLASLT_LIB`, `RTLD_NOLOAD` in-process check, `$ORIGIN`, `$ORIGIN/../nvidia/cu13/lib`, `$ORIGIN/../nvidia/cublas/lib`, `/usr/local/cuda/lib64`, and system `libcublasLt.so.{13,12}`), delete `rustc-link-lib=dylib=cublasLt` in [crates/dinkster-hal/build.rs](../crates/dinkster-hal/build.rs#L438), and assert in Linux CI via `readelf -d` that `dinkster-cli` and `libdinkster_ffi.so` have **zero `DT_NEEDED` entries** for `libcudart.so*` or `libcublas*.so*`.

### Inventory of Existing vs. New CUDA Work & Kernel Counts for Turing/Pascal

Across `32` `.cu` translation units in [crates/dinkster-kernels/cuda/](../crates/dinkster-kernels/cuda/), there are **`227` `__global__` kernel definitions** (`16` files reference `cp.async` / `cp_async`: `8` headers + `8` `.cu` files):

1. **Ada `40-Series` / `L40S` (`sm_89`)**:
   - **`[Already present]`**: `mma_sync_m16n16k32_row_col_f8f8f16` (`.f16`-accumulated FP8 MMA) in [crates/dinkster-kernels/cuda/ck/sage_attention/mma.cuh](../crates/dinkster-kernels/cuda/ck/sage_attention/mma.cuh#L669-L709) and `cuDNN` SDPA frontend in [crates/dinkster-kernels/cuda/cudnn_sdpa.cu](../crates/dinkster-kernels/cuda/cudnn_sdpa.cu).
   - **`[New]`**: Auto-enable `.f16`-accumulated `FP8 PV` with `FP32` cross-tile online-softmax rescaling on `sm_89` in `AttentionPrecisionPolicy` + port `.f16`-accumulated `FP8 PV` into `Spark-Attn` ([crates/dinkster-kernels/cuda/ck/sage_attention/sol_attn_exact.cu](../crates/dinkster-kernels/cuda/ck/sage_attention/sol_attn_exact.cu#L61)); add `sm_89` L2 `cudaAccessPropertyPersisting` window for hoisted `K_ctx / V_ctx`.
   - **Acceptance Gate (`RTX 4090` or RunPod `L40S`)**: `Flux.1-dev` 1024x1024 + `Sage`/`Spark-Attn` at `S = 12288, D = 128`: `cosine_sim >= 0.9995` vs `.f32`-accumulated FP8 MMA, `0` NaNs on `1e4` outlier stress input, and `>= 1.35x` attention kernel speedup over `.f32`-accumulated FP8 MMA.
2. **Ampere Consumer `30-Series` (`sm_86`)**:
   - **`[Already present]`**: `mma_sync_m16n8k16_row_col_f16f16f16` / `m16n16k16` in [crates/dinkster-kernels/cuda/ck/sage_attention/mma.cuh](../crates/dinkster-kernels/cuda/ck/sage_attention/mma.cuh#L269-L340) and `m16n8k32.s32.s8.s8.s32` `INT8 QK^T`.
   - **`[New]`**: `INT8 QK^T + .f16-accumulated FP16 PV` (`FP32` cross-tile rescaling) kernel specialization for `sm_86` (`142 TFLOPS` vs `71 TFLOPS` throttled `BF16`, dynamic SMEM capped at `<= 101,376 B`), plus zero-buffer in-register `FP8 E4M3 -> BF16/FP16` GEMM prologue on `< sm_89`.
   - **Acceptance Gate (`RTX 3090` local or RunPod `RTX 3090` / `A40`)**: `Flux.1-dev` FP8 1024x1024: single-step `cosine_sim >= 0.999` vs BF16 reference, `0` temporary FP8-dequant buffer allocations, and `>= 1.5x` attention + FP8 linear step speedup over `BF16` FA2 + two-pass dequant.
3. **Turing `20-Series` / `T4` / `GTX 16xx` (`sm_75`) -- Exact Second-Implementation Count**:
   - **`[Already present]`**: `m8n8k16.s32.s8.s8.s32` PTX wrapper in [crates/dinkster-kernels/cuda/ck/sage_attention/mma.cuh](../crates/dinkster-kernels/cuda/ck/sage_attention/mma.cuh#L76-L109) and `__dp4a` GEMVs in `int8_linear.cu:999` / `quant4.cu:1324`.
   - **`[New -- Exact Kernel Breakdown]`**: Out of `227` `__global__` kernels (`8` already gated to `Sm90Plus`/`Sm120`), `194` SIMT kernels compile directly for `sm_75`, while **`25` `cp.async`/`sm_80`-MMA kernels** (+ `11` CuTe `Sm80` FA2 template TUs and `1` `cutlass::arch::Sm80` TU) are handled as follows:
     1. **`9` `cp.async`-only non-MMA kernels** (`int8_linear.cu:582,633`, `sol_attn_route.cu:41`, `sol_attn_token.cu:70`, `implicit_conv.cu:408,489,599,701,1082`): handled by **1 `#if __CUDA_ARCH__ >= 800` synchronous global->register->shared fallback** in `cp_async.cuh` / `sol_layout.cuh` (`0` duplicated kernel bodies).
     2. **`4` `sm_80`-only low-bit/conv MMA kernels** (`implicit_conv.cu:69`, `quant4.cu:534,669,1415`): guarded under `#if __CUDA_ARCH__ >= 800`, returning `false` on `sm_75` so `dinkster-nn` takes `im2col` / tile-dequant + `cublasLt`.
     3. **`12` attention kernels + `11` CuTe `Sm80` FA2 TUs**: keep CuTe `Sm80` FA2 TUs gated to `sm_80+` and write **1 net-new Turing `sm_75` `m16n8k8` FP16 FlashAttention-2 kernel** (`<= 48 KB` SMEM, with per-row `2^k` power-of-two exponent scaling for `BF16` inputs so `Flux`/`Wan` outliers never overflow `65504`), plus **`2` `sm_75` `m8n8k16` INT8 specializations** for `qk_int_sv_i8_attn_kernel` (`qk_int_sv_i8_cuda.cuh:1201`) and `sol_exact_kernel` (`sol_attn_exact.cu:61`).
     4. **`1` CUTLASS INT8 GEMM TU** ([crates/dinkster-kernels/cuda/ck/ops/cutlass_gemm_int8.cu](../crates/dinkster-kernels/cuda/ck/ops/cutlass_gemm_int8.cu#L66)): add `cutlass::arch::Sm75` (`m8n8k16`, `<= 48 KB` SMEM) dispatch alongside `Sm80`.
   - **Acceptance Gate (Local `RTX 20-series` card or RunPod `Tesla T4`, naming exact card)**: `SD1.5` 512x512 + `Flux.2-klein-4B` (BF16 checkpoint): `0` NaNs, single-step `cosine_sim >= 0.998` vs FP32 reference, dynamic SMEM `<= 65,536 B`, and `>= 2.0x` step speedup over FP32 SIMT fallback.
4. **Pascal `10-Series` (`sm_61`) -- Exact Second-Implementation Count**:
   - **`[Already present]`**: `ctx->vmm_supported` detection via `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` at [crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu#L868-L870) and `__dp4a` `M=1` GEMVs.
   - **`[New -- Exact Kernel Breakdown]`**: Pascal (`GP102/104/106`) has **no Tensor Cores** and **`1:64` throttled `FP16` (`half2`)**. All `25` Tensor-Core/`cp.async` kernels + `11` CuTe `Sm80` FA2 TUs + `cutlass_gemm_int8.cu` are gated to `sm_75+`/`sm_80+`; Pascal runs the `194` SIMT kernels (promoting `FP16`/`BF16` to `FP32` in registers, zero `half2` FMA), `cublasLt` `CUBLAS_COMPUTE_32F` GEMM, plus **2 net-new `sm_61` device kernels** and **1 HAL allocator fallback**:
     1. **`sm_61` `FP32`-register tiled FlashAttention kernel** (`Br=32, Bc=32`, `32 KB` SMEM, reading `FP16`/`BF16` QKV into `FP32` FMA).
     2. **`sm_61` `__dp4a` (`4x` INT8 rate) tiled `INT8 -> BF16/FP16/FP32` GEMM kernel** (serving `INT8` and `GGUF Q8` `M > 1` linears).
     3. **`SlabArena` `cudaMalloc` sub-allocator fallback in `dk_vmm_alloc`** ([crates/dinkster-hal/cuda/hal.cu](../crates/dinkster-hal/cuda/hal.cu)) when `ctx->vmm_supported == 0` on older Pascal WDDM drivers.
   - **Acceptance Gate (Local `GTX 10-series` card, naming exact card)**: `SD1.5` 512x512 (`FP16` checkpoint) + `GGUF Q8_0` linear suite (tested both with native VMM and forced `vmm_supported = 0` `SlabArena`): single-step `cosine_sim >= 0.999` vs FP32 reference, `>= 40%` of the card's theoretical `FP32` TFLOPS on `4096^3` GEMM (proving `1:64` `half2` is avoided), and `0` WDDM spill.
5. **Datacenter `A100` (`sm_80`), `H100` (`sm_90a`), and `B200` (`sm_100a`)**:
   - **`A100` (`sm_80`)**: Basic `sm_80` FA2, `SageAttention` INT8, and `cutlass::arch::Sm80` INT8 GEMM are **`[Already present]`**. **`[New]`**: `sm_80 == arch` `160 KB`-SMEM 4-stage `128x128` `BF16` FMHA & `Spark-Attn` schedule + `128x256x64` `W4A8` GEMM.
     - *Acceptance Gate (RunPod `A100 80GB`)*: `S = 12288, D = 128` FMHA `cosine_sim >= 0.9995`, `>= 220 TFLOPS` sustained `BF16` (`>= 1.15x` over `99 KB` consumer `sm_80` config).
   - **`H100` (`sm_90a`)**: TMA + `mma.sync` in [crates/dinkster-kernels/cuda/fa2/fa_tma_ws.cu](../crates/dinkster-kernels/cuda/fa2/fa_tma_ws.cu) compiled as `sm_90` under `TuFatbinScope::Sm90Plus` is **`[Already present]`**. **`[New]`**: switch `TuFatbinScope::Sm90Plus` Hopper codegen to **`code=sm_90a`** and add warp-specialized TMA + `wgmma.mma_async` ping-pong FA3 (`BF16`, `FP8`, `Spark-Attn`) and a new Hopper `wgmma` GEMM TU (`cuda/hopper_wgmma_gemm.cu`, `FP8` / `W4A8`).
     - *Acceptance Gate (RunPod `H100 80GB SXM/PCIe`)*: `S = 16384, D = 128` FA3 `cosine_sim >= 0.9995` vs `sm_90` reference and `>= 550 TFLOPS` (`BF16`) / `>= 900 TFLOPS` (`FP8`) on SXM (`>= 1.6x` over `mma.sync` FA2 on the same `H100`).
   - **`B200` (`sm_100a`)**: `-gencode=arch=compute_100f,code=sm_100f` flag is **`[Already present]`**, while existing FP4 kernels in `sage3_nvfp4.cu` / `quant4.cu` are `sm_120` `mma.sync.aligned.block_scale` (`Sm120BlockScaledOnly`, no `tcgen05` anywhere). **`[New]`**: add `TuFatbinScope::Sm100aDatacenter` (`-gencode=arch=compute_100a,code=sm_100a`, `#if __CUDA_ARCH__ == 1000`) implementing `tcgen05.mma` + Tensor Memory (`TMEM`) FMHA and block-scaled `MXFP8`/`NVFP4` GEMM (leaving `sm_120a` consumer Blackwell untouched).
     - *Acceptance Gate (RunPod `B200 180GB`)*: `S = 16384, D = 128` FMHA & `8192^3` `NVFP4`/`MXFP8` GEMM `cosine_sim >= 0.9995` vs reference and `>= 1.4x` throughput over `sm_90a` compatibility kernels on the same `B200`.

---

## Windows CUDA Build Caching and Cold-Compile Sharding

1. **Toolkit-Free Warm Builds via `prebuilt_manifest.json` (`DK_PREBUILT_CUDA_CACHE_DIR`)**:
   - Today, [crates/dinkster-hal/build.rs](../crates/dinkster-hal/build.rs#L178-L256) and [crates/dinkster-kernels/build.rs](../crates/dinkster-kernels/build.rs#L141-L238) require `find_cuda_root()` (`has_nvcc`) and run `nvcc --list-gpu-code` / `nvcc --help` in `probe_nvcc_caps()`; if `nvcc` is absent, they emit `dk_no_cuda` and skip linking cached `.obj` files.
   - **Exact Mechanism**:
     - On a cold build (with `nvcc` installed), `build.rs` stages `hal.obj`, all `cuda_*.obj` files, and `cudart_static.lib` + `cuda.lib` into `.cuda-obj-cache/windows-x64/` and writes `.cuda-obj-cache/windows-x64/prebuilt_manifest.json` recording the SHA-256 of `build.rs`, `hal.cu`, every `.cu` TU, `CudaHeaderDigests` (`root`, `fa2`, `sage3`, `ck`), and the probed `NvccCaps` (`has_sm100f`, `has_sm120f`, `has_compress_size`, `arch`).
     - On a warm build, `build.rs` checks `DK_PREBUILT_CUDA_CACHE_DIR` **before** `find_cuda_root()`: if `prebuilt_manifest.json` exists, all pure-Rust SHA-256 source/header digests match, and all `.obj` + `cudart_static.lib` files are present, `build.rs` emits `dk_has_cuda_hal` / `dk_has_cuda_kernels`, links the cached `.obj` and `cudart_static.lib` directly, and **returns without ever finding or invoking `nvcc`** (and skips downloading `cuda_13.0.0_windows_network.exe` in [.github/workflows/build.yml](../.github/workflows/build.yml)).
2. **Conditional 4-Way Cold `.obj` Sharding (`DK_CUDA_TU_SHARD="i/4"`)**:
   - When a 15-second cache-probe job in `build.yml` detects a cache miss on `.cu`/`.cuh`/`build.rs`, fan out 4 parallel Windows shard jobs (weight-balanced round-robin over TUs sorted descending by compile cost) that populate `.cuda-obj-cache/windows-x64/`, followed by the warm link+test job (`0` extra jobs on warm PRs).
3. **Acceptance Gate**:
   - On GitHub Actions `windows-2022`: a warm PR touching only Rust model code skips `cuda_13.0.0_windows_network.exe`, spawns `0` shard jobs, links `dk_has_cuda_hal` + `dk_has_cuda_kernels` from `prebuilt_manifest.json` in **`<= 6 minutes`**, and passes `--all-features` checks; a cold CUDA cache-miss run builds across 4 shards + link job in **`<= 35 minutes`** wall time.

---

## Declarative Block-Graph Builder (`crates/dinkster-nn/src/block_graph.rs`)

Allows Python node packs (`python/dinkster_runtime/block_graph.py`) to declare transformer, conv, and VAE architectures without compiling Rust, executing across all 6 backends:

1. **Graph Structure (`stem_ops -> block_groups[0..G] (streamed via BlockStreamer) -> head_ops`)**:
   - `stem_ops` and `head_ops` stay permanently resident; `block_groups` bind `.safetensors` / `.gguf` key templates (`"blocks.{i}.attn.qkv.weight"`) into `BlockStreamer::build_streaming_with_caps`, supporting optional U-ViT / UNet cross-block skip-stack edges (`PushSkip(slot)` in encoder blocks -> `PopSkip(slot)` in decoder blocks).
2. **Complete `MacroOp` Set (Including Windowed/Masked Attention & VAE Ops)**:
   - `Linear { in_id, out_id, weight_slot, bias_slot, lora_site_id, input_act, epilogue, residual_id }` -> dispatches through `exec_linear` / `exec_linear_gemv_m1` and `LinearSpec` ([crates/dinkster-nn/src/lib.rs](../crates/dinkster-nn/src/lib.rs#L292), [crates/dinkster-nn/src/linear_exec.rs](../crates/dinkster-nn/src/linear_exec.rs#L508)).
   - `RmsNorm`, `LayerNorm`, `GroupNorm`, `AdaLnModulate`, `GatedResidual`.
   - `QkRmsRope` and standalone `ApplyRope` (supporting both QK-norm-then-RoPE and RoPE-then-QK-norm orderings across 1D, 2D, and 3D `(t, h, w)`, split-half or interleaved `2x2`).
   - `Attention` & `WindowAttention` (supporting block-diagonal segment masks and head-sliced shifted cubic/2D window partitions) -> routes through `AttentionPrecisionPolicy` + `StepCacheRuntime`.
   - **Conv, Spatial & VAE Layout Ops**: `Conv2d`, `CausalConv3d`, `UpsampleNd { scale_t, scale_h, scale_w, mode: Nearest | Bilinear | TrilinearCausal }`, `DownsampleNd { factor_t, factor_h, factor_w, mode: AvgPool | SpaceToDepth }`, `DepthToSpaceNd` (pixel-shuffle / channel-to-space), `SpaceToDepthNd`, `PatchifyNd`, `UnpatchifyNd`, `ReshapeView { in_id, out_id, target_shape }` (zero-copy arena alias), `Concat`, `SplitChunk`, `TransposePermute`.
   - `FusedPointwise { inputs: [TensorId; 4], out_id, program: PointwiseProgram }` -> 64-byte by-value constant-arg bytecode evaluated on a 4-register `float reg[4]` stack (`PushIn(0..3)`, `PushImm(0..7)`, `Add`, `Sub`, `Mul`, `Div`, `Fma`, `Neg`, `Abs`, `Max`, `Min`, `Rsqrt`, `Exp`, `Tanh`, `SiLU`, `GeluTanh`, `SoftCap`, `StoreOut`) via `KernelVtable::dk_fused_pointwise_bytecode`.
3. **Ahead-of-Allocation CPU Validator (`validate_and_plan`) & Error Contract**:
   - Before touching `dk_vmm_alloc`, `validate_and_plan` runs purely on CPU metadata:
     1. Topological / SSA check: every read `TensorId` is `< num_tensors` and written by an input or earlier op `j < k` (and every `PopSkip` matches a prior `PushSkip`).
     2. Full shape & dtype inference across every `MacroOp` (`Linear` `in_features == spec.k`, `Conv` output dimensions `> 0`, `ReshapeView` exact element-count conservation `prod(in) == prod(out)` and contiguity check, `Attention` `hq % hkv == 0`, and existence + shape match of every referenced checkpoint tensor key).
     3. Abstract stack-depth verification of every `PointwiseProgram`: `num_ins <= 4`, `num_ops in 1..=28`, simulated stack pointer `sp` stays strictly within `0..=4` at every instruction, final instruction is `StoreOut` with `sp == 1 -> 0`, and all `PushIn`/`PushImm` indices are in bounds.
   - Any failure aborts before allocating `1` byte of GPU memory and returns a structured `BlockGraphValidationError { code, op_index, op_kind, message }` (surfaced over `dinkster-ffi` as a negative status + JSON error detail raised as Python `dinkster_runtime.BlockGraphValidationError`).
   - Validated graphs assign `256`-byte-aligned linear-scan liveness offsets (`ReshapeView` aliases its parent offset and extends its live interval) inside one chunked arena per shape bucket so step 0 captures cleanly into `CUgraph` / `hipGraph` / backend command graphs.
4. **Acceptance Gates (Existing Parity Reference + Brand-New ComfyUI Model Third-Party Dogfood)**:
   - **Baseline Engine Equivalence Gate**: Rebuild **`Flux.1` (`DoubleStreamBlock` + `SingleStreamBlock` + stem/head)** + **`AutoencoderKL` VAE decode** exclusively through Python `BlockGraphBuilder` and run 4 Euler steps + VAE decode against hand-written Rust `FluxEngine` and `AutoencoderKLEngine` on `flux1-schnell` (`cosine_sim >= 0.99999`, warm step within `<= 1.05x` of hand-written `FluxEngine`), plus negative validator tests (`UninitializedTensor`, `ShapeMismatch`, `MissingWeightKey`, `BytecodeStackOverflow`, `BytecodeStackUnderflow`, `MissingStoreOut`) asserting `backend.allocated_vram_bytes() == 0`.
   - **Real Third-Party-to-First-Party Dogfood Gate (`Ideogram 4 / 4.6`, `ComfyUI#18322`)**: Build **`Ideogram 4 / 4.6`** *first* as a standalone Python node-pack model via `BlockGraphBuilder` (zero new Rust model code), verify end-to-end parity and streaming speed against upstream `ComfyUI`, and then promote it to a built-in first-party `dinkster-models` definition (see next section).

---

## Newly Added ComfyUI Models (December 2026) and Third-Party-to-First-Party Promotion

Recent `Comfy-Org/ComfyUI` additions (`Dec 5 - Dec 10, 2026`) provide both immediate first-party model targets and a live dogfood target for third-party Python `BlockGraphBuilder` model authoring. `Kosinkadink/dinkster-inference` `main` already carries them as PyTorch models (`dinkster_inference/ldm/ideogram4`, `direct3d_v3`, and `yue2`, from its sync through upstream `459abce5`, `#369`), so they run through the PyTorch fallback path before any Rust port exists, and the same code is the parity reference for each port below:

1. **`Ideogram 4 & Ideogram 4.6` (`ComfyUI#18322`, merged `2026-12-09`) -- Third-Party `BlockGraphBuilder` Dogfood -> First-Party Engine**:
   - **Architecture**: Single-stream NextDiT/Lumina2-style transformer consuming 13 concatenated `Qwen3-VL` hidden layers (`53248 -> hidden_size`), packing `[text, references, image]` tokens (with Ideogram 4.6 VAE-latent reference image tokens) under a block-diagonal segment `attn_mask`, 3D split-half MRoPE (`IMAGE_POSITION_OFFSET = 65536`), `attention_norm1/2` + `ffn_norm1/2` RMSNorms, `SwiGLU` FFN, and `AdaLN(4)` (`1 + scale`, `tanh(gate)`).
   - **Two-Step Execution**:
     1. *Third-Party Dogfood Proof*: Author `Ideogram 4 / 4.6` entirely through Python `BlockGraphBuilder` (`python/dinkster_runtime/block_graph.py`) using `Linear`, `SplitChunk`, `FusedPointwise` (`1 + scale`, `tanh`), `RmsNorm`, `QkRmsRope` (split-half), masked `Attention`, and `GatedResidual`, paired with [crates/dinkster-models/src/qwen3_vl.rs](../crates/dinkster-models/src/qwen3_vl.rs) multi-layer hidden-state extraction. Verify a single step against the same model in PyTorch with its fp8 weights widened to bfloat16 (full-precision math): the block graph's cosine must be no lower than ComfyUI's own at each sigma, within `0.0005`. Measured 2026-12-10 on an RTX PRO 6000, 64x64 latent (4352 tokens), sigma 1.0 / 0.75 / 0.5 / 0.25: ComfyUI `0.99642` / `0.99688` / `0.99942` / `0.99991`, block graph `0.99596` / `0.99699` / `0.99944` / `0.99992`. `cosine_sim >= 0.9999` against ComfyUI as loaded cannot be met by a correct implementation: on this card PyTorch rounds the activations of an fp8 checkpoint to fp8, with its own rounding, and two correct fp8 runs agree to about `0.994` at sigma 1.0. (`0` Turing `sm_75` attention crash, eliminating ComfyUI's `#18347` workaround.)
     2. *First-Party Promotion*: Ship `Ideogram 4 / 4.6` as a built-in first-party model in `dinkster-models` (and `dinkster-cli`).
2. **`Direct3D-V3` + `DINOv3` Image Encoder (`ComfyUI#18144`, merged `2026-12-09`)**:
   - Add `DINOv3` (`dino3`) to [crates/dinkster-models/src/vision_encoders.rs](../crates/dinkster-models/src/vision_encoders.rs) and `Direct3DV3Engine` to [crates/dinkster-models/src/three_d.rs](../crates/dinkster-models/src/three_d.rs): 3D voxel-coordinate interleaved RoPE-before-QK-norm `SplitWindowAttention` (half heads on cubic window partition 0, half on shifted cubic window partition 1), `CrossAttention`, U-ViT long skip (`concat([skip, x]) -> Linear(2*dim, dim) -> LayerNorm`), folded-affine `AdaLN(6)`, `16384`-token chunked MLP, and `Trellis2` sparse 3D VAE decoding.
   - *Acceptance Gate*: Single-step `cosine_sim >= 0.9995` vs `ComfyUI#18144` on captured `Direct3D-V3` inputs.
3. **`BiRefNet-v2` Background Removal (`ComfyUI#18240`, merged `2026-12-05`, + `#16605` Training Normalization)**:
   - Extend [crates/dinkster-models/src/vision_preprocessors.rs](../crates/dinkster-models/src/vision_preprocessors.rs) with `BiRefNet-v2` (`DINOv3-Large` backbone + updated training normalization/resolution).
   - *Acceptance Gate*: Mask IoU `>= 0.999` / `max_abs_diff <= 1e-3` vs `ComfyUI#18240`.
4. **December 2026 Upstream Sparse-Attention & `MiniMax-H3` Parity Additions**:
   - **`VSA2` Sparse Attention (`ComfyUI#18281`, `comfy-kitchen#387/#397`, `2026-12-09`) & `Spark-Attn` (`ComfyUI#17988/#18308`, `2026-12-09`)**: Expose `Vsa2` alongside `Spark` in `AttentionPrecisionPolicy` on CUDA, then on ROCm.
   - **`MiniMax-H3` Reference-Only Sparsification & MLP Token Chunking (`ComfyUI#18317` & `#18298`, `2026-12-09`)**: Add reference-token exactness masking for sparse attention and `MLP` sequence chunking in [crates/dinkster-models/src/minimax_h3.rs](../crates/dinkster-models/src/minimax_h3.rs) to lower peak activation VRAM on long `Ref2VA` clips.
   - **`YuE2` Dynamic Layer-Count Detection (`ComfyUI#18125`, `2026-12-06`) & Remaining `comfy/ldm` Backlog Survey**: When porting `YuE2` (`audio_music.rs`), infer tower depth (`28` vs `38` layers) directly from checkpoint keys rather than hardcoding `28`.
   - *Acceptance Gates*:
     - `Vsa2`: attention output on captured `Q`/`K`/`V` inputs reaches `cosine_sim >= 0.9995` vs the upstream `comfy-kitchen` implementation on one CUDA card named in the receipt. The same measurement on the `RX 9070 XT` (ROCm) is taken on the AMD branch and does not hold up the CUDA result.
     - `MiniMax-H3` MLP chunking: a `Ref2VA` single step with chunking on reaches `cosine_sim >= 0.9999` vs the same step with chunking off, and its peak activation VRAM is lower than with chunking off.
     - `MiniMax-H3` reference-only sparsification: single-step `cosine_sim >= 0.9995` vs upstream `ComfyUI#18317` on captured inputs.
     - `YuE2` depth detection: a unit test on key sets for a `28`-layer and a `38`-layer checkpoint returns `28` and `38`.

---

## AMD RDNA4 (`gfx1201` Radeon AI PRO R9700 / RX 9070 XT) and RDNA3 (`gfx11`) Native Wave32 WMMA Kernels

> [!IMPORTANT]
> **Regression Suite & Attribution**: `main` carries the ROCm single-op parity suite ([benches/rocm](../benches/rocm), `62` tests against FP32 CPU references), which is the regression suite for this work. Both the **Radeon AI PRO R9700 (32 GB)** and **Radeon RX 9070 XT (16 GB)** use **Navi 48 (`gfx1201`, RDNA4, wave32)**. Today, [crates/dinkster-kernels/rocm/include/dk_ptx.h](../crates/dinkster-kernels/rocm/include/dk_ptx.h#L97-L140) emulates `m16n8k32` 8-bit MMAs via 12 scalar warp shuffles + 128 scalar VALU multiply-adds (`dk_mma_m16n8k32_8bit`), and [crates/dinkster-hal/src/rocm/blaslt.rs](../crates/dinkster-hal/src/rocm/blaslt.rs#L153) runs unfused `hipBLASLt` `R_8I -> R_32I` + a separate dequant kernel (ROCm `dk_gemm_fp8_bf16` returns `-1` and `supports_fp8_matrix` is `false`, because of a ROCm 10.2 `hipBLASLt` scalar-scale out-of-bounds read). The reference implementation is `Comfy-Org/comfy-kitchen` (`comfy_kitchen/backends/hip/ops/gemm_int8.hip`, Apache-2.0 -- preserve attribution if adapting any code). Its source comment records, on `gfx1200`, `61 TOPS` at `K = 16384` against `121 TOPS` at `K = 16640`, and staggers blocks by `256` bytes when `K` is a multiple of 4 KiB to remove that drop. Those figures are from `gfx1200`, not the `gfx1201` cards targeted here.

1. **Architecture-Specific Wave32 WMMA Policies (`gfx12` vs `gfx11`)**:
   - **`gfx12` (`gfx1200` / `gfx1201`)**: `v_wmma_i32_16x16x16_iu8` and `v_wmma_f32_16x16x16_fp8_fp8` split `K=16` across half-waves (`8 bytes` `v2i` per lane at byte offset `8 * (lane / 16)` of row `lane % 16`), with contiguous half-wave accumulators `acc_row(lane, e) = e + 8 * (lane / 16)` and `8-byte` LDS padding.
   - **`gfx11` (`gfx1100` / `gfx1151`)**: Duplicate full `16-byte` (`v4i`) `K=16` slices across both half-waves with interleaved accumulator rows `2 * e + (lane / 16)`, widening `FP8` losslessly to `BF16` before `v_wmma_f32_16x16x16_bf16`.
2. **Resident Pre-Tiled INT8 Weights (`[N/256][K/64][256][64]`) & Native `gfx12` INT8 / FP8 WMMA GEMMs**:
   - Add a ROCm `gfx12` weight-tiling hook on `LinearSpec` load ([crates/dinkster-nn/src/lib.rs](../crates/dinkster-nn/src/lib.rs#L292)) and `exec_linear` ([crates/dinkster-nn/src/linear_exec.rs](../crates/dinkster-nn/src/linear_exec.rs#L508)) that swizzles resident INT8 weights (`N % 256 == 0, K % 128 == 0`) to `[N/256][K/64][256][64]`, paired with `[M/128][K/128][128][128]` tiled activation quantization and runtime `(M, N, K)` dispatch (16-lane `v_dot4_i32_iu8` GEMV for `M <= 8`, 512-thread dual-M `128x128` WMMA for medium `M`, and 1024-thread `256x256` double-buffered WMMA with `4-M x all-N` MALL supertile walk, `256-byte` K-rotation when `!b_tiled && K % 4096 == 0`, and DPP `0xB1` paired BF16 RNE epilogue stores).
   - **Mandatory `gfx12` Inline-Asm Load Drain**: Pin inline-asm `global_load_b128` prefetch registers (`ra`, `rb`) in `asm volatile("s_wait_loadcnt 0x0" ::"v"(ra.x), ... : "memory")` **both** immediately before any `if (live)` / `else` `kloop` branch split and after the loop tail so LLVM cannot copy `ra`/`rb` before `K-block 1` loads land.
   - Implement native `gfx12` `v_wmma_f32_16x16x16_fp8_fp8` GEMM so ROCm `FP8` linears run on matrix cores without `hipBLASLt` or full-tensor BF16 dequantization, while keeping `MXFP8` and `NVFP4` on fast coalesced HIP dequantize-to-BF16 + WMMA GEMM.
3. **Transposed-Score `gfx12` INT8 SageAttention & Transposed BF16 Hadamard-256 ConvRot**:
   - Evaluate `S^T = K @ Q^T` and `O^T = V^T @ P^T` (`16` queries/wave, `64` keys/iter): on `gfx12`, each lane owns 1 query and 8 keys, and the quantized `U8` `S^T` accumulator register layout directly matches the `v2i` A-operand of the second WMMA without writing `P` through LDS.
   - Add the `512`-thread transposed BF16 Hadamard-256 ConvRot -> tiled-INT8 quantizer for `M >= 1024` (`2560 <= K <= 16384`) with identical FP32 division + RNE (`rintf`) rounding across `M < 1024` and `M >= 1024`.
4. **Acceptance Gate (`AMD Radeon RX 9070 XT` on `LesserRipperPC` and/or `Radeon AI PRO R9700`, `gfx1201`)**:
   - `100%` pass on `benches/rocm` single-op parity suite (`cosine_sim >= 0.999` vs FP32 CPU reference) plus `200` back-to-back iterations of `test_packed_int8_kloop_hazard` with `0` mismatches (a new test to add to `benches/rocm`; it does not exist on `main`),
   - `4096 x 4096 x 16384` (`K % 4096 == 0`) INT8 WMMA GEMM achieves **`>= 100 TOPS`** sustained on `gfx1201` (`>= 1.8x` over `hipBLASLt` `s8->s32` + separate dequant),
   - PR `#19` reports `1.4185 ms` for `hipBLASLt` `s8->s32` plus dequant at `4096 x 3072 x 12288` on the `RX 9070 XT`, which is `109 TOPS` counting one operation per multiply-accumulate, and a speedup of `0.89x` to `1.42x` over that path for its fused kernel without pre-tiled weights. The existing path already meets `>= 100 TOPS`, so both thresholds in the line above are re-derived from a measurement of the pre-tiled path at the gate shape before they are used,
   - End-to-end `Flux.1` FP8 and `MiniMax-H3` / `LTX-2.5` INT8 single-step `cosine_sim >= 0.999` vs CUDA reference and **`>= 2.0x`** step speedup over the baseline commit of this roadmap on the same `gfx1201` GPU.
