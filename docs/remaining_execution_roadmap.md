# Master Continuation Plan: Python+Rust Memory Governance, CPU Backend, & Cross-Generation CUDA SOTA Kernels

- **Repository**: `/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime`
- **Current Green `origin/main` Baseline**: `c68b2a657274780c7d32355a020299603daf4a91` (`6/6` Build Matrix green + `3/3` CI green)
- **Architecture Reference**: [docs/backend_vtable_architecture.md](file:///mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime/docs/backend_vtable_architecture.md)

> [!IMPORTANT]
> **Handoff Context for Next Model / Session**:
> 1. **Already Completed & Landed on `main` (`c68b2a657274780c7d32355a020299603daf4a91`)**:
>    - **Phase 1 (Waves 1-5 Model-Family & Ecosystem Coverage)**: All remaining flagship image/video/audio/3D models, `LTX-2.5` pure-Rust Video+Audio VAE/vocoder/upscaler, universal N-D feathered tiled VAE, `ESRGAN`/`SwinIR`/`SeedVR2` upscalers, `< 0.8 ms` `TAE*` previews, `SD3.5`/`HiDream-I1`/`Flux-Kontext`/`HunyuanVideo+FramePack`/`Cosmos`/`WanMove+Sound`/`Mochi`/`CogVideoX`, `ACE-Step`/`StableAudio`/`MMAudio`, `TRELLIS`/`Hunyuan3D-2.1`, vision preprocessors, default `"comfy_cpu_torch"` seed RNG parity, `< 35 ms` LoRA hot-swap, and `DKSV` snapshot version handshake are **landed in `crates/dinkster-models/`, `crates/dinkster-samplers/`, `crates/dinkster-ffi/`, and `crates/dinkster-cli/`**.
>    - **Multi-Backend Runtime Vtable Overhaul & Audit Remediation**: `dinkster-hal` (`HalDriverVtable`) and `dinkster-kernels` (`KernelVtable`) are completely de-hijacked. All 5 backends (`cuda`, `rocm`, `xpu`, `metal`, `vulkan`) compile into **one single `--all-features` binary**; all audited ROCm/Vulkan/XPU/Metal/BlockStreamer defects are fixed; and the 5 `#2332` hardware PRs (`#6`, `#12`, `#14`, `#15`, `#17`) only touch their isolated per-vendor kernel modules and `KernelVtable` entries.
> 2. **Mandatory Workspace Rules**:
>    - Always wrap local GPU commands on `RipperPC` in `/home/kosin/comfy-vibe-station/tools/gpu-claim run --thread <id> --purpose "..." -- <cmd>` (never touch `gpu0` directly).
>    - Set `CARGO_HOME=/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/cargo`, `RUSTUP_HOME=/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/rustup`, `TMPDIR=/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/tmp`, `RUSTFLAGS="-D warnings"`.
>    - Enforce `100%` pure ASCII (`< 0x80`), zero forbidden old product names, timeless comments, and `cargo check --workspace --tests --all-features` before pushing.

---

## 1. Track A  --  Unified Python + Rust Memory Governance & Real `BackendKind::Cpu` Execution Backend

Because unported 3rd-party custom nodes still execute in Python/PyTorch (in-process via `dinkster-ffi` or out-of-process in `dinkster-workers` subprocesses), Rust and Python must govern **VRAM, System RAM, and Windows WDDM Pinned NonLocal Aperture** as one unified pool -- **without** needing to build a custom PyTorch C++ `CUDAPluggableAllocator` (`comfy-aimdo`).

### A.1 Shared Cross-Process Memory Ledger & WDDM Pinned-Aperture Unification
1. **`DkUnifiedMemoryLedger` (`crates/dinkster-hal/src/ledger.rs` + `crates/dinkster-ffi/src/lib.rs`)**:
   - Create a cache-line-aligned 64-byte atomic ledger (backed by process-local atomics by default, and attachable to a named POSIX `shm_open` / Windows `CreateFileMappingW` page passed via `DK_MEMORY_LEDGER_SHM` across `dinkster-cli` + `dinkster-workers` subprocesses):
     - `rust_vram_bytes[MAX_DEVICES]`, `python_vram_allocated[MAX_DEVICES]`, `python_vram_reserved[MAX_DEVICES]`
     - `rust_pinned_host_bytes`, `python_pinned_host_bytes`
     - `rust_parked_host_bytes`, `python_host_model_bytes`
2. **Process-Wide & Multi-Process Windows WDDM `NonLocal` Quota**:
   - Update `pinned_host_quota_bytes()` across CUDA, ROCm, XPU, and Vulkan HALs to check `rust_pinned_host_bytes + python_pinned_host_bytes` **and** live OS WDDM `NonLocal` segment usage (`IDXGIAdapter3::QueryVideoMemoryInfo` / `D3DKMTQueryVideoMemoryInfo`) before pinning/importing host pages, preventing Rust `PinnedHostBuffer` (`35%`) + PyTorch `pin_memory=True` (`20%+`) from colliding against Windows' ~50%-RAM WDDM NonLocal aperture ceiling.

### A.2 Bidirectional `Rust <-> Python` Reclaim Handshake (No `comfy-aimdo` Required)
1. **Rust -> Python Reclaim Hook (`dk_register_external_memory_reclaimer`)**:
   - Allow `python/dinkster_runtime` (or `dinkster-workers` supervisor over IPC) to register a reclaim callback `fn(device_ordinal: i32, need_vram_bytes: usize, need_ram_bytes: usize, trim_pinned: bool) -> usize`.
   - Whenever `dinkster-hal` (`dk_vmm_alloc` `-100`/`-105`, `dk_host_register_pinned` `-106`) or `StageResidencyPlanner` / `BlockStreamer` observes a VRAM, pinned-aperture, or Host-RAM deficit, invoke the reclaimer **before** demoting or failing:
     1. Offload idle Python `ModelPatcher` / custom-node models off GPU.
     2. Call `torch.cuda.empty_cache()` (and `torch.xpu.empty_cache()` / `torch.mps.empty_cache()` when active) to release PyTorch's cached VRAM blocks.
     3. Call **`torch._C._host_emptyCache()`** whenever `trim_pinned` or WDDM pressure is set (**critical**: `torch.cuda.empty_cache()` does *not* free PyTorch's `CachingHostAllocator` pinned WDDM NonLocal pool!).
     4. Run `gc.collect()` when `need_ram_bytes > 0` to release orphaned Python/NumPy/OpenCV video arrays.
2. **Python -> Rust Pre-Execution Reservation (`dk_reclaim_for_external`)**:
   - Before running an untracked 3rd-party Python custom node (which may call `model.cuda()`, `onnxruntime-gpu`, or allocate large NumPy/CPU buffers without pre-declaring size):
     - Call `dk_reclaim_for_external(backend, reserve_vram_bytes, reserve_ram_bytes)` from `python/dinkster_runtime/patcher.py` / worker host.
     - Rust parks idle `ParkableStage` engines and temporarily lowers active `BlockStreamer` `vram_budget_bytes` via `dk_cuda_set_budget_bytes` (so concurrent Rust workflows smoothly stream fewer resident blocks instead of colliding with the Python node), then restores the budget when the Python node finishes.
   - Standardize Python worker allocator defaults: keep `comfy-aimdo` disabled (`--aimdo-arm off`) whenever `dinkster-runtime` governs the GPU so two VMM managers never fight over WDDM headroom, hook `dinkster_inference.model_management.free_memory()` into `dk_reclaim_for_external`, set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and configure `onnxruntime` CUDA EP options with `arena_extend_strategy = kSameAsRequested`.
   - Use zero-copy DLPack / device IPC (`dk_ipc_alloc_exportable`) or POSIX/Win32 shared-memory `WireTensor` frames (avoiding 3+ GB `FP32` video-frame copies) when handing tensors between `dinkster-runtime` and `dinkster-inference` fallback nodes, and isolate concurrent `dinkster-inference` Python fallback runs per worker process so ComfyUI global state / monkey-patches never race multi-workflow Rust execution.

### A.3 Evictable Disk-Backed Host-RAM Cache (`BlockStreamer` Zero-Swap System-RAM Floor)
1. **Hard System-RAM Safety Floor**:
   - Enforce an OS System-RAM safety floor across Linux (`MemAvailable`), Windows (`ullAvailPhys`), and macOS (`host_statistics64` free+inactive+purgeable): `ram_floor = clamp(total_ram / 16, 4 GiB, 8 GiB)` (overridable via `DK_HOST_RAM_HEADROOM_MIB`).
2. **Zero-Disk-Write Eviction of Clean Parked Host Mirrors**:
   - Record weight provenance `(source_file: Arc<Path>, file_offset: u64, byte_len: usize, transform_recipe)` on `BlockStreamer` / `ParkableStage` blocks loaded from `.safetensors`, `.gguf`, or `.dkst` (noting that runtime `AdapterHook` LoRAs stay separate and non-destructive).
   - When `park_to_pinned_host()` runs or when a Python custom node eats System RAM below `ram_floor`, **evict cold parked host mirrors** (`munmap` / `VirtualFree` or `MADV_DONTNEED` / `DiscardVirtualMemory`  --  **zero swap/pagefile writes!**) and re-stream directly from the `.safetensors`/`.gguf` file on the next GPU promotion instead of pushing Linux into `kswapd`/OOM or Windows into `pagefile.sys` thrashing.

### A.4 Idle GPU-Worker Subprocess Recycling (`dinkster-workers`)
- Each isolated OS subprocess (`dinkster-workers.host`) that creates a CUDA/ROCm/Level Zero context holds **`~250-400 MiB` of non-evictable driver context VRAM** for the lifetime of that process (`empty_cache()` cannot free `cuCtxCreate`).
- Track `has_active_gpu_context: bool` and `in_flight_requests == 0` per worker subprocess in the worker host/supervisor, and expose a recycle hook so when a heavy workflow needs that final `0.5-1.5 GiB` of physical VRAM, idle GPU-attached Python worker subprocesses cleanly exit and respawn lazily on next custom-node call.

### A.5 Real `BackendKind::Cpu` Multithreaded SIMD Execution Backend
Thanks to `HalDriverVtable` ([crates/dinkster-hal/src/vtable.rs](file:///mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime/crates/dinkster-hal/src/vtable.rs)) and `KernelVtable` ([crates/dinkster-kernels/src/vtable.rs](file:///mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime/crates/dinkster-kernels/src/vtable.rs)), a real CPU execution backend slots in with **zero churn in `dinkster-models` or `dinkster-nn`**:
1. **`BackendKind::Cpu` (`CPU_HAL_VTABLE` + `CPU_KERNEL_VTABLE`)**:
   - Implement multithreaded CPU execution in `crates/dinkster-hal/src/cpu/` and `crates/dinkster-kernels/src/cpu/`:
     - **Dense & Low-Bit GEMMs**: Back `dk_gemm_float` (`FP32`, `FP16`, `BF16`, `BF16->FP32`), `dk_gemm_s8_s32`, `dk_gemm_fp8_bf16`, and `dk_gemm_mxfp8_bf16` with cache-blocked multithreaded SIMD (`AVX2+FMA+F16C` / `AVX-512` on `x86_64`, `NEON` + macOS `Accelerate` `cblas_sgemm` AMX on `aarch64`, or pure-Rust `gemm` crate).
     - **Tiled Cache-Resident CPU FlashAttention**: `O(S)` memory online-softmax tiled attention (`Br=32, Bc=64` fitting inside L1/L2 cache per Rayon worker thread) supporting GQA, causal/arbitrary masks, and `FP32`/`BF16`/`FP16`.
     - **Tier-1 & Tier-2 Kernels**: Vectorized `RMSNorm`, `LayerNorm`, `GroupNorm`, 1D/2D/3D `RoPE`, `SwiGLU`/`GeGLU`/`GELU`/`SiLU`/`Snake1D`, `FP8`/`MXFP8`/`NVFP4`/`GGUF`/`INT8 ConvRot` tile dequant & fused `M=1` GEMVs, `im2col` Conv2D/Causal-Conv3D, and N-D window gather/scatter.
2. **Hybrid CPU+GPU Stage Placement & Zero-GPU Fallback**:
   - Allow `StageResidencyPlanner` to pin selected `ParkableStage` components (e.g., `T5-XXL`, `CLIP`, `Qwen3` text encoder, or `AutoencoderKL` VAE) onto `BackendKind::Cpu` on tight `4-8 GiB` GPUs so 100% of VRAM stays dedicated to the DiT/UNet with zero PCIe weight-thrashing, and fall back to `BackendKind::Cpu` automatically when no supported GPU backend reports `device_count() > 0`.

### A.6 `dinkster-inference` (ComfyUI Fork) Fallback Integration & `dinkster-hal`-Backed PyTorch Offloading
When a workflow runs a model or custom node not yet in `dinkster-models` (or Track D), `dinkster-inference` executes it in PyTorch. Implement the following 5 integration seams (recommended as **high priority** inside Track A) so `dinkster-inference` fallback gets `dinkster-hal` zero-spill streaming **without** `comfy-aimdo`:
1. **Replace `comfy-aimdo` with `DinksterPyTorchStreamer` (`dinkster-hal` Partial Residency + 3-Slot VMM Ring + Zero-Copy `DLPack`)**:
   - Without `comfy-aimdo`, stock ComfyUI falls back to legacy `lowvram` per-layer `.to(cuda)` copies, which churn PyTorch's `CUDACachingAllocator` and risk WDDM shared-memory spill.
   - Instead of enabling `comfy-aimdo` (which creates a second competing VMM governor), expose `DinksterPyTorchStreamer` via `dinkster-ffi` (`dk_pytorch_streamer_{create, register_param, apply_patches, prefetch_group, acquire_dlpack, release_group, park_all, destroy}`) and wire it into `dinkster_inference` `ModelPatcher` / `comfy.ops`:
     - **Partial VMM Residency + 3-Slot Streaming Tail**: Keep as many layer groups permanently resident in `dinkster-hal` `VmmAllocation` as fit inside `backend.free_hardware_vram_bytes()` (`0` PCIe traffic for the resident prefix), and stream only the overflow tail layers from `dinkster-hal` `PinnedHostBuffer`s (governed by our shared WDDM NonLocal quota + evictable `.safetensors` disk-cache floor from A.1/A.3) through a 3-slot `VmmAllocation` ring.
     - **Two-Way Hardware `GpuEvent` Ring Fences (Zero Host Stall, Zero Overwrite Race)**:
       - Each ring slot `s in 0..3` owns **two** `GpuEvent`s (`dma_done[s]` and `compute_done[s]`).
       - Before `dma_stream` copies layer `i + 1` into slot `s`, `dma_stream` waits on `compute_done[s]` (`dk_stream_wait_event`) so it never overwrites a slot PyTorch's compute stream is still reading from layer `i - 2`, then queues `dk_memcpy_h2d_async` and records `dma_done[s]`.
       - When PyTorch enters layer `i + 1` on `py_stream = torch.cuda.current_stream().cuda_stream` (or `hipStream_t` / `ze_command_list_handle_t`), `acquire_dlpack` makes `py_stream` wait on `dma_done[s]` and returns a `PyCapsule("dltensor")` **`DLManagedTensor`** (`torch.from_dlpack`, with a no-op capsule deleter since the ring owns the VMM pages).
       - In the layer's `register_forward_hook` post-hook, `release_group` records `compute_done[s]` on `py_stream` and triggers async prefetch of layer `i + 2`.
     - **`ModelPatcher` Weight Patches / LoRAs**: Apply `ModelPatcher.calculate_weight()` patches cleanly into the `PinnedHostBuffer` mirror on patch update (marking only patched layers dirty for host-RAM eviction) or run low-rank `lora_up @ (lora_down @ x)` on GPU alongside the streamed base weight.
2. **Unified `dinkster_inference.model_management` Hook**:
   - Patch `dinkster_inference.model_management.get_free_memory()`, `load_models_gpu()`, and `free_memory()` in `python/dinkster_runtime/patcher.py` to query `dk_backend_free_hw_bytes` + `DkUnifiedMemoryLedger` and invoke `dk_reclaim_for_external` <-> `park_to_host()` / `dk_pytorch_streamer_park_all` so `dinkster-inference` and `dinkster-runtime` evict/park cooperatively as one memory manager.
3. **Zero-Copy Tensor Handoff (`DLPack` + Shared-Memory `WireTensor`, Avoiding `FP32 IMAGE` Bloat)**:
   - Wrap GPU tensor handoffs in-process via `DLPack` + `GpuEvent` stream ordering (zero D2H/H2D roundtrip), and cross-process (`dinkster-workers` <-> `dinkster-cli serve`) via `dk_ipc_alloc_exportable` (Linux/macOS) or POSIX/Win32 shared-memory `WireTensor` (`--shm-threshold 262144`), supporting `BF16`/`FP16`/`UINT8` media frames directly so 1080p video clips don't balloon to 3+ GB `FP32` `numpy` copies.
4. **Concurrency & Optional Environment Packaging**:
   - Isolate `dinkster-inference` Python fallback execution per worker process (or behind a per-interpreter execution lock) so ComfyUI global monkey-patches (`F.scaled_dot_product_attention`, global RNG, `current_loaded_models`) never race concurrent multi-workflow Rust `dinkster-runtime` runs.
   - Keep `dinkster-runtime` buildable and runnable as a standalone ~40 MB zero-Python binary, treating the ~3-4.5 GB `dinkster-inference` PyTorch worker environment as an optional fallback layer spawned lazily only when a workflow graph contains unported Python nodes.
5. **Track A.6 Verification Gate**:
   - Add an automated integration test running an unported multi-GiB PyTorch `ModelPatcher` model (`--aimdo-arm off`) concurrently/sequentially with a native Rust `dinkster-runtime` engine under a constrained VRAM budget, asserting: (a) bit-exact output vs. full-VRAM PyTorch reference, (b) `0` bytes of `CUDACachingAllocator` growth across steps, and (c) `wddm_spill_bytes == 0`.

---

## 2. Track B  --  Cross-Generation Consumer (`40 -> 10` Series) & Datacenter (`A100 / H100 / B200`) CUDA SOTA Kernels & Zero-Toolkit Binary Scalability

All work in Track B lives inside `crates/dinkster-hal/cuda/`, `crates/dinkster-kernels/cuda/`, `crates/dinkster-hal/build.rs`, `crates/dinkster-kernels/build.rs`, and `scripts/build-*`:

### B.1 Zero-External-Toolkit Binary Scalability (`sm_61` -> `sm_121`, Driver `525+` -> `617+`)
1. **Eliminate Dynamic Host `libcublasLt` Toolkit Dependency**:
   - Link `libcublasLt_static.a` + `libculibos.a` on Linux (or dynamically resolve `cublasLt` from Dinkster's locked `nvidia-cublas` wheel in the shared wheel store via `$ORIGIN` / `AddDllDirectory`, matching our zero-DLL `dlopen`/`LoadLibraryW` loader on Windows), so `dinkster-cli` and `libdinkster_ffi` require **only** the OS NVIDIA driver (`libcuda.so.1` / `nvcuda.dll`) and `GLIBC >= 2.28` -- zero host CUDA Toolkit installation ever required.
2. **Dual-Fatbin / Driver-Compatible Pascal (`sm_61`) & Legacy Driver Coverage**:
   - Primary `CUDA 13.2` fatbin (`sm_75, sm_80, sm_86, sm_89, sm_90a, sm_100f, sm_120f` + PTX `compute_120`, `--compress-mode=size`) covers `RTX 20-series` through `RTX 50-series`, `B200`, `DGX Spark`, and `RTX Spark` on Driver `>= 580`.
   - Embed a `CUDA 12.9`-compiled `sm_61` (`GTX 10-series` Pascal) + `sm_70` (`V100`) compressed module loaded via `cuModuleLoadData` when `sm_arch < 75`, plus an optional `cu129` packaging profile for users pinned on legacy `525-579` drivers.

### B.2 Consumer Cross-Generation CUDA SOTA Kernels (`40-Series -> 10-Series`)
1. **40-Series Ada (`sm_89`  --  `RTX 4060..4090`, `L40S`)**:
   - **`f16`-Accumulated `FP8 PV` (`mma.m16n8k32.f16.e4m3.e4m3.f16`)** in `SageAttention2++` and `Spark-Attn` with per-tile `FP32` online softmax rescaling -- bypassing GeForce Ada's `2x` `FP32`-accum throttle to unlock the full **`660 TFLOPS`** (`4x` GeForce `BF16`!).
   - Native `sm_89` CUTLASS `FP8 x FP8` + `SVD32` & `W4A8` GEMMs + `72 MB` L2 `cudaAccessPropertyPersisting` residency window for hoisted `K_ctx/V_ctx`.
2. **30-Series Ampere (`sm_86`  --  `RTX 3060..3090 Ti`)**:
   - **`284 TOPS` `INT8 QK^T` + `142 TFLOPS` `f16`-Accumulated `FP16 PV`** `SageAttention2` & `Spark-Attn` (`4x` / `2x` GeForce `sm_86`'s throttled `71 TFLOPS` `BF16`!) + `100 KB`-SMEM-tuned 3-stage `cp.async` `BF16` FA2.
   - **Zero-Allocation In-Register `FP8 -> FP16/BF16` Tile Dequant (`PRMT` / `lop3`)**: Run community `FP8` checkpoints on 30-series at `1 B/param` VRAM with `0 B` temporary dequant buffers.
3. **20-Series & `GTX 16xx` Turing (`sm_75`  --  `RTX 2060..2080 Ti`, `T4`, `GTX 1660`)**:
   - **Overflow-Guarded `FP16` (`m16n8k8`) & `INT8` (`m8n8k16`) Tensor-Core DiT Path**: Keep `RMSNorm`, `AdaLN`, and residual streams in `FP32` with dynamic pre-MMA range scaling (`0` `65,504` `NaN` overflows on `BF16`-trained `Flux`/`Wan`/`LTX`/`H3`!) + Turing `64 KB`-SMEM register-staged FlashAttention & `Spark-Attn` (with `FP16x2` + `__dp4a` fallback on Tensor-Core-less `GTX 16xx`).
4. **10-Series Pascal (`sm_61`  --  `GTX 1060..1080 Ti`)**:
   - **`4x`-Rate `__dp4a` (`45.2 TOPS`) `INT8`/`GGUF` GEMM/Conv/Attention** + **`FP16-Storage / FP32-FMA` Online Tiled SIMT FlashAttention** (`O(S)` memory, avoiding Pascal's `1:64` `half2` throttle trap and PyTorch's `O(S^2)` `sdp_math` OOMs) + `SlabArena` sub-allocator fallback when WDDM VMM is unavailable.

### B.3 Cloud & Datacenter CUDA SOTA Kernels (`A100`, `H100/H200`, `B200/GB200`)
1. **`A100` (`sm_80`  --  `40 GB / 80 GB` SXM/PCIe)**:
   - Dedicated **`164 KB`-SMEM 4-Stage `128x128` `cp.async` `BF16` FMHA** (`312 TFLOPS` un-throttled `FP32`-accum) + `624 TOPS` `INT8` `Sage`/`Spark-Attn` + `128x256x64` large-SMEM CUTLASS `INT8`/`W4A8` + zero-buffer register `FP8 -> BF16` dequant + 4-8 GPU NVSwitch `Ulysses`/`Window`/`TP` scaling.
2. **`H100 / H200` (`sm_90a`)**:
   - Asynchronous **`wgmma.mma_async` + TMA Warp-Specialized Ping-Pong FlashAttention-3** (`BF16`, `FP8`, & `Spark-Attn`) + CUTLASS 3.x `sm_90a` cooperative `FP8`/`W4A8` GEMMs.
3. **`B200 / GB200` (`sm_100a` / `sm_100f`)**:
   - 5th-gen **`tcgen05.mma` + `TMEM` + 2-CTA Cluster FlashAttention-4** (`BF16`, `FP8`, `NVFP4`, & `Spark-Attn`) + `tcgen05` CUTLASS 4.x `NVFP4`/`MXFP8` GEMMs.

---

## 3. Track C (Optional CI Polish)  --  Windows Warm Link Cache & Conditional Cold-Build Sharding

1. **Skip 7-Minute Windows CUDA Installer on Warm Model-Only PRs**:
   - Cache the ~40 MB `CUDA\v13.0\lib\x64` import-lib directory (`cudart_static.lib`, `cuda.lib`, `cublas.lib`, `cublasLt.lib`) alongside `.cuda-obj-cache/windows-x64`. When `.cuda-obj-cache/windows-x64` hits exact key (`steps.win-cuda-cache.outputs.cache-matched-key == cache-primary-key`), skip downloading/running `cuda_13.0.0_windows_network.exe` completely -- cutting warm Windows PR builds from `~11m 50s` down to **`~4m`**.
2. **Conditional 4-Way Windows `.obj` Sharding on Cold Cache Misses**:
   - Run a 4-way weight-balanced Windows compile matrix (`Shard 0`: `sage3_nvfp4`, `Shard 1`: `ck_cutlass_int8`, `Shard 2`: `ck_sage_launcher`, `Shard 3`: `fa2_fwd_hdim128` + `ck_int8_linear`, plus 7 fast TUs each) **only** when the primary Windows CUDA object cache key misses (`0` extra jobs on warm PRs -> `6` jobs total; `9` peak concurrent jobs on cold rebuilds -> **`~28m` cold wall time instead of `85m`**).

---

## 4. Track D  --  Zero-Overhead Declarative Block-Graph Builder (Custom Models in Node Packs Without Compiling Rust)

Allows internal and 3rd-party Python node packs to define brand-new transformer / conv / autoencoder architectures in ~100 lines of Python and execute them natively on `dinkster-runtime` across **all 6 backends (`CUDA`, `ROCm`, `XPU`, `Metal`, `Vulkan`, `CPU`)** at ~99-100% of hand-written Rust speed:

1. **Coarse Macro-Op IR (`crates/dinkster-nn/src/block_graph.rs`)**:
   - Python sends a declarative JSON / binary topology spec **once at load time** (`dk_block_graph_compile` over `dinkster-ffi` or `DKSV`), mapping `.safetensors` / `.gguf` key patterns onto `dinkster-nn` macro-ops (`LinearExec` with automatic `BF16`/`FP8`/`MXFP8`/`NVFP4`/`GGUF`/`INT8` + runtime `AdapterHook` LoRA sites, `FusedQkvRmsRope` with parameterized N-D RoPE axis splits, `Attention` routed through `AttentionPrecisionPolicy`, `AdaLnModulate`, `GatedResidual`, `RmsNorm`/`LayerNorm`/`GroupNorm`, `CausalConv3d`/`Conv2d`, `PatchifyNd`/`UnpatchifyNd`).
2. **Static Liveness Buffer Packing (`ExactFootprint` + `CUgraph` Safety)**:
   - Run an interval-coloring liveness pass at graph-compile time in Rust to pack all intermediate activations into fixed, non-overlapping byte offsets inside **one** `VmmAllocation` scratch arena -- matching hand-written Rust activation VRAM and guaranteeing fixed device pointers so step 0 captures cleanly into `CUgraph` / `hipGraph` / Level Zero command lists / `VkCommandBuffer` / `DkMtlGraph` (zero per-step interpreter overhead; graceful fallback to eager `KernelVtable` dispatch only for data-dependent dynamic-shape subgraphs).
3. **Single-Pass Fused Pointwise Expression Kernel ("Glue" Math Without Bandwidth Penalty)**:
   - Add one universal register-machine pointwise kernel (`dk_fused_pointwise_bytecode`, taking a compact <=64-byte op array in constant/param memory: `Load`, `Affine`, `Mul`, `Div`, `Tanh`, `SiLU`, `GELU`, `SoftCap`, `Clamp`, `AddResidual`, `CastStore`) implemented once in CUDA, HIP, OpenCL (`xpu`), Metal, Vulkan SPIR-V, and SIMD CPU so novel paper-specific gating/modulation formulas fuse into **1 VRAM roundtrip** without custom shader/CUDA code.

