# Master Implementation Specification: Unified Python+Rust Memory Governance, `dinkster-inference` Offloading, CPU Backend, Cross-Gen CUDA SOTA Kernels, & Declarative Block-Graph Builder

- **Repository**: `/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime`
- **Green `origin/main` Baseline**: `c68b2a657274780c7d32355a020299603daf4a91` (`6/6` Build Matrix green + `3/3` CI green)
- **In-Repo Backup Copy**: `origin/roadmap-next-session` -> `docs/remaining_execution_roadmap.md`
- **Vtable Architecture Doc**: [docs/backend_vtable_architecture.md](file:///mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime/docs/backend_vtable_architecture.md)

---

## 0. Non-Negotiable Guardrails & Anti-Shortcut Rules (Read Before Editing Any File)

> [!CAUTION]
> **Every shortcut below caused real breakages in earlier PRs and is strictly forbidden:**
> 1. **NEVER hijack crate-root symbols or shadow `cpu_stubs::*`**:
>    - All backends (`cuda`, `rocm`, `xpu`, `metal`, `vulkan`, and the new `cpu` backend) MUST coexist in a single `--all-features` binary via `HalDriverVtable` ([crates/dinkster-hal/src/vtable.rs](file:///mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime/crates/dinkster-hal/src/vtable.rs)) and `KernelVtable` ([crates/dinkster-kernels/src/vtable.rs](file:///mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime/crates/dinkster-kernels/src/vtable.rs)).
>    - Never add `#[cfg(feature = "...")] pub use my_backend::*;` in `dinkster-hal/src/lib.rs` or `dinkster-kernels/src/lib.rs`.
>    - Never use `#[path = "../dinkster-hal/..."]` across Cargo crate roots.
>    - If adding a C/ObjC/HIP entry point, add its `#define` to `dk_hal_metal_prefix.h`, `dk_metal_kernel_prefix.h`, or `dk_rocm_kernel_prefix.h` so C symbols never collide when static archives link together.
> 2. **NEVER use process-global mutable pointers for per-device or per-thread state**:
>    - Workspaces, stream bindings, and TLB/allocator locks must be `_Thread_local` / `thread_local!` or keyed per device/context--never a bare `static mut` or single global `Mutex` shared across GPUs or concurrent workflows.
> 3. **NEVER allocate unsplit multi-GiB arenas without respecting `backend.max_single_alloc_bytes()`**:
>    - Vulkan (`maxStorageBufferRange` / `maxBufferSize`, often `1-4 GiB`), Intel XPU (`max_mem_alloc_size`, often `4 GiB`), and Apple Metal (`maxBufferLength`) reject single allocations above device limits. Always chunk arenas with `plan_arena_chunks(..., backend.max_single_alloc_bytes())` (`VarArena` / `BlockStreamer::alloc_chunked_uniform_arena`).
> 4. **NEVER duplicate weights in RAM on Unified-Memory (`UMA`) devices**:
>    - When `backend.capabilities().is_unified_memory` (or `memory_telemetry().is_integrated`) is `true` (Apple Silicon Metal, AMD APU, Intel iGPU, NVIDIA DGX Spark / RTX Spark, and `BackendKind::Cpu`), device memory and system DRAM are the **same physical RAM**. Parking/resuming must unmap/allocate incrementally per chunk (`<= 2 GiB`) rather than holding `2x` copies simultaneously.
> 5. **NEVER add `pyo3` or `libpython` link dependencies to `dinkster-ffi`**:
>    - `libdinkster_ffi` (`.so` / `.dll` / `.dylib`) is a pure C-ABI `cdylib` loaded via `ctypes` so **one** binary works across Python 3.10, 3.11, 3.12, 3.13, and 3.14 without rebuilding per Python minor version. Construct `PyCapsule("dltensor")` on the Python side via `ctypes.pythonapi.PyCapsule_New` around a raw `DLManagedTensor*` pointer returned by `dinkster-ffi`!
> 6. **Workspace & Hygiene Rules**:
>    - On `RipperPC`, NEVER touch `gpu0` directly; wrap all local GPU runs in `/home/kosin/comfy-vibe-station/tools/gpu-claim run --thread <id> --purpose "..." -- <cmd>`.
>    - Export `CARGO_HOME=/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/cargo`, `RUSTUP_HOME=/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/rustup`, `TMPDIR=/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/tmp`, `RUSTFLAGS="-D warnings"`.
>    - Enforce `100%` pure ASCII (`< 0x80`), zero forbidden old product names, timeless source comments (no `Phase X` / `Track Y` / `TODO` in `.rs`/`.cu`/`.metal`/`.cl`), and verify `RUSTFLAGS="-D warnings" cargo check --workspace --tests --all-features` before every push.

---

## 1. Already Completed on `main` (`c68b2a657274780c7d32355a020299603daf4a91` -- Do Not Redo)

- **All Wave 1-5 Model Families & Media Pipelines** (`crates/dinkster-models/src/`): `Flux.1`/`Flux.2`/`Kontext`, `SD1.5`/`SDXL`/`SD3.5`, `HiDream-I1`, `Stable Cascade`/`AuraFlow`/`Sana`/`GLIGEN`/`PhotoMaker`, `MiniMax-H3 AV`, `LTX-2.5` DiT + pure-Rust Video/Audio VAE + vocoder + `2x` latent upscaler (`ltx_media.rs`), `Wan 2.1/2.2/VACE/FunControl/Move/Sound` (`wan.rs`, `wan_ext.rs`), `HunyuanVideo + FramePack` / `Cosmos` / `Mochi-1` / `CogVideoX` (`video_backbones_ext.rs`, `video_vae_ext.rs`), `ACE-Step` / `Stable Audio` / `MMAudio` (`audio_music.rs`), `TRELLIS` / `Hunyuan3D-2.1` / `TripoSplat` (`three_d.rs`), `DepthAnything` / `SAM3` / `MoGe` / `RT-DETR` / `BiRefNet` (`vision_preprocessors.rs`), `ESRGAN` / `SwinIR` / `SeedVR2` (`upscale.rs`), `< 0.8 ms` `TAE*` (`tae.rs`), N-D feathered tiled VAE (`tiled_nd.rs`), default `"comfy_cpu_torch"` seed RNG (`torch_cpu_rng.rs`), `< 35 ms` LoRA hot-swap, and `DKSV` version handshake.
- **Runtime `HalDriverVtable` + `KernelVtable` De-Hijacking, Build Caching, & Backend Smell Fixes**: All 6 stages complete and `6/6` Build Matrix green on `main`.

---

## 2. Track A -- Unified Python + Rust Memory Governance, `dinkster-inference` Offloading (`Track A.6`), & Native `BackendKind::Cpu`

### A.1 Shared Cross-Process Memory Ledger (`crates/dinkster-hal/src/ledger.rs`)
1. **Exact Binary Layout (`4096` bytes, single OS page, zero dynamic allocation)**:
   ```rust
   pub const DK_LEDGER_MAGIC: u64 = 0x444b_4d45_4d4c_4447; // "DKMEMLDG"
   pub const DK_LEDGER_VERSION: u32 = 1;
   pub const DK_MAX_LEDGER_DEVICES: usize = 16;

   #[repr(C, align(64))]
   pub struct DkUnifiedMemoryLedger {
       pub magic: u64,
       pub version: u32,
       pub _pad0: u32,
       pub reclaim_epoch: AtomicU64,
       pub host_pinned_rust_bytes: AtomicU64,
       pub host_pinned_ext_bytes: AtomicU64,      // PyTorch CachingHostAllocator + ORT pinned
       pub host_parked_rust_bytes: AtomicU64,     // BlockStreamer / ParkableStage RAM mirrors
       pub host_model_ext_bytes: AtomicU64,       // Python CPU-resident ModelPatcher weights
       pub dev_vram_rust_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],
       pub dev_vram_ext_alloc_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],
       pub dev_vram_ext_reserved_bytes: [AtomicU64; DK_MAX_LEDGER_DEVICES],
   }
   ```
2. **Backing Store**:
   - Default to a process-global `static LOCAL_LEDGER: DkUnifiedMemoryLedger`.
   - When `DK_MEMORY_LEDGER_SHM` is set (e.g., `/dk_mem_<instance_id>` on Linux/macOS via `shm_open` + `mmap`, or `Local\dk_mem_<instance_id>` on Windows via `CreateFileMappingW(INVALID_HANDLE_VALUE, ..., PAGE_READWRITE, 0, 4096, name)` + `MapViewOfFile`), atomically swap `ACTIVE_LEDGER_PTR: AtomicPtr<DkUnifiedMemoryLedger>` to the shared page so `dinkster-cli serve` and all `dinkster-workers` subprocesses read/write the exact same counters in `O(1)` (~2 ns).
3. **WDDM Pinned-Aperture Unification**:
   - In CUDA (`cuda/hal.cu`), ROCm (`src/rocm/hal.rs`), XPU (`src/xpu/device.rs`), and Vulkan (`src/vulkan/context.rs`), update the pinned quota check from `rust_pinned + req > quota` to:
     `rust_pinned + ledger.host_pinned_ext_bytes + req > quota`, **and** on Windows WDDM also refuse pinning (`return -106`, falling back cleanly to pageable/staged ring DMA) if live OS `QueryVideoMemoryInfo(DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL).CurrentUsage + req > (NonLocal.Budget * 85) / 100`.

### A.2 Bidirectional Reclaim Handshake (`crates/dinkster-hal/src/ledger.rs` + `crates/dinkster-ffi/src/lib.rs`)
1. **Exact C-ABI Entry Points in `dinkster-ffi`**:
   ```rust
   pub type DkExternalReclaimFn = unsafe extern "C" fn(
       user_ctx: *mut c_void,
       device_ordinal: i32,
       need_vram_bytes: usize,
       need_ram_bytes: usize,
       trim_pinned: i32,
   ) -> usize; // returns approximate bytes freed

   pub unsafe extern "C" fn dk_ledger_attach_shm(shm_name: *const c_char) -> i32;
   pub unsafe extern "C" fn dk_ledger_report_external(
       device_ordinal: i32,
       vram_alloc: usize,
       vram_reserved: usize,
       host_pinned: usize,
       host_models: usize,
   );
   pub unsafe extern "C" fn dk_register_external_memory_reclaimer(
       cb: Option<DkExternalReclaimFn>,
       user_ctx: *mut c_void,
   );
   pub unsafe extern "C" fn dk_reclaim_for_external(
       backend: *mut DkBackendHandle,
       need_vram_bytes: usize,
       need_ram_bytes: usize,
       out_freed_vram: *mut usize,
       out_freed_ram: *mut usize,
   ) -> i32;
   ```
2. **CRITICAL Deadlock & Re-Entrancy Rule**:
   - **Never invoke `DkExternalReclaimFn` while holding a HAL internal mutex** (`c.acct`, `g_alloc_lock`, `BlockStreamer` lock, or `VramOrchestrator` lock)! Release the Rust lock, check a `thread_local! { static IN_RECLAIM: Cell<bool> }` guard (if already `true`, return `0` immediately to prevent `Rust -> Python -> Rust` infinite recursion!), invoke `cb(...)`, and retry the allocation once.
3. **Exact Python Reclaimer Sequence (`python/dinkster_runtime/patcher.py`)**:
   1. Offload idle `dinkster_inference.model_management.current_loaded_models` entries (`currently_used == False`) to CPU.
   2. Flush device caching allocator (`torch.cuda.empty_cache()`, `torch.xpu.empty_cache()`, or `torch.mps.empty_cache()`).
   3. If `trim_pinned != 0` or on Windows (`sys.platform == "win32"`): call `getattr(torch._C, "_host_emptyCache", lambda: None)()` (**`torch.cuda.empty_cache()` does NOT free PyTorch's pinned host pool!**).
   4. If `need_ram_bytes > 0`: call `gc.collect()` and re-report updated `torch.cuda.memory_allocated()` / `memory_reserved()` via `dk_ledger_report_external`.

### A.3 Evictable Disk-Backed Host-RAM Cache (`crates/dinkster-nn/src/streamer.rs` + `orchestrator.rs`)
1. **Hard System-RAM Floor**:
   - `host_ram_safety_floor_bytes(total_ram) = std::env::var("DK_HOST_RAM_HEADROOM_MIB").ok()...unwrap_or_else(|| (total_ram / 16).clamp(4 << 30, 8 << 30))`.
2. **Clean vs. Dirty Host Mirror Provenance**:
   - Add `BlockHostBacking` to `BlockStreamer`:
     - `ResidentInRam(PinnedHostBuffer)` (fast `memcpy` / DMA reload)
     - `EvictedToDisk { reload_fn: Arc<dyn Fn(&mut [u8]) -> Result<()> + Send + Sync>, byte_len: usize }` (deterministic reload closure constructed by the model loader from `(Arc<Path>, tensor_slices, quant_packing_recipe)`, avoiding permanently open Windows `mmap` handles that block checkpoint file replacement!).
   - Note: Runtime `AdapterHook` LoRAs live in their own tiny `16-128 MiB` `AdapterHookRuntime` buffer, so base `BlockStreamer` weights remain **clean (`Evictable`)** even when LoRAs are attached or hot-swapped! Only blocks mutated destructively without a `reload_fn` are marked `NonEvictable`.
   - When `avail_host_ram < req_park_bytes + host_ram_safety_floor_bytes`: evict least-recently-used parked `BlockStreamer` host mirrors (`drop(PinnedHostBuffer)` -> `EvictedToDisk`, `0` swap/pagefile writes!) before allocating new host RAM.

### A.4 Idle GPU-Worker Subprocess Recycling
- In Dinkster's worker host manager (and `DinksterDaemonProcess` supervisor): tag any isolated Python worker subprocess that initialized a GPU context (`torch.cuda.is_initialized()`). Because `cuCtxCreate` holds `~250-400 MiB` of non-evictable VRAM until process exit, if `dk_reclaim_for_external` / `VramOrchestrator` still faces a VRAM deficit after step A.2, send a clean shutdown signal to idle (`in_flight == 0`) GPU-attached worker subprocesses so they exit and respawn lazily on next custom-node call.

### A.5 Real `BackendKind::Cpu` Multithreaded SIMD Execution Backend
1. **Enum & Backward Compatibility (`crates/dinkster-hal/src/traits.rs`)**:
   - Keep `BackendKind::CpuStub` as an alias or add `BackendKind::Cpu` (`as_str() -> "cpu"`, accepting both `"cpu"` and `"cpu_stub"` in `BackendKind::from_name`).
   - Priority order in `BackendRegistry::resolve_default_kind()`: `[Cuda, Rocm, Metal, Xpu, Vulkan, Cpu]` (so `Cpu` is automatically selected on zero-GPU machines without overriding any real GPU!).
2. **UMA Semantics (`Zero Duplicate Mirrors`)**:
   - `CPU_HAL_VTABLE.capabilities` MUST report `is_unified_memory: true`, `is_wddm: false`, `supports_vmm: false`, `supports_command_graph: false`. That makes `BlockStreamer` keep weights in a **single** 64-byte-aligned host allocation with zero `H2D`/`D2H` copies and zero duplicate `PinnedHostBuffer` mirrors!
   - Streams on `BackendKind::Cpu` are lightweight in-order task queues (or synchronous Rayon dispatches guarded by a per-stream `Mutex<()>`), and `GpuEvent` is an `Arc<(Mutex<u64>, Condvar)>` sequence counter.
3. **CPU Kernel Crate Layout (`crates/dinkster-kernels/src/cpu/`)**:
   - Add `gemm` (or `matrixmultiply` + custom `AVX2+FMA+F16C` / `NEON` / macOS `Accelerate` `cblas_sgemm` kernels) + `rayon` to `crates/dinkster-kernels/Cargo.toml`:
     - `cpu/gemm.rs`: `dk_gemm_float` (`FP32`, `FP16`, `BF16`, `BF16->FP32`), `dk_gemm_s8_s32`, `dk_gemm_fp8_bf16`, `dk_gemm_mxfp8_bf16`.
     - `cpu/attention.rs`: Cache-tiled online-softmax FlashAttention (`Br=32, Bc=64` in L1/L2 cache per Rayon thread; `O(S)` memory, zero `O(S^2)` allocation!).
     - `cpu/quant.rs`: Vectorized `FP8`, `MXFP8`, `NVFP4`, `GGUF` (`Q4_0..Q8_0, Q2_K..Q6_K, IQ4_NL, IQ4_XS`), `INT8 ConvRot`, and `W4A8` dequant + fused `M=1` GEMVs.
     - `cpu/norm_rope.rs`, `cpu/elementwise.rs`, `cpu/conv_window.rs`: All Tier-1/2 norm, 1D/2D/3D RoPE, activation (`SwiGLU`/`GeGLU`/`GELU`/`SiLU`/`Snake1D`), `im2col` Conv2D/Causal-Conv3D, and N-D window ops.
   - **Threadpool Sizing Rule**: Initialize a dedicated `rayon::ThreadPool` sized to **physical CPU cores** (capped by `DK_CPU_THREADS` / `RAYON_NUM_THREADS`) so hyperthreading contention and multi-workflow oversubscription never degrade GEMM throughput.
4. **Hybrid CPU+GPU Stage Placement (`crates/dinkster-nn/src/orchestrator.rs`)**:
   - Add `StagePlacementPolicy { Auto, GpuOnly, CpuTextEncoder, CpuTextEncoderAndVae }`: when `Auto` sees `< 8 GiB` total GPU VRAM and `> 24 GiB` free System RAM, allow `T5EncoderEngine` / `ClipTextEngine` to execute directly on `BackendKind::Cpu` so the DiT/UNet never has to evict its resident blocks between prompt changes!

### A.6 `dinkster-inference` (ComfyUI Fork) Fallback Integration & `DinksterPyTorchStreamer` (**High Priority**)
This replaces `comfy-aimdo` (`--aimdo-arm off` stays permanently **OFF**) so unported >VRAM PyTorch models inside `dinkster-inference` stream via **`dinkster-hal`** under one unified VMM + WDDM zero-spill governor.

1. **Block-Granularity Grouping (DO NOT Stream Per-`Tensor`!)**:
   - Streaming individual weights (e.g. `q_proj.weight`, `q_proj.bias`, `norm.weight` separately) causes 40+ tiny PCIe DMAs and 40+ `GpuEvent` synchronizations per transformer block.
   - Instead, `DinksterPyTorchStreamer` groups parameters by **module block** (`blocks.0`, `blocks.1`, ..., `input_blocks.0`, etc., ~`32-512 MiB` per group):
     - Each group `g` packs all its parameter tensors at 256-byte-aligned sub-offsets `[off_0, off_1, ...]` inside **one** `PinnedHostBuffer` (with optional `EvictedToDisk` reload from A.3).
     - As many whole groups `0..num_resident` as fit inside `backend.free_hardware_vram_bytes() - activation_headroom` are allocated in permanent `dinkster-hal` `VmmAllocation` chunks (`0` PCIe traffic during forward!).
     - Only the overflow groups `num_resident..num_groups` stream through a **3-slot `VmmAllocation` ring** (`slot_bytes = max_{g >= num_resident} group_aligned_bytes(g)`).
2. **Exact C `DLPack` ABI & `PyCapsule` Ownership Contract (Critical Bug-Prevention Spec)**:
   - Define standard C `DLPack` structs in `crates/dinkster-ffi/src/dlpack.rs` (zero external crate needed):
     ```rust
     #[repr(C)]
     pub enum DLDeviceType { kDLCPU = 1, kDLCUDA = 2, kDLVulkan = 7, kDLMetal = 8, kDLROCM = 10, kDLOneAPI = 14 }
     #[repr(C)]
     pub struct DLDevice { pub device_type: DLDeviceType, pub device_id: i32 }
     #[repr(C)]
     pub struct DLDataType { pub code: u8, pub bits: u8, pub lanes: u16 } // code: Int=0, UInt=1, Float=2, Bfloat=4
     #[repr(C)]
     pub struct DLTensor {
         pub data: *mut c_void,        // VMM slot base_ptr + param.sub_offset
         pub device: DLDevice,
         pub ndim: i32,
         pub dtype: DLDataType,
         pub shape: *mut i64,          // owned by DlPackTensorBox
         pub strides: *mut i64,        // contiguous row-major strides owned by DlPackTensorBox
         pub byte_offset: u64,         // 0 (already baked into `data`, 256B aligned)
     }
     #[repr(C)]
     pub struct DLManagedTensor {
         pub dl_tensor: DLTensor,
         pub manager_ctx: *mut c_void, // Box::into_raw(Box<DlPackTensorBox>)
         pub deleter: Option<unsafe extern "C" fn(*mut DLManagedTensor)>,
     }
     ```
   - **CRITICAL `PyCapsule` & Deleter Lifetime Rule**:
     - When Python wraps `*mut DLManagedTensor` via `ctypes.pythonapi.PyCapsule_New(ptr, b"dltensor", _capsule_destructor)` and calls `torch.utils.dlpack.from_dlpack(capsule)`, PyTorch renames the capsule in-place from `"dltensor"` to `"used_dltensor"` and takes ownership of calling `DLManagedTensor.deleter(ptr)` when the `torch.Tensor` dies.
     - Therefore:
       1. `_capsule_destructor` in Python MUST check `PyCapsule_GetName(cap) == b"dltensor"` and call `dk_dlpack_free_unconsumed(ptr)` **only** if `from_dlpack` threw before consuming it (never double-free a `"used_dltensor"`!).
       2. `DLManagedTensor.deleter` frees **only** the `Box<DlPackTensorBox>` metadata (`shape`/`strides` Vec), **NEVER** the ring's `VmmAllocation`!
       3. Before `forward_post_hook` calls `dk_pytorch_streamer_release_group`, Python MUST assign `module._dk_live_views.clear()` (and must NOT attach streamed weight `Tensor`s to autograd graphs -- run under `torch.inference_mode()` / `.detach()`!) so no lingering reference reads the ring slot after `compute_done[slot]` is recorded!
3. **Exact Two-Way Hardware `GpuEvent` Ring Synchronization (Zero CPU Blocking)**:
   - Each ring slot `s in 0..3` owns `dma_done[s]: GpuEvent`, `compute_done[s]: GpuEvent`, `dma_armed[s]: bool`, `compute_armed[s]: bool`.
   - **`prefetch_group(g)`** (for `g >= num_resident`, mapped to `s = (g - num_resident) % 3`):
     1. If `compute_armed[s]` is `true`: `compute_done[s].wait_on(backend.dma_stream())` (GPU-side wait only; CPU does NOT block!).
     2. Queue `dk_memcpy_h2d_async(ring_vmm[s], host_group[g], group_len, backend.dma_stream())`.
     3. `dma_done[s].record(backend.dma_stream())`; `dma_armed[s] = true`.
   - **`acquire_group(g, py_cuda_stream_raw)`** (called in `module.register_forward_pre_hook`):
     1. If `g < num_resident`: return `DLManagedTensor*` array pointing straight into permanent VMM (`0` event ops).
     2. Else (`s = (g - num_resident) % 3`): if not yet prefetched, call `prefetch_group(g)`; then `dma_done[s].wait_on(py_cuda_stream_raw)` so PyTorch's stream waits on the DMA engine, kick off `prefetch_group(g + 1)` (and `g + 2` on `g == num_resident`), bind temporary `torch.nn.Parameter` / buffer `.data` views via `torch.from_dlpack`, and return.
   - **`release_group(g, py_cuda_stream_raw)`** (called in `module.register_forward_hook` post-hook):
     1. Replace streamed module parameter `.data` references with tiny `0`-byte `meta`/empty placeholders and clear temporary views.
     2. `compute_done[s].record(py_cuda_stream_raw)`; `compute_armed[s] = true`.
   - **CUDA Graph Guard**: In `acquire_group`, check `torch.cuda.is_current_stream_capturing()` -- ring slot reuse across 3+ streamed groups is incompatible with PyTorch `CUDAGraph` capture (weights at the same VMM address change mid-graph unless all groups are resident); if `num_resident < num_groups`, automatically disable PyTorch graph capture for that fallback model.
4. **`dinkster_inference.model_management` & Zero-Copy Tensor Handoff**:
   - Hook `model_management.get_free_memory(dev)` -> `dk_backend_free_hw_bytes` and `model_management.free_memory(bytes, dev)` -> `dk_reclaim_for_external` + `DinksterPyTorchStreamer.park_all()` so Rust engines and PyTorch fallback models share one unified eviction queue.
   - Add `dk_tensor_export_dlpack` / `dk_tensor_import_dlpack` (with `GpuEvent` stream handoff) for in-process `Rust <-> dinkster-inference` GPU tensor exchange, and use POSIX/Win32 shared-memory `WireTensor` (`BF16`/`FP16`/`UINT8` frames supported alongside `FP32`) across `dinkster-workers` subprocesses so 1080p video clips never incur 3+ GB `FP32` `numpy` copies.
   - Guard all `dinkster-inference` Python fallback runs behind a per-worker-process lock so ComfyUI global monkey-patches (`F.scaled_dot_product_attention`, `comfy.ops`, global RNG) never race concurrent Rust workflows.
5. **Track A Verification Gate**:
   - Integration test running a 16-block PyTorch `nn.Module` wrapped in `DinksterPyTorchStreamer` (`--aimdo-arm off`, budget forcing `6` resident blocks + `10` streamed blocks) back-to-back and interleaved with a Rust `FluxEngine` / `ConvUNetEngine` on the same GPU: assert max abs diff `== 0.0` vs. full-VRAM PyTorch, `0` bytes of `torch.cuda.memory_allocated()` weight growth across 10 steps, and `wddm_spill_bytes == 0`.

---

## 3. Track B -- Cross-Generation Consumer (`40 -> 10` Series) & Datacenter (`A100 / H100 / B200`) CUDA SOTA Kernels & Zero-Toolkit Packaging

### B.1 Zero-External-Toolkit Binary Scalability (`sm_61` -> `sm_121`, Driver `525+` -> `617+`)
1. **CRITICAL `nvcc` 13.x vs. 12.9 Architecture Rule (Do Not Break `build.rs`!)**:
   - **CUDA 13.x `nvcc` removed `sm_61` (Pascal) and `sm_70` (Volta) codegen** (`nvcc 13.0+` errors out if passed `-gencode arch=compute_61,code=sm_61`, and only supports `sm_75+`!).
   - Therefore:
     - Primary `CUDA 13.2` build (`build.rs` when `nvcc_major >= 13`) targets `sm_75, sm_80, sm_86, sm_89, sm_90a, sm_100f, sm_120f` + PTX `compute_120` (`--compress-mode=size`), respecting `TuFatbinScope`:
       - `General` (`sm_75+`), `HopperPlus` (`fa_tma_ws.cu`: `sm_90a, sm_100f, sm_120f`), `BlackwellFp4` (`sage3_nvfp4.cu`: `sm_100f, sm_120a/sm_120f`).
     - Pascal `sm_61` (`GTX 1060..1080 Ti`) + Volta `sm_70` (`V100`) are compiled by `CUDA 12.9` (`build-linux-docker.sh --cuda 12-9` / `cu129` leg) either as a standalone `cu129` binary profile (for legacy Driver `525-579` machines) **or** into an embedded compressed `.fatbin` blob loaded via `cuModuleLoadData` when `CUDA 13` binary detects `device_arch < 75` on Driver `580+`!
2. **Zero Host `libcublasLt` Toolkit Dependency on Linux & Windows**:
   - Windows already dynamically binds `nvcuda.dll` and `cublasLt64_13.dll`/`12.dll` (`crates/dinkster-hal/cuda/win_dyn_cuda.h`) with `cudart_static.lib`.
   - Mirror that exact zero-toolkit guarantee on **Linux**: either statically link `libcublasLt_static.a + libculibos.a` inside `scripts/build-linux-docker.sh` **or** dynamically `dlopen` `libcublasLt.so.{13,12}` searching `$DK_CUBLASLT_LIB`, `$ORIGIN`, `$ORIGIN/../nvidia/cu13/lib`, `$ORIGIN/../nvidia/cublas/lib`, and system paths--verifying via `readelf -d target/release/dinkster-cli` in CI that **no `DT_NEEDED` entry** references `libcudart.so*` or `libcublas*.so*`!

### B.2 Consumer Cross-Generation CUDA SOTA Kernels (`40-Series -> 10-Series`)
1. **40-Series Ada (`sm_89` -- `RTX 4060..4090`, `L40S`)**:
   - **Exact PTX Instruction**: `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` for `P @ V` in `SageAttention2++` and `Spark-Attn` (GeForce Ada throttles `.f32`-accumulated FP8 MMA by `2x`, whereas `.f16`-accumulated runs at full **`660 TFLOPS`** on 4090!).
   - **Mandatory `FP16` Accumulator Overflow Guard**: Because unnormalized online-softmax numerator `O_tile` can exceed `65504` if `exp2(s - m)` wasn't pre-normalized or if `V` has outliers, clamp/scale `V` per channel (`V_quant_fp8` with per-head/per-channel `FP32` scale applied **after** converting the tile's `f16` MMA output to `FP32` registers for online-softmax `alpha` rescaling!), keeping the running cross-tile `O_acc` in **`FP32` registers**!
   - Add `sm_89` CUTLASS `FP8 x FP8` + `SVD32` / `W4A8` GEMMs and `72 MB` L2 `cudaAccessPropertyPersisting` window for hoisted `K_ctx / V_ctx`.
2. **30-Series Ampere (`sm_86` -- `RTX 3060..3090 Ti`)**:
   - **`INT8 QK^T` (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, `284 TOPS`) + `f16`-Accumulated `FP16 PV` (`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16`, `142 TFLOPS`)** with `FP32` cross-tile rescaling (`4x` / `2x` GeForce `sm_86`'s throttled `71 TFLOPS` `BF16`!), plus `99 KB`-SMEM (`cudaFuncAttributeMaxDynamicSharedMemorySize = 101376`, **never** `> 101376` on `sm_86`--`sm_80` has `164 KB`, `sm_86` has only `100 KB`!) 3-stage `cp.async` `BF16` FA2.
   - **Zero-Buffer In-Register `FP8 E4M3 -> BF16/FP16` Dequant**: Unpack `uint32_t` (4x `e4m3`) to `2x __nv_bfloat162` / `2x __half2` inside the GEMM `cp.async` -> register fragment prologue using fast bitwise shift + `lop3` + bias multiply (`0` bytes temporary VRAM).
3. **20-Series & `GTX 16xx` Turing (`sm_75` -- `RTX 2060..2080 Ti`, `T4`, `GTX 1660`)**:
   - **CRITICAL Hardware Limits on `sm_75`**: (a) **No `BF16` Tensor-Core MMA** (only `FP16` `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` and `INT8` `m8n8k16`), (b) **No `cp.async`** (must stage global -> registers -> shared memory synchronously), (c) **Max `64 KB` dynamic shared memory** per SM, and (d) **`GTX 1650/1660` (`TU116/TU117`) are `sm_75` chips whose FP16 MMA runs on emulated FMA units** (still valid ISA, and `__dp4a` `INT8` + `half2` run natively!).
   - **Overflow-Safe `BF16`-Checkpoint Execution on Turing**: Keep residual stream, `RMSNorm`, and `AdaLN` modulation in `FP32`/`BF16`, and apply **per-row power-of-two exponent scaling** (`shift = clamp(13 - (max_exp - 127), -126, 126)`, proven in `hal_kernels.metal`) when converting `BF16` tiles into `FP16` Tensor-Core MMA fragments so `Flux` / `Wan` / `LTX` / `H3` activations (`1e5+`) never overflow `65504` to `NaN`!
4. **10-Series Pascal (`sm_61` -- `GTX 1060..1080 Ti`)**:
   - **CRITICAL Pascal `half2` Trap**: `GP102 / GP104 / GP106` (`GTX 1060/1070/1080/1080 Ti`, unlike datacenter `GP100` `sm_60`) have **`1:64` throttled `FP16` (`~0.17 TFLOPS`)**--running `half2` FMA on a 1080 Ti is **64x slower** than `FP32` (`11.3 TFLOPS`)!
   - Always store weights/KV in `FP16`/`BF16`/`INT8`/`GGUF` to save VRAM, convert in registers to **`FP32` FMA** (for dense/attention) or **`4x`-rate `__dp4a` (`45.2 TOPS`) `INT8`** (for `INT8`/`GGUF Q8` GEMM & `QK^T`!), and add a `SlabArena` sub-allocator fallback in `cuda/hal.cu` when `cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)` returns `0` on older Pascal WDDM drivers.

### B.3 Cloud & Datacenter CUDA SOTA Kernels (`A100`, `H100/H200`, `B200/GB200`)
1. **`A100` (`sm_80` -- `164 KB` SMEM/SM, un-throttled `312 TFLOPS` `BF16` + `624 TOPS` `INT8`)**:
   - Dispatch `160 KB`-SMEM 4-stage `128x128` `cp.async` `BF16` FMHA & `INT8` `Sage`/`Spark-Attn` specifically when `sm_arch == 80` (do NOT launch `> 99 KB` SMEM kernels on `sm_86`/`sm_89`!), plus `128x256x64` large-tile CUTLASS `INT8`/`W4A8` and 4-8 GPU NVSwitch `Ulysses`/`Window`/`TP` collectives.
2. **`H100 / H200` (`sm_90a` -- `228 KB` SMEM/SM, TMA + `wgmma.mma_async`)**:
   - **Important `sm_90` vs `sm_90a` Rule**: `wgmma.mma_async` requires compiling that TU (`fa_tma_ws.cu` / `hopper_gemm.cu`) with **`code=sm_90a`** (arch-accelerated), NOT plain `sm_90`! Keep general TUs on `sm_90` and Hopper-WGMMA TUs on `sm_90a` in `build.rs` `TuFatbinScope::HopperPlus`.
   - Implement warp-specialized Producer (TMA) / 2x Consumer (`wgmma`) Ping-Pong FlashAttention-3 (`BF16`, `FP8`, `Spark-Attn`) + CUTLASS 3.x cooperative `FP8`/`W4A8` GEMMs.
3. **`B200 / GB200` (`sm_100a` / `sm_100f` -- `tcgen05.mma` + `TMEM` + 2-CTA Cluster)**:
   - Note: Consumer Blackwell `RTX 5090` (`sm_120`) uses `mma.sync` (no `tcgen05` / `TMEM`), whereas Datacenter Blackwell `B200 / GB200` (`sm_100a`) uses `tcgen05.mma` + Tensor Memory (`TMEM`)! Guard `tcgen05` kernels strictly under `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000)` (`sm_100a`), keeping `sm_120a` on its existing `mma.sync.aligned.block_scale` path.

---

## 4. Track C (Optional CI Speedup) -- Windows Warm Link Cache & Conditional Cold-Build Sharding

1. **Cache `CUDA\v13.0\lib\x64` Import `.lib`s (`40 MB`) in `.github/workflows/build.yml`**:
   - Stage `cudart_static.lib`, `cuda.lib`, `cublas.lib`, `cublasLt.lib` into `.cuda-obj-cache/windows-x64/lib/` during cold builds and pass `LIB="$PWD\.cuda-obj-cache\windows-x64\lib;$env:LIB"`. When `steps.win-cuda-cache.outputs.cache-matched-key == steps.win-cuda-cache.outputs.cache-primary-key`, **skip downloading/running `cuda_13.0.0_windows_network.exe`** (`11m 50s -> ~4m` on warm Windows PRs!).
2. **Conditional 4-Way Weight-Balanced Windows `.obj` Shards (`DK_CUDA_TU_SHARD="idx/total"`)**:
   - Add optional `DK_CUDA_TU_SHARD="i/4"` filtering in `crates/dinkster-kernels/build.rs` (assigning TUs round-robin after sorting descending by historical compile weight: `0: sage3_nvfp4`, `1: ck_cutlass_int8`, `2: ck_sage_launcher`, `3: fa2_fwd_hdim128`, ...). Run the 4 Windows shard jobs in `build.yml` **only** when a 15-second cache-probe job reports a primary key miss (`0` extra jobs when warm; `9` peak concurrent jobs & **`~28m` wall time** vs `85m` when cold).

---

## 5. Track D -- Zero-Overhead Declarative Block-Graph Builder (`crates/dinkster-nn/src/block_graph.rs`)

Enables Python node packs (`python/dinkster_runtime/block_graph.py`) to define brand-new transformer / conv / VAE architectures without compiling Rust, running across **all 6 backends (`CUDA`, `ROCm`, `XPU`, `Metal`, `Vulkan`, `CPU`)**:

1. **Graph Structure (`PreStem -> BlockGroup[0..G] (streamed via BlockStreamer) -> PostHead`)**:
   - Separate the spec into:
     - `stem_ops: Vec<MacroOp>` (permanently resident small patchify / time-embed MLPs),
     - `block_groups: Vec<RepeatedBlockSpec>` (each block `0..num_layers` binds `.safetensors` key templates like `"blocks.{i}.attn.qkv.weight"` directly into **`BlockStreamer::build_streaming_with_caps`** so 30+ GB Python-defined models stream zero-spill automatically!),
     - `head_ops: Vec<MacroOp>` (resident final norm + unpatchify projection).
2. **Exact `MacroOp` Set**:
   - `Linear { in_id, out_id, weight_slot, bias_slot, lora_site_id, act_epilogue, residual_id }` -> calls `LinearExec` (automatic `BF16`/`FP8`/`MXFP8`/`NVFP4`/`GGUF`/`INT8` + scheduled `AdapterHook` LoRA!).
   - `RmsNorm` / `LayerNorm` / `GroupNorm` / `AdaLnModulate { x_id, scale_shift_gate_id, ... }` / `GatedResidual`.
   - `QkRmsRope { q_id, k_id, rope_axes: SmallVec<[RopeAxisSpec; 4]> }` (supports 1D LLM, 2D Image, 3D Video `(t, h, w)`, split-half or interleaved `2x2`).
   - `Attention { q_id, k_id, v_id, mask_id, out_id, is_causal, scale }` -> routes through `AttentionPrecisionPolicy` (`Flash` / `cuDNN` / `Sage INT8` / `Sage3 FP4` / `SOL` / `Spark`) + `StepCacheRuntime` (`EasyCache`/`LazyCache`)!
   - `Conv2d` / `CausalConv3d` / `PatchifyNd` / `UnpatchifyNd` / `Concat` / `SplitChunk` / `TransposePermute`.
   - `FusedPointwise { inputs: [TensorId; 4], out_id, program: PointwiseProgram }`.
3. **Static Liveness Arena Allocator (`ExactFootprint` + `CUgraph` Pointer Invariance)**:
   - Compute `[first_write_op_idx, last_read_op_idx]` for every virtual `TensorId` in a shape bucket.
   - Run linear-scan interval allocation with `256`-byte alignment (`offset = align_up(offset, 256)`), reusing dead intervals greedily, and allocate **one** `VmmAllocation` of `peak_arena_bytes` per shape bucket.
   - Because every `TensorId` resolves to `arena.base_ptr() + fixed_offset`, step 0 records cleanly into `CUgraph` / `hipGraph` / Level Zero command lists / `VkCommandBuffer` / `DkMtlGraph` and replays on steps `1..N` with **zero** Rust loop overhead! (Only subgraphs containing an explicit `DynamicFilterOp` disable graph capture for that subgraph.)
4. **Universal 4-Register Stack-Machine Pointwise Kernel (`dk_fused_pointwise_bytecode`)**:
   - Pass a fixed 64-byte `#[repr(C)] struct PointwiseProgram { num_ins: u8, num_ops: u8, io_dtypes: u16, ops: [u8; 28], imm_f32: [f32; 8] }` by value in kernel constant arguments (zero device pointer indirection!).
   - Each GPU thread evaluates `ops[0..num_ops]` on a tiny **4-element `float reg[4]` register stack**:
     - Opcodes: `PushIn(0..3)`, `PushImm(0..7)`, `Add`, `Sub`, `Mul`, `Div`, `Fma`, `Neg`, `Abs`, `Max`, `Min`, `Rsqrt`, `Exp`, `Tanh`, `SiLU`, `GeluTanh`, `SoftCap` (`imm * tanh(x / imm)`), `StoreOut`.
   - Implemented once (~90 lines each) in CUDA, HIP, OpenCL (`xpu`), Metal, Vulkan SPIR-V, and SIMD CPU (`KernelVtable::dk_fused_pointwise_bytecode`), fusing any novel paper-specific gating/modulation formula into **1 memory-bandwidth pass** at `100%` SM occupancy!

---

## Track E: RDNA4 (`gfx1201` Radeon AI PRO R9700 / RX 9070 XT) & RDNA3 (`gfx11`) Native Wave32 WMMA INT8 / FP8 / Attention SOTA

> [!IMPORTANT]
> Both the **AMD Radeon AI PRO R9700 (32 GB)** and **Radeon RX 9070 XT (16 GB)** are **Navi 48 (`gfx1201`, RDNA4, wave32)**. Right now in `dinkster-runtime` (`main` + `PR #14`), `crates/dinkster-kernels/rocm/include/dk_ptx.h` emulates `mma.sync.aligned.m16n8k32.s32.s8.s8.s32` and `e4m3` in **scalar VALU + warp shuffles** (`dk_mma_m16n8k32_8bit`), `blaslt.rs` runs unfused `hipBLASLt` `R_8I -> R_32I` + a separate dequant/bias launch (and returns `-1` for `FP8` on ROCm 10.2 due to a `hipBLASLt` scalar-scale out-of-bounds read bug), and `int8_linear.cu` runs untransposed CUDA ConvRot code via HIP translation. Replacing those paths with native `gfx12` / `gfx11` wave32 WMMA unlocks massive `2x-5x` R9700 INT8 & FP8 speedups.

1. **Architecture-Split Wave32 WMMA Policy (`gfx12` Non-Duplicated Half-Wave K-Split vs `gfx11` Input-Duplicated)**:
   - **`gfx12` (`gfx1200` / `gfx1201` AI PRO R9700, plus `gfx117*`)**:
     - `v_wmma_i32_16x16x16_iu8` / `v_wmma_f32_16x16x16_fp8_fp8` split the `K=16` step across the two 16-lane half-waves: each lane holds **`8 bytes` (`v2i`)** at byte offset `8 * (lane / 16)` of row `lane % 16` (no duplicate reads across half-waves!).
     - 32-bit accumulators (`v8i` / `v8f`) assign each half-wave a **contiguous 8-row block**: `acc_row(lane, e) = e + 8 * (lane / 16)`, `acc_col(lane) = lane % 16`, with `8-byte` LDS padding (`kLdsPad = 8`) keeping all 16 rows bank-conflict-free in single `ds_load_b64` instructions.
   - **`gfx11` (`gfx1100` / `gfx1151` RDNA3 / Strix Halo)**:
     - Both half-waves duplicate the full `16-byte` (`v4i`) `K=16` row slice at `row = lane % 16`, and accumulator rows interleave across half-waves (`acc_row(lane, e) = 2 * e + (lane / 16)`). Since `gfx11` lacks native FP8 WMMA, `E4M3`/`E5M2` widens Losslessly to `BF16` before `v_wmma_f32_16x16x16_bf16`.
   - **CDNA (`gfx90a` / `gfx942` MI250/MI300, wave64)**: Dispatch MFMA (`__builtin_amdgcn_mfma_i32_16x16x32_i8` / `fp8`) or `hipBLASLt`.
2. **Resident Pre-Tiled INT8 Weights (`[N/256][K/64][256][64]`) + Runtime Shape Dispatch (Bypassing `hipBLASLt`)**:
   - Add a backend weight prepack hook in `LinearExec` (matching `BlockStreamer` load/materialize time) that swizzles resident INT8 weights in-place on ROCm `gfx12` into `[N/256][K/64][256][64]` (`N % 256 == 0, K % 128 == 0`) and writes quantized activations into `[M/128][K/128][128][128]` tiles directly inside the rowwise / ConvRot quantizer (`TILED_QOUT = true`).
   - Dispatch dynamically by runtime `(M, N, K)` and `device_wgp_count()` (no model-specific hints):
     - **`M <= 8`**: `gemv_int8_b_tiled_kernel` (`M in {1, 2, 4}` half-wave 16-lane coalesced `uint4` + `__builtin_amdgcn_sudot4` / `v_dot4_i32_iu8`).
     - **Medium `M` (`blocks <= wgps / 2` or `512 <= M < big_cut`)**: `512`-thread `gemm_int8_dual_m_tiled_kernel` (`2 x BM=128, BN=128` sharing `B` tiles across two M-tiles).
     - **Large `M` on `gfx12`**: `1024`-thread (`32` waves) `gemm_int8_big_tiled_kernel` (`BM=256, BN=256, BK=64`), double-buffered LDS with explicit `global_load_b128` + `s_wait_loadcnt` + `__builtin_amdgcn_sched_barrier(0)` software pipeline, **4-M-tile x all-N-tile supertile walk** (maximizing R9700 64 MB Infinity Cache / MALL reuse of `B`), **256-byte block-ID K-rotation (`rot`) when `!b_tiled && K % 4096 == 0`** (preventing all WGP blocks from colliding on the same L2 slice -- worth **`2x` TOPS** at `K=16384`: `61 -> 121 TOPS`), and **DPP quad-perm (`0xB1`) + `__builtin_amdgcn_perm` paired BF16 RNE epilogue stores** (`row_scale * col_scale + bias` fused in registers!).
   - **Mandatory `gfx12` Inline-Asm Hazard Guard**: Whenever `kloop` is specialized across a `if (live)` / `else` branch with inline-asm `global_load_b128` prefetch registers (`ra`, `rb`), drain pending loads *before* the branch (`asm volatile("s_wait_loadcnt 0x0" ::"v"(ra.x), ... : "memory")`) AND *after* the loop tail so LLVM register copies cannot read `ra`/`rb` before `K-block 1` global loads land!
3. **Transposed-Score RDNA4 INT8 SageAttention (`S^T = K @ Q^T`, `O^T = V^T @ P^T`)**:
   - Do **not** run CUDA's untransposed `Q @ K^T` layout through `dk_ptx.h` scalar shuffles on ROCm!
   - Evaluate `S^T = K @ Q^T` (`16` queries/wave, `64` keys/iter, LDS holding only `K` and `V`): each lane's `v8i` WMMA accumulator then owns **1 query and 8 keys**, making online base-2 softmax (`__builtin_amdgcn_exp2f` with `8.0f` exponent headroom) pure per-lane scalar math + 1 half-wave `__shfl_xor(..., 16, 32)`.
   - Even better: on **`gfx12` (AI PRO R9700)**, the `v8i -> u8` quantized `S^T` accumulator register layout **already matches the `v2i` A-operand layout of the second WMMA (`O^T = V^T @ P^T`) element-for-element**, so `P` **never touches LDS at all** (zero shared-memory round-trip for `P`!).
4. **Fused Hadamard-256 ConvRot + Transposed BF16 Quantizer (`M >= 1024`) & Fast MXFP8/NVFP4 Dequant on ROCm**:
   - For `group_size == 256` (`3` radix-4 butterfly stages), dispatch a `gfx12`-tuned `512`-thread transposed BF16 ConvRot + INT8 tiled-output quantizer for `M >= 1024, 2560 <= K <= 16384`, unifying FP32 division + RNE (`rintf`) rounding across the `M = 1024` switch so SwiGLU/GELU fused activations never drift across batch sizes.
   - Keep `MXFP8` (cuBLAS-swizzled `E8M0` scales) and `NVFP4` on fast coalesced HIP dequantize-to-BF16 kernels + native `gfx12` WMMA BF16/FP8 GEMM (never route ROCm into CUDA-only `sm_100` block-scaled GEMM paths).
