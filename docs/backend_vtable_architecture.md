# Backend Runtime Vtable Architecture & Remediation Blueprint

This document defines the multi-backend runtime dispatch architecture for `dinkster-hal`
and `dinkster-kernels` and tracks the 6-stage remediation pass on
`antigravity-dehijack-and-backend-fixes` (branched from `main` @ `8f73699`).

## Core Invariants

1. **Zero Compile-Time Symbol Hijacking**:
   - Backends (`cuda`, `rocm`, `xpu`, `metal`, `vulkan`) are additive Cargo features.
   - No backend may shadow `cpu_stubs::*` or import backend-specific `dk_cuda_*` / `dk_*`
     functions at crate root in `dinkster-hal/src/lib.rs` or `dinkster-kernels/src/lib.rs`.
   - Native C / Objective-C / HIP archives namespace their exported symbols per backend
     (`dk_metal_hal_*`, `dk_metal_k_*`, `dk_rocm_k_*`) via pre-included prefix headers so
     multiple backend static libraries link cleanly into a single binary.
   - No crate may include source files outside its own Cargo manifest root via
     `#[path = "../dinkster-hal/..."]`. Shared Level Zero / driver helpers are exported as
     proper Rust modules from `dinkster-hal`.

2. **Explicit Instance-Bound `HalDriverVtable` & Thread-Bound `KernelVtable`**:
   - Every `CudaBackend` (`pub type GpuContext = CudaBackend`) carries its true
     `BackendKind` and `&'static HalDriverVtable`.
   - Every RAII allocation/sync handle (`VmmAllocation`, `PinnedHostBuffer`,
     `MappedPortableBuffer`, `GpuEvent`, `CudaGraph`, `CudaIpcExportAllocation`,
     `CudaIpcScope`) carries the `&'static HalDriverVtable` (or `Arc<CudaBackend>`) that
     created it, so cross-thread `Drop` and async transfers always target the owning driver.
   - Opening a `CudaBackend` or calling `CudaBackend::bind_thread()` notifies
     `dinkster-kernels` via a registered thread-bind hook, caching the matching
     `&'static KernelVtable` in thread-local storage for O(1) (`~0.3 ns`) kernel dispatch.

3. **True Hardware Telemetry & Capability Reporting**:
   - `ComputeBackend::kind()`, `ComputeBackend::max_single_alloc_bytes()`,
     `DeviceBackend::capabilities()`, and `dinkster_kernels::has_cutlass_int8()` query the
     active backend's vtable rather than returning hardcoded CUDA constants.

## Stage Progress

- [ ] Stage 1: Build & CI Compilation Speedups (`build.rs` per-TU gencode pruning,
      per-subsystem header digests + cache pruning, `rocm/build_hip.rs` bounded incremental
      caching, fast CI link profile).
- [ ] Stage 2: De-Hijack `dinkster-hal` onto `HalDriverVtable` & remove cross-crate
      `#[path]` includes.
- [ ] Stage 3: De-Hijack `dinkster-kernels` onto `KernelVtable` (`--all-features`
      single-binary multi-backend compilation).
- [ ] Stage 4: Fix shared `BlockStreamer` / `minimax_h3` arena chunking + ROCm + Vulkan
      audited defects.
- [ ] Stage 5: Fix Intel XPU + Apple Metal audited defects & clean up nested workspace
      artifacts.
- [ ] Stage 6: Full multi-feature + live GPU verification, fast-forward `main`, verify
      6/6 green CI, and issue mechanical rebase instructions for paused PRs #6, #12, #14,
      #15, and #17.
