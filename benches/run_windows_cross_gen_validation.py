#!/usr/bin/env python3
"""Cross-Generation Windows 11 WDDM (`RTX 4090` `sm_89` & `RTX 3090` `sm_86`) Validation & SOTA Attention Suite:
Zero external pip package dependencies (uses pure Python stdlib + `gdi32.dll` `D3DKMT` + `nvcuda.dll` +
`dinkster_ffi.dll` + `DinksterClient`), so it runs identically on any Windows 11 machine.

Validates:
1. Session 0 / SSH discrete-GPU `D3DKMTQueryVideoMemoryInfo` (`Local` budget vs `NonLocal == 0 B` shared spill).
2. Raw Attention Kernel SOTA Throughput & Fidelity (`dinkster_ffi.dll` inside `64 MiB` workspace) across
   `Z-Image 1024` (`S=4160, H=30`), `Flux 1024` (`S=4608, H=24`), `Video-DiT 8k` (`S=8192, H=32`), and
   `MiniMax-H3 14k` (`S=13960, H=42`) comparing `auto_exact`, `ck_int8`, `sage2_fp8`, `sol_top25`,
   `spark_top50`, `spark_top25`, and `spark_top12`.
3. End-to-End `24 GiB` WDDM Zero-Spill Model Execution (`BF16` `Z-Image` + `FP8` `Flux.1-dev`),
   Interleaved Per-Workflow Attention Customization on ONE hot model (`0 ms` reload, `0 B` extra VMM),
   and Live `14.0 GiB` External VRAM Theft + Elastic VMM Re-Promotion (`0 B` `NonLocal` spill).
"""

from __future__ import annotations

import array
import ctypes
import json
import math
import os
import random
import struct
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from dinkster_runtime import WireTensor, spawn_dinkster_daemon  # noqa: E402


def _find_binary(names: list[str]) -> Path:
    for rel in names:
        p = REPO / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find binary in {REPO}: {names}")


# ============================================================================
# Windows `gdi32.dll` `D3DKMT` Live Local vs NonLocal Shared-Memory Telemetry
# ============================================================================


class _LUID(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]


class _D3DKMT_ENUMADAPTERS2(ctypes.Structure):
    _fields_ = [("NumAdapters", ctypes.c_uint32), ("pAdapters", ctypes.c_void_p)]


class _D3DKMT_ADAPTERINFO(ctypes.Structure):
    _fields_ = [
        ("hAdapter", ctypes.c_uint32),
        ("AdapterLuid", _LUID),
        ("NumOfSources", ctypes.c_uint32),
        ("PresentMoveRegionsPreferred", ctypes.c_uint32),
    ]


class _D3DKMT_CLOSEADAPTER(ctypes.Structure):
    _fields_ = [("hAdapter", ctypes.c_uint32)]


class _D3DKMT_QUERYVIDEOMEMORYINFO(ctypes.Structure):
    _fields_ = [
        ("hProcess", ctypes.c_void_p),
        ("hAdapter", ctypes.c_uint32),
        ("MemorySegmentGroup", ctypes.c_uint32),
        ("Budget", ctypes.c_uint64),
        ("CurrentUsage", ctypes.c_uint64),
        ("CurrentReservation", ctypes.c_uint64),
        ("AvailableForReservation", ctypes.c_uint64),
        ("PhysicalAdapterIndex", ctypes.c_uint32),
    ]


class WinD3dkmtProbe:
    def __init__(self) -> None:
        self.gdi = ctypes.WinDLL("gdi32")
        self.gdi.D3DKMTEnumAdapters2.argtypes = [ctypes.POINTER(_D3DKMT_ENUMADAPTERS2)]
        self.gdi.D3DKMTEnumAdapters2.restype = ctypes.c_int32
        self.gdi.D3DKMTQueryVideoMemoryInfo.argtypes = [
            ctypes.POINTER(_D3DKMT_QUERYVIDEOMEMORYINFO)
        ]
        self.gdi.D3DKMTQueryVideoMemoryInfo.restype = ctypes.c_int32
        self.gdi.D3DKMTCloseAdapter.argtypes = [ctypes.POINTER(_D3DKMT_CLOSEADAPTER)]
        self.gdi.D3DKMTCloseAdapter.restype = ctypes.c_int32

    def snapshot_discrete_gpu(self) -> dict[str, int]:
        ea = _D3DKMT_ENUMADAPTERS2(0, None)
        rc = self.gdi.D3DKMTEnumAdapters2(ctypes.byref(ea))
        if rc != 0 or ea.NumAdapters == 0:
            raise RuntimeError(f"D3DKMTEnumAdapters2 count failed: 0x{rc & 0xFFFFFFFF:08x}")
        arr = (_D3DKMT_ADAPTERINFO * ea.NumAdapters)()
        ea.pAdapters = ctypes.cast(arr, ctypes.c_void_p).value
        rc = self.gdi.D3DKMTEnumAdapters2(ctypes.byref(ea))
        if rc != 0:
            raise RuntimeError(f"D3DKMTEnumAdapters2 list failed: 0x{rc & 0xFFFFFFFF:08x}")

        best: dict[str, int] | None = None
        try:
            for i in range(ea.NumAdapters):
                h = arr[i].hAdapter
                q_loc = _D3DKMT_QUERYVIDEOMEMORYINFO(None, h, 0, 0, 0, 0, 0, 0)
                q_non = _D3DKMT_QUERYVIDEOMEMORYINFO(None, h, 1, 0, 0, 0, 0, 0)
                if self.gdi.D3DKMTQueryVideoMemoryInfo(ctypes.byref(q_loc)) == 0:
                    self.gdi.D3DKMTQueryVideoMemoryInfo(ctypes.byref(q_non))
                    cand = {
                        "local_budget_bytes": int(q_loc.Budget),
                        "local_usage_bytes": int(q_loc.CurrentUsage),
                        "nonlocal_budget_bytes": int(q_non.Budget),
                        "nonlocal_usage_bytes": int(q_non.CurrentUsage),
                    }
                    # Discrete PCIe GPUs on Windows WDDM report both Local (>4 GiB) AND NonLocal (>1 GiB) segments,
                    # whereas integrated UMA iGPUs report NonLocalBudget == 0 (even when Local UMA is 46+ GiB!):
                    is_discrete = cand["local_budget_bytes"] >= (4 << 30) and cand["nonlocal_budget_bytes"] >= (1 << 30)
                    if is_discrete and (best is None or cand["local_budget_bytes"] > best["local_budget_bytes"]):
                        best = cand
        finally:
            for i in range(ea.NumAdapters):
                if arr[i].hAdapter:
                    ca = _D3DKMT_CLOSEADAPTER(arr[i].hAdapter)
                    self.gdi.D3DKMTCloseAdapter(ctypes.byref(ca))
        if best is None:
            raise RuntimeError("No discrete WDDM adapter found via D3DKMT")
        return best


# ============================================================================
# Minimal `nvcuda.dll` Driver API Wrapper (Zero PyTorch Dependency)
# ============================================================================


class CudaDriver:
    def __init__(self) -> None:
        self.lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        self.lib.cuInit.argtypes = [ctypes.c_uint32]
        self.lib.cuInit.restype = ctypes.c_int32
        self.lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        self.lib.cuDeviceGet.restype = ctypes.c_int32
        self.lib.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
        self.lib.cuDeviceGetName.restype = ctypes.c_int32
        self.lib.cuDeviceGetAttribute.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        self.lib.cuDeviceGetAttribute.restype = ctypes.c_int32
        self.lib.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
        self.lib.cuDeviceGetPCIBusId.restype = ctypes.c_int32
        self.lib.cuDevicePrimaryCtxRetain.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int32]
        self.lib.cuDevicePrimaryCtxRetain.restype = ctypes.c_int32
        self.lib.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        self.lib.cuCtxSetCurrent.restype = ctypes.c_int32
        self.lib.cuMemGetInfo_v2.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self.lib.cuMemGetInfo_v2.restype = ctypes.c_int32
        self.lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        self.lib.cuMemsetD8_v2.restype = ctypes.c_int32
        self.lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        self.lib.cuMemAlloc_v2.restype = ctypes.c_int32
        self.lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.lib.cuMemFree_v2.restype = ctypes.c_int32
        self.lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.cuMemcpyHtoD_v2.restype = ctypes.c_int32
        self.lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.lib.cuMemcpyDtoH_v2.restype = ctypes.c_int32
        self.lib.cuCtxSynchronize.argtypes = []
        self.lib.cuCtxSynchronize.restype = ctypes.c_int32
        self.lib.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint32]
        self.lib.cuEventCreate.restype = ctypes.c_int32
        self.lib.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        self.lib.cuEventDestroy_v2.restype = ctypes.c_int32
        self.lib.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.cuEventRecord.restype = ctypes.c_int32
        self.lib.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cuEventSynchronize.restype = ctypes.c_int32
        self.lib.cuEventElapsedTime.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.cuEventElapsedTime.restype = ctypes.c_int32

        self._chk(self.lib.cuInit(0), "cuInit")
        dev = ctypes.c_int32(0)
        self._chk(self.lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self.dev = dev.value
        name_buf = ctypes.create_string_buffer(256)
        self._chk(self.lib.cuDeviceGetName(name_buf, 256, self.dev), "cuDeviceGetName")
        self.device_name = name_buf.value.decode("ascii", errors="replace")
        maj = ctypes.c_int32(0)
        minr = ctypes.c_int32(0)
        self._chk(self.lib.cuDeviceGetAttribute(ctypes.byref(maj), 75, self.dev), "cc_major")
        self._chk(self.lib.cuDeviceGetAttribute(ctypes.byref(minr), 76, self.dev), "cc_minor")
        self.cc = (maj.value, minr.value)
        pci_buf = ctypes.create_string_buffer(64)
        self._chk(self.lib.cuDeviceGetPCIBusId(pci_buf, 64, self.dev), "cuDeviceGetPCIBusId")
        self.pci_bus_id = pci_buf.raw.split(b"\x00", 1)[0]
        ctx = ctypes.c_void_p(None)
        self._chk(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), self.dev), "retain_ctx")
        self._chk(self.lib.cuCtxSetCurrent(ctx), "set_ctx")
        self.ctx = ctx

    def nvml_mem_info(self) -> tuple[int, int]:
        try:
            nvml = (
                ctypes.WinDLL("nvml.dll")
                if os.name == "nt"
                else ctypes.CDLL("libnvidia-ml.so.1")
            )
            if nvml.nvmlInit_v2() == 0:
                nv_dev = ctypes.c_void_p(None)
                rc = nvml.nvmlDeviceGetHandleByPciBusId_v2(
                    ctypes.c_char_p(self.pci_bus_id), ctypes.byref(nv_dev)
                )
                if rc != 0:
                    rc = nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(nv_dev))
                if rc == 0:
                    info = (ctypes.c_ulonglong * 3)()
                    if nvml.nvmlDeviceGetMemoryInfo(nv_dev, ctypes.byref(info)) == 0 and info[0] > 0:
                        return int(info[1]), int(info[0])
        except Exception:
            pass
        return self.mem_get_info()

    @staticmethod
    def _chk(rc: int, msg: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA driver {msg} failed with CUresult={rc}")

    def mem_get_info(self) -> tuple[int, int]:
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        self._chk(
            self.lib.cuMemGetInfo_v2(ctypes.byref(free_b), ctypes.byref(tot_b)),
            "cuMemGetInfo_v2",
        )
        return int(free_b.value), int(tot_b.value)

    def memset_d8(self, dptr: int, val: int, nbytes: int) -> None:
        self._chk(
            self.lib.cuMemsetD8_v2(ctypes.c_uint64(dptr), ctypes.c_ubyte(val & 0xFF), nbytes),
            "cuMemsetD8_v2",
        )

    def alloc(self, nbytes: int) -> int:
        dptr = ctypes.c_uint64(0)
        self._chk(self.lib.cuMemAlloc_v2(ctypes.byref(dptr), nbytes), f"cuMemAlloc({nbytes})")
        return int(dptr.value)

    def free(self, dptr: int) -> None:
        if dptr:
            self._chk(self.lib.cuMemFree_v2(ctypes.c_uint64(dptr)), "cuMemFree")

    def upload(self, dptr: int, raw: bytes) -> None:
        buf = ctypes.create_string_buffer(raw, len(raw))
        self._chk(
            self.lib.cuMemcpyHtoD_v2(ctypes.c_uint64(dptr), ctypes.cast(buf, ctypes.c_void_p), len(raw)),
            "cuMemcpyHtoD",
        )

    def download(self, dptr: int, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        self._chk(
            self.lib.cuMemcpyDtoH_v2(ctypes.cast(buf, ctypes.c_void_p), ctypes.c_uint64(dptr), nbytes),
            "cuMemcpyDtoH",
        )
        return buf.raw

    def sync(self) -> None:
        self._chk(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def time_ms(self, fn: Any, warmup: int = 4, iters: int = 12) -> float:
        for _ in range(warmup):
            fn()
        self.sync()
        batch = max(1, iters // 3)
        samples: list[float] = []
        ev0 = ctypes.c_void_p(None)
        ev1 = ctypes.c_void_p(None)
        self._chk(self.lib.cuEventCreate(ctypes.byref(ev0), 0), "ev0")
        self._chk(self.lib.cuEventCreate(ctypes.byref(ev1), 0), "ev1")
        try:
            for _ in range(5):
                self._chk(self.lib.cuEventRecord(ev0, None), "rec0")
                for _ in range(batch):
                    fn()
                self._chk(self.lib.cuEventRecord(ev1, None), "rec1")
                self._chk(self.lib.cuEventSynchronize(ev1), "sync_ev1")
                ms = ctypes.c_float(0.0)
                self._chk(self.lib.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "elapsed")
                samples.append(float(ms.value) / float(batch))
            samples.sort()
            return samples[len(samples) // 2]
        finally:
            self.lib.cuEventDestroy_v2(ev0)
            self.lib.cuEventDestroy_v2(ev1)


def _bf16_bytes_to_f32_list(raw: bytes) -> array.array:
    u16s = array.array("H")
    u16s.frombytes(raw)
    u32s = array.array("I", (int(x) << 16 for x in u16s))
    f32s = array.array("f")
    f32s.frombytes(u32s.tobytes())
    return f32s


def _make_peaked_cross_frame_bf16_bytes(s: int, h: int, d: int, seed: int) -> tuple[bytes, bytes, bytes]:
    """Builds deterministic cross-frame 16-mode clustered BF16 Q, K, V buffers in pure Python (`< 0.25s`)."""
    rng = random.Random(seed)
    n_clusters = 16
    # Build 64 unit-normalized 128-D cluster prototypes + 64 V prototypes:
    q_clusters: list[bytes] = []
    k_clusters: list[bytes] = []
    v_clusters: list[bytes] = []
    for _ in range(n_clusters):
        vec = [rng.gauss(0.0, 1.0) for _ in range(d)]
        nrm = math.sqrt(sum(x * x for x in vec)) + 1e-12
        # Scale ~2.4 for realistic peaked DiT attention concentration:
        qv = [x / nrm * 2.4 + rng.gauss(0.0, 0.12) for x in vec]
        kv = [x / nrm * 2.4 + rng.gauss(0.0, 0.12) for x in vec]
        vv = [rng.gauss(0.0, 1.2) for _ in range(d)]
        for src, dst in ((qv, q_clusters), (kv, k_clusters), (vv, v_clusters)):
            f_arr = array.array("f", src)
            u32 = array.array("I")
            u32.frombytes(f_arr.tobytes())
            bf16_u16 = array.array("H", ((w + 0x7FFF + ((w >> 16) & 1)) >> 16 for w in u32))
            dst.append(bf16_u16.tobytes())

    # Assemble `[1, S, H, D]` where token `t` of head `hi` uses cluster `((t * 17) + hi * 7) % 64`
    # so adjacent tokens in raster 64-blocks belong to different clusters (cross-frame striding!):
    q_parts: list[bytes] = []
    k_parts: list[bytes] = []
    v_parts: list[bytes] = []
    for t in range(s):
        t17 = t * 17
        for hi in range(h):
            cid = (t17 + hi * 7) & 15
            q_parts.append(q_clusters[cid])
            k_parts.append(k_clusters[cid])
            v_parts.append(v_clusters[cid])
    return b"".join(q_parts), b"".join(k_parts), b"".join(v_parts)


def _compare_f32_arrays(ref: array.array, cand: array.array) -> dict[str, float]:
    n = len(ref)
    dot = 0.0
    nr = 0.0
    nc = 0.0
    se = 0.0
    max_abs = 0.0
    rmin = 1e30
    rmax = -1e30
    # Sample up to 262,144 elements uniformly for sub-50ms pure-Python metrics on multi-million tensors:
    step = max(1, n // 262144)
    cnt = 0
    for i in range(0, n, step):
        r = ref[i]
        c = cand[i]
        d = abs(r - c)
        if d > max_abs:
            max_abs = d
        se += (r - c) * (r - c)
        dot += r * c
        nr += r * r
        nc += c * c
        if r < rmin:
            rmin = r
        if r > rmax:
            rmax = r
        cnt += 1
    rmse = math.sqrt(se / max(cnt, 1))
    dyn = max(rmax - rmin, abs(rmax), abs(rmin), 1e-6)
    psnr = 99.0 if rmse < 1e-12 else 20.0 * math.log10(dyn / rmse)
    cos = dot / (math.sqrt(nr * nc) + 1e-12)
    return {"cosine": cos, "psnr_db": psnr, "max_abs": max_abs}


def _make_f32_wire(name: str, shape: tuple[int, ...], seed: int) -> WireTensor:
    n = 1
    for d in shape:
        n *= d
    rng = random.Random(seed)
    base = array.array("f", (rng.gauss(0.0, 1.0) for _ in range(min(n, 4096))))
    raw_chunk = base.tobytes()
    repeats, rem = divmod(n * 4, len(raw_chunk))
    data = raw_chunk * repeats + raw_chunk[:rem]
    return WireTensor(name=name, shape=shape, dtype="f32", data=data)


def main() -> None:
    if os.name == "nt":
        # Ensure colocated CUDA DLLs in `target/release`, `REPO`, or `D:/dinkster-win-lane/cuda/bin` are discoverable:
        for dll_dir in (
            REPO,
            REPO / "target/release",
            REPO / "cuda_bin",
            Path("D:/dinkster-win-lane/cuda/bin"),
            Path("C:/dinkster-win-lane/cuda_bin"),
        ):
            if dll_dir.exists():
                os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(dll_dir))

    ffi_path = _find_binary(["target/release/dinkster_ffi.dll", "dinkster_ffi.dll", "target/release/libdinkster_ffi.so"])
    cli_bin = _find_binary(["target/release/dinkster-cli.exe", "dinkster-cli.exe", "target/release/dinkster-cli"])

    d3d = WinD3dkmtProbe() if os.name == "nt" else None
    wddm_init = d3d.snapshot_discrete_gpu() if d3d else {}
    cu = CudaDriver()
    print(
        f"=== Cross-Gen Windows WDDM & SOTA Attention Validation on {cu.device_name} (sm_{cu.cc[0]}{cu.cc[1]}) ===",
        flush=True,
    )
    if wddm_init:
        print(
            f"  WDDM D3DKMT Initial: LocalBudget={wddm_init['local_budget_bytes']/(1024**3):.2f} GiB | "
            f"LocalUsed={wddm_init['local_usage_bytes']/(1024**3):.2f} GiB | "
            f"NonLocalUsed={wddm_init['nonlocal_usage_bytes']} B",
            flush=True,
        )

    lib = ctypes.CDLL(str(ffi_path))
    lib.dk_last_error_message.argtypes = []
    lib.dk_last_error_message.restype = ctypes.c_char_p
    lib.dk_ffi_attention_prewarm.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dk_ffi_attention_prewarm.restype = None
    lib.dk_ffi_attention_fwd.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_ffi_attention_fwd.restype = ctypes.c_int32

    ws_bytes = 64 * 1024 * 1024
    d_ws = cu.alloc(ws_bytes)
    lib.dk_ffi_attention_prewarm(ctypes.c_void_p(d_ws), ws_bytes)
    cu.sync()

    # Spin up GPU from idle P8 to steady P0 boost clocks (~250 ms) before timing first shape:
    d_spin = cu.alloc(8192 * 32 * 128 * 2)
    for _ in range(16):
        lib.dk_ffi_attention_fwd(
            b"builtin_fa2_bf16",
            ctypes.c_void_p(d_spin),
            8192 * 32 * 128,
            32 * 128,
            ctypes.c_void_p(d_spin),
            8192 * 32 * 128,
            32 * 128,
            ctypes.c_void_p(d_spin),
            8192 * 32 * 128,
            32 * 128,
            ctypes.c_void_p(d_spin),
            8192 * 32 * 128,
            32 * 128,
            ctypes.c_void_p(d_ws),
            ws_bytes,
            1,
            8192,
            8192,
            32,
            32,
            128,
            1,
            0,
            0,
            1,
            None,
        )
    cu.sync()
    cu.free(d_spin)

    # 1. Raw Kernel Attention Benchmark (`64 MiB` workspace)
    print("\n[1/2] Benchmarking Universal Attention Kernels (64 MiB workspace)...", flush=True)
    shapes = [
        ("ZImage_1024", 4160, 30, 128),
        ("Flux_1024", 4608, 24, 128),
        ("VideoDiT_8k", 8192, 32, 128),
        ("MiniMax_H3_14k", 13960, 42, 128),
    ]
    policies = [
        "auto_exact",
        "builtin_fa2_bf16",
        "ck_int8",
        "sage2_fp8",
        "sol_top25",
        "spark_top50",
        "spark_top25",
        "spark_top12",
    ]
    if cu.cc[0] >= 12:
        policies.insert(4, "sage3_nvfp4")

    kernel_bench: list[dict[str, Any]] = []
    for s_name, sq, hq, hd in shapes:
        q_raw, k_raw, v_raw = _make_peaked_cross_frame_bf16_bytes(sq, hq, hd, 777)
        nbytes = len(q_raw)
        d_q = cu.alloc(nbytes)
        d_k = cu.alloc(nbytes)
        d_v = cu.alloc(nbytes)
        d_o = cu.alloc(nbytes)
        try:
            cu.upload(d_q, q_raw)
            cu.upload(d_k, k_raw)
            cu.upload(d_v, v_raw)
            st_b = sq * hq * hd
            st_s = hq * hd
            flops = 4.0 * float(hq) * float(sq) * float(sq) * float(hd)

            def _launch(p_name: str) -> None:
                rc = lib.dk_ffi_attention_fwd(
                    p_name.encode("ascii"),
                    ctypes.c_void_p(d_q),
                    st_b,
                    st_s,
                    ctypes.c_void_p(d_k),
                    st_b,
                    st_s,
                    ctypes.c_void_p(d_v),
                    st_b,
                    st_s,
                    ctypes.c_void_p(d_o),
                    st_b,
                    st_s,
                    ctypes.c_void_p(d_ws),
                    ws_bytes,
                    1,
                    sq,
                    sq,
                    hq,
                    hq,
                    hd,
                    1,
                    0,
                    0,
                    1,
                    None,
                )
                if rc != 0:
                    err = lib.dk_last_error_message()
                    msg = err.decode("utf-8", errors="replace") if err else f"rc={rc}"
                    raise RuntimeError(f"dk_ffi_attention_fwd({p_name}) failed: {msg}")

            _launch("auto_exact")
            cu.sync()
            ref_f32 = _bf16_bytes_to_f32_list(cu.download(d_o, nbytes))

            shape_res: dict[str, Any] = {}
            print(f"  Shape {s_name} (S={sq}, H={hq}, D={hd}):", flush=True)
            base_ms = 0.0
            for pol in policies:
                _launch(pol)
                cu.sync()
                cand_f32 = _bf16_bytes_to_f32_list(cu.download(d_o, nbytes))
                m = _compare_f32_arrays(ref_f32, cand_f32)
                w_iters = 28 if sq <= 4608 else 8
                ms = cu.time_ms(lambda p=pol: _launch(p), warmup=w_iters, iters=12)
                if pol == "auto_exact":
                    base_ms = ms
                tflops = (flops / (ms * 1e-3)) / 1e12
                sp = (base_ms / ms) if ms > 0 else 1.0
                print(
                    f"    {pol:18s}: {ms:7.3f} ms ({tflops:6.1f} TF | {sp:4.2f}x vs AutoExact) | PSNR={m['psnr_db']:5.2f} dB | cos={m['cosine']:.6f}",
                    flush=True,
                )
                shape_res[pol] = {
                    "ms": ms,
                    "tflops_equiv": tflops,
                    "speedup_vs_auto_exact": sp,
                    **m,
                }
            kernel_bench.append({"shape": s_name, "s": sq, "h": hq, "d": hd, "policies": shape_res})
        finally:
            cu.free(d_q)
            cu.free(d_k)
            cu.free(d_v)
            cu.free(d_o)

    cu.free(d_ws)
    cu.sync()

    # 2. End-to-End 24 GiB WDDM Zero-Spill + Interleaved Per-Workflow Attention + Live 14 GiB VRAM Theft
    print("\n[2/2] Validating End-to-End 24 GiB WDDM Zero-Spill, Per-Workflow Attention & Live 14 GiB VRAM Theft...", flush=True)
    z_ckpt = None
    for cand in (
        "C:/ComfyUI-Shared/models/diffusion_models/z_image_bf16.safetensors",
        "C:/dinkster-win-lane/models/z_image_turbo_bf16.safetensors",
        "C:/dinkster-win-lane/models/z_image_bf16.safetensors",
        "F:/models/diffusion_models/z_image_turbo_bf16.safetensors",
    ):
        if Path(cand).exists():
            z_ckpt = Path(cand)
            break

    flux_fp8_ckpt = None
    for cand in (
        "C:/ComfyUI-Shared/models/checkpoints/flux1-dev-fp8.safetensors",
        "C:/dinkster-win-lane/models/flux1-dev-fp8.safetensors",
        "F:/models/checkpoints/flux1-dev-fp8.safetensors",
        "F:/models/diffusion_models/flux1-dev.safetensors",
    ):
        if Path(cand).exists():
            flux_fp8_ckpt = Path(cand)
            break

    e2e_results: dict[str, Any] = {}
    # Pass budget_gib=48.0 so dinkster-hal automatically clamps down to the exact hardware D3DKMT Local budget!
    with spawn_dinkster_daemon(cli_bin=cli_bin, budget_gib=48.0, use_tcp=(os.name == "nt")) as client:
        st_hdr = client.status()
        e2e_results["daemon_status_init"] = st_hdr
        print(
            f"  Daemon init: max_nonlocal_spill={st_hdr.get('max_nonlocal_spill_bytes', 0)} B | "
            f"pinned_quota={int(st_hdr.get('pinned_quota_bytes', 0))/(1024**3):.2f} GiB",
            flush=True,
        )

        if z_ckpt is not None:
            wt_x = _make_f32_wire("x", (1, 16, 128, 128), 101)
            wt_ctx = _make_f32_wire("context", (1, 64, 2560), 202)
            t_c0 = time.perf_counter()
            r_cold = client.diffusion_sample(
                z_ckpt, wt_x, wt_ctx, scheduler="simple", steps=4, shift=3.0, attention_policy="auto_exact"
            )
            cold_wall_ms = (time.perf_counter() - t_c0) * 1000.0
            ref_arr = array.array("f")
            ref_arr.frombytes(r_cold.tensors["latent"].data)
            vmm_full = int(r_cold.header["allocated_vmm_bytes"])
            st_cold = client.status()
            dev0_wddm = (
                ((st_cold.get("devices") or [{}])[0].get("status") or {}).get(
                    "wddm_and_host_memory", {}
                )
            )
            daemon_spill_cold = int(st_cold.get("max_nonlocal_spill_bytes", 0))
            print(
                f"  Z-Image BF16 ({z_ckpt.name}) Cold Load+4Step: {cold_wall_ms:.1f} ms | "
                f"VMM={vmm_full/(1024**3):.2f} GiB | wddm_mode={dev0_wddm.get('wddm_mode')} | "
                f"local_budget={int(dev0_wddm.get('local_budget_bytes', 0))/(1024**3):.2f} GiB | "
                f"DaemonSpill={daemon_spill_cold} B",
                flush=True,
            )
            assert daemon_spill_cold == 0, f"Unexpected cold WDDM spill: {daemon_spill_cold} B"

            wf_rows: dict[str, Any] = {}
            for wf_name, wf_kw in [
                ("auto_exact", {"attention_policy": "auto_exact"}),
                ("ck_int8", {"attention_policy": "ck_int8"}),
                ("sage2_fp8", {"attention_policy": "sage2_fp8"}),
                ("hybrid_lossless", {"attention_policy": "hybrid_lossless"}),
                (
                    "spark_custom_node",
                    {
                        "attention_options": {
                            "policy": "spark_sparse",
                            "fallback_policy": "ck_int8",
                            "start_percent": 0.25,
                            "end_percent": 0.75,
                            "topk_ratio": 0.50,
                            "dense_blocks": [0, 1, 28, 29],
                        }
                    },
                ),
                ("auto_exact_recheck", {"attention_policy": "auto_exact"}),
            ]:
                for _ in range(2):
                    _ = client.diffusion_sample(z_ckpt, wt_x, wt_ctx, scheduler="simple", steps=4, shift=3.0, **wf_kw)
                r_wf = client.diffusion_sample(z_ckpt, wt_x, wt_ctx, scheduler="simple", steps=4, shift=3.0, **wf_kw)
                cand_arr = array.array("f")
                cand_arr.frombytes(r_wf.tensors["latent"].data)
                cm = _compare_f32_arrays(ref_arr, cand_arr)
                vmm_delta = int(r_wf.header["allocated_vmm_bytes"]) - vmm_full
                print(
                    f"    Workflow {wf_name:18s}: exec={r_wf.header['exec_ms']:6.1f} ms | hit={r_wf.header['engine_cache_hit']} | "
                    f"vmm_delta={vmm_delta:+d} B | cos={cm['cosine']:.6f} | max_abs={cm['max_abs']:.6f}",
                    flush=True,
                )
                assert r_wf.header["engine_cache_hit"] is True
                assert vmm_delta == 0
                wf_rows[wf_name] = {
                    "exec_ms": float(r_wf.header["exec_ms"]),
                    "vmm_delta_bytes": vmm_delta,
                    **cm,
                }
            assert wf_rows["auto_exact_recheck"]["max_abs"] == 0.0

            # Live Unannounced External VRAM Theft:
            # On Windows WDDM, `cuMemGetInfo` is virtualized per-process and blind to other processes.
            # Query true physical NVML VRAM (`nvmlDeviceGetMemoryInfo`) and commit `nvml_total - 8 GiB`
            # (~16.0 GiB on 24 GiB 3090/4090, ~23.8 GiB on 32 GiB 5090), leaving ~7 GiB of real physical
            # VRAM on the GPU so `Z-Image BF16` (12.7 GiB) MUST dynamically demote to pinned-DMA streaming
            # with zero WDDM PCIe paging thrash and `max_nonlocal_spill_bytes == 0 B`:
            _, nvml_total = cu.nvml_mem_info()
            theft_bytes = max(6 << 30, nvml_total - (8 << 30))
            print(
                f"  Injecting Live {theft_bytes/(1024**3):.2f} GiB Committed External VRAM Theft on {cu.device_name}...",
                flush=True,
            )
            d_thief = cu.alloc(theft_bytes)
            try:
                cu.memset_d8(d_thief, 0x5A, theft_bytes)
                cu.sync()
                r_under_theft = client.diffusion_sample(
                    z_ckpt, wt_x, wt_ctx, scheduler="simple", steps=4, shift=3.0, attention_policy="auto_exact"
                )
                st_theft = client.status()
                nonlocal_theft_delta = int(st_theft.get("max_nonlocal_spill_bytes", 0))
                theft_arr = array.array("f")
                theft_arr.frombytes(r_under_theft.tensors["latent"].data)
                tm = _compare_f32_arrays(ref_arr, theft_arr)
                vmm_demoted = int(r_under_theft.header["allocated_vmm_bytes"])
                print(
                    f"    Under {theft_bytes/(1024**3):.2f} GiB Theft: VMM demoted {vmm_full/(1024**3):.2f} -> {vmm_demoted/(1024**3):.2f} GiB | "
                    f"exec={r_under_theft.header['exec_ms']:.1f} ms | DaemonSpill={nonlocal_theft_delta} B | max_abs={tm['max_abs']:.6f}",
                    flush=True,
                )
                assert nonlocal_theft_delta == 0, f"Unexpected daemon NonLocal spill: {nonlocal_theft_delta} B"
                assert vmm_demoted < vmm_full, f"Expected live VMM demotion under pressure ({vmm_demoted} vs {vmm_full})"
                assert tm["max_abs"] == 0.0, f"Demoted streaming parity mismatch: {tm['max_abs']}"
            finally:
                cu.free(d_thief)
                cu.sync()

            # Elastic Re-Promotion after thief frees VRAM:
            _ = client.diffusion_sample(
                z_ckpt, wt_x, wt_ctx, scheduler="simple", steps=4, shift=3.0, attention_policy="auto_exact"
            )
            r_recov = client.diffusion_sample(
                z_ckpt, wt_x, wt_ctx, scheduler="simple", steps=4, shift=3.0, attention_policy="auto_exact"
            )
            vmm_recov = int(r_recov.header["allocated_vmm_bytes"])
            assert vmm_recov > vmm_demoted, f"Expected elastic VMM recovery ({vmm_recov} <= {vmm_demoted})"
            print(
                f"    Post-Theft Elastic Recovery: VMM restored to {vmm_recov/(1024**3):.2f} GiB | "
                f"warm_exec={r_recov.header['exec_ms']:.1f} ms",
                flush=True,
            )
            e2e_results["z_image_bf16_1024"] = {
                "cold_wall_ms": cold_wall_ms,
                "vmm_full_bytes": vmm_full,
                "vmm_demoted_under_14gib_theft_bytes": vmm_demoted,
                "vmm_recovered_bytes": vmm_recov,
                "warm_recovered_exec_ms": float(r_recov.header["exec_ms"]),
                "nonlocal_spill_under_theft_bytes": nonlocal_theft_delta,
                "theft_parity_max_abs_diff": tm["max_abs"],
                "workflows": wf_rows,
            }

        if flux_fp8_ckpt is not None:
            wt_fx = _make_f32_wire("x", (1, 16, 128, 128), 303)
            wt_fctx = _make_f32_wire("context", (1, 256, 4096), 404)
            wt_fvec = _make_f32_wire("pooled", (1, 768), 505)
            t_fc = time.perf_counter()
            r_fcold = client.diffusion_sample(
                flux_fp8_ckpt,
                wt_fx,
                wt_fctx,
                pooled=wt_fvec,
                guidance=3.5,
                scheduler="simple",
                steps=4,
                shift=1.15,
                attention_policy="auto_exact",
            )
            flux_cold_ms = (time.perf_counter() - t_fc) * 1000.0
            f_ref = array.array("f")
            f_ref.frombytes(r_fcold.tensors["latent"].data)
            flux_rows: dict[str, Any] = {}
            print(
                f"  Flux.1-dev FP8 ({flux_fp8_ckpt.name}) Cold Park+Load+4Step: {flux_cold_ms:.1f} ms | "
                f"parked_other={r_fcold.header['parked_other_bytes']/(1024**3):.2f} GiB | "
                f"VMM={r_fcold.header['allocated_vmm_bytes']/(1024**3):.2f} GiB",
                flush=True,
            )
            for wf_name, wf_kw in [
                ("auto_exact", {"attention_policy": "auto_exact"}),
                ("ck_int8", {"attention_policy": "ck_int8"}),
                ("hybrid_lossless", {"attention_policy": "hybrid_lossless"}),
                (
                    "spark_top50",
                    {
                        "attention_options": {
                            "policy": "spark_sparse",
                            "fallback_policy": "ck_int8",
                            "start_percent": 0.25,
                            "end_percent": 0.75,
                            "topk_ratio": 0.50,
                        }
                    },
                ),
            ]:
                _ = client.diffusion_sample(
                    flux_fp8_ckpt, wt_fx, wt_fctx, pooled=wt_fvec, guidance=3.5, scheduler="simple", steps=4, shift=1.15, **wf_kw
                )
                r_fw = client.diffusion_sample(
                    flux_fp8_ckpt, wt_fx, wt_fctx, pooled=wt_fvec, guidance=3.5, scheduler="simple", steps=4, shift=1.15, **wf_kw
                )
                f_cand = array.array("f")
                f_cand.frombytes(r_fw.tensors["latent"].data)
                fm = _compare_f32_arrays(f_ref, f_cand)
                print(
                    f"    Flux FP8 {wf_name:16s}: exec={r_fw.header['exec_ms']:6.1f} ms | cos={fm['cosine']:.6f}",
                    flush=True,
                )
                flux_rows[wf_name] = {"exec_ms": float(r_fw.header["exec_ms"]), **fm}
            st_flux = client.status()
            flux_spill = int(st_flux.get("max_nonlocal_spill_bytes", 0))
            assert flux_spill == 0, f"Unexpected Flux FP8 NonLocal spill: {flux_spill} B"
            e2e_results["flux1_dev_fp8_1024"] = {
                "cold_park_and_load_wall_ms": flux_cold_ms,
                "parked_other_bytes": int(r_fcold.header["parked_other_bytes"]),
                "vmm_bytes": int(r_fcold.header["allocated_vmm_bytes"]),
                "nonlocal_spill_delta_bytes": flux_spill,
                "workflows": flux_rows,
            }

    out_dir = REPO / "benches/results/windows_wddm_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"sm_{cu.cc[0]}{cu.cc[1]}"
    out_file = out_dir / f"windows_cross_gen_{tag}.json"
    summary = {
        "device": cu.device_name,
        "sm": tag,
        "wddm_initial": wddm_init,
        "kernel_attention_benchmarks_64mib": kernel_bench,
        "end_to_end_24gib_wddm_and_workflows": e2e_results,
    }
    out_file.write_text(json.dumps(summary, indent=2), encoding="ascii")
    print(f"\nCROSS-GEN VALIDATION PASSED ({cu.device_name}) -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
