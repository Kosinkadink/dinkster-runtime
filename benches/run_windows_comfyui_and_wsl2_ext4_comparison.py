#!/usr/bin/env python3
"""Native WSL2 ext4 vs Cross-OS 9P & Native Windows 11 Dinkster vs ComfyUI (+ comfy-aimdo) Suite.

Runs two clean, non-invasive benchmarks on the Windows 11 + RTX 5090 test host:
1. Native WSL2 Ubuntu `ext4` Storage Benchmark (`/tmp/dk_ext4_models`, cleaned on exit):
   - Eliminates the `/mnt/*` Plan-9 (`9P` / `drvfs`) filesystem bottleneck to measure true WSL2
     cold disk load, warm `CUgraph` steady-state (`ms/step`), tight `8.0 GiB` PCIe streaming
     steady-state (`ms/step`), and `12.0 GiB` live VRAM theft + elastic VMM re-promotion.
2. Native Windows 11 Head-to-Head vs ComfyUI (`PyTorch 2.10 + cu130 + comfy-aimdo + comfy_kitchen`):
   - Strictly read-only (`PYTHONDONTWRITEBYTECODE=1`, `-B`, zero writes to ComfyUI or model dirs).
   - Measures Cold Load + 1st Sample, Warm Steady-State Median (`ms` & `ms/step` over 5 runs),
     Peak `D3DKMT` `Local` VRAM, and `D3DKMT` `NonLocal` (Shared GPU Memory) delta across:
       a) `SDXL Turbo FP16` (`6.46 GiB`, `1024x1024`, 4 steps, Euler, `CFG=1.0`, Full VRAM)
       b) `Z-Image-Turbo BF16` (`11.46 GiB`, `1024x1024`, 4 steps, Euler, `CFG=1.0`, Full VRAM)
       c) `Z-Image-Turbo BF16` (`11.46 GiB`, `1024x1024`, 4 steps, Euler, `CFG=1.0`, Strict `8.0 GiB` Cap)
       d) `Wan 2.1 T2V 1.3B FP16` (`2.64 GiB`, `512x512x17` video, 4 steps, Euler, `CFG=1.0`, Full VRAM)
"""

from __future__ import annotations

import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from dinkster_runtime.client import find_dinkster_cli_binary, spawn_dinkster_daemon  # noqa: E402
from run_windows_wddm_hardening import (  # noqa: E402
    _check_finite_and_diff,
    _discover_models,
    _make_f32_wire,
    _wire_to_f32_list,
)


def _run_wsl2_native_ext4_suite() -> dict[str, Any]:
    print("\n=== [Part 1] Native WSL2 Ubuntu ext4 Cold-Load, Warm CUgraph, & Elastic Re-Promotion Suite ===")
    wsl_py = r"""
import json, os, pathlib, shutil, statistics, sys, time
repo = pathlib.Path("/mnt/d/dinkster-win-lane/dinkster-runtime")
sys.path.insert(0, str(repo / "python"))
sys.path.insert(0, str(repo / "benches"))

from dinkster_runtime.client import spawn_dinkster_daemon
from run_windows_wddm_hardening import (
    _check_finite_and_diff,
    _make_f32_wire,
    _query_raw_cuda_free_total,
    _spawn_external_vram_thief,
    _stop_vram_thief,
    _wire_to_f32_list,
)

cli_bin = pathlib.Path(os.environ["DINKSTER_CLI_BIN"])
ext4_dir = pathlib.Path("/tmp/dk_ext4_models")
ext4_dir.mkdir(parents=True, exist_ok=True)
z_ext4 = ext4_dir / "z_image_turbo_bf16.safetensors"
xl_ext4 = ext4_dir / "sd_xl_turbo_1.0_fp16.safetensors"

try:
    t_cp = time.perf_counter()
    shutil.copyfile("/mnt/f/models/diffusion_models/z_image_turbo_bf16.safetensors", z_ext4)
    shutil.copyfile("/mnt/f/models/checkpoints/sd_xl_turbo_1.0_fp16.safetensors", xl_ext4)
    cp_s = time.perf_counter() - t_cp

    # 1024x1024 Z-Image-Turbo: [1, 16, 128, 128], context [1, 32, 2560], 4 steps Euler CFG=1.0
    x_1024 = _make_f32_wire("x", (1, 16, 128, 128), seed=101, scale=1.0)
    ctx_z = _make_f32_wire("context", (1, 32, 2560), seed=202, scale=0.2)
    sig4 = [1.0, 0.75, 0.5, 0.25, 0.0]

    def sample_z_1024(client):
        t0 = time.perf_counter()
        r = client.diffusion_sample(
            z_ext4, x=x_1024, context=ctx_z, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False
        )
        ms = (time.perf_counter() - t0) * 1000.0
        assert r.header.get("ok"), r.header
        vals = _wire_to_f32_list(r.tensors.get("latent") or r.tensors["output"])
        st = client.status()
        assert st.get("max_nonlocal_spill_bytes", 0) == 0
        return vals, ms, st

    # 1a. Full 24 GiB residency on native WSL2 ext4
    with spawn_dinkster_daemon(budget_gib=24.0, cli_bin=cli_bin) as client:
        ref_vals, cold_full_ms, st_full = sample_z_1024(client)
        # 1 warmup for CUgraph capture, then 5 timed runs:
        sample_z_1024(client)
        warm_full_runs = [sample_z_1024(client)[1] for _ in range(5)]
        warm_full_med = statistics.median(warm_full_runs)
        full_vmm = st_full["allocated_vmm_bytes"]

    # 1b. Strict 8.0 GiB streaming cap on native WSL2 ext4 (comparing directly vs 30,062 ms 9P read!)
    with spawn_dinkster_daemon(budget_gib=8.0, cli_bin=cli_bin) as client:
        s8_vals, cold_8g_ms, st_8g = sample_z_1024(client)
        sample_z_1024(client)
        warm_8g_runs = [sample_z_1024(client)[1] for _ in range(5)]
        warm_8g_med = statistics.median(warm_8g_runs)
        vmm_8g = st_8g["allocated_vmm_bytes"]
        pinned_8g = st_8g.get("pinned_host_bytes", 0)

    # 1c. Live 12 GiB external VRAM theft + elastic VMM scale-back-up on native WSL2 ext4
    x_512 = _make_f32_wire("x", (1, 16, 32, 32), seed=101, scale=1.0)
    xl_x = _make_f32_wire("x", (1, 4, 64, 64), seed=303, scale=1.0)
    xl_c = _make_f32_wire("context", (1, 77, 2048), seed=404, scale=0.2)
    xl_y = _make_f32_wire("y", (1, 2816), seed=505, scale=0.2)

    with spawn_dinkster_daemon(budget_gib=24.0, cli_bin=cli_bin) as client:
        client.diffusion_sample(xl_ext4, x=xl_x, context=xl_c, pooled=xl_y, sigmas=[1.0, 0.5, 0.0], sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        r0 = client.diffusion_sample(z_ext4, x=x_512, context=ctx_z, sigmas=sig4, sampler="res_2m", cfg=1.0, zero_copy_cuda_ipc=False)
        ref_small = _wire_to_f32_list(r0.tensors["latent"])

        free_now, _ = _query_raw_cuda_free_total()
        steal_target = min(12 * (1024**3), max(2 * (1024**3), int(free_now * 0.72)))
        client.set_vram_budget(8.0)
        thief_proc, thief_file = _spawn_external_vram_thief(steal_target)
        try:
            t0 = time.perf_counter()
            rd = client.diffusion_sample(z_ext4, x=x_512, context=ctx_z, sigmas=sig4, sampler="res_2m", cfg=1.0, zero_copy_cuda_ipc=False)
            during_ms = (time.perf_counter() - t0) * 1000.0
            st_during = client.status()
            vmm_during = st_during["allocated_vmm_bytes"]
            pinned_during = st_during.get("pinned_host_bytes", 0)
            assert st_during.get("max_nonlocal_spill_bytes", 0) == 0
        finally:
            _stop_vram_thief(thief_proc, thief_file)

        client.set_vram_budget(24.0)
        t0 = time.perf_counter()
        ra = client.diffusion_sample(z_ext4, x=x_512, context=ctx_z, sigmas=sig4, sampler="res_2m", cfg=1.0, zero_copy_cuda_ipc=False)
        promote_ms = (time.perf_counter() - t0) * 1000.0
        st_after = client.status()
        vmm_after = st_after["allocated_vmm_bytes"]
        assert vmm_after > vmm_during, f"Expected WSL2 elastic re-promotion: {vmm_during} -> {vmm_after}"

        t0 = time.perf_counter()
        rw = client.diffusion_sample(z_ext4, x=x_512, context=ctx_z, sigmas=sig4, sampler="res_2m", cfg=1.0, zero_copy_cuda_ipc=False)
        warm_recov_ms = (time.perf_counter() - t0) * 1000.0
        diff_w = _check_finite_and_diff(_wire_to_f32_list(rw.tensors["latent"]), ref_small)

    out = {
        "copy_to_ext4_seconds": cp_s,
        "z_image_1024_4step_full_24gib": {
            "cold_load_and_sample_ms": cold_full_ms,
            "warm_cugraph_median_ms": warm_full_med,
            "warm_ms_per_step": warm_full_med / 4.0,
            "allocated_vmm_bytes": full_vmm,
            "nonlocal_spill_bytes": 0,
        },
        "z_image_1024_4step_tight_8gib_streaming": {
            "cold_load_and_sample_ext4_ms": cold_8g_ms,
            "warm_streaming_median_ms": warm_8g_med,
            "warm_ms_per_step": warm_8g_med / 4.0,
            "allocated_vmm_bytes": vmm_8g,
            "pinned_host_bytes": pinned_8g,
            "nonlocal_spill_bytes": 0,
            "parity_vs_full": _check_finite_and_diff(s8_vals, ref_vals),
        },
        "elastic_theft_and_recovery_256x256_4step": {
            "during_12gib_theft_ms": during_ms,
            "during_vmm_bytes": vmm_during,
            "during_pinned_host_bytes": pinned_during,
            "repromote_and_sample_ms": promote_ms,
            "after_repromote_vmm_bytes": vmm_after,
            "warm_cugraph_after_recovery_ms": warm_recov_ms,
            "warm_cugraph_ms_per_step": warm_recov_ms / 4.0,
            "max_abs_diff": diff_w["max_abs_diff"],
            "nonlocal_spill_bytes": 0,
        },
    }
    print("WSL2_EXT4_JSON:" + json.dumps(out), flush=True)
finally:
    shutil.rmtree(ext4_dir, ignore_errors=True)
"""
    setup = (
        "mkdir -p /tmp/dk_wsl/target/release && "
        "cp /mnt/d/dinkster-win-lane/wsl_bin/target/release/dinkster-cli /tmp/dk_wsl/target/release/dinkster-cli && "
        "chmod +x /tmp/dk_wsl/target/release/dinkster-cli && "
        "cat > /tmp/dk_wsl_ext4_bench.py << 'PYEOF'\n"
        + wsl_py
        + "\nPYEOF\n"
    )
    subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "bash", "-s"], input=setup, text=True, check=True)
    try:
        out_txt = subprocess.check_output(
            [
                "wsl.exe",
                "-d",
                "Ubuntu",
                "--",
                "env",
                "DINKSTER_CLI_BIN=/tmp/dk_wsl/target/release/dinkster-cli",
                "LD_LIBRARY_PATH=/usr/lib/wsl/lib:/mnt/d/dinkster-win-lane/wsl_bin/libs",
                "python3",
                "-u",
                "/tmp/dk_wsl_ext4_bench.py",
            ],
            text=True,
        )
    finally:
        subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "rm", "-f", "/tmp/dk_wsl_ext4_bench.py"], check=False)

    for ln in out_txt.splitlines():
        if ln.startswith("WSL2_EXT4_JSON:"):
            res = json.loads(ln[len("WSL2_EXT4_JSON:") :])
            print("  WSL2 ext4 Full 24 GiB (Z-Image 1024x1024, 4 steps):", res["z_image_1024_4step_full_24gib"])
            print("  WSL2 ext4 Tight 8 GiB (Z-Image 1024x1024, 4 steps):", res["z_image_1024_4step_tight_8gib_streaming"])
            print("  WSL2 ext4 Elastic Theft & Recovery:", res["elastic_theft_and_recovery_256x256_4step"])
            return res
    raise RuntimeError(f"Missing WSL2_EXT4_JSON output: {out_txt}")


def _run_dinkster_windows_workloads(cli_bin: pathlib.Path, models: dict[str, pathlib.Path]) -> dict[str, Any]:
    print("\n=== [Part 2a] Benchmarking Dinkster Native Windows 11 (RTX 5090) Cold & Warm Steady-State ===")
    sig4 = [1.0, 0.75, 0.5, 0.25, 0.0]
    results: dict[str, Any] = {}

    # 1. SDXL Turbo 1024x1024, 4 steps Euler CFG=1.0, Full VRAM
    xl_x = _make_f32_wire("x", (1, 4, 128, 128), seed=303, scale=1.0)
    xl_c = _make_f32_wire("context", (1, 77, 2048), seed=404, scale=0.2)
    xl_y = _make_f32_wire("y", (1, 2816), seed=505, scale=0.2)
    with spawn_dinkster_daemon(budget_gib=24.0, cli_bin=cli_bin) as client:
        t0 = time.perf_counter()
        r0 = client.diffusion_sample(models["sdxl"], x=xl_x, context=xl_c, pooled=xl_y, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert r0.header.get("ok")
        for _ in range(2):
            client.diffusion_sample(models["sdxl"], x=xl_x, context=xl_c, pooled=xl_y, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        warm_runs = []
        for _ in range(5):
            t1 = time.perf_counter()
            client.diffusion_sample(models["sdxl"], x=xl_x, context=xl_c, pooled=xl_y, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
            warm_runs.append((time.perf_counter() - t1) * 1000.0)
        st = client.status()
        med = statistics.median(warm_runs)
        results["sdxl_1024_4step_full"] = {
            "cold_load_and_sample_ms": cold_ms,
            "warm_median_ms": med,
            "warm_ms_per_step": med / 4.0,
            "vmm_bytes": st["allocated_vmm_bytes"],
            "nonlocal_spill_bytes": st.get("max_nonlocal_spill_bytes", 0),
        }
        print(f"  Dinkster SDXL 1024x1024 (4 steps): cold={cold_ms:.1f} ms | warm={med:.1f} ms ({med/4.0:.1f} ms/step)")

    # 2. Z-Image-Turbo BF16 (11.46 GiB) 1024x1024, 4 steps Euler CFG=1.0, Full 24 GiB VRAM
    z_x = _make_f32_wire("x", (1, 16, 128, 128), seed=101, scale=1.0)
    z_c = _make_f32_wire("context", (1, 32, 2560), seed=202, scale=0.2)
    with spawn_dinkster_daemon(budget_gib=24.0, cli_bin=cli_bin) as client:
        t0 = time.perf_counter()
        r0 = client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert r0.header.get("ok")
        for _ in range(2):
            client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        warm_runs = []
        for _ in range(5):
            t1 = time.perf_counter()
            client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
            warm_runs.append((time.perf_counter() - t1) * 1000.0)
        st = client.status()
        med = statistics.median(warm_runs)
        results["z_image_1024_4step_full"] = {
            "cold_load_and_sample_ms": cold_ms,
            "warm_median_ms": med,
            "warm_ms_per_step": med / 4.0,
            "vmm_bytes": st["allocated_vmm_bytes"],
            "nonlocal_spill_bytes": st.get("max_nonlocal_spill_bytes", 0),
        }
        print(f"  Dinkster Z-Image BF16 1024x1024 Full VRAM (4 steps): cold={cold_ms:.1f} ms | warm={med:.1f} ms ({med/4.0:.1f} ms/step)")

    # 3. Z-Image-Turbo BF16 (11.46 GiB) 1024x1024, 4 steps Euler CFG=1.0, Strict 8.0 GiB Cap (Streaming!)
    with spawn_dinkster_daemon(budget_gib=8.0, cli_bin=cli_bin) as client:
        t0 = time.perf_counter()
        r0 = client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert r0.header.get("ok")
        for _ in range(2):
            client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        warm_runs = []
        for _ in range(5):
            t1 = time.perf_counter()
            client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
            warm_runs.append((time.perf_counter() - t1) * 1000.0)
        st = client.status()
        med = statistics.median(warm_runs)
        results["z_image_1024_4step_8gib_cap"] = {
            "cold_load_and_sample_ms": cold_ms,
            "warm_median_ms": med,
            "warm_ms_per_step": med / 4.0,
            "vmm_bytes": st["allocated_vmm_bytes"],
            "nonlocal_spill_bytes": st.get("max_nonlocal_spill_bytes", 0),
        }
        print(f"  Dinkster Z-Image BF16 1024x1024 8.0 GiB Cap (4 steps): cold={cold_ms:.1f} ms | warm={med:.1f} ms ({med/4.0:.1f} ms/step)")

    # 4. Wan 2.1 T2V 1.3B FP16 (2.64 GiB) 512x512x17 ([1, 16, 5, 64, 64]), 4 steps Euler CFG=1.0, Full VRAM
    w_x = _make_f32_wire("x", (1, 16, 5, 64, 64), seed=601, scale=1.0)
    w_c = _make_f32_wire("context", (1, 77, 4096), seed=602, scale=0.2)
    with spawn_dinkster_daemon(budget_gib=24.0, cli_bin=cli_bin) as client:
        t0 = time.perf_counter()
        r0 = client.diffusion_sample(models["wan_1_3b"], x=w_x, context=w_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        assert r0.header.get("ok")
        for _ in range(2):
            client.diffusion_sample(models["wan_1_3b"], x=w_x, context=w_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
        warm_runs = []
        for _ in range(5):
            t1 = time.perf_counter()
            client.diffusion_sample(models["wan_1_3b"], x=w_x, context=w_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
            warm_runs.append((time.perf_counter() - t1) * 1000.0)
        st = client.status()
        med = statistics.median(warm_runs)
        results["wan_512x512x17_4step_full"] = {
            "cold_load_and_sample_ms": cold_ms,
            "warm_median_ms": med,
            "warm_ms_per_step": med / 4.0,
            "vmm_bytes": st["allocated_vmm_bytes"],
            "nonlocal_spill_bytes": st.get("max_nonlocal_spill_bytes", 0),
        }
        print(f"  Dinkster Wan 2.1 1.3B 512x512x17 (4 steps): cold={cold_ms:.1f} ms | warm={med:.1f} ms ({med/4.0:.1f} ms/step)")

    return results


def _run_comfyui_single_case(case_name: str, ckpt_path: str, mode: str) -> dict[str, Any]:
    """Runs one isolated ComfyUI + comfy-aimdo workload in F:\\ComfyUI\\venv\\Scripts\\python.exe -B
    so cold load, warm steady-state, and WDDM D3DKMT Local/NonLocal usage are uncontaminated across cases.
    """
    comfy_py = pathlib.Path(r"F:\ComfyUI\venv\Scripts\python.exe")
    worker = r"""
import ctypes, gc, json, statistics, sys, time

case_name = sys.argv[1]
ckpt_path = sys.argv[2]
mode = sys.argv[3]

# Configure ComfyUI CLI flags BEFORE importing comfy modules:
if mode == "8gib_lowvram":
    sys.argv = ["comfy_bench", "--lowvram", "--reserve-vram", "23.8"]
else:
    sys.argv = ["comfy_bench"]

sys.path.insert(0, r"F:\ComfyUI")

# D3DKMT WDDM segment probe for ComfyUI process itself:
class LUID(ctypes.Structure):
    _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

class D3DKMT_OPENADAPTERFROMLUID(ctypes.Structure):
    _fields_ = [("AdapterLuid", LUID), ("hAdapter", ctypes.c_uint32)]

class D3DKMT_QUERYVIDEOMEMORYINFO(ctypes.Structure):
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

def query_d3dkmt():
    gdi = ctypes.WinDLL("gdi32.dll")
    gdi.D3DKMTOpenAdapterFromLuid.argtypes = [ctypes.POINTER(D3DKMT_OPENADAPTERFROMLUID)]
    gdi.D3DKMTOpenAdapterFromLuid.restype = ctypes.c_int32
    gdi.D3DKMTQueryVideoMemoryInfo.argtypes = [ctypes.POINTER(D3DKMT_QUERYVIDEOMEMORYINFO)]
    gdi.D3DKMTQueryVideoMemoryInfo.restype = ctypes.c_int32
    cuda = ctypes.WinDLL("nvcuda.dll")
    cuda.cuInit.argtypes = [ctypes.c_uint32]
    cuda.cuInit.restype = ctypes.c_int32
    cuda.cuDeviceGetLuid.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int32]
    cuda.cuDeviceGetLuid.restype = ctypes.c_int32
    cuda.cuInit(0)
    luid_buf = (ctypes.c_char * 8)()
    mask = ctypes.c_uint32(0)
    cuda.cuDeviceGetLuid(luid_buf, ctypes.byref(mask), 0)
    oa = D3DKMT_OPENADAPTERFROMLUID()
    ctypes.memmove(ctypes.byref(oa.AdapterLuid), luid_buf, 8)
    gdi.D3DKMTOpenAdapterFromLuid(ctypes.byref(oa))
    loc = D3DKMT_QUERYVIDEOMEMORYINFO()
    loc.hAdapter = oa.hAdapter
    loc.MemorySegmentGroup = 0
    gdi.D3DKMTQueryVideoMemoryInfo(ctypes.byref(loc))
    nloc = D3DKMT_QUERYVIDEOMEMORYINFO()
    nloc.hAdapter = oa.hAdapter
    nloc.MemorySegmentGroup = 1
    gdi.D3DKMTQueryVideoMemoryInfo(ctypes.byref(nloc))
    return int(loc.CurrentUsage), int(nloc.CurrentUsage)

import torch
import comfy.model_management as mm
import comfy.samplers as c_samp
import comfy.sd as c_sd

dev = mm.get_torch_device()
torch.cuda.init()
_ = torch.empty(1, device=dev)
loc_base, nloc_base = query_d3dkmt()

sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], dtype=torch.float32, device=dev)
sampler = c_samp.ksampler("euler")

t_cold0 = time.perf_counter()
if case_name == "sdxl_1024_4step_full":
    mp, _, _, _ = c_sd.load_checkpoint_guess_config(ckpt_path, output_vae=False, output_clip=False)
    noise = torch.randn((1, 4, 128, 128), device=dev, dtype=torch.float32)
    latent = torch.zeros_like(noise)
    txt = torch.randn((1, 77, 2048), device=dev, dtype=torch.float16)
    pooled = torch.randn((1, 1280), device=dev, dtype=torch.float16)
    pos = [[txt, {"pooled_output": pooled}]]
    neg = [[torch.zeros_like(txt), {"pooled_output": torch.zeros_like(pooled)}]]
elif case_name in ("z_image_1024_4step_full", "z_image_1024_4step_8gib_cap"):
    mp = c_sd.load_diffusion_model(ckpt_path)
    noise = torch.randn((1, 16, 128, 128), device=dev, dtype=torch.float32)
    latent = torch.zeros_like(noise)
    txt = torch.randn((1, 32, 2560), device=dev, dtype=torch.bfloat16)
    pos = [[txt, {}]]
    neg = [[torch.zeros_like(txt), {}]]
elif case_name == "wan_512x512x17_4step_full":
    mp = c_sd.load_diffusion_model(ckpt_path)
    noise = torch.randn((1, 16, 5, 64, 64), device=dev, dtype=torch.float32)
    latent = torch.zeros_like(noise)
    txt = torch.randn((1, 77, 4096), device=dev, dtype=torch.float16)
    pos = [[txt, {}]]
    neg = [[torch.zeros_like(txt), {}]]
else:
    raise ValueError(case_name)

def run_once():
    guider = c_samp.CFGGuider(mp)
    guider.set_conds(pos, neg)
    guider.set_cfg(1.0)
    out = guider.sample(noise.clone(), latent.clone(), sampler, sigmas, seed=42, disable_pbar=True)
    torch.cuda.synchronize()
    return out

_ = run_once()
cold_ms = (time.perf_counter() - t_cold0) * 1000.0
loc_cold, nloc_cold = query_d3dkmt()

for _ in range(2):
    _ = run_once()

warm_runs = []
max_loc = loc_cold
max_nloc = nloc_cold
for _ in range(5):
    t1 = time.perf_counter()
    _ = run_once()
    warm_runs.append((time.perf_counter() - t1) * 1000.0)
    lc, nlc = query_d3dkmt()
    max_loc = max(max_loc, lc)
    max_nloc = max(max_nloc, nlc)

med = statistics.median(warm_runs)
res = {
    "torch_version": torch.__version__,
    "vram_state": str(mm.vram_state),
    "aimdo_active": bool(getattr(mm, "AIMDO_ENABLED", False) or "comfy_aimdo" in sys.modules),
    "cold_load_and_sample_ms": cold_ms,
    "warm_median_ms": med,
    "warm_ms_per_step": med / 4.0,
    "d3dkmt_peak_local_bytes": max_loc,
    "d3dkmt_nonlocal_delta_bytes": max(0, max_nloc - nloc_base),
}
print("COMFY_CASE_JSON:" + json.dumps(res), flush=True)
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Keep ComfyUI's own cu130 wheel DLLs unshadowed by D:\dinkster-win-lane\cuda\bin (cu129):
    env["PATH"] = ";".join(
        p for p in env.get("PATH", "").split(";") if "dinkster-win-lane\\cuda" not in p.lower()
    )
    try:
        out_txt = subprocess.check_output(
            [str(comfy_py), "-B", "-c", worker, case_name, ckpt_path, mode],
            env=env,
            text=True,
            stderr=subprocess.STDOUT,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"ComfyUI subprocess failed (code={exc.returncode}) for {case_name}:\n{exc.output}") from exc
    for ln in out_txt.splitlines():
        if ln.startswith("COMFY_CASE_JSON:"):
            return json.loads(ln[len("COMFY_CASE_JSON:") :])
    raise RuntimeError(f"ComfyUI benchmark failed for {case_name}:\n{out_txt}")


def _run_physical_8gib_vram_streaming_head_to_head(cli_bin: pathlib.Path, models: dict[str, pathlib.Path]) -> dict[str, Any]:
    """Holds ~22 GiB of real physical VRAM in an external CUDA process on the 32 GiB RTX 5090
    (leaving ~8.25 GiB physical free VRAM), forcing BOTH ComfyUI (`comfy-aimdo`) AND Dinkster
    (`BlockStreamer`) to genuinely stream the 11.46 GiB `Z-Image-Turbo BF16` model (`1024x1024`, 4 steps)
    under identical physical WDDM pressure.
    """
    from run_windows_wddm_hardening import _query_raw_cuda_free_total, _spawn_external_vram_thief, _stop_vram_thief

    print("\n=== [Part 2c] Real Physical 8.2 GiB Free-VRAM Head-to-Head (22 GiB External VRAM Held): Dinkster vs ComfyUI + comfy-aimdo ===")
    free_before, _ = _query_raw_cuda_free_total()
    leave_bytes = int(8.25 * (1024**3))
    steal_bytes = max(4 * (1024**3), free_before - leave_bytes)

    thief_proc, thief_file = _spawn_external_vram_thief(steal_bytes)
    try:
        stolen_actual = int(thief_file.read_text(encoding="ascii").strip())
        free_constrained, _ = _query_raw_cuda_free_total()
        print(
            f"  External process holding {stolen_actual / (1024**3):.2f} GiB -> "
            f"Real physical free VRAM = {free_constrained / (1024**3):.2f} GiB"
        )

        sig4 = [1.0, 0.75, 0.5, 0.25, 0.0]
        z_x = _make_f32_wire("x", (1, 16, 128, 128), seed=101, scale=1.0)
        z_c = _make_f32_wire("context", (1, 32, 2560), seed=202, scale=0.2)
        with spawn_dinkster_daemon(budget_gib=24.0, cli_bin=cli_bin) as client:
            t0 = time.perf_counter()
            r0 = client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
            dk_cold_ms = (time.perf_counter() - t0) * 1000.0
            assert r0.header.get("ok")
            for _ in range(2):
                client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
            dk_warm_runs = []
            for _ in range(5):
                t1 = time.perf_counter()
                client.diffusion_sample(models["z_image_bf16"], x=z_x, context=z_c, sigmas=sig4, sampler="euler", cfg=1.0, zero_copy_cuda_ipc=False)
                dk_warm_runs.append((time.perf_counter() - t1) * 1000.0)
            st_dk = client.status()
            dk_med = statistics.median(dk_warm_runs)
            dk_spill = int(st_dk.get("max_nonlocal_spill_bytes", 0))
            dk_vmm = int(st_dk["allocated_vmm_bytes"])

        comfy_res = _run_comfyui_single_case("z_image_1024_4step_full", str(models["z_image_bf16"]), "full")

        warm_speedup = comfy_res["warm_median_ms"] / dk_med
        cold_speedup = comfy_res["cold_load_and_sample_ms"] / dk_cold_ms
        print(
            f"  Physical {free_constrained / (1024**3):.2f} GiB Free VRAM (11.46 GiB Z-Image 1024x1024, 4 steps):\n"
            f"    ComfyUI + comfy-aimdo: cold={comfy_res['cold_load_and_sample_ms']:.1f} ms | "
            f"warm={comfy_res['warm_median_ms']:.1f} ms ({comfy_res['warm_ms_per_step']:.1f} ms/step) | "
            f"Local={comfy_res['d3dkmt_peak_local_bytes']/(1024**3):.2f} GiB | "
            f"NonLocal delta={comfy_res['d3dkmt_nonlocal_delta_bytes']/(1024**2):.1f} MiB\n"
            f"    Dinkster BlockStreamer: cold={dk_cold_ms:.1f} ms | "
            f"warm={dk_med:.1f} ms ({dk_med/4.0:.1f} ms/step) | "
            f"VMM={dk_vmm/(1024**3):.2f} GiB | NonLocal spill={dk_spill} B\n"
            f"    -> Dinkster is {warm_speedup:.2f}x faster warm ({cold_speedup:.2f}x faster cold) under physical VRAM streaming!"
        )
        return {
            "external_vram_held_bytes": stolen_actual,
            "physical_free_vram_bytes": free_constrained,
            "dinkster": {
                "cold_load_and_sample_ms": dk_cold_ms,
                "warm_median_ms": dk_med,
                "warm_ms_per_step": dk_med / 4.0,
                "vmm_bytes": dk_vmm,
                "nonlocal_spill_bytes": dk_spill,
            },
            "comfyui_aimdo": comfy_res,
            "dinkster_warm_speedup_vs_comfyui_aimdo": warm_speedup,
            "dinkster_cold_speedup_vs_comfyui_aimdo": cold_speedup,
        }
    finally:
        _stop_vram_thief(thief_proc, thief_file)


def main() -> None:
    if platform.system() != "Windows":
        raise SystemExit("Must be invoked on the Native Windows 11 host.")

    cli_bin = find_dinkster_cli_binary()
    models = _discover_models()
    out_dir = REPO_ROOT / "benches" / "results" / "windows_wddm_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "windows_comfyui_and_wsl2_ext4_comparison.json"
    if "--physical-8g-only" in sys.argv and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing["physical_8gib_vram_streaming_head_to_head"] = _run_physical_8gib_vram_streaming_head_to_head(cli_bin, models)
        out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {out_path} with physical_8gib_vram_streaming_head_to_head!")
        return
    cache_path = out_dir / "_partial_dk_wsl2_cache.json"

    if "--reuse-dinkster" in sys.argv and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        wsl2_ext4 = cached["wsl2_native_ext4_suite"]
        dk_win = cached["dinkster_windows_native"]
    else:
        wsl2_ext4 = _run_wsl2_native_ext4_suite()
        dk_win = _run_dinkster_windows_workloads(cli_bin, models)
        cache_path.write_text(
            json.dumps({"wsl2_native_ext4_suite": wsl2_ext4, "dinkster_windows_native": dk_win}, indent=2),
            encoding="utf-8",
        )

    print("\n=== [Part 2b] Benchmarking ComfyUI (PyTorch 2.10+cu130 + comfy-aimdo + comfy_kitchen) on Native Windows 11 ===")
    comfy_cases = [
        ("sdxl_1024_4step_full", str(models["sdxl"]), "full"),
        ("z_image_1024_4step_full", str(models["z_image_bf16"]), "full"),
        ("z_image_1024_4step_8gib_cap", str(models["z_image_bf16"]), "8gib_lowvram"),
        ("wan_512x512x17_4step_full", str(models["wan_1_3b"]), "full"),
    ]
    comfy_win: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}
    for cname, cpath, cmode in comfy_cases:
        cres = _run_comfyui_single_case(cname, cpath, cmode)
        comfy_win[cname] = cres
        dres = dk_win[cname]
        warm_speedup = cres["warm_median_ms"] / dres["warm_median_ms"]
        cold_speedup = cres["cold_load_and_sample_ms"] / dres["cold_load_and_sample_ms"]
        comparisons[cname] = {
            "dinkster_warm_ms": dres["warm_median_ms"],
            "dinkster_warm_ms_per_step": dres["warm_ms_per_step"],
            "comfyui_warm_ms": cres["warm_median_ms"],
            "comfyui_warm_ms_per_step": cres["warm_ms_per_step"],
            "dinkster_warm_speedup_vs_comfyui": warm_speedup,
            "dinkster_cold_ms": dres["cold_load_and_sample_ms"],
            "comfyui_cold_ms": cres["cold_load_and_sample_ms"],
            "dinkster_cold_speedup_vs_comfyui": cold_speedup,
        }
        print(
            f"  {cname:30s}: ComfyUI warm={cres['warm_median_ms']:7.1f} ms ({cres['warm_ms_per_step']:6.1f} ms/step, {cres['vram_state']}) "
            f"vs Dinkster warm={dres['warm_median_ms']:7.1f} ms ({dres['warm_ms_per_step']:6.1f} ms/step) "
            f"-> Dinkster {warm_speedup:.2f}x faster warm ({cold_speedup:.2f}x cold)!"
        )

    phys_8g = _run_physical_8gib_vram_streaming_head_to_head(cli_bin, models)

    out = {
        "wsl2_native_ext4_suite": wsl2_ext4,
        "dinkster_windows_native": dk_win,
        "comfyui_windows_native": comfy_win,
        "head_to_head_speedups": comparisons,
        "physical_8gib_vram_streaming_head_to_head": phys_8g,
    }
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    cache_path.unlink(missing_ok=True)
    print(f"\nALL WSL2 EXT4 & WINDOWS COMFYUI HEAD-TO-HEAD BENCHMARKS COMPLETED! Saved to {out_path}")


if __name__ == "__main__":
    main()
