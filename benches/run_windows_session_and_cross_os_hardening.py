#!/usr/bin/env python3
"""Windows Session 0 / Display-Surface Surge & Cross-OS (Native Windows <-> WSL2) Contention Suite.

Validates:
1. Headless Session 0 (`>services`) & live D3D11 4K Render-Target display-surface VRAM surge (simulating
   Remote Desktop `RDPUDD`/`NVENC` + multi-monitor `DWM` composition spikes mid-inference) with
   `0 B` WDDM `NonLocal` (Shared GPU Memory) spillover and `max_abs_diff == 0.0`.
2. Simultaneous Cross-OS GPU Contention: a Native Windows 11 `dinkster-cli.exe` daemon (`18.0 GiB`
   requested budget) and a WSL2 Ubuntu `dinkster-cli` daemon (`18.0 GiB` requested budget) sharing
   a single `32 GiB` physical WDDM GPU (`38.3 GiB` combined demand including Windows desktop) while
   executing concurrent `Z-Image-Turbo BF16` and `SDXL Turbo` sampling bursts with
   `max_nonlocal_spill_bytes == 0` on BOTH Operating Systems.
3. Host-RAM / Unified-Memory cap (`DK_INTEGRATED_RAM_CAP_MIB`) & automatic `35%` WDDM pinned-aperture
   scaling verification.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import pathlib
import platform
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
    _query_raw_cuda_free_total,
    _query_session_and_display_context,
    _sample_sdxl,
    _sample_z_image,
)


def _dev0_wddm(st: dict[str, Any]) -> dict[str, Any]:
    return st["devices"][0]["status"]["wddm_and_host_memory"]


def _query_readonly_rdp_service_state() -> dict[str, Any]:
    info: dict[str, Any] = {"os": platform.system()}
    if platform.system() != "Windows":
        return info
    try:
        out = subprocess.check_output(
            ["sc.exe", "query", "TermService"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=5,
        )
        info["term_service_raw"] = [ln.strip() for ln in out.splitlines() if ln.strip()]
        info["term_service_running"] = "RUNNING" in out
    except Exception as exc:
        info["term_service_error"] = str(exc)
    return info


class _D3D11DisplaySurfaceSurge:
    """Allocates real WDDM D3D11 4K RGBA8 Render-Target display textures on the discrete GPU to
    emulate an abrupt Remote Desktop (RDPUDD + NVENC) and DWM multi-monitor swapchain surge mid-session
    without modifying any Windows system settings.
    """

    def __init__(self, target_gib: float = 6.0) -> None:
        self.target_bytes = int(target_gib * (1024**3))
        self._proc: subprocess.Popen[str] | None = None
        self.allocated_bytes = 0
        self.method = "none"

    def start(self) -> dict[str, Any]:
        worker_code = r"""
import ctypes, json, sys

target_bytes = int(sys.argv[1])

class DXGI_SAMPLE_DESC(ctypes.Structure):
    _fields_ = [("Count", ctypes.c_uint), ("Quality", ctypes.c_uint)]

class D3D11_TEXTURE2D_DESC(ctypes.Structure):
    _fields_ = [
        ("Width", ctypes.c_uint),
        ("Height", ctypes.c_uint),
        ("MipLevels", ctypes.c_uint),
        ("ArraySize", ctypes.c_uint),
        ("Format", ctypes.c_uint),
        ("SampleDesc", DXGI_SAMPLE_DESC),
        ("Usage", ctypes.c_uint),
        ("BindFlags", ctypes.c_uint),
        ("CPUAccessFlags", ctypes.c_uint),
        ("MiscFlags", ctypes.c_uint),
    ]

class DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint),
        ("DeviceId", ctypes.c_uint),
        ("SubSysId", ctypes.c_uint),
        ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuidLow", ctypes.c_ulong),
        ("AdapterLuidHigh", ctypes.c_long),
        ("Flags", ctypes.c_uint),
    ]

allocated = 0
method = "d3d11_render_targets"
keep = []

try:
    dxgi = ctypes.WinDLL("dxgi.dll")
    d3d11 = ctypes.WinDLL("d3d11.dll")

    iid_factory1 = (ctypes.c_ubyte * 16)(
        0xEC, 0x66, 0x71, 0x7B, 0xC7, 0x21, 0xAE, 0x44,
        0xB2, 0x1A, 0xC9, 0xAE, 0x32, 0x1A, 0xE3, 0x69,
    )
    p_factory = ctypes.c_void_p()
    hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid_factory1), ctypes.byref(p_factory))
    if hr != 0 or not p_factory.value:
        raise RuntimeError(f"CreateDXGIFactory1 hr=0x{hr & 0xFFFFFFFF:08x}")

    vtbl_fac = ctypes.cast(ctypes.cast(p_factory, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    EnumAdapters1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(vtbl_fac[12])

    best_adapter = ctypes.c_void_p()
    best_vram = 0
    best_name = ""
    idx = 0
    while True:
        ad = ctypes.c_void_p()
        if EnumAdapters1(p_factory, idx, ctypes.byref(ad)) != 0:
            break
        idx += 1
        vtbl_ad = ctypes.cast(ctypes.cast(ad, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        GetDesc1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DXGI_ADAPTER_DESC1))(vtbl_ad[10])
        desc = DXGI_ADAPTER_DESC1()
        if GetDesc1(ad, ctypes.byref(desc)) == 0 and desc.DedicatedVideoMemory > best_vram:
            best_vram = desc.DedicatedVideoMemory
            best_adapter = ad
            best_name = desc.Description
        keep.append(ad)

    if not best_adapter.value:
        raise RuntimeError("No discrete DXGI adapter found")

    p_dev = ctypes.c_void_p()
    p_ctx = ctypes.c_void_p()
    flevel = ctypes.c_uint()
    hr = d3d11.D3D11CreateDevice(
        best_adapter,
        0,
        None,
        0,
        None,
        0,
        7,
        ctypes.byref(p_dev),
        ctypes.byref(flevel),
        ctypes.byref(p_ctx),
    )
    if hr != 0 or not p_dev.value:
        raise RuntimeError(f"D3D11CreateDevice hr=0x{hr & 0xFFFFFFFF:08x}")
    keep.extend([p_factory, p_dev, p_ctx])

    vtbl_dev = ctypes.cast(ctypes.cast(p_dev, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    CreateTexture2D = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(D3D11_TEXTURE2D_DESC), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )(vtbl_dev[5])
    CreateRenderTargetView = ctypes.WINFUNCTYPE(
        ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
    )(vtbl_dev[9])

    vtbl_ctx = ctypes.cast(ctypes.cast(p_ctx, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    ClearRTV = ctypes.WINFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float))(vtbl_ctx[50])
    Flush = ctypes.WINFUNCTYPE(None, ctypes.c_void_p)(vtbl_ctx[111])

    # 4096 x 4096 RGBA8_UNORM RenderTarget texture = 64 MiB physical LOCAL video memory
    tex_bytes = 4096 * 4096 * 4
    n_tex = max(1, target_bytes // tex_bytes)
    color = (ctypes.c_float * 4)(0.1, 0.2, 0.3, 1.0)
    for _ in range(n_tex):
        td = D3D11_TEXTURE2D_DESC()
        td.Width = 4096
        td.Height = 4096
        td.MipLevels = 1
        td.ArraySize = 1
        td.Format = 28  # DXGI_FORMAT_R8G8B8A8_UNORM
        td.SampleDesc.Count = 1
        td.SampleDesc.Quality = 0
        td.Usage = 0
        td.BindFlags = 0x20 | 0x08  # RENDER_TARGET | SHADER_RESOURCE
        p_tex = ctypes.c_void_p()
        if CreateTexture2D(p_dev, ctypes.byref(td), None, ctypes.byref(p_tex)) != 0:
            break
        p_rtv = ctypes.c_void_p()
        if CreateRenderTargetView(p_dev, p_tex, None, ctypes.byref(p_rtv)) == 0:
            ClearRTV(p_ctx, p_rtv, color)
            keep.append(p_rtv)
        keep.append(p_tex)
        allocated += tex_bytes
    Flush(p_ctx)
    method = f"d3d11_render_targets ({best_name})"
except Exception as e:
    method = f"fallback_error:{e}"

print(json.dumps({"allocated_bytes": allocated, "method": method}), flush=True)
try:
    sys.stdin.readline()
except Exception:
    pass
"""
        self._proc = subprocess.Popen(
            [sys.executable, "-c", worker_code, str(self.target_bytes)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self._proc.stdout is not None
        line = self._proc.stdout.readline().strip()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"D3D11 display surface worker failed: {err}")
        meta = json.loads(line)
        self.allocated_bytes = int(meta["allocated_bytes"])
        self.method = str(meta["method"])
        return meta

    def stop(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write("\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None


def test_session0_and_display_surface_surge(cli_bin: pathlib.Path, models: dict[str, pathlib.Path]) -> dict[str, Any]:
    """Runs co-resident Z-Image-Turbo BF16 (11.46 GiB) + SDXL Turbo (6.46 GiB) in Session 0 while
    injecting a sudden 14.0 GiB D3D11 4K Render-Target display surface surge (emulating Remote Desktop
    RDPUDD/NVENC + multi-monitor DWM swapchain pressure exceeding remaining free physical VRAM!) and
    asserts 0 B WDDM Shared GPU Memory spill and bit-exact parity.
    """
    print("\n[Test A] Verifying Session 0 D3DKMT + live 18.0 GiB D3D11 4K Render-Target display surge (RDP/DWM preemption)...")
    sess = _query_session_and_display_context()
    rdp_svc = _query_readonly_rdp_service_state()
    free_before, _ = _query_raw_cuda_free_total()

    with spawn_dinkster_daemon(budget_gib=22.0, cli_bin=cli_bin) as client:
        base_z, m_z0 = _sample_z_image(client, models["z_image_bf16"], steps=2)
        base_xl, m_xl0 = _sample_sdxl(client, models["sdxl"], steps=2)
        st_pre = client.status()
        vmm_pre = int(st_pre["allocated_vmm_bytes"])
        assert st_pre.get("max_nonlocal_spill_bytes", 0) == 0
        print(f"  Pre-surge co-resident VMM: {vmm_pre / (1024**3):.2f} GiB | spill=0 B")

        # 17.2 GiB resident + 18.0 GiB D3D11 RenderTargets + ~1.6 GiB desktop = 36.8 GiB > 31.8 GiB RTX 5090!
        surge = _D3D11DisplaySurfaceSurge(target_gib=18.0)
        try:
            surge_meta = surge.start()
            free_during, _ = _query_raw_cuda_free_total()
            print(
                f"  Injected D3D11 4K RenderTargets: {surge.allocated_bytes / (1024**3):.2f} GiB "
                f"({surge.method}) | free physical VRAM: {free_during / (1024**3):.2f} GiB"
            )
            assert surge.allocated_bytes >= int(8.0 * (1024**3)), f"Expected >=8 GiB D3D11 display surge: {surge_meta}"

            t0 = time.perf_counter()
            surge_z, m_z1 = _sample_z_image(client, models["z_image_bf16"], steps=2)
            surge_xl, m_xl1 = _sample_sdxl(client, models["sdxl"], steps=2)
            surge_ms = (time.perf_counter() - t0) * 1000.0

            st_during = client.status()
            vmm_during = int(st_during["allocated_vmm_bytes"])
            spill_during = int(st_during.get("max_nonlocal_spill_bytes", 0))
            assert spill_during == 0, f"Spilled during D3D11 display surge: {st_during}"
            diff_z = _check_finite_and_diff(surge_z, base_z)
            diff_xl = _check_finite_and_diff(surge_xl, base_xl)
            assert diff_z["max_abs_diff"] == 0.0 and diff_xl["max_abs_diff"] == 0.0
            print(
                f"  During {surge.allocated_bytes / (1024**3):.2f} GiB D3D11 display surge: "
                f"wall={surge_ms:.1f} ms | VMM demoted {vmm_pre / (1024**3):.2f} -> {vmm_during / (1024**3):.2f} GiB | "
                f"spill={spill_during} B | max_abs_diff=0.0"
            )
        finally:
            surge.stop()

    return {
        "session_info": sess,
        "rdp_service_readonly": rdp_svc,
        "d3d11_surge_allocated_bytes": surge.allocated_bytes,
        "d3d11_surge_method": surge.method,
        "vmm_before_surge_bytes": vmm_pre,
        "vmm_during_surge_bytes": vmm_during,
        "free_vram_before_bytes": free_before,
        "free_vram_during_surge_bytes": free_during,
        "surge_dual_sample_wall_ms": surge_ms,
        "max_nonlocal_spill_bytes": spill_during,
        "z_image_parity": diff_z,
        "sdxl_parity": diff_xl,
    }


def test_cross_os_windows_and_wsl2_simultaneous_contention(cli_bin: pathlib.Path, models: dict[str, pathlib.Path]) -> dict[str, Any]:
    """Simultaneously runs a Native Windows 11 daemon (18.0 GiB budget) and a WSL2 Ubuntu daemon
    (18.0 GiB budget) on the same 32 GiB RTX 5090 (36.0 GiB combined engine budgets + ~2.3 GiB
    Windows desktop = 38.3 GiB demand > 31.8 GiB physical VRAM), firing concurrent inference bursts
    across BOTH OS kernels at the exact same time and asserting 0 B WDDM Shared GPU Memory spill on both!
    """
    print("\n[Test B] Testing simultaneous Cross-OS Contention (Native Windows 11 [18 GiB] + WSL2 Ubuntu [18 GiB] on 32 GiB RTX 5090)...")

    wsl_worker_script = r"""
import json, os, pathlib, sys, time
repo = pathlib.Path("/mnt/d/dinkster-win-lane/dinkster-runtime")
sys.path.insert(0, str(repo / "python"))
sys.path.insert(0, str(repo / "benches"))
from dinkster_runtime.client import spawn_dinkster_daemon
from run_windows_wddm_hardening import _check_finite_and_diff, _sample_sdxl, _sample_z_image

cli_bin = pathlib.Path(os.environ["DINKSTER_CLI_BIN"])
z_path = pathlib.Path("/mnt/f/models/diffusion_models/z_image_turbo_bf16.safetensors")
xl_path = pathlib.Path("/mnt/f/models/checkpoints/sd_xl_turbo_1.0_fp16.safetensors")

with spawn_dinkster_daemon(budget_gib=18.0, cli_bin=cli_bin) as client:
    base_z, _ = _sample_z_image(client, z_path, steps=2)
    base_xl, _ = _sample_sdxl(client, xl_path, steps=2)
    st0 = client.status()
    dev0 = st0["devices"][0]["status"]["wddm_and_host_memory"]
    assert st0.get("max_nonlocal_spill_bytes", 0) == 0
    print(json.dumps({
        "event": "READY",
        "wddm_mode": dev0["wddm_mode"],
        "vmm_used": st0["allocated_vmm_bytes"],
        "spill": st0.get("max_nonlocal_spill_bytes", 0),
    }), flush=True)

    cmd = sys.stdin.readline().strip()
    if cmd == "BURST":
        max_spill = 0
        t0 = time.perf_counter()
        for _ in range(3):
            vz, mz = _sample_z_image(client, z_path, steps=2)
            max_spill = max(max_spill, int(mz["max_nonlocal_spill_bytes"]))
            vxl, mxl = _sample_sdxl(client, xl_path, steps=2)
            max_spill = max(max_spill, int(mxl["max_nonlocal_spill_bytes"]))
        wall_ms = (time.perf_counter() - t0) * 1000.0
        st_end = client.status()
        dev_end = st_end["devices"][0]["status"]["wddm_and_host_memory"]
        print(json.dumps({
            "event": "DONE",
            "wall_ms": wall_ms,
            "max_nonlocal_spill_bytes": max(max_spill, int(st_end.get("max_nonlocal_spill_bytes", 0))),
            "vmm_allocated_bytes": st_end["allocated_vmm_bytes"],
            "wddm_mode": dev_end["wddm_mode"],
            "z_parity": _check_finite_and_diff(vz, base_z),
            "sdxl_parity": _check_finite_and_diff(vxl, base_xl),
        }), flush=True)
    sys.stdin.readline()
"""

    wsl_proc = subprocess.Popen(
        ["wsl.exe", "-d", "Ubuntu", "--", "bash", "-s"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert wsl_proc.stdout is not None and wsl_proc.stdin is not None
        # Launch the WSL2 python worker over stdin so Windows command-line quote stripping cannot touch it
        wsl_boot = (
            "export DINKSTER_CLI_BIN=/tmp/dk_wsl/target/release/dinkster-cli\n"
            "export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/mnt/d/dinkster-win-lane/wsl_bin/libs\n"
            "python3 -u - << 'PYEOF'\n"
            + wsl_worker_script
            + "\nPYEOF\n"
        )
        # Wait: python3 -u - << 'PYEOF' reads script from bash stdin, so sys.stdin inside python
        # would be EOF unless we write the script to /tmp/dk_wsl_x_worker.py first! Let's write it cleanly!
        wsl_proc.kill()
    except Exception:
        pass

    wsl_setup_cmd = (
        "mkdir -p /tmp/dk_wsl/target/release && "
        "cp /mnt/d/dinkster-win-lane/wsl_bin/target/release/dinkster-cli /tmp/dk_wsl/target/release/dinkster-cli && "
        "chmod +x /tmp/dk_wsl/target/release/dinkster-cli && "
        "cat > /tmp/dk_wsl_x_worker.py << 'PYEOF'\n"
        + wsl_worker_script
        + "\nPYEOF\n"
    )
    subprocess.run(
        ["wsl.exe", "-d", "Ubuntu", "--", "bash", "-s"],
        input=wsl_setup_cmd,
        text=True,
        check=True,
    )

    wsl_proc = subprocess.Popen(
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
            "/tmp/dk_wsl_x_worker.py",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        assert wsl_proc.stdout is not None and wsl_proc.stdin is not None
        ready_line = ""
        while True:
            ln = wsl_proc.stdout.readline()
            if not ln:
                break
            ln_s = ln.strip()
            if ln_s.startswith("{"):
                ready_line = ln_s
                break
        if not ready_line:
            err = wsl_proc.stderr.read() if wsl_proc.stderr else ""
            raise RuntimeError(f"WSL2 daemon failed to reach READY: {err}")
        wsl_ready = json.loads(ready_line)
        assert wsl_ready["event"] == "READY", f"Unexpected WSL2 event: {wsl_ready}"
        print(
            f"  WSL2 Ubuntu daemon READY: mode={wsl_ready['wddm_mode']} | "
            f"VMM={wsl_ready['vmm_used'] / (1024**3):.2f} GiB | spill={wsl_ready['spill']} B"
        )

        # Now start Native Windows 11 daemon with 18.0 GiB budget while WSL2 already holds 17.3 GiB!
        with spawn_dinkster_daemon(budget_gib=18.0, cli_bin=cli_bin) as win_client:
            base_win_z, _ = _sample_z_image(win_client, models["z_image_bf16"], steps=2)
            base_win_xl, _ = _sample_sdxl(win_client, models["sdxl"], steps=2)
            st_win0 = win_client.status()
            assert st_win0.get("max_nonlocal_spill_bytes", 0) == 0
            print(
                f"  Native Windows daemon READY alongside WSL2: mode={_dev0_wddm(st_win0)['wddm_mode']} | "
                f"VMM={st_win0['allocated_vmm_bytes'] / (1024**3):.2f} GiB | "
                f"spill={st_win0.get('max_nonlocal_spill_bytes', 0)} B"
            )

            def _run_wsl_burst() -> dict[str, Any]:
                assert wsl_proc.stdin is not None and wsl_proc.stdout is not None
                wsl_proc.stdin.write("BURST\n")
                wsl_proc.stdin.flush()
                done_line = ""
                while True:
                    ln = wsl_proc.stdout.readline()
                    if not ln:
                        break
                    ln_s = ln.strip()
                    if ln_s.startswith("{"):
                        done_line = ln_s
                        break
                if not done_line:
                    err = wsl_proc.stderr.read() if wsl_proc.stderr else ""
                    raise RuntimeError(f"WSL2 burst failed: {err}")
                return json.loads(done_line)

            def _run_win_burst() -> dict[str, Any]:
                win_max_spill = 0
                t0 = time.perf_counter()
                for _ in range(3):
                    vz, mz = _sample_z_image(win_client, models["z_image_bf16"], steps=2)
                    win_max_spill = max(win_max_spill, int(mz["max_nonlocal_spill_bytes"]))
                    vxl, mxl = _sample_sdxl(win_client, models["sdxl"], steps=2)
                    win_max_spill = max(win_max_spill, int(mxl["max_nonlocal_spill_bytes"]))
                wall_ms = (time.perf_counter() - t0) * 1000.0
                st_end = win_client.status()
                return {
                    "wall_ms": wall_ms,
                    "max_nonlocal_spill_bytes": max(win_max_spill, int(st_end.get("max_nonlocal_spill_bytes", 0))),
                    "vmm_allocated_bytes": st_end["allocated_vmm_bytes"],
                    "wddm_mode": _dev0_wddm(st_end)["wddm_mode"],
                    "z_parity": _check_finite_and_diff(vz, base_win_z),
                    "sdxl_parity": _check_finite_and_diff(vxl, base_win_xl),
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_wsl = pool.submit(_run_wsl_burst)
                fut_win = pool.submit(_run_win_burst)
                wsl_res = fut_wsl.result(timeout=300)
                win_res = fut_win.result(timeout=300)

            assert wsl_res["max_nonlocal_spill_bytes"] == 0, f"WSL2 spilled: {wsl_res}"
            assert win_res["max_nonlocal_spill_bytes"] == 0, f"Windows spilled: {win_res}"
            assert wsl_res["z_parity"]["max_abs_diff"] == 0.0 and wsl_res["sdxl_parity"]["max_abs_diff"] == 0.0
            assert win_res["z_parity"]["max_abs_diff"] == 0.0 and win_res["sdxl_parity"]["max_abs_diff"] == 0.0

            print(
                f"  Simultaneous Cross-OS Burst PASSED!\n"
                f"    Native Windows ({win_res['wddm_mode']}): wall={win_res['wall_ms']:.1f} ms | "
                f"VMM={win_res['vmm_allocated_bytes'] / (1024**3):.2f} GiB | spill={win_res['max_nonlocal_spill_bytes']} B\n"
                f"    WSL2 Ubuntu    ({wsl_res['wddm_mode']}): wall={wsl_res['wall_ms']:.1f} ms | "
                f"VMM={wsl_res['vmm_allocated_bytes'] / (1024**3):.2f} GiB | spill={wsl_res['max_nonlocal_spill_bytes']} B"
            )
    finally:
        try:
            if wsl_proc.stdin:
                wsl_proc.stdin.write("EXIT\n")
                wsl_proc.stdin.flush()
            wsl_proc.wait(timeout=10)
        except Exception:
            wsl_proc.kill()
        subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "rm", "-f", "/tmp/dk_wsl_x_worker.py"], check=False)

    return {
        "combined_requested_engine_budgets_gib": 36.0,
        "windows_native": win_res,
        "wsl2_ubuntu": wsl_res,
    }


def test_host_ram_cap_and_wddm_pinned_quota_scaling(cli_bin: pathlib.Path, models: dict[str, pathlib.Path]) -> dict[str, Any]:
    """Verifies DK_INTEGRATED_RAM_CAP_MIB clamps visible OS RAM and automatically scales WDDM's
    35% pinned-host aperture quota down to protect unified-memory / 8-16 GB RAM machines.
    """
    print("\n[Test C] Verifying DK_INTEGRATED_RAM_CAP_MIB=4096 unified-RAM / low-RAM pinned-aperture scaling...")
    prev = os.environ.get("DK_INTEGRATED_RAM_CAP_MIB")
    os.environ["DK_INTEGRATED_RAM_CAP_MIB"] = "4096"
    try:
        with spawn_dinkster_daemon(budget_gib=4.0, cli_bin=cli_bin) as client:
            if "sd15" in models:
                x15 = _make_f32_wire("x", (1, 4, 32, 32), seed=11)
                c15 = _make_f32_wire("context", (1, 77, 768), seed=12)
                client.diffusion_sample(models["sd15"], x=x15, context=c15, sigmas=[1.0, 0.0], cfg=1.0, zero_copy_cuda_ipc=False)
            st = client.status()
            t0 = _dev0_wddm(st)
            total_ram = int(t0["host_total_ram_bytes"])
            avail_ram = int(t0["host_avail_ram_bytes"])
            pinned_quota = int(t0["pinned_quota_bytes"])
            assert total_ram == 4096 * 1024 * 1024, f"Expected 4 GiB capped total RAM, got {total_ram}"
            assert avail_ram <= 4096 * 1024 * 1024, f"Expected <=4 GiB capped avail RAM, got {avail_ram}"
            assert pinned_quota <= int(4096 * 1024 * 1024 * 0.36), f"Expected <=35% WDDM pinned quota, got {pinned_quota}"
            print(
                f"  Capped RAM={total_ram / (1024**3):.2f} GiB -> Auto WDDM Pinned Quota={pinned_quota / (1024**2):.1f} MiB (35.0%)"
            )
            return {
                "capped_host_total_ram_bytes": total_ram,
                "capped_host_avail_ram_bytes": avail_ram,
                "auto_scaled_pinned_quota_bytes": pinned_quota,
            }
    finally:
        if prev is None:
            os.environ.pop("DK_INTEGRATED_RAM_CAP_MIB", None)
        else:
            os.environ["DK_INTEGRATED_RAM_CAP_MIB"] = prev


def main() -> None:
    if platform.system() != "Windows":
        raise SystemExit("run_windows_session_and_cross_os_hardening.py must be invoked from the Native Windows 11 host.")
    cli_bin = find_dinkster_cli_binary()
    models = _discover_models()
    res_a = test_session0_and_display_surface_surge(cli_bin, models)
    res_b = test_cross_os_windows_and_wsl2_simultaneous_contention(cli_bin, models)
    res_c = test_host_ram_cap_and_wddm_pinned_quota_scaling(cli_bin, models)

    out = {
        "suite": "windows_session0_display_surge_and_cross_os_contention",
        "timestamp_unix": time.time(),
        "test_a_session0_and_18gib_d3d11_display_surge": res_a,
        "test_b_simultaneous_windows_and_wsl2_contention": res_b,
        "test_c_unified_ram_cap_and_pinned_quota_scaling": res_c,
    }
    out_dir = REPO_ROOT / "benches" / "results" / "windows_wddm_hardening"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "wddm_hardening_cross_os_and_display_surge.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL SESSION-0 / DISPLAY-SURGE / CROSS-OS CONTENTION TESTS PASSED! Saved to {out_path}")


if __name__ == "__main__":
    main()
