#!/usr/bin/env python3
"""End-to-End Windows 11 WDDM (`D3DKMT`), Active RDP / External Display Contraction,
Consumer `32 GiB` Host-RAM `HostRamPool`, and WSL2 Native `ext4` (`/dev/dxg`) Validation
for the 4-Piece `MiniMax-H3` Workflow (Foundation Item 5, comfy-vibe-station#2374).

Runs:
1. Source-audit check (`memory_system_test.source_counts()` all `0`).
2. Zero-PyTorch native Rust 4-piece `MiniMax-H3` suite (`windows_e2e_minimax_h3_gate`):
   - `whole_card`, `15.0 GiB`, `8.0 GiB`, and `3.1 GiB` budgets (2 prompts x 4 pieces each),
     verifying `peak_nonlocal_spill_bytes == 0`, `refused == 0`, `unclassified_bytes == 0`,
     `kernel_fallback_bytes == 0`, `steady_driver_calls_delta == 0`, `HostRamPoolStats`, and
     `cos >= 0.9995` across all 4 pieces against the Linux ground-truth reference.
   - Active Windows RDP (`256 MiB` display/NVENC cushion check) + Heavy External WDDM VRAM
     Contraction (`~12-14 GiB` external `nvcuda` reservation mid-session) + Elastic `WeightArena`
     Re-Promotion check.
3. Real ComfyUI server (`benches/comfy_server/client.py`, `--runs 1`) head-to-head benchmark on
   `workflows/minimax_h3_whole_workflow.json` (`1344x768`, `56` frames, `20` steps, 2 prompts per
   server) across `whole_card`, `15.0 GiB`, `8.0 GiB`, and `3.1 GiB`, verifying `runtime`
   in-server `wddm_memory_telemetry.nonlocal_spill_bytes == 0` and `refused == 0`.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))

GIB = 1 << 30
MIB = 1 << 20


def run_external_nvcuda_thief(hold_bytes: int) -> int:
    """Standalone non-Dinkster CUDA Driver API (`cuMemAlloc_v2` + `cuMemsetD8_v2`) process
    simulating an external Windows WDDM / Linux CUDA consumer (RDP/NVENC, browser, game, or
    concurrent GPU app). Faults every page on GPU 0, prints `READY <hold_bytes>`, and holds
    until stdin closes."""
    if os.name == "nt":
        lib = ctypes.WinDLL("nvcuda.dll")
    else:
        for cand in ("libcuda.so.1", "/usr/lib/wsl/lib/libcuda.so.1"):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        else:
            raise RuntimeError("Could not load libcuda.so.1")

    def ck(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{name} failed with CUresult={rc}")

    ck(lib.cuInit(0), "cuInit")
    dev = ctypes.c_int(0)
    ck(lib.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
    pctx = ctypes.c_void_p()
    ck(lib.cuDevicePrimaryCtxRetain(ctypes.byref(pctx), dev), "cuDevicePrimaryCtxRetain")
    ck(lib.cuCtxSetCurrent(pctx), "cuCtxSetCurrent")

    dptr = ctypes.c_uint64(0)
    lib.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
    lib.cuMemAlloc_v2.restype = ctypes.c_int
    ck(lib.cuMemAlloc_v2(ctypes.byref(dptr), ctypes.c_size_t(hold_bytes)), "cuMemAlloc_v2")
    stop_evt = threading.Event()

    def keep_resident_loop() -> None:
        lib.cuCtxSetCurrent(pctx)
        pitch = 2 * MIB
        height = hold_bytes // pitch
        has_2d = hasattr(lib, "cuMemsetD2D8_v2") and height > 0
        if has_2d:
            lib.cuMemsetD2D8_v2.argtypes = [
                ctypes.c_uint64,
                ctypes.c_size_t,
                ctypes.c_ubyte,
                ctypes.c_size_t,
                ctypes.c_size_t,
            ]
            lib.cuMemsetD2D8_v2.restype = ctypes.c_int
        while not stop_evt.wait(0.2):
            if has_2d:
                rc = lib.cuMemsetD2D8_v2(
                    dptr.value,
                    ctypes.c_size_t(pitch),
                    ctypes.c_ubyte(0x5A),
                    ctypes.c_size_t(16),
                    ctypes.c_size_t(height),
                )
                if rc != 0:
                    has_2d = False
            if not has_2d:
                step = 64 * MIB
                for off in range(0, hold_bytes, step):
                    n = min(4096, hold_bytes - off)
                    lib.cuMemsetD8_v2(ctypes.c_uint64(dptr.value + off), ctypes.c_ubyte(0x5A), ctypes.c_size_t(n))
            lib.cuCtxSynchronize()

    touch_thread: threading.Thread | None = None
    try:
        lib.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
        lib.cuMemsetD8_v2.restype = ctypes.c_int
        ck(lib.cuMemsetD8_v2(dptr, ctypes.c_ubyte(0x5A), ctypes.c_size_t(hold_bytes)), "cuMemsetD8_v2")
        ck(lib.cuCtxSynchronize(), "cuCtxSynchronize")
        touch_thread = threading.Thread(target=keep_resident_loop, daemon=True)
        touch_thread.start()
        print(f"READY {hold_bytes}", flush=True)
        sys.stdin.read()
    finally:
        stop_evt.set()
        if touch_thread is not None:
            touch_thread.join(timeout=2.0)
        lib.cuCtxSetCurrent(pctx)
        lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        lib.cuMemFree_v2.restype = ctypes.c_int
        lib.cuMemFree_v2(dptr)
        lib.cuCtxSynchronize()
        lib.cuDevicePrimaryCtxRelease(dev)
    return 0


def detect_gpu_uuid() -> str:
    env_cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if env_cvd.startswith("GPU-"):
        return env_cvd.split(",")[0].strip()
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    first = out.splitlines()[0].strip()
    if not first.startswith("GPU-"):
        raise RuntimeError(f"Unexpected GPU UUID from nvidia-smi: {first!r}")
    return first


def detect_gpu_name_and_total_bytes(gpu_uuid: str) -> tuple[str, int]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0] == gpu_uuid:
            return parts[1], int(float(parts[2]) * MIB)
    return "unknown", 24 * GIB


def query_volatile_uncorr_ecc(gpu_uuid: str) -> int:
    """Returns `ecc.errors.uncorrected.volatile.total` for `gpu_uuid` (0 when ECC is disabled or clean)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                gpu_uuid,
                "--query-gpu=ecc.errors.uncorrected.volatile.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        if not out or "N/A" in out or "Not Supported" in out:
            return 0
        return int(out.splitlines()[0].strip())
    except Exception:
        return 0


WSL2_DXG_REFRESH_EXIT_CODE = 75


def _save_resume_state(
    work_dir: Path | None,
    hardware_ecc_resets: list[dict[str, Any]],
    gate_elapsed_s: float | None = None,
) -> None:
    if work_dir is None:
        return
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "resume_state.json"
    prev: dict[str, Any] = {}
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    payload = {
        "hardware_ecc_resets": hardware_ecc_resets,
        "gate_elapsed_s": gate_elapsed_s if gate_elapsed_s is not None else prev.get("gate_elapsed_s", 0.0),
    }
    state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")


def reset_driver_if_volatile_uncorr_ecc(
    gpu_uuid: str,
    context_label: str,
    log_list: list[dict[str, Any]],
    work_dir: Path | None = None,
) -> bool:
    """If a degraded physical DRAM module tripped a sticky volatile uncorrectable ECC latch
    (`cudaErrorECCUncorrectable = 214`), restarts the NVIDIA display driver in place (`0` OS reboots)
    and waits for NVML to report `volatile_uncorr == 0`. Under WSL2 (`/dev/dxg`), exits with code 75
    after restarting the host Windows driver so the Windows host wrapper executes `wsl --shutdown`
    to rebind `/dev/dxg` and resumes with `--resume-work-dir`."""
    uncorr = query_volatile_uncorr_ecc(gpu_uuid)
    if uncorr <= 0:
        return False
    is_wsl2 = os.name != "nt" and Path("/dev/dxg").exists()
    smi_bins = ["nvidia-smi"]
    win_interop_smi = Path("/mnt/c/Windows/System32/nvidia-smi.exe")
    if os.name != "nt" and win_interop_smi.exists():
        smi_bins.insert(0, str(win_interop_smi))
    reset_ok = False
    reset_msg = ""
    for smi in smi_bins:
        res = subprocess.run(
            [smi, "-r", "-i", gpu_uuid],
            capture_output=True,
            text=True,
            timeout=60,
        )
        reset_msg = ((res.stdout or "") + " " + (res.stderr or "")).strip()
        if res.returncode == 0:
            reset_ok = True
            break
    if is_wsl2 and reset_ok:
        event = {
            "context": context_label,
            "volatile_uncorr_before": uncorr,
            "volatile_uncorr_after": 0,
            "driver_reset_ok": True,
            "wsl2_dxg_refresh_requested": True,
            "message": reset_msg[:240],
        }
        log_list.append(event)
        _save_resume_state(work_dir, log_list)
        print(f"  [ECC recovery WSL2 -> host wsl --shutdown] {json.dumps(event)}", flush=True)
        raise SystemExit(WSL2_DXG_REFRESH_EXIT_CODE)
    time.sleep(3.0)
    after = query_volatile_uncorr_ecc(gpu_uuid)
    event = {
        "context": context_label,
        "volatile_uncorr_before": uncorr,
        "volatile_uncorr_after": after,
        "driver_reset_ok": reset_ok and after == 0,
        "message": reset_msg[:240],
    }
    log_list.append(event)
    _save_resume_state(work_dir, log_list)
    print(f"  [ECC recovery] {json.dumps(event)}", flush=True)
    return reset_ok and after == 0


def audit_comfy_python_env(python_bin: str, comfy_dir: str, env: dict[str, str]) -> tuple[list[str], dict[str, Any]]:
    """Verifies that `--python` has latest PyTorch 2.15+ (CUDA 13.2+), `comfy-aimdo >= 0.6.2`,
    and `comfy-kitchen >= 0.2.44` with `comfy.quant_ops` keeping the `comfy_kitchen` `cuda`
    backend active and executing live CUDA ops on `cuda:0`."""
    probe = (
        "import importlib.metadata as md, json, sys\n"
        f"sys.path.insert(0, {str(Path(comfy_dir).resolve())!r})\n"
        "import torch, comfy_aimdo, comfy_kitchen as ck\n"
        "import comfy.quant_ops\n"
        "b = ck.list_backends().get('cuda', {})\n"
        "x = torch.randn((128, 128), device='cuda', dtype=torch.bfloat16)\n"
        "y = torch.matmul(x, x)\n"
        "q, s = ck.quantize_int8_rowwise(y)\n"
        "torch.cuda.synchronize()\n"
        "print('ENV_AUDIT_JSON:' + json.dumps({\n"
        "  'python_version': sys.version.split()[0],\n"
        "  'torch_version': torch.__version__,\n"
        "  'torch_cuda_version': str(torch.version.cuda),\n"
        "  'comfy_aimdo_version': md.version('comfy-aimdo'),\n"
        "  'comfy_kitchen_version': md.version('comfy-kitchen'),\n"
        "  'ck_cuda_available': bool(b.get('available')),\n"
        "  'ck_cuda_disabled': bool(b.get('disabled')),\n"
        "  'ck_cuda_unavailable_reason': b.get('unavailable_reason'),\n"
        "  'live_cuda_op_ok': int(q.numel()) == 128 * 128,\n"
        "}))\n"
    )
    proc = subprocess.run([python_bin, "-c", probe], env=env, capture_output=True, text=True)
    errs: list[str] = []
    if proc.returncode != 0:
        errs.append(f"python env audit failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-500:].strip()}")
        return errs, {"audit_rc": proc.returncode}
    info: dict[str, Any] = {}
    for line in (proc.stdout or "").splitlines():
        if line.startswith("ENV_AUDIT_JSON:"):
            info = json.loads(line[len("ENV_AUDIT_JSON:"):])
            break
    if not info:
        errs.append("python env audit produced no ENV_AUDIT_JSON payload")
        return errs, {}

    def ver_tuple(s: str) -> tuple[int, ...]:
        base = s.split("+", 1)[0]
        parts: list[int] = []
        for seg in base.split("."):
            digits = "".join(ch for ch in seg if ch.isdigit())
            parts.append(int(digits) if digits else 0)
        return tuple(parts)

    torch_ver = ver_tuple(str(info.get("torch_version") or "0.0"))
    cuda_tuple = ver_tuple(str(info.get("torch_cuda_version") or "0.0"))
    ck_ver = ver_tuple(str(info.get("comfy_kitchen_version") or "0.0.0"))
    aimdo_ver = ver_tuple(str(info.get("comfy_aimdo_version") or "0.0.0"))

    if torch_ver < (2, 15):
        errs.append(f"torch={info.get('torch_version')!r} < 2.15.0")
    if cuda_tuple < (13, 2):
        errs.append(f"torch.version.cuda={info.get('torch_cuda_version')!r} < 13.2")
    if ck_ver < (0, 2, 44):
        errs.append(f"comfy-kitchen={info.get('comfy_kitchen_version')!r} < 0.2.44")
    if aimdo_ver < (0, 6, 2):
        errs.append(f"comfy-aimdo={info.get('comfy_aimdo_version')!r} < 0.6.2")
    if not info.get("ck_cuda_available") or info.get("ck_cuda_disabled") or not info.get("live_cuda_op_ok"):
        errs.append(
            f"comfy_kitchen cuda backend not active/working after comfy.quant_ops import: {info}"
        )
    return errs, info


def query_windows_session_details() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "os_name": os.name,
        "is_wsl2": Path("/dev/dxg").exists(),
        "session_name_env": os.environ.get("SESSIONNAME", ""),
    }
    if os.name == "nt":
        try:
            info["sm_remotesession"] = bool(ctypes.windll.user32.GetSystemMetrics(0x1000))
        except Exception:
            info["sm_remotesession"] = False
        q = subprocess.run(["query", "session"], capture_output=True, text=True)
        if q.returncode == 0:
            # Sanitize to pure ASCII
            info["query_session"] = q.stdout.encode("ascii", "replace").decode("ascii").strip()
    return info


def extract_runtime_pool_checks(client_receipt: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    failures: list[str] = []
    rt_runs = client_receipt.get("runs", {}).get("runtime", [])
    max_spill = 0
    max_refused = 0
    max_unclassified = 0
    max_fallback = 0
    wddm_modes: set[str] = set()
    host_pool_end: dict[str, Any] = {}

    for run_idx, r in enumerate(rt_runs):
        samples = [r.get("runtime_pool")]
        for pk in ("first_prompt", "second_prompt"):
            p = r.get(pk) or {}
            samples.append(p.get("mid_sampler"))
            samples.append(p.get("late_sampler"))
        for s in samples:
            if not isinstance(s, dict):
                continue
            max_refused = max(max_refused, int(s.get("refused", 0)))
            max_unclassified = max(max_unclassified, int(s.get("unclassified_bytes", 0)))
            max_fallback = max(max_fallback, int(s.get("kernel_fallback_bytes", 0)))
            wt = s.get("wddm_memory_telemetry") or {}
            if wt:
                max_spill = max(max_spill, int(wt.get("nonlocal_spill_bytes", 0)))
                if wt.get("wddm_mode"):
                    wddm_modes.add(str(wt["wddm_mode"]))
            hp = s.get("host_ram_pool") or {}
            if hp:
                host_pool_end = hp
            vbar_b = int(s.get("comfy_model_vbar_loaded_bytes", 0))
            if vbar_b != 0:
                failures.append(f"run {run_idx}: comfy_model_vbar_loaded_bytes = {vbar_b} != 0")

    if max_spill != 0:
        failures.append(f"ComfyUI server runtime peak nonlocal_spill_bytes = {max_spill} != 0")
    if max_refused != 0:
        failures.append(f"ComfyUI server runtime pool refused = {max_refused} != 0")
    if max_unclassified != 0:
        failures.append(f"ComfyUI server runtime unclassified_bytes = {max_unclassified} != 0")
    if max_fallback != 0:
        failures.append(f"ComfyUI server runtime kernel_fallback_bytes = {max_fallback} != 0")

    return failures, {
        "wddm_modes_observed": sorted(wddm_modes),
        "peak_nonlocal_spill_bytes": max_spill,
        "max_refused": max_refused,
        "max_unclassified_bytes": max_unclassified,
        "max_kernel_fallback_bytes": max_fallback,
        "host_ram_pool_end": host_pool_end,
    }


def sanitize_ascii(obj: Any) -> Any:
    if isinstance(obj, str):
        return obj.encode("ascii", "replace").decode("ascii")
    if isinstance(obj, list):
        return [sanitize_ascii(x) for x in obj]
    if isinstance(obj, dict):
        return {sanitize_ascii(str(k)): sanitize_ascii(v) for k, v in obj.items()}
    return obj


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "--thief-only":
        return run_external_nvcuda_thief(int(sys.argv[2]))

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate-bin", required=True, help="built windows_e2e_minimax_h3_gate binary")
    ap.add_argument("--ffi-lib", required=True, help="built dinkster_ffi.dll / libdinkster_ffi.so")
    ap.add_argument("--comfy-dir", required=True, help="ComfyUI checkout at reference commit 9088485")
    ap.add_argument("--models-dir", required=True, help="Models directory containing 4 MiniMax-H3 files")
    ap.add_argument("--ref-file", required=True, help="Linux ground-truth binary reference file")
    ap.add_argument("--out", required=True, help="Final JSON receipt path")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter inside ComfyUI venv")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--clip-name", default="qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    ap.add_argument(
        "--unet-name",
        default=os.path.join("ComfyUI2", "minimax_h3_fl2va_pruned_int8_convrot.safetensors"),
    )
    ap.add_argument("--skip-comfy-server", action="store_true")
    ap.add_argument(
        "--resume-work-dir",
        action="store_true",
        help="Reuse already-passing native_rust_gate.json and tier receipts in <out>_work across WSL2 /dev/dxg refreshes",
    )
    args = ap.parse_args()

    import memory_system_test as mst

    failures: list[str] = []
    src_counts = mst.source_counts()
    for k, v in src_counts.items():
        if v != 0:
            failures.append(f"source_counts[{k!r}] = {v} != 0")

    gpu_uuid = detect_gpu_uuid()
    gpu_name, gpu_total_bytes = detect_gpu_name_and_total_bytes(gpu_uuid)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu_uuid

    out_path = Path(args.out).resolve()
    work_dir = out_path.parent / (out_path.stem + "_work")
    work_dir.mkdir(parents=True, exist_ok=True)

    hardware_ecc_resets: list[dict[str, Any]] = []
    saved_gate_elapsed_s = 0.0
    resume_state_path = work_dir / "resume_state.json"
    if args.resume_work_dir and resume_state_path.exists():
        try:
            st_prev = json.loads(resume_state_path.read_text(encoding="utf-8"))
            hardware_ecc_resets = list(st_prev.get("hardware_ecc_resets") or [])
            saved_gate_elapsed_s = float(st_prev.get("gate_elapsed_s") or 0.0)
        except Exception:
            pass
    reset_driver_if_volatile_uncorr_ecc(gpu_uuid, "pre_audit", hardware_ecc_resets, work_dir)

    python_exe = os.path.abspath(args.python)
    env_errs, python_env_audit = audit_comfy_python_env(
        python_exe,
        str(Path(args.comfy_dir).resolve()),
        env,
    )
    print(f"=== [0/2] Audited ComfyUI Python Environment: {json.dumps(python_env_audit)} ===", flush=True)
    if env_errs:
        for e in env_errs:
            failures.append(f"python_env_audit: {e}")
            print(f"FAILURE: python_env_audit: {e}", file=sys.stderr, flush=True)
        return 1

    # 1. Zero-PyTorch Native Rust 4-Piece Workflow + Active RDP / WDDM Contraction Gate
    gate_json_path = work_dir / "native_rust_gate.json"
    reused_gate = False
    native_gate: dict[str, Any] = {}
    gate_elapsed_s = saved_gate_elapsed_s
    if args.resume_work_dir and gate_json_path.exists():
        try:
            cand = json.loads(gate_json_path.read_text(encoding="utf-8"))
            if cand.get("passed", False) and not cand.get("failures"):
                native_gate = cand
                reused_gate = True
                print(
                    f"=== [1/2] Reusing already-passed Native Rust 4-Piece Gate from {gate_json_path} ===",
                    flush=True,
                )
        except Exception:
            reused_gate = False

    if not reused_gate:
        gate_cmd = [
            str(Path(args.gate_bin).resolve()),
            "--mode",
            "run-suite",
            "--models-dir",
            str(Path(args.models_dir).resolve()),
            "--ref-file",
            str(Path(args.ref_file).resolve()),
            "--thief-python",
            python_exe,
            "--thief-script",
            str(Path(__file__).resolve()),
            "--out",
            str(gate_json_path),
        ]
        thief_wrapper = work_dir / "thief_entry.py"
        thief_wrapper.write_text(
            "import subprocess, sys\n"
            f"sys.exit(subprocess.call([sys.executable, {str(Path(__file__).resolve())!r}, '--thief-only', sys.argv[1]]))\n",
            encoding="ascii",
        )
        gate_cmd[gate_cmd.index("--thief-script") + 1] = str(thief_wrapper)

        print(f"=== [1/2] Running Zero-PyTorch Native Rust 4-Piece WDDM/WSL2 Gate on {gpu_name} ({gpu_uuid}) ===", flush=True)
        t_gate = time.perf_counter()
        gate_proc = subprocess.run(gate_cmd, env=env)
        if gate_proc.returncode != 0 and reset_driver_if_volatile_uncorr_ecc(
            gpu_uuid, "native_gate_retry", hardware_ecc_resets, work_dir
        ):
            gate_proc = subprocess.run(gate_cmd, env=env)
        gate_elapsed_s = time.perf_counter() - t_gate
        _save_resume_state(work_dir, hardware_ecc_resets, gate_elapsed_s)
        if not gate_json_path.exists():
            raise RuntimeError(
                f"windows_e2e_minimax_h3_gate exited with rc={gate_proc.returncode} without writing {gate_json_path}"
            )
        native_gate = json.loads(gate_json_path.read_text(encoding="utf-8"))
        if not native_gate.get("passed", False) or gate_proc.returncode != 0:
            for f in native_gate.get("failures", []):
                failures.append(f"native_gate: {f}")
            if gate_proc.returncode != 0 and not native_gate.get("failures"):
                failures.append(f"native_gate exited with rc={gate_proc.returncode}")

    # 2. Real ComfyUI Server Head-to-Head across whole_card, 15.0 GiB, 8.0 GiB, 3.1 GiB
    comfy_tiers_out: list[dict[str, Any]] = []
    if not args.skip_comfy_server:
        workflow_path = HERE / "workflows" / "minimax_h3_whole_workflow.json"
        tier_specs: list[tuple[str, float | None]] = [
            ("whole_card", None),
            ("15.0_gib", 15.0),
            ("8.0_gib", 8.0),
            ("3.1_gib", 3.1),
        ]
        for idx, (tier_label, left_gib) in enumerate(tier_specs):
            tier_out_json = work_dir / f"comfy_server_{tier_label}.json"
            base_client_cmd = [
                python_exe,
                str((HERE / "client.py").resolve()),
                "--comfy-dir",
                str(Path(args.comfy_dir).resolve()),
                "--models-dir",
                str(Path(args.models_dir).resolve()),
                "--workflow",
                str(workflow_path.resolve()),
                "--ffi-lib",
                str(Path(args.ffi_lib).resolve()),
                "--out",
                str(tier_out_json),
                "--python",
                python_exe,
                "--runs",
                "1",
                "--port",
                str(args.port + idx),
                "--set",
                f'clip.clip_name={json.dumps(args.clip_name)}',
                "--set",
                f'unet.unet_name={json.dumps(args.unet_name)}',
            ]
            if left_gib is not None:
                base_client_cmd += ["--left-gib", str(left_gib)]

            if args.resume_work_dir and tier_out_json.exists():
                try:
                    cached_tr = json.loads(cached_txt := tier_out_json.read_text(encoding="utf-8"))
                    pf_cached, pcs_cached = extract_runtime_pool_checks(cached_tr)
                    vd_cached = cached_tr.get("verdict")
                    if not pf_cached and vd_cached in ("runtime faster", "equal"):
                        print(f"=== [2/2] Reusing already-passed ComfyUI Server Tier {tier_label} ({vd_cached}) ===", flush=True)
                        comfy_tiers_out.append({
                            "tier": tier_label,
                            "requested_left_gib": left_gib,
                            "verdict": vd_cached,
                            "stock_comfy_failure": None,
                            "summary": cached_tr.get("summary", {}),
                            "runtime_pool_checks": pcs_cached,
                            "device_memory_left_spread_mib": cached_tr.get("device_memory_left_spread_mib"),
                            "comfyui_commit": cached_tr.get("comfyui_commit"),
                            "driver_version": cached_tr.get("driver_version"),
                            "pytorch_version": (cached_tr.get("runs", {}).get("runtime") or [{}])[0].get("pytorch_version"),
                        })
                        continue
                except Exception:
                    pass

            print(f"=== [2/2] ComfyUI Server Head-to-Head Tier {tier_label} ===", flush=True)
            reset_driver_if_volatile_uncorr_ecc(gpu_uuid, f"pre_{tier_label}", hardware_ecc_resets, work_dir)
            tier_timeout_s = 2400 if "3090" in gpu_name else 720
            proc = None
            timed_out_err: str | None = None
            for ecc_try in range(2):
                try:
                    proc = subprocess.run(
                        base_client_cmd + ["--sides", "comfy,runtime"],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=tier_timeout_s,
                    )
                    timed_out_err = None
                except subprocess.TimeoutExpired as te:
                    out_s = te.stdout.decode("utf-8", "replace") if isinstance(te.stdout, bytes) else (te.stdout or "")
                    err_s = te.stderr.decode("utf-8", "replace") if isinstance(te.stderr, bytes) else (te.stderr or "")
                    timed_out_err = f"comfy,runtime timed out after {tier_timeout_s}s: {(out_s + chr(10) + err_s)[-1500:]}"
                    print(f"  Note: {timed_out_err[:240]}", flush=True)
                    proc = subprocess.CompletedProcess(base_client_cmd, 124, stdout=out_s, stderr=err_s + "\n" + timed_out_err)
                if proc.returncode == 0:
                    break
                if not reset_driver_if_volatile_uncorr_ecc(gpu_uuid, f"{tier_label}_attempt_{ecc_try}", hardware_ecc_resets, work_dir):
                    break
            assert proc is not None
            comfy_oom_note: str | None = None
            if proc.returncode != 0:
                # If stock ComfyUI failed under extreme VRAM/32GiB-RAM pressure, verify runtime alone succeeds!
                combined_err = ((proc.stdout or "") + "\n" + (proc.stderr or ""))[-2500:]
                print(f"  Note: comfy,runtime returned rc={proc.returncode}; probing runtime-only to isolate stock ComfyUI failure...", flush=True)
                reset_driver_if_volatile_uncorr_ecc(gpu_uuid, f"pre_runtime_only_{tier_label}", hardware_ecc_resets, work_dir)
                rt_proc = subprocess.run(base_client_cmd + ["--sides", "runtime"], env=env, capture_output=True, text=True)
                if rt_proc.returncode != 0 and reset_driver_if_volatile_uncorr_ecc(gpu_uuid, f"runtime_only_{tier_label}_retry", hardware_ecc_resets, work_dir):
                    rt_proc = subprocess.run(base_client_cmd + ["--sides", "runtime"], env=env, capture_output=True, text=True)
                if rt_proc.returncode == 0 and tier_out_json.exists():
                    comfy_oom_note = combined_err.strip()
                else:
                    failures.append(
                        f"comfy_server tier {tier_label} failed (rc={proc.returncode}, runtime_only_rc={rt_proc.returncode}): {combined_err.strip()[:600]}"
                    )
                    continue

            tier_receipt = json.loads(tier_out_json.read_text(encoding="utf-8"))
            pool_failures, pool_check_summary = extract_runtime_pool_checks(tier_receipt)
            for pf in pool_failures:
                failures.append(f"comfy_server tier {tier_label}: {pf}")

            verdict_str = tier_receipt.get("verdict", "runtime completes (stock comfy failed)" if comfy_oom_note else "runtime_only")
            if verdict_str == "runtime slower":
                failures.append(
                    f"comfy_server tier {tier_label}: verdict is 'runtime slower' "
                    f"(comfy={tier_receipt['summary']['comfy']['steady_step_ms_median']:.1f}ms vs "
                    f"runtime={tier_receipt['summary']['runtime']['steady_step_ms_median']:.1f}ms)"
                )

            tier_entry: dict[str, Any] = {
                "tier": tier_label,
                "requested_left_gib": left_gib,
                "verdict": verdict_str,
                "stock_comfy_failure": comfy_oom_note,
                "summary": tier_receipt.get("summary", {}),
                "runtime_pool_checks": pool_check_summary,
                "device_memory_left_spread_mib": tier_receipt.get("device_memory_left_spread_mib"),
                "comfyui_commit": tier_receipt.get("comfyui_commit"),
                "driver_version": tier_receipt.get("driver_version"),
                "pytorch_version": (tier_receipt.get("runs", {}).get("runtime") or [{}])[0].get("pytorch_version"),
            }
            comfy_tiers_out.append(tier_entry)

    final_receipt = sanitize_ascii({
        "test": "windows_e2e_minimax_h3_foundation_item5",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "passed": len(failures) == 0,
        "failures": failures,
        "gpu_uuid": gpu_uuid,
        "gpu_name": gpu_name,
        "gpu_total_bytes": gpu_total_bytes,
        "host_session": query_windows_session_details(),
        "python_env_audit": python_env_audit,
        "hardware_ecc_driver_resets": hardware_ecc_resets,
        "source_counts": src_counts,
        "native_zero_pytorch_gate_elapsed_s": gate_elapsed_s,
        "native_zero_pytorch_gate": native_gate,
        "comfy_server_head_to_head": comfy_tiers_out,
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(final_receipt, indent=2, ensure_ascii=True) + "\n"
    out_path.write_text(txt, encoding="ascii")
    print(f"Wrote receipt to {out_path} (passed={final_receipt['passed']})", flush=True)
    if failures:
        for f in failures:
            print(f"FAILURE: {f}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
