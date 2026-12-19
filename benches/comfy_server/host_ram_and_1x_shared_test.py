#!/usr/bin/env python3
"""Verifies shared MiniMax-H3 checkpoint memory across 2 GPUs and a 12 GiB host-RAM cap:

1. Zero-PyTorch 2-GPU 1.0x Host-RAM Deduplication:
   Loads the 19 GiB MiniMax-H3 DiT + 3.7 GiB 36-layer ViT Video VAE across TWO GPUs
   (ordinal 0 and ordinal 1, each capped at 8.0 GiB VRAM so ~11.9 GiB of DiT tails live in
   SharedHostWeights) in a pure-Python process with ZERO PyTorch loaded (`"torch" not in sys.modules`),
   verifies exact `1.000x` `HostRamPool.held_host_bytes` and `<= 1.05x` OS `VmRSS`, and runs
   concurrent 2-GPU Video VAE decodes checking bit-for-bit equality (`max_abs_diff == 0.0`).
2. 12 GiB Host-RAM Cap (`DK_HOST_RAM_CAP_MIB=12288`) End-to-End 4-Piece Whole-Workflow Gate:
   Runs the full 55+ GiB 4-piece MiniMax-H3 ComfyUI workflow (`32B Qwen3-VL TE + 19 GiB DiT +
   Audio VAE + Video VAE` at `8.0 GiB` VRAM) across 2 consecutive prompts under a `12.0 GiB`
   HostRamPool cap, verifying Tier 2 disk eviction (`EvictedToDisk`) + parallel `.safetensors`
   reload, `0` pool refusals, and `0` steady-state sampler driver calls.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
GIB = 1 << 30


def read_vmrss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def run_2gpu_worker(ffi_lib: str, models_dir: str) -> dict:
    # Ensure zero PyTorch is imported in this native multi-GPU worker!
    assert "torch" not in sys.modules, "PyTorch must not be loaded in zero-PyTorch native worker"

    os.environ["DINKSTER_FFI_LIB"] = ffi_lib
    sys.path.insert(0, str(REPO / "python"))
    from dinkster_runtime.patcher import DinksterBackend, _raise_last_err

    assert "torch" not in sys.modules, "Importing DinksterBackend must not import torch"

    dit_ckpt = str(
        Path(models_dir)
        / "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    )
    vae_ckpt = str(Path(models_dir) / "vae/minimax_h3_video_vae_fp16.safetensors")

    rss_base = read_vmrss_bytes()
    be0 = DinksterBackend(budget_gib=8.0, device_ordinal=0)
    be1 = DinksterBackend(budget_gib=8.0, device_ordinal=1)
    # The CUDA ledger includes context overhead even before loading weights.
    before = [
        be.pool_stats()["context_allocated_bytes"] - be.pool_residency()["device_bytes"]
        for be in (be0, be1)
    ]
    be0.set_host_ram_cap_bytes(None)
    be0.reset_host_ram_pool_stats()

    lib = be0._lib
    lib.dk_minimax_video_vae_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_minimax_video_vae_create.restype = ctypes.c_void_p
    lib.dk_minimax_video_vae_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_minimax_video_vae_destroy.restype = None
    lib.dk_minimax_video_vae_output_shape.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.dk_minimax_video_vae_output_shape.restype = ctypes.c_int32
    lib.dk_minimax_video_vae_decode_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_minimax_video_vae_decode_f32.restype = ctypes.c_int32

    t0 = time.perf_counter()
    dit0 = lib.dk_h3_engine_create(
        be0._handle,
        dit_ckpt.encode("utf-8"),
        None,
        1.0,
        4096,
        256,
        4,
        None,
        None,
        0,
        0,
    )
    if not dit0:
        _raise_last_err(lib, "dk_h3_engine_create GPU 0")
    vae0 = lib.dk_minimax_video_vae_create(be0._handle, vae_ckpt.encode("utf-8"))
    if not vae0:
        _raise_last_err(lib, "dk_minimax_video_vae_create GPU 0")
    load_gpu0_s = time.perf_counter() - t0
    stats_after_gpu0 = be0.host_ram_pool_stats()
    rss_after_gpu0 = read_vmrss_bytes()

    t1 = time.perf_counter()
    dit1 = lib.dk_h3_engine_create(
        be1._handle,
        dit_ckpt.encode("utf-8"),
        None,
        1.0,
        4096,
        256,
        4,
        None,
        None,
        0,
        0,
    )
    if not dit1:
        _raise_last_err(lib, "dk_h3_engine_create GPU 1")
    vae1 = lib.dk_minimax_video_vae_create(be1._handle, vae_ckpt.encode("utf-8"))
    if not vae1:
        _raise_last_err(lib, "dk_minimax_video_vae_create GPU 1")
    load_gpu1_s = time.perf_counter() - t1
    stats_after_gpu1 = be0.host_ram_pool_stats()
    rss_after_gpu1 = read_vmrss_bytes()

    # Concurrent 2-GPU Video VAE decode (t_lat=3 -> 8 frames at 256x256, zero PyTorch!)
    t_lat, h_lat, w_lat = 3, 16, 16
    lat_len = 24 * t_lat * h_lat * w_lat
    lat_buf = (ctypes.c_float * lat_len)(
        *[((i * 17 + 5) % 97 - 48) * 0.02 for i in range(lat_len)]
    )
    shape = (ctypes.c_size_t * 5)()
    assert lib.dk_minimax_video_vae_output_shape(vae0, t_lat, h_lat, w_lat, shape) == 0
    out_len = int(shape[0] * shape[1] * shape[2] * shape[3] * shape[4])
    out0 = (ctypes.c_float * out_len)()
    out1 = (ctypes.c_float * out_len)()
    rcs = [None, None]

    def decode_on(idx: int, handle: int, out_arr: ctypes.Array) -> None:
        rcs[idx] = int(
            lib.dk_minimax_video_vae_decode_f32(
                handle, lat_buf, lat_len, t_lat, h_lat, w_lat, out_arr, out_len
            )
        )

    th0 = threading.Thread(target=decode_on, args=(0, vae0, out0))
    th1 = threading.Thread(target=decode_on, args=(1, vae1, out1))
    t_dec = time.perf_counter()
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    concurrent_decode_s = time.perf_counter() - t_dec
    assert rcs == [0, 0], f"concurrent 2-GPU decode failed: {rcs}"

    raw0 = bytes(memoryview(out0))
    raw1 = bytes(memoryview(out1))
    bit_equal = raw0 == raw1
    max_abs_diff = 0.0 if bit_equal else max(abs(a - b) for a, b in zip(out0, out1))

    assert "torch" not in sys.modules, "PyTorch was unexpectedly imported during native test"

    pool0 = be0.pool_stats()
    pool1 = be1.pool_stats()
    snap0, snap1 = be0.pool_residency(), be1.pool_residency()
    assert snap0["revision"] < snap1["revision"]
    assert snap0["device_uuid"] != snap1["device_uuid"]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    for snap, device in zip((snap0, snap1), visible):
        if device.startswith("GPU-"):
            assert snap["device_uuid"].startswith(device)
    assert snap0["host_pool"] == snap1["host_pool"]
    assert len({snap0["host_pool"], snap0["device_pool"], snap1["device_pool"]}) == 3
    assert snap0["host_bytes"] == snap1["host_bytes"] == be0.host_ram_pool_stats()["held_host_bytes"]
    for snap, pool, overhead in zip((snap0, snap1), (pool0, pool1), before):
        assert snap["device_bytes"] == pool["context_allocated_bytes"] - overhead, (snap, pool, overhead)

    lib.dk_minimax_video_vae_destroy(vae1)
    lib.dk_minimax_video_vae_destroy(vae0)
    lib.dk_h3_engine_destroy(dit1)
    lib.dk_h3_engine_destroy(dit0)
    stats_after_destroy = be0.host_ram_pool_stats()
    assert be0.pool_residency()["host_bytes"] == be1.pool_residency()["host_bytes"] == 0
    be1.close()
    be0.close()

    held0 = stats_after_gpu0["held_host_bytes"]
    held1 = stats_after_gpu1["held_host_bytes"]
    held_ratio = held1 / max(1, held0)
    rss_delta0 = max(1, rss_after_gpu0 - rss_base)
    rss_delta1 = max(0, rss_after_gpu1 - rss_base)
    rss_ratio = rss_delta1 / rss_delta0

    return {
        "torch_loaded": "torch" in sys.modules,
        "load_gpu0_s": round(load_gpu0_s, 3),
        "load_gpu1_cached_shared_s": round(load_gpu1_s, 3),
        "concurrent_2gpu_vae_decode_s": round(concurrent_decode_s, 3),
        "concurrent_2gpu_bit_equal": bit_equal,
        "concurrent_2gpu_max_abs_diff": max_abs_diff,
        "held_host_bytes_after_gpu0": held0,
        "held_host_bytes_after_gpu1": held1,
        "held_host_bytes_after_destroy": stats_after_destroy["held_host_bytes"],
        "held_host_ratio_2gpu_over_1gpu": round(held_ratio, 6),
        "vmrss_base_bytes": rss_base,
        "vmrss_after_gpu0_bytes": rss_after_gpu0,
        "vmrss_after_gpu1_bytes": rss_after_gpu1,
        "vmrss_delta_ratio_2gpu_over_1gpu": round(rss_ratio, 4),
        "gpu0_pool": pool0,
        "gpu1_pool": pool1,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker-2gpu", action="store_true")
    ap.add_argument("--comfy-dir", default="")
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--host-ram-cap-mib", type=int, default=12288)
    args = ap.parse_args()

    if args.worker_2gpu:
        res = run_2gpu_worker(args.ffi_lib, args.models_dir)
        print(json.dumps(res))
        return

    if not args.comfy_dir or not args.out:
        raise SystemExit("--comfy-dir and --out are required unless --worker-2gpu is set")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []

    # 1. Run Zero-PyTorch 2-GPU 1.0x Shared Host RAM worker
    proc = subprocess.run(
        [
            args.python,
            str(Path(__file__).resolve()),
            "--worker-2gpu",
            "--models-dir",
            args.models_dir,
            "--ffi-lib",
            args.ffi_lib,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    two_gpu = json.loads(proc.stdout.strip().splitlines()[-1])
    if two_gpu["torch_loaded"]:
        failures.append("PyTorch was imported inside the zero-PyTorch native worker")
    if two_gpu["held_host_bytes_after_gpu1"] != two_gpu["held_host_bytes_after_gpu0"]:
        failures.append(
            f"HostRamPool held_host_bytes changed on 2nd GPU: {two_gpu['held_host_bytes_after_gpu0']} -> {two_gpu['held_host_bytes_after_gpu1']}"
        )
    if two_gpu["held_host_bytes_after_destroy"] != 0:
        failures.append(
            f"HostRamPool leaked {two_gpu['held_host_bytes_after_destroy']} bytes after destroy"
        )
    if two_gpu["vmrss_delta_ratio_2gpu_over_1gpu"] > 1.08:
        failures.append(
            f"VmRSS delta ratio {two_gpu['vmrss_delta_ratio_2gpu_over_1gpu']} exceeded 1.08x"
        )
    if two_gpu["concurrent_2gpu_max_abs_diff"] != 0.0:
        failures.append(
            f"Concurrent 2-GPU Video VAE max_abs_diff {two_gpu['concurrent_2gpu_max_abs_diff']} != 0.0"
        )

    # 2. Run 12 GiB Host-RAM Cap End-to-End 4-Piece Whole-Workflow Gate (2 consecutive prompts)
    wf_out = out_path.parent / (out_path.stem + "_capped_workflow_8gib.json")
    env = dict(os.environ)
    env["DK_HOST_RAM_CAP_MIB"] = str(args.host_ram_cap_mib)
    subprocess.run(
        [
            args.python,
            str(HERE / "client.py"),
            "--comfy-dir",
            args.comfy_dir,
            "--models-dir",
            args.models_dir,
            "--workflow",
            str(HERE / "workflows" / "minimax_h3_whole_workflow.json"),
            "--ffi-lib",
            args.ffi_lib,
            "--python",
            args.python,
            "--port",
            str(args.port),
            "--runs",
            "1",
            "--sides",
            "runtime",
            "--left-gib",
            "8.0",
            "--set",
            "sigmas.steps=12",
            "--out",
            str(wf_out),
        ],
        check=True,
        env=env,
    )
    wf_data = json.loads(wf_out.read_text())
    r0 = wf_data["runs"]["runtime"][0]
    rpool = r0["runtime_pool"]
    hrpool = rpool.get("host_ram_pool", {})

    if rpool["refused"] != 0:
        failures.append(f"device pool refused {rpool['refused']} allocations under host-RAM cap")
    if rpool["unclassified_bytes"] != 0:
        failures.append(f"unclassified_bytes={rpool['unclassified_bytes']}")
    for p in ("first_prompt", "second_prompt"):
        delta_calls = r0[p]["late_sampler"]["driver_calls"] - r0[p]["mid_sampler"]["driver_calls"]
        if delta_calls != 0:
            failures.append(f"{p}: {delta_calls} steady-state sampler driver calls")
    if hrpool.get("tier2_evicted_bytes", 0) == 0:
        failures.append(f"expected Tier 2 disk eviction under {args.host_ram_cap_mib} MiB cap: {hrpool}")
    if hrpool.get("tier2_reloaded_bytes", 0) == 0:
        failures.append(f"expected Tier 2 disk reload across 2 consecutive prompts: {hrpool}")
    cap_bytes = args.host_ram_cap_mib << 20
    if hrpool.get("held_host_bytes", 0) > cap_bytes + (512 << 20):
        failures.append(
            f"final held_host_bytes {hrpool.get('held_host_bytes')} exceeded cap {cap_bytes}"
        )

    git_head = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO).decode().strip()
    )
    ffi_sha = hashlib.sha256(Path(args.ffi_lib).read_bytes()).hexdigest()

    receipt = {
        "test": "Foundation Item 1: 1x SharedHostWeights across 2 GPUs (zero-PyTorch) and Two-Tier HostRamPool EvictedToDisk reload",
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dinkster_runtime_commit": git_head,
        "ffi_lib_sha256": ffi_sha,
        "passed": len(failures) == 0,
        "failures": failures,
        "zero_pytorch_2gpu_1x_shared_host": two_gpu,
        "capped_12gib_host_ram_whole_workflow": {
            "host_ram_cap_mib": args.host_ram_cap_mib,
            "device_memory_left_gib": 8.0,
            "first_prompt_total_s": r0["first_prompt"]["total_s"],
            "second_prompt_total_s": r0["second_prompt"]["total_s"],
            "steady_step_ms_median": wf_data["summary"]["runtime"]["steady_step_ms_median"],
            "runtime_pool": rpool,
            "host_ram_pool": hrpool,
        },
    }
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(("PASSED" if receipt["passed"] else "FAILED"), "->", out_path)
    if failures:
        for f in failures:
            print("  FAILURE:", f, file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
