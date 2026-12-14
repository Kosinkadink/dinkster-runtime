#!/usr/bin/env python3
"""Verifies Foundation Item 2 (ModelWeights &self vs ExecutionContext &mut ctx split and
same-GPU concurrent multi-workflow execution) on real MiniMax-H3 checkpoints:

1. Test 2C (Pure-Rust Zero-PyTorch Native Binary):
   Verifies `target/release/examples/same_gpu_multiworkflow_gate` links zero `libtorch`,
   zero `libc10`, and zero `libpython` shared libraries via `ldd`.
2. Test 2A (Resident Same-GPU Dual-Stream + Mid-Flight Step-3 Cancellation Isolation):
   Runs two concurrent 20-step 4-piece MiniMax-H3 workflows (`Qwen3-VL 32B TE -> TokenRefiner ->
   20-step DiT ResMultistep -> Audio VAE -> 36-layer ViT Video VAE`) on two independent CUDA
   streams sharing `1.0x` `Arc<ModelWeights>` (`PoolUse::Weights` ratio == `1.0x`), verifying
   `cos >= 0.99999` vs solo baseline across all 4 stages, `refused == 0`, `unclassified == 0`,
   and verifying lock-free step-3 cancellation of Workflow A while Workflow B completes cleanly.
3. Test 2B (Tight-VRAM 8.0 GiB Same-GPU Concurrent Interleaved 4-Piece Execution):
   Runs two concurrent 4-piece MiniMax-H3 workflows on a single GPU capped at `8.0 GiB` total
   VRAM, verifying step-boundary interleaving, `peak_vram_bytes <= 8.0 GiB`, `refused == 0`,
   `unclassified == 0`, and `cos >= 0.9999` vs solo `8.0 GiB` baseline.
4. Zero-PyTorch C-ABI FFI Concurrent `DkExecutionContextHandle` Verification:
   Exercises `dk_execution_context_create`, `dk_minimax_audio_vae_decode_f32_with_ctx`,
   `dk_minimax_video_vae_decode_f32_with_ctx`, `dk_execution_context_cancel`, and
   `dk_execution_context_clear_cancel` across two concurrent threads with zero PyTorch loaded.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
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


def git_head(repo_dir: Path) -> str:
    return (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_dir))
        .decode("utf-8")
        .strip()
    )


def inspect_binary_ldd(bin_path: Path) -> dict:
    out = subprocess.check_output(["ldd", str(bin_path)], text=True)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    forbidden = []
    for ln in lines:
        low = ln.lower()
        if any(tok in low for tok in ("libtorch", "libc10", "libpython", "libshm")):
            forbidden.append(ln)
    return {
        "binary": str(bin_path),
        "linked_libraries_count": len(lines),
        "linked_libraries": lines,
        "forbidden_torch_or_python_links": forbidden,
    }


def run_ffi_ctx_worker(ffi_lib: str, models_dir: str) -> dict:
    assert "torch" not in sys.modules, "PyTorch must not be imported in zero-PyTorch FFI worker"
    os.environ["DINKSTER_FFI_LIB"] = ffi_lib
    sys.path.insert(0, str(REPO / "python"))
    from dinkster_runtime.patcher import DinksterBackend, _raise_last_err

    assert "torch" not in sys.modules, "DinksterBackend must not import torch"

    be = DinksterBackend(budget_gib=8.0, device_ordinal=0)
    lib = be._lib

    lib.dk_execution_context_create.argtypes = [ctypes.c_void_p]
    lib.dk_execution_context_create.restype = ctypes.c_void_p
    lib.dk_execution_context_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_execution_context_destroy.restype = None
    lib.dk_execution_context_cancel.argtypes = [ctypes.c_void_p]
    lib.dk_execution_context_cancel.restype = None
    lib.dk_execution_context_clear_cancel.argtypes = [ctypes.c_void_p]
    lib.dk_execution_context_clear_cancel.restype = None

    lib.dk_minimax_audio_vae_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.dk_minimax_audio_vae_create.restype = ctypes.c_void_p
    lib.dk_minimax_audio_vae_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_minimax_audio_vae_destroy.restype = None
    lib.dk_minimax_audio_vae_decode_f32_with_ctx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_minimax_audio_vae_decode_f32_with_ctx.restype = ctypes.c_int32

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
    lib.dk_minimax_video_vae_decode_f32_with_ctx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
    ]
    lib.dk_minimax_video_vae_decode_f32_with_ctx.restype = ctypes.c_int32

    audio_ckpt = str(Path(models_dir) / "vae/minimax_h3_audio_vae_fp32.safetensors")
    video_ckpt = str(Path(models_dir) / "vae/minimax_h3_video_vae_fp16.safetensors")

    aud_h = lib.dk_minimax_audio_vae_create(be._handle, audio_ckpt.encode("utf-8"))
    if not aud_h:
        _raise_last_err(lib, "dk_minimax_audio_vae_create")
    vid_h = lib.dk_minimax_video_vae_create(be._handle, video_ckpt.encode("utf-8"))
    if not vid_h:
        _raise_last_err(lib, "dk_minimax_video_vae_create")

    ctx_a = lib.dk_execution_context_create(be._handle)
    ctx_b = lib.dk_execution_context_create(be._handle)
    assert ctx_a and ctx_b, "dk_execution_context_create returned null"

    t_lat, h_lat, w_lat = 3, 16, 16
    v_len = 24 * t_lat * h_lat * w_lat
    v_lat_a = (ctypes.c_float * v_len)(*[((i * 13 + 7) % 89 - 44) * 0.02 for i in range(v_len)])
    v_lat_b = (ctypes.c_float * v_len)(*[((i * 19 + 3) % 83 - 41) * 0.02 for i in range(v_len)])

    shape = (ctypes.c_size_t * 5)()
    assert lib.dk_minimax_video_vae_output_shape(vid_h, t_lat, h_lat, w_lat, shape) == 0
    v_out_len = int(shape[0] * shape[1] * shape[2] * shape[3] * shape[4])

    t_aud = 16
    a_len = 64 * t_aud
    a_out_len = 800 * t_aud * 2
    a_lat_a = (ctypes.c_float * a_len)(*[((i * 11 + 5) % 71 - 35) * 0.02 for i in range(a_len)])
    a_lat_b = (ctypes.c_float * a_len)(*[((i * 23 + 9) % 73 - 36) * 0.02 for i in range(a_len)])

    v_solo_a = (ctypes.c_float * v_out_len)()
    v_solo_b = (ctypes.c_float * v_out_len)()
    assert (
        lib.dk_minimax_video_vae_decode_f32_with_ctx(
            vid_h, ctx_a, v_lat_a, v_len, t_lat, h_lat, w_lat, v_solo_a, v_out_len
        )
        == 0
    )
    assert (
        lib.dk_minimax_video_vae_decode_f32_with_ctx(
            vid_h, ctx_b, v_lat_b, v_len, t_lat, h_lat, w_lat, v_solo_b, v_out_len
        )
        == 0
    )

    v_conc_a = (ctypes.c_float * v_out_len)()
    v_conc_b = (ctypes.c_float * v_out_len)()
    a_conc_a = (ctypes.c_float * a_out_len)()
    a_conc_b = (ctypes.c_float * a_out_len)()
    rcs = [None, None]
    bar = threading.Barrier(2)

    def run_lane(idx: int, ctx_h: int, al: ctypes.Array, ao: ctypes.Array, vl: ctypes.Array, vo: ctypes.Array) -> None:
        bar.wait()
        rc1 = int(
            lib.dk_minimax_audio_vae_decode_f32_with_ctx(
                aud_h, ctx_h, al, a_len, t_aud, ao, a_out_len
            )
        )
        rc2 = int(
            lib.dk_minimax_video_vae_decode_f32_with_ctx(
                vid_h, ctx_h, vl, v_len, t_lat, h_lat, w_lat, vo, v_out_len
            )
        )
        rcs[idx] = (rc1, rc2)

    th0 = threading.Thread(target=run_lane, args=(0, ctx_a, a_lat_a, a_conc_a, v_lat_a, v_conc_a))
    th1 = threading.Thread(target=run_lane, args=(1, ctx_b, a_lat_b, a_conc_b, v_lat_b, v_conc_b))
    t0 = time.perf_counter()
    th0.start()
    th1.start()
    th0.join()
    th1.join()
    conc_s = time.perf_counter() - t0
    assert rcs == [(0, 0), (0, 0)], f"FFI concurrent decode failed: {rcs}"

    max_diff_a = max(abs(x - y) for x, y in zip(v_solo_a, v_conc_a))
    max_diff_b = max(abs(x - y) for x, y in zip(v_solo_b, v_conc_b))

    # Verify FFI cancellation affects only ctx_a and clears cleanly
    lib.dk_execution_context_cancel(ctx_a)
    rc_cancelled_a = int(
        lib.dk_minimax_audio_vae_decode_f32_with_ctx(
            aud_h, ctx_a, a_lat_a, a_len, t_aud, a_conc_a, a_out_len
        )
    )
    rc_unaffected_b = int(
        lib.dk_minimax_audio_vae_decode_f32_with_ctx(
            aud_h, ctx_b, a_lat_b, a_len, t_aud, a_conc_b, a_out_len
        )
    )
    lib.dk_execution_context_clear_cancel(ctx_a)
    rc_recovered_a = int(
        lib.dk_minimax_audio_vae_decode_f32_with_ctx(
            aud_h, ctx_a, a_lat_a, a_len, t_aud, a_conc_a, a_out_len
        )
    )

    pool_st = be.pool_stats()
    lib.dk_execution_context_destroy(ctx_b)
    lib.dk_execution_context_destroy(ctx_a)
    lib.dk_minimax_video_vae_destroy(vid_h)
    lib.dk_minimax_audio_vae_destroy(aud_h)
    be.close()

    return {
        "torch_loaded": "torch" in sys.modules,
        "concurrent_decode_s": round(conc_s, 4),
        "video_max_abs_diff_a": max_diff_a,
        "video_max_abs_diff_b": max_diff_b,
        "rc_cancelled_a": rc_cancelled_a,
        "rc_unaffected_b": rc_unaffected_b,
        "rc_recovered_a": rc_recovered_a,
        "pool_refused": pool_st["refused"],
        "pool_unclassified_bytes": pool_st["unclassified_bytes"],
    }


def check_parity_dict(label: str, p: dict, floor: float, failures: list[str]) -> None:
    for key in (
        "qwen_hidden_cos",
        "refined_text_cos",
        "video_latent_cos",
        "audio_latent_cos",
        "audio_waveform_cos",
        "video_frames_cos",
    ):
        val = float(p[key])
        if val < floor:
            failures.append(f"{label} {key} = {val:.6f} < {floor:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker-ffi", action="store_true")
    ap.add_argument("--models-dir", default="/home/kosin/Dinkster/Models")
    ap.add_argument(
        "--gate-bin",
        default=str(REPO / "target/release/examples/same_gpu_multiworkflow_gate"),
    )
    ap.add_argument(
        "--ffi-lib",
        default=str(REPO / "target/release/libdinkster_ffi.so"),
    )
    ap.add_argument(
        "--out",
        default=str(
            REPO / "benches/results/comfy_server/minimax_h3_item2_same_gpu_multiworkflow.json"
        ),
    )
    ap.add_argument("--resident-steps", type=int, default=20)
    ap.add_argument("--tight-steps", type=int, default=10)
    args = ap.parse_args()

    if args.worker_ffi:
        print(json.dumps(run_ffi_ctx_worker(args.ffi_lib, args.models_dir)))
        return

    gate_bin = Path(args.gate_bin).resolve()
    ffi_lib = Path(args.ffi_lib).resolve()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(HERE))
    import memory_system_test as mst

    src_counts = mst.source_counts()
    failures: list[str] = []
    for k, v in src_counts.items():
        if v != 0:
            failures.append(f"source_counts[{k!r}] = {v} != 0")

    # Test 2C: Pure-Rust zero-PyTorch binary check
    ldd_info = inspect_binary_ldd(gate_bin)
    if ldd_info["forbidden_torch_or_python_links"]:
        failures.append(
            f"Native Rust binary linked forbidden libraries: {ldd_info['forbidden_torch_or_python_links']}"
        )

    # Test 2A: Resident whole_card dual-stream + cancellation isolation
    proc_res = subprocess.run(
        [
            str(gate_bin),
            "--mode",
            "resident",
            "--models-dir",
            args.models_dir,
            "--steps",
            str(args.resident_steps),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    res_2a = json.loads(proc_res.stdout.strip().splitlines()[-1])
    if not res_2a["streams_distinct"]:
        failures.append("Test 2A: ExecutionContext lanes did not use distinct CUDA streams")
    if float(res_2a["concurrent_weights_ratio_over_solo"]) > 1.01:
        failures.append(
            f"Test 2A: concurrent weights ratio {res_2a['concurrent_weights_ratio_over_solo']:.6f} > 1.01"
        )
    for snap_key in ("pool_after_load", "pool_after_solo", "pool_after_concurrent", "pool_final"):
        snap = res_2a[snap_key]
        if snap["refused"] != 0:
            failures.append(f"Test 2A {snap_key}: refused = {snap['refused']}")
        if snap["unclassified_bytes"] != 0:
            failures.append(
                f"Test 2A {snap_key}: unclassified_bytes = {snap['unclassified_bytes']}"
            )
        if snap["kernel_fallback_bytes"] != 0:
            failures.append(
                f"Test 2A {snap_key}: kernel_fallback_bytes = {snap['kernel_fallback_bytes']}"
            )
    check_parity_dict("Test 2A Workflow A", res_2a["parity_workflow_a_vs_solo"], 0.99999, failures)
    check_parity_dict("Test 2A Workflow B", res_2a["parity_workflow_b_vs_solo"], 0.99999, failures)

    canc = res_2a["cancellation_isolation"]
    if not canc["workflow_a_cancelled_cleanly"]:
        failures.append(f"Test 2A cancellation: Workflow A did not cancel cleanly: {canc}")
    if int(canc["workflow_a_steps_entered_before_abort"]) != 4:
        failures.append(
            f"Test 2A cancellation: expected 4 steps entered (0..=3), got {canc['workflow_a_steps_entered_before_abort']}"
        )
    if not canc["workflow_b_completed"]:
        failures.append("Test 2A cancellation: Workflow B did not complete")
    check_parity_dict(
        "Test 2A Cancellation Workflow B",
        canc["workflow_b_parity_vs_solo"],
        0.99999,
        failures,
    )
    if float(canc["workflow_a_recovered_after_clear_cancel_qwen_cos"]) < 0.99999:
        failures.append(
            f"Test 2A cancellation recovery cos = {canc['workflow_a_recovered_after_clear_cancel_qwen_cos']}"
        )

    # Test 2B: Tight-VRAM 8.0 GiB concurrent step-interleaved 4-piece gate
    proc_tight = subprocess.run(
        [
            str(gate_bin),
            "--mode",
            "tight-8gib",
            "--models-dir",
            args.models_dir,
            "--steps",
            str(args.tight_steps),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    res_2b = json.loads(proc_tight.stdout.strip().splitlines()[-1])
    for snap_key in ("pool_after_load", "pool_after_solo", "pool_after_concurrent", "pool_final"):
        snap = res_2b[snap_key]
        if snap["refused"] != 0:
            failures.append(f"Test 2B {snap_key}: refused = {snap['refused']}")
        if snap["unclassified_bytes"] != 0:
            failures.append(
                f"Test 2B {snap_key}: unclassified_bytes = {snap['unclassified_bytes']}"
            )
        if snap["kernel_fallback_bytes"] != 0:
            failures.append(
                f"Test 2B {snap_key}: kernel_fallback_bytes = {snap['kernel_fallback_bytes']}"
            )
        if snap["peak_vram_bytes"] > 8 * GIB:
            failures.append(
                f"Test 2B {snap_key}: peak_vram_bytes {snap['peak_vram_bytes']} > 8 GiB ({8 * GIB})"
            )
    if int(res_2b["step_interleave_transitions"]) < 2:
        failures.append(
            f"Test 2B: expected interleaved workflow steps (>= 2 transitions), got {res_2b['step_interleave_transitions']}"
        )
    check_parity_dict("Test 2B Workflow A", res_2b["parity_workflow_a_vs_solo"], 0.9999, failures)
    check_parity_dict("Test 2B Workflow B", res_2b["parity_workflow_b_vs_solo"], 0.9999, failures)

    # Zero-PyTorch C-ABI FFI ExecutionContext smoke gate
    proc_ffi = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker-ffi",
            "--models-dir",
            args.models_dir,
            "--ffi-lib",
            str(ffi_lib),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    ffi_res = json.loads(proc_ffi.stdout.strip().splitlines()[-1])
    if ffi_res["torch_loaded"]:
        failures.append("FFI worker unexpectedly loaded torch")
    if ffi_res["rc_cancelled_a"] == 0:
        failures.append("FFI cancelled ctx_a unexpectedly returned 0")
    if ffi_res["rc_unaffected_b"] != 0:
        failures.append(f"FFI sibling ctx_b failed when ctx_a was cancelled: {ffi_res['rc_unaffected_b']}")
    if ffi_res["rc_recovered_a"] != 0:
        failures.append(f"FFI ctx_a did not recover after clear_cancel: {ffi_res['rc_recovered_a']}")
    if ffi_res["pool_refused"] != 0 or ffi_res["pool_unclassified_bytes"] != 0:
        failures.append(f"FFI pool errors: {ffi_res}")

    gpu_name = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        )
        .strip()
        .splitlines()[0]
    )

    receipt = {
        "gate": "foundation_item2_same_gpu_concurrent_multiworkflow",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dinkster_runtime_commit": git_head(REPO),
        "gpu_name": gpu_name,
        "passed": len(failures) == 0,
        "failures": failures,
        "source_counts": src_counts,
        "test_2c_pure_rust_zero_pytorch_binary": ldd_info,
        "test_2a_resident_dual_stream_and_cancellation": res_2a,
        "test_2b_tight_8gib_concurrent_interleaved": res_2b,
        "ffi_zero_pytorch_execution_context_check": ffi_res,
    }
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="ascii")
    print(f"Wrote receipt to {out_path} (passed={receipt['passed']})")
    if failures:
        for f in failures:
            print(f"FAILURE: {f}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
