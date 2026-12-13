#!/usr/bin/env python3
"""Device memory system and fidelity test for Ideogram 4 declared in Python via BlockGraphBuilder.

Checks:
- Zero `VmmAllocation::alloc` and zero free/budget counter reads in `crates/dinkster-nn/src/block_graph.rs`,
  `crates/dinkster-ffi/src/block_graph.rs`, and the memory-system core (`streamer.rs`, `weight_arena.rs`,
  `workspace.rs`).
- Pre-device graph validation raises `BlockGraphValidationError` with exact error codes on bad graphs.
- Four-sigma (`1.0, 0.75, 0.5, 0.25`) accuracy and step-time comparison against `dinkster-inference`
  with widened BF16 reference weights and shipped FP8 weights.
- Fresh-process execution at `whole_card`, `6 GiB` left (forces streaming on the 8.7 GiB FP8 checkpoint),
  and `2.5 GiB` left (tight streaming without `reserve`, exercising `ManagedWorkspace` reclaim from
  `WeightArena`, plus `park()` and resume), verifying `refused == 0`, `kernel_fallback_bytes == 0`,
  `unclassified_bytes == 0`, constant context overhead, zero steady-state driver memory calls, and
  exact value-for-value output equality (`max_abs_difference == 0.0`) against `whole_card`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
COMFY_BENCH = REPO / "benches" / "comfy_server"
sys.path.insert(0, str(COMFY_BENCH))
from memory_system_test import (  # noqa: E402
    GIB,
    HELD,
    SOURCE_COUNTS,
    SYSTEM_SOURCES,
    raw_counter_reads,
)


def git_head(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def block_graph_source_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    for src in (
        REPO / "crates" / "dinkster-nn" / "src" / "block_graph.rs",
        REPO / "crates" / "dinkster-ffi" / "src" / "block_graph.rs",
    ):
        text = src.read_text()
        rel = src.relative_to(REPO).as_posix()
        for name, pattern in SOURCE_COUNTS.items():
            counts[f"{rel}: {name}"] = len(pattern.findall(text))
    reads = [r for path in SYSTEM_SOURCES for r in raw_counter_reads(path)]
    key = "budget, allocated or free counters read on the arena's path" + (
        ": " + ", ".join(sorted(set(reads))) if reads else ""
    )
    counts[key] = len(reads)
    return counts


def worker_fidelity(ckpt: str, inference_dir: str, ffi_lib: str, side: int, out_json: str) -> None:
    os.environ["DINKSTER_FFI_LIB"] = ffi_lib
    sys.path[:0] = [str(REPO / "python"), inference_dir, str(HERE)]
    import safetensors.torch
    import torch
    import dinkster_inference.model_management as mm
    import dinkster_inference.sd as sd
    from dinkster_runtime.block_graph import BlockGraphBuilder, BlockGraphValidationError
    from dinkster_runtime.patcher import DinksterBackend
    from ideogram4 import Ideogram4, build_graph

    # 1. Pre-device validation check
    checks = {}
    g_uninit = BlockGraphBuilder(2)
    g_uninit.input("x", 8, "S")
    g_uninit.output("y", 4, "S")
    g_uninit.tensor("t", 8, "S")
    g_uninit.tensor("t2", 8, "S")
    g_uninit.block.silu("t", "t2")
    g_uninit.block.linear("x", "y", "layers.{i}.attention.o")
    try:
        g_uninit.validate(ckpt)
        checks["uninitialized"] = "accepted_unexpectedly"
    except BlockGraphValidationError as exc:
        checks["uninitialized"] = exc.code

    g_missing = build_graph(num_layers=35)
    try:
        g_missing.validate(ckpt)
        checks["missing_key"] = "accepted_unexpectedly"
    except BlockGraphValidationError as exc:
        checks["missing_key"] = exc.code

    build_graph(num_layers=34).validate(ckpt)
    checks["valid_ideogram4"] = "ok"

    # 2. Four-sigma fidelity and median step time against dinkster-inference
    dev = mm.get_torch_device()
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((1, 128, side, side), generator=gen).to(dev)
    ctx = (torch.randn((1, 256, 53248), generator=gen) * 0.25).to(dev)

    raw = safetensors.torch.load_file(ckpt)
    wide = {}
    for k, v in raw.items():
        if k.endswith(".comfy_quant") or k.endswith(".weight_scale"):
            continue
        if v.dtype == torch.float8_e4m3fn:
            v = (v.float() * raw[k + "_scale"].float()).to(torch.bfloat16)
        wide[k] = v
    del raw

    reference_model = sd.load_diffusion_model_state_dict(wide)
    del wide
    shipped_model = sd.load_diffusion_model(ckpt)
    mm.load_models_gpu([reference_model, shipped_model])

    backend = DinksterBackend(budget_gib=torch.cuda.get_device_properties(dev).total_memory / GIB)
    reserve = (1, 256, side, side)
    bg_fp8 = Ideogram4(backend, ckpt, reserve=reserve)
    bg_full = Ideogram4(backend, ckpt, full_precision_activations=True, reserve=reserve)

    def timed(fn, n: int = 7):
        times = []
        out = None
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        return out.float(), sorted(times)[n // 2]

    def cosine(a, b) -> float:
        return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())

    dm = shipped_model.model.diffusion_model
    pytorch_forward = dm.forward
    sigmas_out = {}
    for sigma in (1.0, 0.75, 0.5, 0.25):
        t = torch.tensor([sigma], device=dev)
        ref_out, ref_ms = timed(lambda: reference_model.model.apply_model(x, t, c_crossattn=ctx))
        ship_out, ship_ms = timed(lambda: shipped_model.model.apply_model(x, t, c_crossattn=ctx))

        dm.forward = bg_fp8.forward
        fp8_out, fp8_ms = timed(lambda: shipped_model.model.apply_model(x, t, c_crossattn=ctx))
        dm.forward = bg_full.forward
        full_out, full_ms = timed(lambda: shipped_model.model.apply_model(x, t, c_crossattn=ctx))
        dm.forward = pytorch_forward

        sigmas_out[str(sigma)] = {
            "pytorch_bf16_ref_ms": ref_ms,
            "pytorch_shipped_fp8_ms": ship_ms,
            "pytorch_shipped_fp8_cosine": cosine(ship_out, ref_out),
            "block_graph_fp8_ms": fp8_ms,
            "block_graph_fp8_cosine": cosine(fp8_out, ref_out),
            "block_graph_full_precision_ms": full_ms,
            "block_graph_full_precision_cosine": cosine(full_out, ref_out),
        }

    pool_end = backend.pool_stats()
    bg_fp8.engine.close()
    bg_full.engine.close()
    Path(out_json).write_text(
        json.dumps({"validation": checks, "sigmas": sigmas_out, "pool_end": pool_end}, indent=1) + "\n"
    )


def worker_level(
    ckpt: str,
    ffi_lib: str,
    side: int,
    use_reserve: bool,
    test_park: bool,
    out_tensor_path: str,
    out_json: str,
) -> None:
    os.environ["DINKSTER_FFI_LIB"] = ffi_lib
    sys.path[:0] = [str(REPO / "python"), str(HERE)]
    import torch
    from dinkster_runtime.patcher import DinksterBackend
    from ideogram4 import Ideogram4

    dev = torch.device("cuda:0")
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((1, 128, side, side), generator=gen).to(dev, dtype=torch.bfloat16)
    ctx = (torch.randn((1, 256, 53248), generator=gen) * 0.25).to(dev, dtype=torch.bfloat16)
    t = torch.tensor([0.75], device=dev, dtype=torch.float32)

    free_before, total_bytes = torch.cuda.mem_get_info(dev)
    backend = DinksterBackend(budget_gib=total_bytes / GIB)
    reserve = (1, 256, side, side) if use_reserve else None
    model = Ideogram4(backend, ckpt, reserve=reserve)

    samples = []
    step_ms = []
    out = None
    for step in range(9):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.forward(x, t, ctx)
        torch.cuda.synchronize()
        step_ms.append((time.perf_counter() - t0) * 1e3)
        samples.append(backend.pool_stats())

    resumed_max_abs_diff = None
    parked_stats = None
    if test_park:
        model.engine.park()
        parked_stats = backend.pool_stats()
        with torch.inference_mode():
            out_after_park = model.forward(x, t, ctx)
        torch.cuda.synchronize()
        resumed_max_abs_diff = float((out_after_park.float() - out.float()).abs().max().item())
        samples.append(backend.pool_stats())

    torch.save(out.float().cpu(), out_tensor_path)
    end_stats = backend.pool_stats()
    num_resident = model.engine.num_resident_blocks
    model.engine.close()

    Path(out_json).write_text(
        json.dumps(
            {
                "free_before_bytes": int(free_before),
                "use_reserve": use_reserve,
                "num_resident_blocks": num_resident,
                "step_ms": step_ms,
                "steady_step_ms_median": sorted(step_ms[1:])[len(step_ms[1:]) // 2],
                "mid_sample": samples[6],
                "late_sample": samples[8],
                "parked_sample": parked_stats,
                "resumed_max_abs_difference": resumed_max_abs_diff,
                "end_pool": end_stats,
            },
            indent=1,
        )
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default="/home/kosin/Dinkster/Models/diffusion_models/ideogram4_fp8_scaled.safetensors")
    ap.add_argument("--inference-dir", default="/mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-inference")
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--side", type=int, default=64)
    ap.add_argument("--worker-mode", choices=("fidelity", "level"), default=None)
    ap.add_argument("--use-reserve", action="store_true")
    ap.add_argument("--test-park", action="store_true")
    ap.add_argument("--out-tensor", default="")
    args = ap.parse_args()

    if args.worker_mode == "fidelity":
        worker_fidelity(args.checkpoint, args.inference_dir, args.ffi_lib, args.side, args.out)
        return
    if args.worker_mode == "level":
        worker_level(
            args.checkpoint,
            args.ffi_lib,
            args.side,
            args.use_reserve,
            args.test_park,
            args.out_tensor,
            args.out,
        )
        return

    import torch

    failures: list[str] = []
    counts = block_graph_source_counts()
    for name, n in counts.items():
        if n:
            failures.append(f"source contains {n} of: {name}")

    tmp = Path(tempfile.mkdtemp(prefix="ideogram4_block_graph_"))
    fid_json = tmp / "fidelity.json"
    cmd_fid = [
        args.python,
        str(Path(__file__).resolve()),
        "--worker-mode",
        "fidelity",
        "--checkpoint",
        args.checkpoint,
        "--inference-dir",
        args.inference_dir,
        "--ffi-lib",
        args.ffi_lib,
        "--side",
        str(args.side),
        "--out",
        str(fid_json),
    ]
    print("+", shlex.join(cmd_fid), flush=True)
    subprocess.run(cmd_fid, check=True)
    fidelity = json.loads(fid_json.read_text())

    if fidelity["validation"].get("uninitialized") != "UninitializedTensor":
        failures.append(f"validation uninitialized returned {fidelity['validation'].get('uninitialized')}")
    if fidelity["validation"].get("missing_key") != "MissingWeightKey":
        failures.append(f"validation missing_key returned {fidelity['validation'].get('missing_key')}")
    for sigma, row in fidelity["sigmas"].items():
        floor_fp8 = row["pytorch_shipped_fp8_cosine"] - 0.001
        if row["block_graph_fp8_cosine"] < floor_fp8:
            failures.append(
                f"sigma {sigma}: block_graph_fp8 cosine {row['block_graph_fp8_cosine']:.6f} < {floor_fp8:.6f}"
            )
        if row["block_graph_full_precision_cosine"] < 0.9995:
            failures.append(
                f"sigma {sigma}: block_graph_full_precision cosine {row['block_graph_full_precision_cosine']:.6f} < 0.9995"
            )

    def run_level(tag: str, left_gib: float | None, use_reserve: bool, test_park: bool):
        ballast = None
        if left_gib is not None:
            ballast = subprocess.Popen(
                [args.python, str(COMFY_BENCH / "ballast.py"), str(int(left_gib * GIB))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            ready = ballast.stdout.readline()
            if not ready.startswith("ready"):
                raise RuntimeError(f"ballast failed to start for {tag}: {ready!r}")
        lvl_json = tmp / f"{tag}.json"
        lvl_pt = tmp / f"{tag}.pt"
        cmd = [
            args.python,
            str(Path(__file__).resolve()),
            "--worker-mode",
            "level",
            "--checkpoint",
            args.checkpoint,
            "--ffi-lib",
            args.ffi_lib,
            "--side",
            str(args.side),
            "--out-tensor",
            str(lvl_pt),
            "--out",
            str(lvl_json),
        ]
        if use_reserve:
            cmd.append("--use-reserve")
        if test_park:
            cmd.append("--test-park")
        try:
            print("+", shlex.join(cmd), f"(left_gib={left_gib})", flush=True)
            subprocess.run(cmd, check=True)
        finally:
            if ballast is not None:
                try:
                    ballast.stdin.close()
                    ballast.wait(timeout=15)
                except Exception:
                    ballast.kill()
        return json.loads(lvl_json.read_text()), torch.load(lvl_pt, map_location="cpu")

    levels = {}
    whole_data, whole_tensor = run_level("whole_card", None, True, False)
    levels["whole_card"] = whole_data
    six_data, six_tensor = run_level("6gib_left", 6.0, True, False)
    levels["6gib_left"] = six_data
    tight_data, tight_tensor = run_level("2.5gib_left_unreserved", 2.5, False, True)
    levels["2.5gib_left_unreserved"] = tight_data

    if six_data["num_resident_blocks"] >= 34:
        failures.append(f"6gib_left did not stream blocks (num_resident={six_data['num_resident_blocks']})")
    if tight_data["num_resident_blocks"] >= 34:
        failures.append(f"2.5gib_left_unreserved did not stream blocks (num_resident={tight_data['num_resident_blocks']})")
    if (
        tight_data["parked_sample"]["weights_bytes"] != 0
        or tight_data["parked_sample"]["weight_ring_bytes"] != 0
        or tight_data["parked_sample"]["workspace_bytes"] != 0
    ):
        failures.append(f"park() left device memory mapped: {tight_data['parked_sample']}")
    if tight_data["resumed_max_abs_difference"] != 0.0:
        failures.append(f"resume after park() differed by {tight_data['resumed_max_abs_difference']}")

    against_whole_card = {}
    for tag, data, tensor in (
        ("whole_card", whole_data, whole_tensor),
        ("6gib_left", six_data, six_tensor),
        ("2.5gib_left_unreserved", tight_data, tight_tensor),
    ):
        end = data["end_pool"]
        mid = data["mid_sample"]
        late = data["late_sample"]
        if end["refused"]:
            failures.append(f"{tag}: pool refused {end['refused']} requests")
        if end["kernel_fallback_bytes"]:
            failures.append(f"{tag}: kernel_fallback_bytes = {end['kernel_fallback_bytes']}")
        for s in (mid, late, end):
            if s["unclassified_bytes"]:
                failures.append(f"{tag}: unclassified_bytes = {s['unclassified_bytes']}")
        beside = {s["context_allocated_bytes"] - sum(s[k] for k in HELD) for s in (mid, late, end)}
        if len(beside) != 1:
            failures.append(f"{tag}: context overhead varied across samples: {sorted(beside)}")
        steady_calls = late["driver_calls"] - mid["driver_calls"]
        if steady_calls != 0:
            failures.append(f"{tag}: {steady_calls} driver memory calls between step 7 and step 9")
        if tag != "whole_card":
            diff = float((tensor - whole_tensor).abs().max().item())
            equal = diff == 0.0
            against_whole_card[tag] = {"equal": equal, "max_abs_difference": diff}
            if not equal:
                failures.append(f"{tag}: output differs from whole_card by {diff}")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "test": "Ideogram 4 through Python BlockGraphBuilder on the device memory system",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "dinkster_runtime_commit": git_head(REPO),
        "dinkster_inference_commit": git_head(Path(args.inference_dir)),
        "ffi_lib_sha256": sha256_file(Path(args.ffi_lib)),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "latent_side": args.side,
        "source_counts": counts,
        "validation": fidelity["validation"],
        "fidelity_against_pytorch_bf16": fidelity["sigmas"],
        "levels": levels,
        "against_whole_card": against_whole_card,
        "failures": failures,
        "passed": not failures,
    }
    out_path.write_text(json.dumps(receipt, indent=1) + "\n")
    for line in failures:
        print("FAIL:", line)
    print("PASSED" if not failures else f"FAILED ({len(failures)})", "->", out_path)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
