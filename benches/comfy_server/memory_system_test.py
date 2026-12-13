#!/usr/bin/env python3
"""The test of the device memory system on the MiniMax-H3 diffusion model.

Runs the stock MiniMax-H3 workflow in the ComfyUI server, stock and routed through
dinkster-runtime (`client.py`), with the whole card and with 31, 15, and 8 GiB of device
memory left, and at one further level at which one block of the model is larger than the
device memory left for weights. Then runs the single-step fidelity comparison
(`fidelity.py`). It passes when all of these hold:

- Two prompts in a row finish at every level, the VAE decode included, and the runtime's
  device memory pool refused no request and no kernel allocated outside the pool.
- Single-step fidelity is no lower than `--fidelity-floor` records.
- At the four named levels the runtime's steady step is equal to or faster than ComfyUI's,
  and not slower than the earlier figure for that level (`EARLIER_STEP_MS`). Two medians are
  equal when they differ by no more than the larger min-to-max spread of the per-run medians,
  as in `client.py`. At the further level the step time is reported.
- `crates/dinkster-models/src/minimax_h3.rs` contains no `VmmAllocation::alloc` and no use of
  free or budgeted device memory.

The further level is worked out from the run at 8 GiB: the device memory the workflow
holds beside the weights half way through the sampler, plus half a block and half the
largest operation of a block, so that what is left for weights is less than a block and
more than an operation. The receipt names it with the figures it came from, and the run at
that level must report that it read weights one operation at a time.

    tools/gpu-claim run ... -- python benches/comfy_server/memory_system_test.py \
        --comfy-dir ~/ComfyUI --models-dir ~/Models --ffi-lib target/release/libdinkster_ffi.so \
        --reference minimax_h3_fl2va_bf16.safetensors \
        --fidelity-checkpoint minimax_h3_fl2va_int8_convrot.safetensors \
        --out-dir benches/results/comfy_server
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import struct
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
MODEL_SOURCE = REPO / "crates" / "dinkster-models" / "src" / "minimax_h3.rs"
GIB = 1 << 30

# Steady step of the runtime at each named level before the memory system, from
# benches/results/comfy_server/scoreboard.md at 588bfb6.
EARLIER_STEP_MS = {"whole_card": 2514.0, "31gib": 2515.0, "15gib": 2520.0, "8gib": 2540.0}
NAMED_LEVELS = [("whole_card", None), ("31gib", 31.0), ("15gib", 15.0), ("8gib", 8.0)]

# A model file takes device memory only through its weight arena and workspaces, and never
# looks at how much is free: both are the memory system's business.
SOURCE_COUNTS = {
    "VmmAllocation::alloc": re.compile(r"VmmAllocation::alloc\b"),
    "free or budgeted device memory": re.compile(
        r"\b(vram_budget_bytes|allocated_vram_bytes|free_hardware_vram_bytes|free_device_bytes|reachable_bytes|free_bytes)\s*\("
    ),
}


def source_counts() -> dict[str, int]:
    text = MODEL_SOURCE.read_text()
    return {name: len(pattern.findall(text)) for name, pattern in SOURCE_COUNTS.items()}


def block_sizes(checkpoint: Path) -> tuple[int, int]:
    """Bytes of the largest transformer block and of the largest tensor in one, from the
    checkpoint's header. `adaln_proj` is not part of a block's pass."""
    with open(checkpoint, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    blocks: dict[str, int] = {}
    largest_tensor = 0
    for name, meta in header.items():
        m = re.match(r"blocks\.(\d+)\.(?!adaln_proj)", name)
        if not m or not isinstance(meta, dict) or "data_offsets" not in meta:
            continue
        size = meta["data_offsets"][1] - meta["data_offsets"][0]
        blocks[m.group(1)] = blocks.get(m.group(1), 0) + size
        largest_tensor = max(largest_tensor, size)
    return max(blocks.values()), largest_tensor


def run(cmd: list[str]) -> None:
    print("+", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--reference", required=True, help="full-precision checkpoint for the fidelity comparison")
    ap.add_argument("--fidelity-checkpoint", required=True, help="quantized checkpoint the fidelity floor was measured on")
    ap.add_argument("--fidelity-floor", default=str(HERE.parent / "results" / "comfy_server" / "minimax_h3_fidelity_floor.json"),
                    help="fidelity receipt whose runtime cosine similarities are the floor")
    ap.add_argument("--out-dir", required=True, help="directory for the receipts")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--runs", type=int, default=3, help="fresh servers per side at each named level")
    ap.add_argument("--port", type=int, default=8199)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workflow = HERE / "workflows" / "minimax_h3.json"
    spec = json.loads(workflow.read_text())
    failures: list[str] = []

    counts = source_counts()
    for name, n in counts.items():
        if n:
            failures.append(f"{MODEL_SOURCE.name} contains {n} of: {name}")

    common = [
        args.python, str(HERE / "client.py"), "--comfy-dir", args.comfy_dir, "--models-dir", args.models_dir,
        "--workflow", str(workflow), "--ffi-lib", args.ffi_lib, "--python", args.python, "--port", str(args.port),
    ]

    def level_receipt(name: str) -> Path:
        return out_dir / f"minimax_h3_{name}.json"

    def run_level(name: str, left_gib: float | None, runs: int, sides: str) -> dict:
        cmd = common + ["--runs", str(runs), "--sides", sides, "--out", str(level_receipt(name))]
        if left_gib is not None:
            cmd += ["--left-gib", str(left_gib)]
        run(cmd)
        return json.loads(level_receipt(name).read_text())

    def check_pool(name: str, receipt: dict) -> None:
        for n, r in enumerate(receipt["runs"]["runtime"]):
            pool = r["runtime_pool"]
            if pool["refused"]:
                failures.append(f"{name}, runtime run {n}: the pool refused {pool['refused']} requests")
            if pool["kernel_fallback_bytes"]:
                failures.append(f"{name}, runtime run {n}: kernels allocated {pool['kernel_fallback_bytes']} bytes outside the pool")

    levels: dict[str, dict] = {}
    receipts: dict[str, dict] = {}
    # 8 GiB first: the further level is worked out from it.
    for name, left in sorted(NAMED_LEVELS, key=lambda lv: lv[0] != "8gib"):
        receipt = run_level(name, left, args.runs, "comfy,runtime")
        receipts[name] = receipt
        check_pool(name, receipt)
        comfy, runtime = receipt["summary"]["comfy"], receipt["summary"]["runtime"]
        spread = max(max(s["steady_step_ms_median_per_run"]) - min(s["steady_step_ms_median_per_run"]) for s in (comfy, runtime))
        step = runtime["steady_step_ms_median"]
        if step - comfy["steady_step_ms_median"] > spread:
            failures.append(f"{name}: runtime step {step:.0f} ms is slower than ComfyUI's {comfy['steady_step_ms_median']:.0f} ms (spread {spread:.0f} ms)")
        if step - EARLIER_STEP_MS[name] > spread:
            failures.append(f"{name}: runtime step {step:.0f} ms is slower than the earlier {EARLIER_STEP_MS[name]:.0f} ms (spread {spread:.0f} ms)")
        levels[name] = {
            "device_memory_left_gib": left,
            "comfy_step_ms": comfy["steady_step_ms_median"],
            "runtime_step_ms": step,
            "earlier_runtime_step_ms": EARLIER_STEP_MS[name],
            "spread_ms": spread,
            "verdict": receipt.get("verdict"),
            "runtime_pool_refused": [r["runtime_pool"]["refused"] for r in receipt["runs"]["runtime"]],
        }

    # What the workflow holds beside the weights at 8 GiB, half way through the second
    # prompt's sampler: all that was left, less the weights and what was still free.
    checkpoint = Path(args.models_dir) / "diffusion_models" / spec["checkpoints"]["diffusion_models"]
    block_bytes, op_bytes = block_sizes(checkpoint)
    beside = []
    for r in receipts["8gib"]["runs"]["runtime"]:
        mid = r["second_prompt"]["mid_sampler"]
        beside.append(r["device_memory_left_bytes"] - mid["weights_bytes"] - mid["weight_ring_bytes"] - mid["free_bytes"])
    beside_bytes = max(beside)
    further_bytes = beside_bytes + (block_bytes + op_bytes) // 2
    further_gib = round(further_bytes / GIB, 2)
    further = run_level("one_block_does_not_fit", further_gib, 1, "runtime")
    check_pool("one_block_does_not_fit", further)
    log = Path(further["runs"]["runtime"][0]["server_log"]).read_text(errors="replace")
    by_operation = re.findall(r"weight arena: .*weights are read one operation at a time[^\r\n]*", log)
    if not by_operation:
        failures.append(f"at {further_gib} GiB left the model did not read weights one operation at a time")
    levels["one_block_does_not_fit"] = {
        "device_memory_left_gib": further_gib,
        "worked_out_from": {
            "held_beside_the_weights_at_8gib_bytes": beside_bytes,
            "largest_block_bytes": block_bytes,
            "largest_operation_bytes": op_bytes,
            "rule": "held beside the weights + (largest block + largest operation) / 2",
        },
        "runtime_step_ms": further["summary"]["runtime"]["steady_step_ms_median"],
        "runtime_pool_refused": [r["runtime_pool"]["refused"] for r in further["runs"]["runtime"]],
        "server_said": by_operation[-1:] ,
    }

    floor = json.loads(Path(args.fidelity_floor).read_text())
    fidelity_out = out_dir / "minimax_h3_fidelity.json"
    run([
        args.python, str(HERE / "fidelity.py"), "--comfy-dir", args.comfy_dir, "--models-dir", args.models_dir,
        "--workflow", str(workflow), "--reference", args.reference, "--ffi-lib", args.ffi_lib, "--port", str(args.port + 100),
        "--set", "sigmas.steps=1", "--set", f"unet.unet_name={json.dumps(args.fidelity_checkpoint)}", "--out", str(fidelity_out),
    ])
    fidelity = json.loads(fidelity_out.read_text())
    for n, (now, was) in enumerate(zip(fidelity["fidelity"]["runtime"], floor["fidelity"]["runtime"])):
        if now["cosine_similarity"] < was["cosine_similarity"]:
            failures.append(f"fidelity, tensor {n}: cosine similarity {now['cosine_similarity']:.10f} is below the floor {was['cosine_similarity']:.10f}")

    result = {
        "test": "the device memory system on the MiniMax-H3 diffusion model",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "dinkster_runtime_commit": receipts["8gib"]["dinkster_runtime_commit"],
        "comfyui_commit": receipts["8gib"]["comfyui_commit"],
        "ffi_lib_sha256": receipts["8gib"]["ffi_lib_sha256"],
        "source_counts": counts,
        "levels": levels,
        "fidelity": {
            "runtime": fidelity["fidelity"]["runtime"],
            "floor": floor["fidelity"]["runtime"],
            "floor_receipt": str(Path(args.fidelity_floor).name),
        },
        "failures": failures,
        "passed": not failures,
    }
    (out_dir / "minimax_h3_memory_system_test.json").write_text(json.dumps(result, indent=1) + "\n")
    for line in failures:
        print("FAIL:", line)
    print("PASSED" if not failures else f"FAILED ({len(failures)})", "->", out_dir / "minimax_h3_memory_system_test.json")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
