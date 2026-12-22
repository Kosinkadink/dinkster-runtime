#!/usr/bin/env python3
"""The test of the device memory system on the MiniMax-H3 diffusion model.

Runs the stock MiniMax-H3 workflow in the ComfyUI server, stock and routed through
dinkster-runtime (`client.py`), with the whole card and with 31, 15, and 8 GiB of device
memory left, and at one further level at which one block of the model is larger than the
device memory left for weights. Then runs the single-step fidelity comparison
(`fidelity.py`). It passes when all of these hold:

- Two prompts in a row finish at every level, the VAE decodes included, and the runtime's
  device memory pool refused no request and no kernel allocated outside the pool.
- In every runtime run the model's weights were in a weight arena: half way through each
  sampler the pool held weight pages and nothing whose owner did not say what it was for.
- In every runtime run the pool's own count of held bytes and the backend's count of
  allocated bytes moved together: their difference, what the device context itself takes,
  is the same at every sample.
- In every runtime run the driver was asked to create, release, map, or unmap no memory
  between the middle of each sampler and three quarters of the way through it.
- Single-step fidelity is no lower than `--fidelity-floor` records, with the whole card, with
  8 GiB left, and at the further level, so that streamed weights, weights read one operation
  at a time, and a model that fits are each checked for a right answer and not only for an
  answer.
- At the four named levels the runtime's steady step is equal to or faster than ComfyUI's,
  and not slower than the earlier figure for that level (`EARLIER_STEP_MS`). Each side is
  measured once at each level, and two medians are equal when they differ by no more than 1%
  of the larger (`client.tolerance_ms`). At the further level the step time is reported,
  beside one run of stock ComfyUI there, which is not a condition and may not finish.
- At the lowest level at which stock ComfyUI finishes, found to 0.1 GiB, the runtime's
  steady step is equal to or faster than ComfyUI's by the same rule: the runtime is not
  slower anywhere stock ComfyUI runs.
- With a LoRA attached (`--lora`, strength 1.0), on the whole card, with 8 GiB left, and at
  the further level, the pool held nothing unclassified, refused nothing, and single-step
  fidelity is no lower than `--lora-floor` records. The reference for this is stock ComfyUI
  on the full-precision checkpoint started with `--fp32-unet`, which adds the LoRA to 32-bit
  weights (repository owner, 2026-12-13): the runtime applies a LoRA in full, beside the
  weight, where stock ComfyUI on a 16-bit checkpoint keeps only what survives rounding.
- With and without the LoRA, the runtime's single-step output with 8 GiB left and at the
  further level is equal, value for value, to its output with the whole card: how much
  device memory is left decides where weights are and never what is computed.
- `crates/dinkster-models/src/minimax_h3.rs`, `crates/dinkster-models/src/flux.rs` and the
  adapter hooks they attach contain no `VmmAllocation::alloc`, the models make no use of free
  or budgeted device memory, and the streamer, arena, and workspace code their path goes
  through reads no budget, allocated, or free counter of the backend itself.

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
sys.path.insert(0, str(HERE))
from client import tolerance_ms, verdict  # noqa: E402
MODEL_SOURCES = [
    REPO / "crates" / "dinkster-models" / "src" / "minimax_h3.rs",
    REPO / "crates" / "dinkster-models" / "src" / "flux.rs",
]
GIB = 1 << 30

# Steady step of the runtime at each named level before the memory system, from
# benches/results/comfy_server/scoreboard.md at 588bfb6.
EARLIER_STEP_MS = {"whole_card": 2514.0, "31gib": 2515.0, "15gib": 2520.0, "8gib": 2540.0}
NAMED_LEVELS = [("whole_card", None), ("31gib", 31.0), ("15gib", 15.0), ("8gib", 8.0)]

# A model file takes device memory only through its weight arena and workspaces, and never
# looks at how much is free: both are the memory system's business.
SOURCE_COUNTS = {
    "VmmAllocation::alloc": re.compile(r"VmmAllocation::(alloc\w*|unmapped)\b|\b(VmmSpanRange|VmmRing|ResidentWeights)::"),
    "free or budgeted device memory": re.compile(
        r"\b(vram_budget_bytes|allocated_vram_bytes|free_hardware_vram_bytes|free_device_bytes|reachable_bytes|free_bytes"
        r"|vram_pressure_deficit|reclaim_vram|set_budget_bytes|memory_telemetry|pool)\s*\("
    ),
}
DECODE_CLASSES = {"VAEDecode", "VAEDecodeAudio"}
HELD = ("weights_bytes", "weight_ring_bytes", "workspace_bytes", "library_bytes", "exportable_bytes", "unclassified_bytes", "spare_bytes")


# The code a model's path goes through reads the pool's figures. These files may not read
# the backend's budget, allocated, or free counters themselves, outside the functions of the
# staging-slot streamer, which a model whose blocks are in a weight arena does not reach
# (the test checks per run that they were) and which devices that cannot map pages keep.
SYSTEM_SOURCES = [
    REPO / "crates" / "dinkster-nn" / "src" / "streamer.rs",
    REPO / "crates" / "dinkster-nn" / "src" / "weight_arena.rs",
    REPO / "crates" / "dinkster-hal" / "src" / "workspace.rs",
]
STAGING_SLOT_FUNCTIONS = {
    "build", "from_arena_and_tail", "from_var_arena_and_tail", "remap_workspace",
    "resume_staging_slots", "govern_staging_slots",
}
RAW_COUNTERS = re.compile(r"\b(vram_budget_bytes|allocated_vram_bytes|free_hardware_vram_bytes|vram_pressure_deficit)\s*\(")


def raw_counter_reads(path: Path) -> list[str]:
    """Functions of a system file, tests aside, that read the backend's counters themselves."""
    found = []
    function = None
    for line in path.read_text().splitlines():
        if line.startswith("mod tests"):
            break
        m = re.match(r"\s*(?:pub(?:\(crate\))? )?(?:unsafe )?fn (\w+)", line)
        if m:
            function = m.group(1)
        if not line.lstrip().startswith("//") and RAW_COUNTERS.search(line) and function not in STAGING_SLOT_FUNCTIONS:
            found.append(f"{path.name}:{function}")
    return found


def source_counts() -> dict[str, int]:
    counts = {}
    for name, pattern in SOURCE_COUNTS.items():
        found = {path.name: len(pattern.findall(path.read_text())) for path in MODEL_SOURCES}
        where = ", ".join(file for file, n in found.items() if n)
        counts[name + (f" in {where}" if where else "")] = sum(found.values())
    hooks = (REPO / "crates" / "dinkster-nn" / "src" / "adapter_hooks.rs").read_text()
    counts["VmmAllocation::alloc in the adapter hooks the model attaches"] = hooks.count("VmmAllocation::alloc")
    reads = [r for path in SYSTEM_SOURCES for r in raw_counter_reads(path)]
    counts["budget, allocated or free counters read on the arena's path" + (": " + ", ".join(sorted(set(reads))) if reads else "")] = len(reads)
    return counts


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
    ap.add_argument("--lora", required=True, help="LoRA file for the run with a LoRA attached")
    ap.add_argument("--lora-floor", default=str(HERE.parent / "results" / "comfy_server" / "minimax_h3_fidelity_lora_floor.json"),
                    help="fidelity receipt of that LoRA at strength 1.0 whose runtime cosine similarities are the floor")
    ap.add_argument("--out-dir", required=True, help="directory for the receipts")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--runs", type=int, default=1,
                    help="fresh servers per side at each named level (repository owner, 2026-12-12: once per level on both sides)")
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
            failures.append(f"source contains {n} of: {name}")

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

    def check_fidelity(what: str, fidelity: dict, sides: list[str], floor: dict) -> None:
        for side in sides:
            # A floor receipt without this level holds the side to the whole-card figures.
            was_side = floor["fidelity"].get(side, floor["fidelity"]["runtime"])
            for n, (now, was) in enumerate(zip(fidelity["fidelity"][side], was_side, strict=True)):
                if not now["cosine_similarity"] >= was["cosine_similarity"]:
                    failures.append(f"{what}, {side}, tensor {n}: cosine similarity {now['cosine_similarity']:.10f} is below the floor {was['cosine_similarity']:.10f}")
            check_samples(f"{what}, {side}", fidelity["runtime_pool"][side], [])

    def check_same_at_every_level(what: str, fidelity: dict) -> None:
        for side, tensors in fidelity["against_whole_card"].items():
            for n, t in enumerate(tensors):
                if not t["equal"]:
                    failures.append(f"{what}, {side}, tensor {n}: differs from the whole card's output, by up to {t['max_abs_difference']:.3g}")

    def check_samples(where: str, end: dict, mid: list[dict]) -> None:
        """`end` is the pool after the work, `mid` its state while a sampler ran."""
        if end["refused"]:
            failures.append(f"{where}: the pool refused {end['refused']} requests")
        if end["kernel_fallback_bytes"]:
            failures.append(f"{where}: kernels allocated {end['kernel_fallback_bytes']} bytes outside the pool")
        for sample in mid:
            if sample["weights_bytes"] + sample["weight_ring_bytes"] == 0:
                failures.append(f"{where}: no weight arena held device memory while the sampler ran")
        beside = {s["context_allocated_bytes"] - sum(s[k] for k in HELD) for s in mid + [end]}
        if len(beside) != 1:
            failures.append(f"{where}: the pool's held bytes and the backend's allocated bytes differ by {sorted(beside)} at different samples")
        if any(s["unclassified_bytes"] for s in mid + [end]):
            failures.append(f"{where}: the pool held memory whose owner did not say what it was for")

    def check_pool(name: str, receipt: dict) -> None:
        for n, r in enumerate(receipt["runs"]["runtime"]):
            where = f"{name}, runtime run {n}"
            check_samples(where, r["runtime_pool"], [r[p]["mid_sampler"] for p in ("first_prompt", "second_prompt")])
            for p in ("first_prompt", "second_prompt"):
                calls = r[p]["late_sampler"]["driver_calls"] - r[p]["mid_sampler"]["driver_calls"]
                if calls:
                    failures.append(f"{where}, {p}: {calls} driver memory calls between the middle and three quarters of the sampler")
                decoded = {node["class_type"] for node in r[p]["node_s"]}
                if not DECODE_CLASSES <= decoded:
                    failures.append(f"{where}, {p}: the VAE decodes did not run")

    levels: dict[str, dict] = {}
    receipts: dict[str, dict] = {}
    # 8 GiB first: the further level is worked out from it.
    for name, left in sorted(NAMED_LEVELS, key=lambda lv: lv[0] != "8gib"):
        receipt = run_level(name, left, args.runs, "comfy,runtime")
        receipts[name] = receipt
        check_pool(name, receipt)
        comfy, runtime = receipt["summary"]["comfy"], receipt["summary"]["runtime"]
        spread = tolerance_ms(comfy, runtime)
        step = runtime["steady_step_ms_median"]
        if step - comfy["steady_step_ms_median"] > spread:
            failures.append(f"{name}: runtime step {step:.0f} ms is slower than ComfyUI's {comfy['steady_step_ms_median']:.0f} ms (tolerance {spread:.0f} ms)")
        if step - EARLIER_STEP_MS[name] > spread:
            failures.append(f"{name}: runtime step {step:.0f} ms is slower than the earlier {EARLIER_STEP_MS[name]:.0f} ms (tolerance {spread:.0f} ms)")
        levels[name] = {
            "device_memory_left_gib": left,
            "comfy_step_ms": comfy["steady_step_ms_median"],
            "runtime_step_ms": step,
            "earlier_runtime_step_ms": EARLIER_STEP_MS[name],
            "tolerance_ms": spread,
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
    # Stock ComfyUI at the same level, for the record: not a condition of the test, and it
    # may not run there at all.
    try:
        further_comfy = run_level("one_block_does_not_fit_comfy", further_gib, 1, "comfy")
        further_comfy_step_ms = further_comfy["summary"]["comfy"]["steady_step_ms_median"]
    except subprocess.CalledProcessError as e:
        further_comfy_step_ms = None
        print(f"stock ComfyUI did not finish at {further_gib} GiB left: {e}", flush=True)
    log = Path(further["runs"]["runtime"][0]["server_log"]).read_text(errors="replace")
    # Said by the arena of the transformer blocks, not by a smaller one in the process: its
    # largest block is the checkpoint's, to within the packing overhead.
    by_operation = [
        m.group(0)
        for m in re.finditer(r"weight arena: .*largest block of (\d+) MiB, so weights are read one operation at a time[^\r\n]*", log)
        if 0 <= int(m.group(1)) * (1 << 20) - block_bytes <= 16 << 20
    ]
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
        "comfy_step_ms": further_comfy_step_ms,
        "comfy_finished": further_comfy_step_ms is not None,
        "runtime_pool_refused": [r["runtime_pool"]["refused"] for r in further["runs"]["runtime"]],
        "server_said": by_operation[-1:] ,
    }

    # The lowest level at which stock ComfyUI finishes, to 0.1 GiB, found by halving between
    # 8 GiB, where it finished above, and the further level or 2 GiB below it; then the
    # runtime at that level, which must not be slower there.
    def comfy_finishes(gib: float) -> dict | None:
        try:
            return run_level(f"stock_comfyui_probe_{gib:g}gib", gib, 1, "comfy")
        except subprocess.CalledProcessError:
            return None

    probes: dict[str, bool] = {}
    finishes_at, finished = 8.0, receipts["8gib"]
    fails_at = further_gib if further_comfy_step_ms is None else max(further_gib - 2.0, 0.5)
    seen_to_fail = further_comfy_step_ms is None
    if further_comfy_step_ms is not None:
        finishes_at, finished = further_gib, further_comfy
    while round(finishes_at - fails_at, 1) > 0.1:
        mid = round((finishes_at + fails_at) / 2, 1)
        receipt = comfy_finishes(mid)
        probes[f"{mid:g}"] = receipt is not None
        if receipt is None:
            fails_at, seen_to_fail = mid, True
        else:
            finishes_at, finished = mid, receipt
    lowest_runtime = run_level("lowest_level_stock_comfyui_finishes", finishes_at, 1, "runtime")
    check_pool("lowest_level_stock_comfyui_finishes", lowest_runtime)
    lowest_comfy_summary = finished["summary"]["comfy"]
    lowest_runtime_summary = lowest_runtime["summary"]["runtime"]
    lowest = {
        "device_memory_left_gib": finishes_at,
        "stock_comfyui_did_not_finish_at_gib": fails_at if seen_to_fail else None,
        "stock_comfyui_probes_finished": probes,
        "comfy_step_ms": lowest_comfy_summary["steady_step_ms_median"],
        "runtime_step_ms": lowest_runtime_summary["steady_step_ms_median"],
        "tolerance_ms": tolerance_ms(lowest_comfy_summary, lowest_runtime_summary),
        "verdict": verdict(lowest_comfy_summary, lowest_runtime_summary),
    }
    print(f"lowest level stock ComfyUI finishes at: {finishes_at} GiB left, ComfyUI {lowest['comfy_step_ms']:.0f} ms, "
          f"runtime {lowest['runtime_step_ms']:.0f} ms, {lowest['verdict']}", flush=True)
    if lowest["verdict"] == "runtime slower":
        failures.append(
            f"at {finishes_at} GiB left, the lowest level stock ComfyUI finishes at, the runtime's step is "
            f"{lowest['runtime_step_ms']:.0f} ms and ComfyUI's {lowest['comfy_step_ms']:.0f} ms"
        )

    floor = json.loads(Path(args.fidelity_floor).read_text())
    fidelity_out = out_dir / "minimax_h3_fidelity.json"
    run([
        args.python, str(HERE / "fidelity.py"), "--comfy-dir", args.comfy_dir, "--models-dir", args.models_dir,
        "--workflow", str(workflow), "--reference", args.reference, "--ffi-lib", args.ffi_lib, "--port", str(args.port + 100),
        "--set", "sigmas.steps=1", "--set", f"unet.unet_name={json.dumps(args.fidelity_checkpoint)}", "--out", str(fidelity_out),
        "--runtime-left-gib", "8", "--runtime-left-gib", str(further_gib),
    ])
    fidelity = json.loads(fidelity_out.read_text())
    fidelity_sides = ["runtime", "runtime_8gib_left", f"runtime_{further_gib:g}gib_left"]
    check_fidelity("fidelity", fidelity, fidelity_sides, floor)
    check_same_at_every_level("fidelity", fidelity)
    further_log = (fidelity_out.parent / (fidelity_out.stem + "_logs") / f"{fidelity_sides[2]}.server.log").read_text(errors="replace")
    if "weights are read one operation at a time" not in further_log:
        failures.append(f"fidelity at {further_gib} GiB left did not read weights one operation at a time")

    # With a LoRA attached, at the same levels: its weights are the model's, so the pool must
    # hold nothing unclassified, and the output must be what it was.
    lora_floor = json.loads(Path(args.lora_floor).read_text())
    lora_out = out_dir / "minimax_h3_fidelity_lora_1.json"
    run([
        args.python, str(HERE / "fidelity.py"), "--comfy-dir", args.comfy_dir, "--models-dir", args.models_dir,
        "--workflow", str(workflow), "--reference", args.reference, "--ffi-lib", args.ffi_lib, "--port", str(args.port + 100),
        "--set", "sigmas.steps=1", "--set", f"unet.unet_name={json.dumps(args.fidelity_checkpoint)}", "--out", str(lora_out),
        "--lora", args.lora, "--lora-strength", "1.0", "--runtime-left-gib", "8", "--runtime-left-gib", str(further_gib),
        "--reference-server-args=--fp32-unet",
    ])
    lora_fidelity = json.loads(lora_out.read_text())
    lora_sides = fidelity_sides
    check_fidelity("fidelity with a LoRA", lora_fidelity, lora_sides, lora_floor)
    check_same_at_every_level("fidelity with a LoRA", lora_fidelity)

    result = {
        "test": "the device memory system on the MiniMax-H3 diffusion model",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "dinkster_runtime_commit": receipts["8gib"]["dinkster_runtime_commit"],
        "comfyui_commit": receipts["8gib"]["comfyui_commit"],
        "ffi_lib_sha256": receipts["8gib"]["ffi_lib_sha256"],
        "source_counts": counts,
        "levels": levels,
        "lowest_level_stock_comfyui_finishes": lowest,
        "fidelity": {
            **{side: fidelity["fidelity"][side] for side in fidelity_sides},
            "against_whole_card": fidelity["against_whole_card"],
            "floor": floor["fidelity"]["runtime"],
            "floor_receipt": str(Path(args.fidelity_floor).name),
        },
        "fidelity_with_a_lora": {
            **{side: lora_fidelity["fidelity"][side] for side in lora_sides},
            "against_whole_card": lora_fidelity["against_whole_card"],
            "pool": {side: lora_fidelity["runtime_pool"][side] for side in lora_sides},
            "floor": lora_floor["fidelity"]["runtime"],
            "floor_receipt": str(Path(args.lora_floor).name),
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
