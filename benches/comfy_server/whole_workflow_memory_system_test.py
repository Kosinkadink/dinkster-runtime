#!/usr/bin/env python3
"""Workflow-level device memory system test for the complete MiniMax-H3 pipeline.

Routes the Qwen3-VL 32B text encoder (including its vision tower on keyframes), the MiniMax-H3
diffusion model, the MiniMax-H3 video VAE (single-frame keyframe encode and full clip decode),
and the MiniMax-H3 audio VAE through dinkster-runtime on one shared device memory pool.

Checks:
- Both MiniMax-H3 and Flux leave device allocations and host cache decisions to the
  runtime. The source check covers both pipelines; the workflow runs below exercise H3.
- Two prompts in a row finish at `whole_card`, `31 GiB`, `15 GiB`, `8 GiB`, `3.1 GiB` (lowest
  level stock ComfyUI finishes), and `one_block_does_not_fit`, with zero refused allocations,
  zero kernel fallback bytes, zero unclassified bytes, zero `comfy-aimdo` VRAM bytes, zero
  non-runtime ComfyUI models loaded on the device, constant context overhead (`len(beside) == 1`),
  and zero steady-state driver memory calls between `mid_sampler` and `late_sampler`.
- Runtime steady step time is equal to or faster than stock ComfyUI (within 1% tolerance) at
  every level stock ComfyUI finishes.
- Piece-by-piece and whole-workflow fidelity (`pieces_fidelity.py`), both without keyframes and
  with first-and-last keyframes (against stock ComfyUI started with `--fp32-text-enc`), passes
  its cosine floors and matches whole-card outputs value-for-value (`max_abs_difference == 0.0`)
  at `8 GiB` and `3.1 GiB` left.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
from client import tolerance_ms, verdict  # noqa: E402
from memory_system_test import (  # noqa: E402
    DECODE_CLASSES,
    GIB,
    HELD,
    NAMED_LEVELS,
    SOURCE_COUNTS,
    SYSTEM_SOURCES,
    block_sizes,
    raw_counter_reads,
)

MODEL_DIR = REPO / "crates" / "dinkster-models" / "src"
PIPELINE_SOURCES = (
    "minimax_h3.rs", "qwen3_vl.rs", "qwen3_vl_vision.rs", "minimax_video_vae.rs",
    "minimax_video_vae_encode.rs", "minimax_audio_vae.rs",
    "flux.rs", "text_encoders.rs", "autoencoder_kl.rs",
)
MODEL_CHECKS = {
    **SOURCE_COUNTS,
    "host cache policy": re.compile(
        r"\b(?:host_staging_bytes|host_cache_bytes|requires_host_grants|set_host_staging_bytes"
        r"|compute_tier2_shortfall|ensure_host_ram_budget|optional_room_bytes|for_single_pass)\s*\("
    ),
    "uncounted transfer allocation": re.compile(r"\bPinnedHostBuffer::alloc(?:_huge_unpinned)?\s*\("),
}

PIECE_FLOORS_NO_KEYFRAMES = {
    "text_encoder": 0.9999,
    "video_vae": 0.99999,
    "audio_vae": 0.99999,
}

PIECE_FLOORS_KEYFRAMES = {
    "text_encoder": 0.9999,
    "video_vae": 0.9990,
    "audio_vae": 0.9999,
    "video_vae_keyframes": 0.99995,
}


def pipeline_source_counts() -> dict[str, int]:
    counts: dict[str, int] = {}
    sources = {src: (MODEL_DIR / src).read_text() for src in PIPELINE_SOURCES}
    # Other families share this file but do not run in either workflow.
    controls = (MODEL_DIR / "dit_control.rs").read_text()
    start = controls.index("const H3_HIDDEN:")
    sources["dit_control.rs (MiniMax H3)"] = controls[start:controls.index("struct Uni3CBlockSpec", start)]
    for src, text in sources.items():
        for name, pattern in MODEL_CHECKS.items():
            counts[f"{src}: {name}"] = len(pattern.findall(text))
    hooks = (REPO / "crates" / "dinkster-nn" / "src" / "adapter_hooks.rs").read_text()
    counts["adapter_hooks.rs: VmmAllocation::alloc"] = hooks.count("VmmAllocation::alloc")
    reads = [r for path in SYSTEM_SOURCES for r in raw_counter_reads(path)]
    key = "budget, allocated or free counters read on the arena's path" + (
        ": " + ", ".join(sorted(set(reads))) if reads else ""
    )
    counts[key] = len(reads)
    return counts


def run(cmd: list[str]) -> None:
    print("+", shlex.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--lowest-comfy-gib", type=float, default=3.1)
    ap.add_argument("--reuse-pieces-receipts", action="store_true",
                    help="verify existing pieces_fidelity receipts in --out-dir when already generated for this library")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    workflow = HERE / "workflows" / "minimax_h3_whole_workflow.json"
    kf_workflow = HERE / "workflows" / "minimax_h3_keyframes.json"
    spec = json.loads(workflow.read_text())
    failures: list[str] = []

    counts = pipeline_source_counts()
    for name, n in counts.items():
        if n:
            failures.append(f"source contains {n} of: {name}")

    def check_samples(where: str, end: dict, mid: list[dict], *, require_all_routed: bool = True) -> None:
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
        for s in mid + [end]:
            if s["unclassified_bytes"]:
                failures.append(f"{where}: the pool held {s['unclassified_bytes']} unclassified bytes")
            if require_all_routed:
                if s.get("comfy_model_vbar_loaded_bytes", 0):
                    failures.append(f"{where}: ComfyUI model VBARs held {s['comfy_model_vbar_loaded_bytes']} bytes of VRAM outside the pool")
                if s.get("comfy_non_runtime_loaded_models"):
                    failures.append(f"{where}: ComfyUI kept non-runtime models loaded on the device: {s['comfy_non_runtime_loaded_models']}")

    def check_pool(name: str, receipt: dict) -> None:
        for n, r in enumerate(receipt["runs"]["runtime"]):
            where = f"{name}, runtime run {n}"
            check_samples(
                where,
                r["runtime_pool"],
                [r[p]["mid_sampler"] for p in ("first_prompt", "second_prompt")]
                + [r[p]["late_sampler"] for p in ("first_prompt", "second_prompt")],
            )
            for p in ("first_prompt", "second_prompt"):
                calls = r[p]["late_sampler"]["driver_calls"] - r[p]["mid_sampler"]["driver_calls"]
                if calls:
                    failures.append(f"{where}, {p}: {calls} driver memory calls between the middle and three quarters of the sampler")
                decoded = {node["class_type"] for node in r[p]["node_s"]}
                if not DECODE_CLASSES <= decoded:
                    failures.append(f"{where}, {p}: the VAE decodes did not run")

    common = [
        args.python, str(HERE / "client.py"), "--comfy-dir", args.comfy_dir, "--models-dir", args.models_dir,
        "--workflow", str(workflow), "--ffi-lib", args.ffi_lib, "--python", args.python, "--port", str(args.port),
    ]

    def level_receipt(name: str) -> Path:
        return out_dir / f"minimax_h3_whole_workflow_{name}.json"

    def run_level(name: str, left_gib: float | None, runs: int, sides: str) -> dict:
        cmd = common + ["--runs", str(runs), "--sides", sides, "--out", str(level_receipt(name))]
        if left_gib is not None:
            cmd += ["--left-gib", str(left_gib)]
        run(cmd)
        return json.loads(level_receipt(name).read_text())

    levels: dict[str, dict] = {}
    receipts: dict[str, dict] = {}
    all_named = list(NAMED_LEVELS) + [(f"{args.lowest_comfy_gib:g}gib", args.lowest_comfy_gib)]
    for name, left in sorted(all_named, key=lambda lv: lv[0] != "8gib"):
        receipt = run_level(name, left, args.runs, "comfy,runtime")
        receipts[name] = receipt
        check_pool(name, receipt)
        comfy, runtime = receipt["summary"]["comfy"], receipt["summary"]["runtime"]
        spread = tolerance_ms(comfy, runtime)
        step = runtime["steady_step_ms_median"]
        if step - comfy["steady_step_ms_median"] > spread:
            failures.append(f"{name}: runtime step {step:.0f} ms is slower than ComfyUI's {comfy['steady_step_ms_median']:.0f} ms (tolerance {spread:.0f} ms)")
        levels[name] = {
            "device_memory_left_gib": left,
            "comfy_step_ms": comfy["steady_step_ms_median"],
            "runtime_step_ms": step,
            "comfy_second_prompt_s": comfy["second_prompt_total_s_median"],
            "runtime_second_prompt_s": runtime["second_prompt_total_s_median"],
            "tolerance_ms": spread,
            "verdict": verdict(comfy, runtime),
            "runtime_pool_refused": [r["runtime_pool"]["refused"] for r in receipt["runs"]["runtime"]],
        }

    checkpoint = Path(args.models_dir) / "diffusion_models" / spec["checkpoints"]["diffusion_models"]
    block_bytes, op_bytes = block_sizes(checkpoint)
    beside_list = []
    for r in receipts["8gib"]["runs"]["runtime"]:
        mid = r["second_prompt"]["mid_sampler"]
        beside_list.append(r["device_memory_left_bytes"] - mid["weights_bytes"] - mid["weight_ring_bytes"] - mid["free_bytes"])
    beside_bytes = max(beside_list)
    further_bytes = beside_bytes + (block_bytes + op_bytes) // 2
    further_gib = round(further_bytes / GIB, 2)
    further = run_level("one_block_does_not_fit", further_gib, 1, "runtime")
    check_pool("one_block_does_not_fit", further)
    log = Path(further["runs"]["runtime"][0]["server_log"]).read_text(errors="replace")
    by_operation = [
        m.group(0)
        for m in re.finditer(r"weight arena: .*largest block of (\d+) MiB, so weights are read one operation at a time[^\r\n]*", log)
        if 0 <= int(m.group(1)) * (1 << 20) - block_bytes <= 16 << 20
    ]
    if not by_operation:
        failures.append(f"at {further_gib} GiB left the diffusion model did not read weights one operation at a time")
    levels["one_block_does_not_fit"] = {
        "device_memory_left_gib": further_gib,
        "worked_out_from": {
            "held_beside_the_weights_at_8gib_bytes": beside_bytes,
            "largest_block_bytes": block_bytes,
            "largest_operation_bytes": op_bytes,
        },
        "runtime_step_ms": further["summary"]["runtime"]["steady_step_ms_median"],
        "runtime_second_prompt_s": further["summary"]["runtime"]["second_prompt_total_s_median"],
        "runtime_pool_refused": [r["runtime_pool"]["refused"] for r in further["runs"]["runtime"]],
        "server_said": by_operation[-1:],
    }

    nokf_out = out_dir / "minimax_h3_pieces_fidelity.json"
    kf_out = out_dir / "minimax_h3_keyframes_pieces_fidelity.json"
    if not (args.reuse_pieces_receipts and nokf_out.exists()):
        run([
            args.python, str(HERE / "pieces_fidelity.py"),
            "--comfy-dir", args.comfy_dir, "--models-dir", args.models_dir,
            "--workflow", str(workflow),
            "--conditioning-node", "cond", "--frames-node", "decode_video", "--audio-node", "decode_audio",
            "--ffi-lib", args.ffi_lib, "--python", args.python, "--port", str(args.port + 110),
            "--set", "sigmas.steps=1",
            "--runtime-left-gib", "8", "--runtime-left-gib", str(args.lowest_comfy_gib),
            "--out", str(nokf_out),
        ])
    if not (args.reuse_pieces_receipts and kf_out.exists()):
        run([
            args.python, str(HERE / "pieces_fidelity.py"),
            "--comfy-dir", args.comfy_dir, "--models-dir", args.models_dir,
            "--workflow", str(kf_workflow),
            "--conditioning-node", "cond", "--frames-node", "decode_video", "--audio-node", "decode_audio",
            "--ffi-lib", args.ffi_lib, "--python", args.python, "--port", str(args.port + 120),
            "--set", "sigmas.steps=1",
            "--reference-server-args=--fp32-text-enc",
            "--runtime-left-gib", "8", "--runtime-left-gib", str(args.lowest_comfy_gib),
            "--out", str(kf_out),
        ])

    def check_pieces(label: str, data: dict, floors: dict[str, float]) -> None:
        for piece, floor in floors.items():
            if piece in data["pieces"]:
                cos = data["pieces"][piece]["cosine_similarity"]
                if cos < floor:
                    failures.append(f"{label}, {piece}: cosine similarity {cos:.6f} is below floor {floor:.6f}")
        for tag, pool in data["runtime_pool"].items():
            check_samples(f"{label}, {tag}", pool, [], require_all_routed=tag.startswith("all_pieces"))
        for tag, tensors in data.get("against_whole_card", {}).items():
            for tname, eq in tensors.items():
                if not eq["equal"]:
                    failures.append(f"{label}, {tag}, {tname}: differs from whole card by {eq['max_abs_difference']:.6g}")

    nokf = json.loads(nokf_out.read_text())
    kf = json.loads(kf_out.read_text())
    check_pieces("pieces_no_keyframes", nokf, PIECE_FLOORS_NO_KEYFRAMES)
    check_pieces("pieces_keyframes_fp32_ref", kf, PIECE_FLOORS_KEYFRAMES)

    result = {
        "test": "the device memory system on the whole MiniMax-H3 workflow (text encoder, vision tower, diffusion model, video VAE, audio VAE)",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "dinkster_runtime_commit": receipts["8gib"]["dinkster_runtime_commit"],
        "comfyui_commit": receipts["8gib"]["comfyui_commit"],
        "ffi_lib_sha256": receipts["8gib"]["ffi_lib_sha256"],
        "source_counts": counts,
        "levels": levels,
        "pieces_fidelity": {
            "no_keyframes": {
                "pieces": nokf["pieces"],
                "against_whole_card": nokf.get("against_whole_card", {}),
            },
            "keyframes_against_fp32_text_enc": {
                "pieces": kf["pieces"],
                "against_whole_card": kf.get("against_whole_card", {}),
            },
        },
        "failures": failures,
        "passed": not failures,
    }
    summary_path = out_dir / "minimax_h3_whole_workflow_memory_system_test.json"
    summary_path.write_text(json.dumps(result, indent=1) + "\n")
    for line in failures:
        print("FAIL:", line)
    print("PASSED" if not failures else f"FAILED ({len(failures)})", "->", summary_path)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
