#!/usr/bin/env python3
"""Writes the scoreboard from the receipts `client.py` produced.

usage: scoreboard.py <directory of receipts> > scoreboard.md
"""
import json
import statistics
import sys
from pathlib import Path


def main() -> None:
    receipts = [json.loads(p.read_text()) | {"file": p.name} for p in sorted(Path(sys.argv[1]).glob("*.json"))]
    print("# Step time in the ComfyUI server: stock against dinkster-runtime\n")
    print("Each row is one receipt in this directory. Step time is the median of the steps after the")
    print("first, from the server's own progress events. A side is called faster or slower only when")
    print("the medians differ by more than the larger run-to-run spread. The second prompt is the whole")
    print("prompt on a loaded server, from submission to its end; a runtime time above ComfyUI's is in")
    print("bold. First prompts are comparable only where the file cache column says cold or warm.\n")
    print("| Workflow | Memory left (GiB) | ComfyUI step (ms) | Runtime step (ms) | ComfyUI first prompt (s) | Runtime first prompt (s) | File cache | ComfyUI second prompt (s) | Runtime second prompt (s) | ComfyUI peak (GiB) | Runtime peak (GiB) | Verdict | Library (sha256) | Receipt |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in receipts:
        s = r.get("summary", {})
        if "comfy" not in s or "runtime" not in s:
            continue
        c, d = s["comfy"], s["runtime"]
        left = statistics.median(c["device_memory_left_gib"] + d["device_memory_left_gib"])
        c2, d2 = c["second_prompt_total_s_median"], d["second_prompt_total_s_median"]
        second = f"{d2:.1f}" if d2 <= c2 else f"**{d2:.1f}**"
        print(
            f"| {r['workflow']} | {left:.1f} | {c['steady_step_ms_median']:.0f} | {d['steady_step_ms_median']:.0f} "
            f"| {c['first_prompt_total_s_median']:.1f} | {d['first_prompt_total_s_median']:.1f} "
            f"| {r.get('file_cache', 'not set')} | {c2:.1f} | {second} "
            f"| {c['peak_device_gib']:.1f} | {d['peak_device_gib']:.1f} | {r['verdict']} | {r['ffi_lib_sha256'][:8]} | {r['file']} |"
        )


if __name__ == "__main__":
    main()
