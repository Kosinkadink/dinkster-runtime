"""Tables of one alternating series of workflow benchmark reports.

    python summarize.py EVIDENCE_DIRECTORY PAIRS > tables.md

Reads stock-N/ and dinkster-N/ for N in 1..PAIRS. For each job it gives wall time, the
time from submission to the end of step 1, the time of steps 2 to the last, the rest
after the last step, the median step interval and seconds per node; for each report its
verdict, memory and output hashes. Node times use the clock each system reports them on
(the benchmark pack's events for ComfyUI, the run journal for Dinkster), so compare them
by stage. It states no verdict on the comparison.
"""

from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

GIB = 2**30


def node_seconds(directory: Path, report: dict, index: int) -> dict[str, float]:
    started: dict[str, float] = {}
    spent: dict[str, float] = {}
    if report["system"] == "comfyui":
        events = json.loads((directory / report["runs"][index]["step_events_file"]).read_text())
        rows = [(e["event"] == "node_start", e["event"] == "node_finish", e["node"], e["t"])
                for e in events]
    else:
        journal = json.loads((directory / f"{index}-journal.json").read_text())
        rows = [(r["name"] == "node_started", r["name"] == "node_finished",
                 r["payload"].get("nodeId"), r["timestamp"]) for r in journal["records"]]
    for start, finish, node, at in rows:
        if start:
            started[node] = at
        elif finish and node in started:
            spent[node] = at - started.pop(node)
    return spent


def job(directory: Path, report: dict, index: int) -> dict:
    run = report["runs"][index]
    ticks = [at for at, _ in run["steps"]["ticks"]]
    # ComfyUI ticks are on the monotonic clock, Dinkster ticks on the epoch clock.
    epoch = ticks[0] > 1e9
    start = run["start_epoch_ns"] / 1e9 if epoch else run["start_monotonic_seconds"]
    end = run["end_epoch_ns"] / 1e9 if epoch else run["end_monotonic_seconds"]
    nodes = node_seconds(directory, report, index)
    stage = {
        "text": nodes.get("cond", 0.0) + nodes.get("clip", 0.0),
        "sampler": nodes.get("sampler", 0.0),
        "decode": nodes.get("decode_video", 0.0) + nodes.get("decode_audio", 0.0),
        "video and save": nodes.get("video", 0.0) + nodes.get("save", 0.0),
    }
    stage["other nodes"] = sum(nodes.values()) - sum(stage.values())
    return {
        "wall": run["client_wall_seconds"],
        "to step 1": ticks[0] - start,
        "steps 2 to last": ticks[-1] - ticks[0],
        "after last step": end - ticks[-1],
        "step median": run["steps"]["median_seconds"],
        "step least": min(b - a for a, b in zip(ticks, ticks[1:])),
        "step most": max(b - a for a, b in zip(ticks, ticks[1:])),
        **{f"node {name}": seconds for name, seconds in stage.items()},
        "nodes": nodes,
        "outside nodes": run["client_wall_seconds"] - sum(nodes.values()),
        "outputs": [hashlib.sha256((directory / o["file"]).read_bytes()).hexdigest()
                    for o in run["outputs"]],
    }


def line(cells: list) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def main() -> int:
    evidence, pairs = Path(sys.argv[1]), int(sys.argv[2])
    sides = {"stock": [], "dinkster": []}
    for side, rows in sides.items():
        for n in range(1, pairs + 1):
            directory = evidence / f"{side}-{n}"
            report = json.loads((directory / "report.json").read_text())
            rows.append((directory, report, [job(directory, report, i) for i in range(2)]))

    print("## Reports\n")
    print(line(["report", "all_ok", "cleanup", "server exit", "startup s", "shutdown s",
                "peak tree RSS GiB", "peak device GiB", "least available RAM GiB",
                "peak swap used", "swap out bytes", "page-outs", "nodes executed, cached"]))
    print(line(["---"] * 13))
    for n in range(pairs):
        for side in sides:
            directory, report, _ = sides[side][n]
            memory = report["memory"]
            if side == "dinkster":
                histories = [json.loads((directory / f"{i}-history.json").read_text()) for i in range(2)]
                executed = "; ".join(
                    f"{len(h['executed'])}, {' '.join(sorted(h['cached'])) or 'none'}" for h in histories)
            else:
                executed = "; ".join(str(len(node_seconds(directory, report, i))) + ", -" for i in range(2))
            print(line([
                directory.name, report["all_ok"], report["cleanup_verified"], report["server_exit_code"],
                f"{report['startup_seconds']:.2f}", f"{report['shutdown']['seconds']:.2f}",
                f"{memory['sampled_peak_tree_rss_bytes'] / GIB:.2f}",
                f"{memory['sampled_peak_device_used_bytes'] / GIB:.2f}",
                f"{memory['sampled_minimum_available_bytes'] / GIB:.1f}",
                memory["sampled_peak_swap_used_bytes"], memory["swap_out_bytes"],
                memory["pressure_guard"]["pages_out"], executed]))

    for index, phase in enumerate(("cold", "changed prompt")):
        print(f"\n## {phase} job, seconds (pairs 1 to {pairs})\n")
        print(line(["", "stock", "stock median", "stock spread %", "Dinkster", "Dinkster median",
                    "Dinkster minus stock by pair", "ratio of medians"]))
        print(line(["---"] * 8))
        keys = [k for k in sides["stock"][0][2][index] if k not in ("nodes", "outputs")]
        for key in keys:
            digits = 3 if key.startswith("step") else 2
            stock = [rows[2][index][key] for rows in sides["stock"]]
            ours = [rows[2][index][key] for rows in sides["dinkster"]]
            ms, mo = statistics.median(stock), statistics.median(ours)
            print(line([
                key, ", ".join(f"{v:.{digits}f}" for v in stock), f"{ms:.{digits}f}",
                f"{100 * (max(stock) - min(stock)) / ms:.1f}" if ms > 0.05 else "-",
                ", ".join(f"{v:.{digits}f}" for v in ours), f"{mo:.{digits}f}",
                ", ".join(f"{b - a:+.{digits}f}" for a, b in zip(stock, ours)),
                f"{mo / ms:.3f}" if ms > 0.05 else "-"]))

    print("\n## Seconds per node\n")
    for side, rows in sides.items():
        for directory, _, jobs in rows:
            for phase, item in zip(("cold", "changed"), jobs):
                print(f"- {directory.name} {phase}: "
                      + ", ".join(f"{k}={v:.2f}" for k, v in item["nodes"].items()))

    print("\n## Output sha256\n")
    for side, rows in sides.items():
        for index in range(2):
            found = {tuple(r[2][index]["outputs"]) for r in rows}
            same = "identical in all reports" if len(found) == 1 else "DIFFERS between reports"
            print(f"- {side} job {index}: {same}: " + "; ".join(",".join(f) for f in sorted(found)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
