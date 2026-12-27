"""Run first_summary.py TAG JOURNAL_OR_DASH [CUPTI_PID] beside the flattened records.

Place the job JSONs at TAG-{0,1}.json. Keep telemetry, logs and traces under their
original names. Use only a stopped, checkpointed journal, never a live database.
"""

import csv
import itertools
import json
import sqlite3
import sys
from bisect import bisect_left
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def union(intervals):
    total = right = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(right, a))
        right = max(right, b)
    return total


def activities(path):
    anchors = []
    events = []
    for line in path.read_text().splitlines():
        if line.startswith("clock "):
            a, t, b = map(int, line.split()[1:])
            anchors.append(
                (t, ((a + b) * 50 - 11644473600000000000) - t, (b - a) * 100)
            )
        elif line != "ready":
            a, b, x, _, _, name = line.split("\t")
            events.append((int(a), int(b), int(x), name))
    assert anchors and events
    print(
        path,
        "anchors, max bracket ns, offset spread ns",
        len(anchors),
        max(a[2] for a in anchors),
        max(a[1] for a in anchors) - min(a[1] for a in anchors),
    )
    for a, b, size, name in events:
        i = bisect_left(anchors, (a,))
        offset = min(anchors[max(0, i - 1) : i + 1], key=lambda item: abs(item[0] - a))[
            1
        ]
        kind = name if name.startswith("copy") else "kernel"
        yield ((a + offset) / 1e9, (b + offset) / 1e9, kind, size)


def summarize(tag, journal, pid=None):
    managed = tag.startswith("managed-")
    launch = (
        int(
            next(
                line.split()[1]
                for line in Path(tag + ".log").read_text().splitlines()
                if line.startswith("driver_launch_ns ")
            )
        )
        / 1e9
    )
    events = []
    if pid:
        events.extend(activities(Path(f"{tag}-{pid}.tsv")))
        if managed:
            with open(f"{tag}-spans-{pid}.csv") as f:
                for a, b, kind, size, _ in csv.reader(f):
                    events.append((int(a) / 1e9, int(b) / 1e9, kind, int(size)))
            assert any(k == "construct_qwen" for _, _, k, _ in events)
            assert not any(k == "read_fallback" for _, _, k, _ in events)
    with open(tag + "-gpu.csv") as f:
        rows = csv.reader(f)
        next(rows)
        gpu = [
            (
                datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=ZoneInfo("America/Los_Angeles"))
                .timestamp(),
                int(r[5].split()[0]),
            )
            for r in rows
        ]
    with open(tag + "-memory.csv") as f:
        memory = list(csv.DictReader(f))
    host = [r for r in memory if r["pid"] == "0"]
    if not pid:
        pid = max(memory, key=lambda r: int(r["rss"]))["pid"]
    proc = [r for r in memory if r["pid"] == pid and pid != "0"]

    def state(at):
        def nearest(rows):
            return min(rows, key=lambda r: abs(int(r["utc_ns"]) / 1e9 - at))

        r = nearest(host)
        p = nearest(proc) if proc else None
        used = min(gpu, key=lambda item: abs(item[0] - at))[1]
        disk = (int(r["disk_read"]) - int(host[0]["disk_read"])) / 1e9
        print(
            f" +{at - launch:.3f} cache/available GB {int(r['cache']) / 1e9:.3f}"
            f" {int(r['available']) / 1e9:.3f} GPU MiB {used} disk GB {disk:.3f}",
            "pid/RSS/read/CPU",
            (pid, *[round(int(p[k]) / 1e9, 3) for k in ("rss", "read")], p["cpu"])
            if p and abs(int(p["utc_ns"]) / 1e9 - at) < 0.4
            else None,
        )

    for i in (0, 1):
        data = json.loads(Path(f"{tag}-{i}.json").read_text())
        if managed:
            j = data["job"]
            assert j["state"] == "completed" and not j["cached"]
            ready = data["submit_ns"] / 1e9
            rows = journal.execute(
                "select name,ts,payload from journal where stream=? order by seq",
                ("execution-run/" + j["runId"],),
            )
            starts, ends = {}, {}
            for name, t, payload in rows:
                if name in ("node_started", "node_finished"):
                    (starts if name == "node_started" else ends)[
                        json.loads(payload)["nodeId"]
                    ] = t
            assert len(starts) == len(ends) == 15
            sample = starts["sample"]
            end = ends["save"]
            decode = min(starts["videodec"], starts["audiodec"])
            export = starts["combine"]
            windows = {
                "pre-node": (ready, min(starts.values())),
                "text": (starts["text"], ends["text"]),
                "sample": (sample, ends["sample"]),
            }
        else:
            x = data["times"]
            ready = x["ready_ns"] / 1e9
            text = ready + x["setup"]
            sample = text + x["text"]
            end = ready + x["through_save"]
            decode = sample + x["sample"]
            export = end - x["save"]
            windows = {
                "setup": (ready, text),
                "text": (text, sample),
                "sample": (sample, sample + x["sample"]),
            }
        print(
            tag,
            i,
            "launch offset, ready to sample, ready to save",
            ready - launch,
            sample - ready,
            end - ready,
        )
        boundaries = [ready, windows["text"][0], sample, decode, export, end]
        print(
            "setup, text to sample, sample, decoders, export (exclusive)",
            [round(b - a, 6) for a, b in itertools.pairwise(boundaries)],
        )
        for at in (ready, windows["text"][0], sample, end):
            state(at)
        for label, (lo, hi) in windows.items():
            print(label, "wall", round(hi - lo, 6))
            groups = {}
            for a, b, kind, size in events:
                if b > lo and a < hi:
                    groups.setdefault(kind, []).append((max(a, lo), min(b, hi), size))
            spans = {k: [(a, b) for a, b, _ in v] for k, v in groups.items()}
            for k, v in groups.items():
                print(
                    k,
                    len(v),
                    round(union(spans[k]), 6),
                    sum(x[2] for x in v) if k.startswith(("copy", "buffered")) else "",
                )
            device = [
                span
                for k, v in spans.items()
                if k.startswith(("kernel", "copy"))
                for span in v
            ]
            reads = spans.get("buffered_read", [])
            packs = spans.get("pack", []) + spans.get("repack", [])
            if device:
                print(
                    "GPU union, pack union, pack outside reads, GPU/read overlap",
                    *[
                        round(x, 6)
                        for x in (
                            union(device),
                            union(packs),
                            union(packs + reads) - union(reads),
                            union(device) + union(reads) - union(device + reads),
                        )
                    ],
                )


if __name__ == "__main__":
    summarize(
        sys.argv[1],
        sqlite3.connect(f"file:{sys.argv[2]}?immutable=1", uri=True)
        if sys.argv[1].startswith("managed-")
        else None,
        *sys.argv[3:],
    )
