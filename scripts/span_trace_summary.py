#!/usr/bin/env python3
"""Summarizes DK_SPAN_TRACE files: one line for each exported call, in order.

    python scripts/span_trace_summary.py TRACE.<pid>.jsonl [...] [--min-ms 50] [--since UNIX_S] [--passes]

A call's line gives when it began (seconds after the first line of its file, or after
--since), how long it took, the passes each weight arena began inside it (one pass is one
forward of the model that owns the arena), and what the process's meters gained while it
was open. Calls shorter than --min-ms are counted at the end instead of listed. With
--passes, each pass, placement and load inside a call gets a line of its own, with what
the host held of the arena's blocks. See
crates/dinkster-hal/src/span_trace.rs for what each meter measures.
"""
import argparse
import collections
import json

METERS = [
    "read", "host_copy", "pack", "h2d", "d2h", "wait_compute", "wait_dma", "wait_event",
    "device_waits_for_copies", "device_copies_wait", "graph_capture", "graph_launch", "prewarm",
]


def gib(n):
    return f"{n / 2**30:.2f} GiB"


def meters(scope):
    parts = []
    for name in METERS:
        m = scope.get(name)
        if not m:
            continue
        size = f" {gib(m['bytes'])}" if m["bytes"] else ""
        parts.append(f"{name}{size} {m['wall_s']:.3f}s ({m['calls']} calls, {m['s']:.3f}s summed)")
    if scope.get("pack_buffer"):
        made = scope["pack_buffer"]
        parts.append(f"pack_buffer {gib(made['bytes'])} in {made['calls']} made")
    if scope.get("stream_wait"):
        parts.append(f"stream_wait {scope['stream_wait']['calls']} queued")
    for name, f in scope.get("files", {}).items():
        parts.append(
            f"{name}: direct {gib(f['direct'])}, buffered {gib(f['buffered'])}, mapped {gib(f['mapped'])}"
        )
    return parts


HOST = [
    ("kept_before_bytes", "kept before"),
    ("dropped_before_bytes", "dropped before"),
    ("kept_bytes", "kept"),
    ("dropped_bytes", "dropped"),
    ("packed_copies_bytes", "packed copies"),
    ("produced_bytes", "produced"),
    ("unbacked_copies_bytes", "unbacked copies"),
    ("host_pool_bytes", "host pool"),
    ("host_required_bytes", "host required"),
]


def host(scope):
    return ", ".join(f"{label} {scope[key] >> 20} MiB" for key, label in HOST if key in scope)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-ms", type=float, default=50.0)
    ap.add_argument("--since", type=float)
    ap.add_argument("--passes", action="store_true")
    args = ap.parse_args()
    for path in args.files:
        scopes = [json.loads(line) for line in open(path) if line.strip()]
        head = next((s for s in scopes if s["kind"] == "trace"), None)
        origin = args.since if args.since is not None else (head or scopes[0])["t"]
        print(f"== {path}: pid {head and head['pid']}, times after {origin:.6f}")
        inner = [s for s in scopes if s["kind"] in ("pass", "placement", "load")]
        short = collections.Counter()
        short_s = collections.Counter()
        for call in sorted((s for s in scopes if s["kind"] == "call"), key=lambda s: s["t"]):
            if call["dur"] * 1e3 < args.min_ms:
                short[call["name"]] += 1
                short_s[call["name"]] += call["dur"]
                continue
            end = call["t"] + call["dur"]
            within = [s for s in inner if call["t"] <= s["t"] and s["t"] + s["dur"] <= end + 1e-6]
            print(f"+{call['t'] - origin:10.3f}s {call['dur']:9.3f}s  {call['name']}")
            by_arena = collections.defaultdict(list)
            for s in within:
                by_arena[(s["name"], s["kind"])].append(s)
            for (name, kind), group in sorted(by_arena.items()):
                total = sum(s["dur"] for s in group)
                extra = ""
                if kind == "placement":
                    extra = "; resident " + ", ".join(
                        f"{s['resident_bytes'] >> 20} -> {s.get('resident_after_bytes', 0) >> 20} MiB"
                        for s in group
                    )
                print(f"    {len(group)} x {kind} of {name}: {total:.3f}s{extra}")
            for part in meters(call):
                print(f"    {part}")
            for s in sorted(within, key=lambda s: s["t"]) if args.passes else []:
                number = f" {s['pass']}" if "pass" in s else ""
                print(f"    +{s['t'] - origin:10.3f}s {s['dur']:9.3f}s  {s['kind']}{number} of {s['name']}")
                if host(s):
                    print(f"        {host(s)}")
                for part in meters(s):
                    print(f"        {part}")
        if short:
            print(f"calls shorter than {args.min_ms:g} ms:")
            for name, n in short.most_common():
                print(f"    {n} x {name}: {short_s[name]:.3f}s")
        passes = collections.Counter(s["name"] for s in scopes if s["kind"] == "pass")
        print("passes begun in all:", ", ".join(f"{n} of {name}" for name, n in passes.items()) or "none")


if __name__ == "__main__":
    main()
