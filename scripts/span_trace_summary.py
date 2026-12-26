#!/usr/bin/env python3
"""Summarizes DK_SPAN_TRACE files: one line for each exported call, in order.

    python scripts/span_trace_summary.py TRACE.<pid>.jsonl [...] [--min-ms 50] [--since UNIX_S]
        [--window FROM_UNIX_S TO_UNIX_S]

A call's line gives when it began (seconds after the first line of its file, or after
--since), how long it took, the forwards of each model inside it with what preceded the
model's own work in them (enter), the passes, placements and loads of each weight arena,
and what the process's meters gained while it was open. Scopes of one kind can overlap,
on two threads or one inside another: where they do, the time during which at least one
was open (wall) is given beside their sum. Calls shorter than --min-ms are counted at the
end instead of listed. After the calls, each time a weight arena gave device memory back
is listed with the path it took and why, the bytes asked and freed, what it held and the
device had free before and after, and what a WDDM system said the process owed.

With --window, the time between two moments, such as those a node's journal gives for
its start and end, is split into what was inside exported calls and what was not, and
into the forwards, passes, placements and loads that were open in it. See
crates/dinkster-hal/src/span_trace.rs for what each scope and meter measures.
"""
import argparse
import collections
import json

METERS = [
    "read", "host_copy", "pack", "h2d", "d2h", "wait_compute", "wait_dma", "wait_event",
    "device_waits_for_copies", "device_copies_wait",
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
    if scope.get("stream_wait"):
        parts.append(f"stream_wait {scope['stream_wait']['calls']} queued")
    for name, f in scope.get("files", {}).items():
        parts.append(
            f"{name}: direct {gib(f['direct'])}, buffered {gib(f['buffered'])}, mapped {gib(f['mapped'])}"
        )
    return parts


def union(spans):
    """The (start, end) pairs merged where they touch or overlap, in order."""
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def length(merged):
    return sum(end - start for start, end in merged)


def shared(a, b):
    """The time that two merged lists both cover."""
    total, i, j = 0.0, 0, 0
    while i < len(a) and j < len(b):
        total += max(0.0, min(a[i][1], b[j][1]) - max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def clipped(scopes, since, until):
    """The part of each scope inside the window, for those that have one."""
    return [
        (max(s["t"], since), min(s["t"] + s["dur"], until))
        for s in scopes
        if s["t"] < until and s["t"] + s["dur"] > since
    ]


def reconcile(scopes, since, until):
    """Says where the window's time went, counting overlapping scopes once."""
    print(f"window of {until - since:.3f}s from {since:.6f} to {until:.6f}:")

    def row(label, group):
        spans = clipped(group, since, until)
        merged = union(spans)
        if spans:
            summed = sum(end - start for start, end in spans)
            print(f"    {length(merged):9.3f}s wall {summed:9.3f}s summed {len(spans):5d} x {label}")
        return merged

    by_kind = collections.defaultdict(list)
    for s in scopes:
        by_kind[s["kind"]].append(s)
    calls = row("exported call", by_kind["call"])
    print(f"    {until - since - length(calls):9.3f}s outside every exported call")
    accounted = []
    for kind in ("forward", "enter", "pass", "placement", "load"):
        for name in sorted({s["name"] for s in by_kind[kind]}):
            group = [s for s in by_kind[kind] if s["name"] == name]
            merged = row(f"{kind} of {name}", group)
            if kind in ("forward", "placement", "load"):
                accounted += merged
            if kind == "enter":
                # An enter lies inside the forward it began with.
                forwards = clipped([s for s in by_kind["forward"] if s["name"] == name], since, until)
                enters = clipped(group, since, until)
                wall = length(union(forwards)) - length(merged)
                summed = sum(end - start for start, end in forwards) - sum(end - start for start, end in enters)
                print(f"    {wall:9.3f}s wall {summed:9.3f}s summed       x forward less enter of {name}")
    accounted = union(accounted)
    print(f"    {length(calls) - shared(calls, accounted):9.3f}s in calls and in no forward, placement or load")
    print(f"    {length(accounted) - shared(calls, accounted):9.3f}s in a forward, placement or load outside every call")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--min-ms", type=float, default=50.0)
    ap.add_argument("--since", type=float)
    ap.add_argument(
        "--window",
        type=float,
        nargs=2,
        metavar=("FROM_UNIX_S", "TO_UNIX_S"),
        help="also say where the time between two moments went, such as a node's start and end",
    )
    args = ap.parse_args()
    for path in args.files:
        scopes = [json.loads(line) for line in open(path) if line.strip()]
        head = next((s for s in scopes if s["kind"] == "trace"), None)
        origin = args.since if args.since is not None else (head or scopes[0])["t"]
        print(f"== {path}: pid {head and head['pid']}, times after {origin:.6f}")
        inner = [s for s in scopes if s["kind"] in ("forward", "enter", "pass", "placement", "load")]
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
                wall = length(union((s["t"], s["t"] + s["dur"]) for s in group))
                if total - wall > 1e-3:
                    extra = f" summed, {wall:.3f}s wall{extra}"
                print(f"    {len(group)} x {kind} of {name}: {total:.3f}s{extra}")
            for part in meters(call):
                print(f"    {part}")
        if short:
            print(f"calls shorter than {args.min_ms:g} ms:")
            for name, n in short.most_common():
                print(f"    {n} x {name}: {short_s[name]:.3f}s")
        for kind, label in (("forward", "forwards in all:"), ("pass", "passes begun in all:")):
            count = collections.Counter(s["name"] for s in scopes if s["kind"] == kind)
            print(label, ", ".join(f"{n} of {name}" for name, n in count.items()) or "none")
        gave = sorted((s for s in scopes if s["kind"] == "give_back"), key=lambda s: s["t"])
        if gave:
            print("device memory given back, each with the call or forward it happened in:")
        outer = [s for s in scopes if s["kind"] in ("call", "forward")]
        for s in gave:
            end = s["t"] + s["dur"]
            around = [
                o
                for o in outer
                if o["thread"] == s["thread"] and o["t"] <= s["t"] and end <= o["t"] + o["dur"] + 1e-6
            ]
            where = min(around, key=lambda o: o["dur"])["name"] if around else "no call or forward"
            mib = lambda key: s.get(key, 0) >> 20
            print(
                f"+{s['t'] - origin:10.3f}s {s['dur']:7.3f}s  {s['name']}\n"
                f"    asked {mib('asked_bytes')} MiB, freed {mib('freed_bytes')} MiB,"
                f" held {mib('held_before_bytes')} -> {mib('held_after_bytes')} MiB,"
                f" device free {mib('free_before_bytes')} -> {mib('free_after_bytes')} MiB,"
                f" WDDM owed {mib('wddm_owed_bytes')} MiB{' (clamped)' if s.get('wddm_clamped') else ''}"
                f"{'; left the device whole' if s.get('left_whole') else ''}; in {where}"
            )
        if args.window:
            reconcile([s for s in scopes if s["kind"] != "trace"], *args.window)


if __name__ == "__main__":
    main()
