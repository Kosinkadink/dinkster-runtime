"""Print the encoder comparison from the JSON documents of one series.

    python table.py <directory>

The directory holds `stock-<family>-<n>.json`, `native-<family>-managed-<n>.json` and
`native-<family>-direct-<n>.json` for n of 1 to 3, written by `stock.py` and `native.py`
in that order three times over, and optionally `control-<family>-bf16.json`.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

O = Path(sys.argv[1])
MS = 1e3
MIB = 1 << 20


def load(name: str) -> dict | None:
    path = O / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def ms(values: list[float]) -> str:
    return ", ".join(f"{value * MS:.1f}" for value in values)


for family in ("flux", "minimax"):
    stock = [load(f"stock-{family}-{n}") for n in (1, 2, 3)]
    managed = [load(f"native-{family}-managed-{n}") for n in (1, 2, 3)]
    direct = [load(f"native-{family}-direct-{n}") for n in (1, 2, 3)]
    control = load(f"control-{family}-bf16")
    if not all(stock + managed + direct):
        print(family, "incomplete")
        continue
    print(f"\n===== {family}")
    one = stock[0]
    print("stock:", one["comfyui"][:9], one["torch"], "kitchen", one["comfy_kitchen_file"].split("/")[-3],
          "| precision", json.dumps(one["precision"]))
    print("native:", managed[0]["runtime"][:9], managed[0]["nodes"][:9], managed[0]["engine"][:9])
    print("\nload, seconds (file cache warm), by process:")
    print("  stock build+first encode:", [round(r["load"]["total_seconds"], 2) for r in stock],
          "build", [round(r["load"]["build_model_seconds"], 2) for r in stock],
          "import+setup", [round(r["import_and_setup_seconds"], 2) for r in stock])
    for label, runs in (("managed", managed), ("direct", direct)):
        print(f"  native {label} first call:", [round(r["load"]["first_call_seconds"], 2) for r in runs],
              "of it runtime encode", [round(r["load"]["first_call_parts"]["runtime_encode"], 2) for r in runs],
              "tokenize", [round(r["load"]["first_call_parts"]["tokenize"], 2) for r in runs],
              "import+setup", [round(r["import_and_setup_seconds"], 2) for r in runs])
    print("\nresidency:")
    r = one["resident_at_end"]
    print("  stock loaded_size", r["loaded_size"] // MIB, "MiB of model_size", r["model_size"] // MIB,
          "| by part", {k: {a: b // MIB for a, b in v.items()} for k, v in r["weights_on_device"].items()},
          "| torch allocated", r["torch_allocated"] // MIB, "reserved", r["torch_reserved"] // MIB)
    r = managed[0]["resident_at_end"]
    layout = managed[0]["host_layout_of_weights"]
    print("  native mapped", r["encoder_mapped_bytes"] // MIB, "MiB; pool weights", r["pool"]["weights_bytes"] // MIB,
          "ring", r["pool"]["weight_ring_bytes"] // MIB, "workspace", r["pool"]["workspace_bytes"] // MIB,
          "| layout total", layout["total"] // MIB, "streamed", layout["streamed"] // MIB,
          "| loads", [x["encoder_loads"] for x in managed + direct])
    for case in one["cases"]:
        s = [x["cases"][case] for x in stock]
        m = [x["cases"][case] for x in managed]
        d = [x["cases"][case] for x in direct]
        print(f"\n--- {case}: {json.dumps({k: v for k, v in s[0].items() if k in ('tokens', 't5_own_tokens', 't5_rows', 'clip_l_chunks', 'output_shapes')})}")
        print("  encodes per process:", len(s[0]["encode_seconds"]), "stock,", len(m[0]["parts"]), "native")
        sm = [x["median_encode_seconds"] for x in s]
        mm = [x["median_call_seconds"] for x in m]
        dm = [x["median_call_seconds"] for x in d]
        print(f"  whole node call, ms, median per process: stock [{ms(sm)}] managed [{ms(mm)}] direct [{ms(dm)}]")
        a, b, c = (statistics.median(v) for v in (sm, mm, dm))
        print(f"  median of three: stock {a * MS:.1f} managed {b * MS:.1f} direct {c * MS:.1f} "
              f"| stock/managed {a / b:.2f}x stock/direct {a / c:.2f}x managed-direct {(b - c) * MS:+.1f} ms")
        sf = [x["median_forward_seconds"] for x in s]
        me = [x["median_runtime_encode_seconds"] for x in m]
        de = [x["median_runtime_encode_seconds"] for x in d]
        print(f"  encoder only, ms: stock forward [{ms(sf)}] managed runtime encode [{ms(me)}] direct [{ms(de)}]"
              f" | medians {statistics.median(sf) * MS:.1f} / {statistics.median(me) * MS:.1f} / {statistics.median(de) * MS:.1f}"
              f" = {statistics.median(sf) / statistics.median(me):.2f}x")
        print(f"  stock rest, ms: before first forward [{ms([x['median_before_first_forward_seconds'] for x in s])}]"
              f" after last forward (export) [{ms([x['median_after_last_forward_seconds'] for x in s])}]"
              f" remainder [{ms([x['median_remainder_seconds'] for x in s])}]"
              f" by model {[{k: round(v * MS, 1) for k, v in x['instrumented'][0]['forward'].items()} for x in s][0]}")
        print(f"  managed rest, ms: plan [{ms([x['median_plan_seconds'] for x in m])}]"
              f" open grants [{ms([x['median_open_grants_seconds'] for x in m])}]"
              f" node export [{ms([x['median_rest_of_node_call_seconds'] for x in m])}]"
              f" close [{ms([x['median_close_call_seconds'] for x in m])}]"
              f" tokenize [{ms([x['median_tokenize_seconds'] for x in m])}] stock tokenize [{ms([statistics.median(x['tokenize_seconds']) for x in s])}]")
        print(f"  direct rest, ms: node export [{ms([x['median_rest_of_node_call_seconds'] for x in d])}]")
        print("  uncached: forwards per encode", [x["forwards_per_encode"] for x in s][0],
              "| runtime encodes per call", [x["runtime_encodes_per_call"] for x in m + d],
              "| distinct outputs", s[0]["distinct_outputs_of_prompts"], m[0]["distinct_outputs_of_prompts"],
              f"| first seen vs repeated ms: stock {s[0]['median_first_seen_seconds'] * MS:.1f}/{s[0]['median_repeated_seconds'] * MS:.1f}"
              f" managed {m[0]['median_first_seen_seconds'] * MS:.1f}/{m[0]['median_repeated_seconds'] * MS:.1f}")
        print("  residency during: stock loaded_size", [v // MIB for v in s[0]["loaded_size_seen"]],
              "native mapped", [v // MIB for v in m[0]["mapped_bytes_seen"]])
        print("  stock repeat against first stock process:", [x.get("against_saved") for x in s[1:]])
        print("  managed against stock:", json.dumps(m[0]["against_stock"]))
        print("  direct against stock:", json.dumps(d[0]["against_stock"]))
        same = all(x["against_stock"] == m[0]["against_stock"] for x in m + d)
        print("  all six native processes agree with stock identically:", same)
        if control:
            k = control["cases"][case]
            print(f"  control, ComfyUI handed BF16 activations (not stock): call {k['median_encode_seconds'] * MS:.1f} ms,"
                  f" forward {k['median_forward_seconds'] * MS:.1f} ms; activations {json.dumps(control['precision']['linear_activations'])}")
