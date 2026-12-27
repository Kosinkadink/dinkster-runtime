"""Run in an empty directory with a private copy named encoder.safetensors.

On Linux x86_64 apply pack_replay.patch to c87fab5 and build with:
cargo build -p dinkster-models --locked --release --no-default-features --example pack_replay
Pass the resulting binary and a list of modes, under taskset and RAYON_NUM_THREADS.
Only the private copy's scale pages are eligible for eviction. No system cache flush.
"""

import csv
import itertools
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

path = Path("encoder.safetensors")
assert not path.is_symlink() and path.stat().st_nlink == 1
assert (
    os.environ["CUDA_VISIBLE_DEVICES"] == ""
    and os.environ["DINKSTER_ACCELERATOR"] == "cpu"
)
with path.open("rb") as f:
    header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    offset = f.tell()
scales = sorted(
    v["data_offsets"]
    for k, v in header.items()
    if k.startswith("model.layers.") and k.endswith(".weight_scale")
)
assert len(scales) == 350 and all(a[1] == b[0] for a, b in itertools.pairwise(scales))
start = offset + scales[0][0]
size = scales[-1][1] - scales[0][0]
assert size == 1_523_712_000

reference = None
for trial, mode in enumerate(sys.argv[2:]):
    state, probe = mode.split("-")
    assert state in ("warm", "cold") and probe in ("plain", "profile", "touch")
    tag = f"{os.environ['RAYON_NUM_THREADS']}-{trial}-{mode}"
    env = os.environ.copy()
    env.pop("PROFILE", None)
    env.pop("TOUCH", None)
    if probe != "plain":
        env["PROFILE"] = "1"
    if probe == "touch":
        env["TOUCH"] = "1"
    with path.open("rb") as f:
        if state == "cold":
            os.posix_fadvise(f.fileno(), start, size, os.POSIX_FADV_DONTNEED)
        else:
            f.seek(start)
            for pos in range(0, size, 8 << 20):
                f.read(min(size - pos, 8 << 20))
    subprocess.run(["fincore", "-bn", path], check=True)
    with open(tag + ".csv", "x") as out, open(tag + ".hash", "x") as hashes:
        subprocess.run(
            [sys.argv[1], path], stdout=out, stderr=hashes, env=env, check=True
        )
    packed = Path(tag + ".hash").read_bytes()
    if reference is None:
        reference = packed
    assert len(packed.splitlines()) == 50 and packed == reference
    with open(tag + ".csv") as out:
        rows = list(csv.reader(out))
    counts = Counter(r[0] for r in rows)
    assert counts["block"] == 50
    if probe != "plain":
        assert counts["layout"] == counts["swap"] == counts["read"] == 350
    print(
        tag,
        "wall ms, process CPU ms, minor/major faults, input MiB, voluntary/involuntary switches",
    )
    for label in counts:
        data = [list(map(int, r[2:])) for r in rows if r[0] == label]
        ns, user, system, minor, major, inputs, voluntary, involuntary = map(
            sum, zip(*data)
        )
        print(
            label,
            round(ns / 1e6, 2),
            round((user + system) / 1e3, 2),
            minor,
            major,
            round(inputs / 2**20, 2),
            voluntary,
            involuntary,
            flush=True,
        )
