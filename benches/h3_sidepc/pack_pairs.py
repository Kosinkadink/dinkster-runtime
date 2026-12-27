"""Apply pack_outer.patch to c87fab5, then add pack_direct.patch for candidate.

Build pack_replay as in pack_matrix.py. In an empty directory with those
binaries named parent and candidate and an independent encoder.safetensors,
run with RAYON_NUM_THREADS=8 taskset -c 16-23 python pack_pairs.py.

Separately, after building each timing binary, git apply --unidiff-zero
pack_scratch.patch to that source and run cargo test -p dinkster-nn --lib
--release padded_scale_spans -- --nocapture. Read peak scale scratch as
retained writer capacity plus the largest concurrent temporary (siblings
run sequentially). Do not use these diagnostic builds for timing.
"""

import hashlib
import itertools
import json
import os
import statistics
import subprocess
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

for state in ("warm", "cold"):
    pairs = []
    for i in range(8):
        results = {}
        for name in ("candidate", "parent") if i % 2 else ("parent", "candidate"):
            tag = f"{state}-{i}-{name}"
            with path.open("rb") as f:
                if state == "cold":
                    os.posix_fadvise(f.fileno(), start, size, os.POSIX_FADV_DONTNEED)
                else:
                    f.seek(start)
                    for pos in range(0, size, 8 << 20):
                        f.read(min(size - pos, 8 << 20))
            subprocess.run(["fincore", "-bn", path], check=True)
            with open(tag + ".ns", "x") as out, open(tag + ".hash", "x") as hashes:
                subprocess.run(
                    ["./" + name, path], stdout=out, stderr=hashes, check=True
                )
            digest = hashlib.sha256(Path(tag + ".hash").read_bytes()).hexdigest()
            assert (
                digest
                == "11ddfed54b587985cfbef69d4aec8145e5aa38b17c1d07b941f9460354dc9505"
            )
            ns = list(map(int, Path(tag + ".ns").read_text().splitlines()))
            assert len(ns) == 50
            results[name] = sum(ns) / 1e6
            print(tag, results[name], flush=True)
        pairs.append(results["parent"] - results["candidate"])
    print(state, "paired savings ms", pairs, statistics.median(pairs), flush=True)
