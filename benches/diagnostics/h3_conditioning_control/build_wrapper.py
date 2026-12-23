"""Builds the MiniMax pack wrapper the H3 conditioning control ran in. Diagnostic only.

usage: build_wrapper.py NODES_CHECKOUT OUT_DIR

NODES_CHECKOUT is a dinkster-nodes checkout at the commit the control was run against
(2ed23848762bfe1036632efa9df277b910dcc1af). OUT_DIR must not exist.

The wrapper is that commit's `packages/dinkster-nodes-minimax` Python sources, unchanged,
with the files of `wrapper/` in place of the package's metadata and with three modules
added beside the pack's own: `managed_catalog.py` and `_lane_conditioning_control.py`
from this directory and `_lane_fidelity_tap.py` from `../h3_fidelity_tap`. Every file
written is then checked against `wrapper.sha256`; the build fails on any difference, a
missing file or an extra one, so a wrapper it returns is the one that ran.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
nodes, out = Path(sys.argv[1]), Path(sys.argv[2])
package = nodes / "packages" / "dinkster-nodes-minimax"
module = out / "src" / "dinkster_minimax"
module.mkdir(parents=True)

for source in sorted((package / "src" / "dinkster_minimax").glob("*.py")):
    shutil.copyfile(source, module / source.name)
for name in ("managed_catalog.py", "_lane_conditioning_control.py"):
    shutil.copyfile(here / name, module / name)
shutil.copyfile(here.parent / "h3_fidelity_tap" / "_lane_fidelity_tap.py", module / "_lane_fidelity_tap.py")
for source in sorted(p for p in (here / "wrapper").rglob("*") if p.is_file()):
    target = out / source.relative_to(here / "wrapper")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

expected = {}
for line in (here / "wrapper.sha256").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    expected[name] = digest
found = {
    path.relative_to(out).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(out.rglob("*"))
    if path.is_file()
}
problems = [f"differs: {name}" for name in sorted(expected.keys() & found.keys()) if expected[name] != found[name]]
problems += [f"missing: {name}" for name in sorted(expected.keys() - found.keys())]
problems += [f"extra: {name}" for name in sorted(found.keys() - expected.keys())]
if problems:
    print("\n".join(problems))
    sys.exit("the wrapper is not the one that ran; is the checkout at the recorded commit?")
print(f"wrapper written: {len(found)} files, all equal to wrapper.sha256")
