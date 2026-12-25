"""Write the workload whose only job is the series' changed-prompt job.

    python make_changed_first.py INPUTS OUT

INPUTS is the series' workload (workflow.json, changed-text.json, native-jobs.json,
provenance.json, artifacts.json). OUT gets the same workflow with the changed prompt as
its literal, the second native request alone, and a provenance that names both. Run
with seed 1065 and no warm job, a fresh server then submits exactly the graph the
series submitted second.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

source, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir()
workflow = json.loads((source / "workflow.json").read_text())
(changed,) = json.loads((source / "changed-text.json").read_text())
for target, text in changed.items():
    node, name = target.split(".")
    workflow[node]["inputs"][name] = text
api = json.dumps(workflow, indent=1).encode()
(out / "workflow.json").write_bytes(api)

native = json.loads((source / "native-jobs.json").read_text())
native["api_sha256"] = hashlib.sha256(api).hexdigest()
native["jobs"] = native["jobs"][1:]
# The prompt is a literal of this workload, so only the seed is still renamed.
native["bindings"] = {name: to for name, to in native["bindings"].items() if name not in changed}
native["origin"] += "; the second request alone"
exported = json.dumps(native, indent=1).encode()
(out / "native-jobs.json").write_bytes(exported)

provenance = json.loads((source / "provenance.json").read_text())
provenance["api_sha256"] = native["api_sha256"]
provenance["native_jobs_sha256"] = hashlib.sha256(exported).hexdigest()
provenance["exporter"] += "; then cond.prompt set to the series' changed text"
(out / "provenance.json").write_text(json.dumps(provenance, indent=1))
shutil.copy(source / "artifacts.json", out / "artifacts.json")
print(json.dumps({"api_sha256": native["api_sha256"],
                  "native_jobs_sha256": provenance["native_jobs_sha256"],
                  "job_source_graph_sha256": native["jobs"][0]["source_graph_sha256"],
                  "seed": native["jobs"][0]["seed"]}, indent=1))
