"""Register the comparison's model and output mounts in the isolated installation.

The retained X570 configure_mounts.py (cmp5) with this lane's isolated root:
one read-only mount for the model files and one writable output mount, both
inside the isolated root, written through the library helper with a receipt.
"""

import json
from pathlib import Path

from dinkster.project_folders import ProjectFolders
from dinkster_assets import MountConfiguration, MountDef
from dinkster_library import LibraryClient

ROOT = Path("/mnt/data2/agent-lanes/shared-rank-planning-2374-20261224T1031Z/roomy/dk")
library = ROOT / "i" / "dinkster-library"
added = [
    MountDef("benchmark-models", ROOT / "models", "read", kind="model/vae"),
    MountDef("benchmark-output", ROOT / "outputs", "readwrite"),
]
for mount in added:
    if not mount.path.is_dir() or not mount.path.resolve().is_relative_to(ROOT):
        raise ValueError("Mount escaped root or is missing")
with LibraryClient(library) as helper:
    before = MountConfiguration.load(helper)
    if any(mount.id in {row.id for row in before.mounts} for mount in added):
        raise ValueError("Mount already registered")
    after = before.save([*before.mounts, *added], output_mount="benchmark-output")
    projects = ProjectFolders(helper, shared_grants=True)
    for mount in added:
        projects.register(mount.id, project="default", shared=False)
    with (ROOT / "library-mount-receipt.json").open("x") as stream:
        json.dump(
            {
                "library": str(library),
                "before_revision": before.revision,
                "after_revision": after.revision,
                "before": [[m.id, str(m.path), m.mode, m.kind] for m in before.mounts],
                "added": [
                    {"id": m.id, "path": str(m.path), "mode": m.mode, "kind": m.kind,
                     "project": "default", "shared": False}
                    for m in added
                ],
            },
            stream,
            indent=2,
        )
print("registered", [m.id for m in added])
