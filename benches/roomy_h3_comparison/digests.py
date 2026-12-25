"""SHA-256 and BLAKE3 of every model file under MODELS, read once each, as JSON."""
import hashlib, json, sys
from pathlib import Path
from blake3 import blake3
root = Path(sys.argv[1]); out = {}
for path in sorted(root.glob("*/*.safetensors")):
    sha, b3 = hashlib.sha256(), blake3(max_threads=blake3.AUTO)
    with path.open("rb") as stream:
        while block := stream.read(1 << 26):
            sha.update(block); b3.update(block)
    out[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": sha.hexdigest(), "blake3": b3.hexdigest()}
print(json.dumps(out, indent=1))
