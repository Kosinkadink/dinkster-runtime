"""Check context isolation and release across one, two and one assigned CUDA devices."""

import argparse
import hashlib
import math
import sys
from pathlib import Path

sys.modules["torch"] = None
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from dinkster_runtime import DinksterBackend, DinksterDiffusionSampler, DinksterQwen3VlEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--budget-gib", type=float, default=32)
    args = parser.parse_args()
    backends = tuple(DinksterBackend(args.budget_gib, i) for i in range(2))
    encoder = DinksterQwen3VlEncoder(backends[0], args.encoder)
    try:
        prompt = encoder.encode_buffer([9707, 11, 1879, 0])
    finally:
        encoder.close()

    windows = {"temporal": {
        "schedule": "standard_static", "fuse_method": "pyramid",
        "context_length": 7, "context_overlap": 2, "causal_window_fix": False,
    }}
    runs = []
    for count in (1, 2, 1):
        engine = DinksterDiffusionSampler(args.model, backends=backends[:count])
        try:
            outputs = []
            for plan in (None, windows, None):
                video, audio = engine.sample_empty_av(
                    prompt, None, frames=12, height=8, width=12, audio_frames=65,
                    seed=42, steps=2, cfg=1.0, sampler="res_multistep", windows=plan,
                )
                assert video.shape == (1, 24, 12, 8, 12) and audio.shape == (1, 32, 2, 65)
                for stream in (video, audio):
                    assert all(map(math.isfinite, stream.cast("B").cast("f")))
                outputs.append(tuple(hashlib.sha256(v).hexdigest() for v in (video, audio)))
            assert outputs[0] == outputs[2], "Window settings leaked into the next request"
            assert all(a != b for a, b in zip(outputs[0], outputs[1])), "A stream ignored windows"
            runs.append(outputs)
        finally:
            engine.close()
        for backend in backends:
            pool = backend.pool_residency()
            assert pool["weights_bytes"] == pool["host_bytes"] == 0, pool
        print(count, outputs[:2])
    assert runs[0] == runs[1] == runs[2], "Changing workers or reloading changed the output"


if __name__ == "__main__":
    main()
