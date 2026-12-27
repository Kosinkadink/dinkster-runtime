"""Compare raw RGB float32 clips from h3_video_replay.py, one frame at a time."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def compare(reference, candidate):
    errors = []
    motion = []
    previous = None
    for a, b in zip(reference, candidate, strict=True):
        if not (0 <= a.min() <= a.max() <= 1 and 0 <= b.min() <= b.max() <= 1):
            raise ValueError("Expected finite RGB values in [0, 1]")
        delta = a - b
        errors.append(float(np.mean(delta**2, dtype=np.float64)))
        if previous is not None:
            motion.append(float(np.mean((delta - previous) ** 2, dtype=np.float64)))
        previous = delta
    worst = max(errors)
    return {
        "identical": worst == 0,
        "psnr_db": -10 * math.log10(np.mean(errors)) if worst else None,
        "worst_psnr_db": -10 * math.log10(worst) if worst else None,
        "worst_frame": errors.index(worst) if worst else None,
        "motion_rmse": math.sqrt(np.mean(motion)),
    }


def frames(path):
    return np.memmap(path, mode="r", dtype="<f4").reshape(73, 1312, 736, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()
    ref = frames(args.reference)
    for path in args.candidates:
        print(json.dumps({"candidate": str(path), **compare(ref, frames(path))}))
