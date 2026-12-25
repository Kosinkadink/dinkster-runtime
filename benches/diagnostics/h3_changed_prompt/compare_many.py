"""Compare several saved videos of one job pairwise.

    python compare_many.py SHEET.png LABEL=FILE.mp4 LABEL=FILE.mp4 ...

Prints, for every pair, the median and least decoded-frame PSNR, the frames at which
the two differ most, and the waveform correlation; and for every file the frames where
it cuts (mean absolute change to the previous frame above 20 of 255). The sheet has one
row per file with eight evenly spaced frames at quarter size.
"""

from __future__ import annotations

import itertools
import json
import sys

import av
import numpy as np
from PIL import Image


def decode(path: str) -> tuple[np.ndarray, np.ndarray]:
    with av.open(path) as container:
        frames = np.stack([f.to_ndarray(format="rgb24")
                           for f in container.decode(container.streams.video[0])])
    with av.open(path) as container:
        audio = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=audio.rate)
        wave = np.concatenate([out.to_ndarray() for frame in container.decode(audio)
                               for out in resampler.resample(frame)], axis=1)
    return frames, wave


def main() -> int:
    sheet_path = sys.argv[1]
    files = dict(item.split("=", 1) for item in sys.argv[2:])
    loaded = {label: decode(path) for label, path in files.items()}
    out: dict = {"cuts": {}, "pairs": {}}
    for label, (frames, _) in loaded.items():
        change = np.abs(np.diff(frames.astype(np.float64), axis=0)).mean(axis=(1, 2, 3))
        out["cuts"][label] = [int(i) + 1 for i in np.flatnonzero(change > 20)]
    for (la, (fa, wa)), (lb, (fb, wb)) in itertools.combinations(loaded.items(), 2):
        error = ((fa.astype(np.float64) - fb.astype(np.float64)) ** 2).mean(axis=(1, 2, 3))
        psnr = 10 * np.log10(255**2 / np.maximum(error, 1e-12))
        n = min(wa.shape[1], wb.shape[1])
        out["pairs"][f"{la} | {lb}"] = {
            "identical_frames": bool(np.array_equal(fa, fb)),
            "frame_psnr_db_median": round(float(np.median(psnr)), 1),
            "frame_psnr_db_least": round(float(psnr.min()), 1),
            "frames_below_8_db": [int(i) for i in np.flatnonzero(psnr < 8)],
            "wave_correlation": round(float(np.corrcoef(
                wa[:, :n].astype(np.float64).ravel(), wb[:, :n].astype(np.float64).ravel())[0, 1]), 3),
        }
    count = min(len(frames) for frames, _ in loaded.values())
    picks = np.linspace(0, count - 1, 8).round().astype(int)
    rows = [np.concatenate(list(frames[picks][:, ::4, ::4]), axis=1) for frames, _ in loaded.values()]
    Image.fromarray(np.concatenate(rows, axis=0)).save(sheet_path)
    out["sheet_rows"] = list(loaded)
    out["sheet_frames"] = [int(i) for i in picks]
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
