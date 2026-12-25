"""Compare the samples `h3_stock.py` and `h3_managed.py` wrote under one directory.

Prints, for each sample, what a broken output would show (frame brightness and
contrast, frame-to-frame change, waveform level, peak and clipping), and for each pair
how far apart the two are: latent cosine and relative L2 by stream, frame PSNR,
waveform correlation and the distance of the two log spectra. Writes a WAV for each
sample and a sheet of frames for each case, one row a sample.
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.signal import stft

ROWS = ("stock-{}-own", "stock-{}-native", "stock-{}-control",
        "managed-{}-own", "managed-{}-stock", "managed-{}-control")
PAIRS = (
    ("stock repeated", "stock-{}-own", "stock-{}-own-again"),
    ("managed repeated", "managed-{}-own", "managed-{}-own-again"),
    ("whole workflow: stock against managed", "stock-{}-own", "managed-{}-own"),
    ("sampler and decoders: stock against managed, stock text", "stock-{}-own", "managed-{}-stock"),
    ("encoder in managed: native text against stock text", "managed-{}-own", "managed-{}-stock"),
    ("encoder in stock: native text against stock text", "stock-{}-native", "stock-{}-own"),
    ("BF16 control in managed: control text against stock text", "managed-{}-control", "managed-{}-stock"),
    ("BF16 control in stock: control text against stock text", "stock-{}-control", "stock-{}-own"),
)


def closeness(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return (float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
            float(np.linalg.norm(x - y) / np.linalg.norm(y)))


def log_spectrum(wave_: np.ndarray, rate: int) -> np.ndarray:
    _, _, z = stft(wave_.mean(0), fs=rate, nperseg=1024, noverlap=768)
    return 20 * np.log10(np.abs(z) + 1e-5)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cases", nargs="+", default=["qwen_511", "qwen_64"])
    parser.add_argument("--rate", type=int, default=32000)
    args = parser.parse_args()
    out: dict[str, object] = {}
    for case in args.cases:
        def load(name: str, case: str = case) -> dict[str, np.ndarray] | None:
            base = args.folder / name.format(case)
            if not Path(f"{base}-frames.npy").exists():
                return None
            return {"video": np.fromfile(f"{base}-video.f32", "f"),
                    "audio": np.fromfile(f"{base}-audio.f32", "f"),
                    "frames": np.load(f"{base}-frames.npy"),
                    "wave": np.load(f"{base}-wave.npy")[0]}

        each = {}
        sheet = []
        for name in ROWS:
            sample = load(name)
            if sample is None:
                continue
            frames, sound = sample["frames"].astype(np.float64), sample["wave"]
            each[name.format(case)] = {
                "frame_mean": round(float(frames.mean()), 2),
                "frame_std": round(float(frames.std()), 2),
                "least_frame_std": round(float(frames.std(axis=(1, 2, 3)).min()), 2),
                "mean_abs_change_between_frames": round(float(np.abs(np.diff(frames, axis=0)).mean()), 2),
                "wave_rms": round(float(np.sqrt((sound.astype(np.float64) ** 2).mean())), 4),
                "wave_peak": round(float(np.abs(sound).max()), 4),
                "wave_fraction_at_or_over_1": float((np.abs(sound) >= 1).mean()),
                "wave_dc": round(float(sound.mean()), 5),
            }
            pcm = np.rint(sound.T.clip(-1, 1) * 32767).astype("<i2")
            with wave.open(str(args.folder / f"{name.format(case)}.wav"), "wb") as file:
                file.setnchannels(pcm.shape[1])
                file.setsampwidth(2)
                file.setframerate(args.rate)
                file.writeframes(pcm.tobytes())
            picked = sample["frames"][[0, 18, 37, 55]]
            row = Image.fromarray(np.concatenate(list(picked), axis=1))
            ImageDraw.Draw(row).text((8, 8), name.format(case), fill=(255, 255, 0))
            sheet.append(np.asarray(row))
        Image.fromarray(np.concatenate(sheet, axis=0)).save(args.folder / f"sheet-{case}.png")
        pairs = {}
        for title, first, second in PAIRS:
            a, b = load(first), load(second)
            if a is None or b is None:
                continue
            error = (a["frames"].astype(np.float64) - b["frames"].astype(np.float64)) ** 2
            by_frame = error.mean(axis=(1, 2, 3))
            psnr = 10 * np.log10(255**2 / np.maximum(by_frame, 1e-12))
            same = bool(np.array_equal(a["video"], b["video"]) and np.array_equal(a["audio"], b["audio"]))
            x, y = a["wave"].astype(np.float64).ravel(), b["wave"].astype(np.float64).ravel()
            pairs[title] = {
                "same_latent_bytes": same,
                "video_latent_cosine": round(closeness(a["video"], b["video"])[0], 5),
                "video_latent_relative_l2": round(closeness(a["video"], b["video"])[1], 4),
                "audio_latent_cosine": round(closeness(a["audio"], b["audio"])[0], 5),
                "audio_latent_relative_l2": round(closeness(a["audio"], b["audio"])[1], 4),
                "frame_psnr_db_mean": None if same and not by_frame.any() else round(float(psnr.mean()), 2),
                "frame_psnr_db_least": None if same and not by_frame.any() else round(float(psnr.min()), 2),
                "wave_correlation": round(float(np.corrcoef(x, y)[0, 1]), 4),
                "log_spectrum_mean_abs_db": round(float(np.abs(
                    log_spectrum(a["wave"], args.rate) - log_spectrum(b["wave"], args.rate)).mean()), 2),
            }
        out[case] = {"each": each, "pairs": pairs}
    (args.folder / "compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
