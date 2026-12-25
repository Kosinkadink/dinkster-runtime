"""Compare the saved videos of the two systems for one job.

    python compare_outputs.py STOCK.mp4 DINKSTER.mp4 SHEET.png

Decodes both files and prints, for each, what a broken output would show (frame
brightness and contrast, change between frames, waveform level and peak) and, for the
pair, frame PSNR, the stock frame nearest to each Dinkster frame, waveform correlation
and the mean distance of the log spectra. The sheet has four frames of each file, stock
on top. The two systems compute with different code and encode the file with different
library versions, so equal bytes are not expected.
"""

from __future__ import annotations

import json
import sys

import av
import numpy as np
from PIL import Image


def decode(path: str) -> dict:
    with av.open(path) as container:
        video = container.streams.video[0]
        frames = np.stack([f.to_ndarray(format="rgb24") for f in container.decode(video)])
        described = {"codec": video.codec_context.name, "pix_fmt": video.codec_context.pix_fmt,
                     "fps": float(video.average_rate), "frames": int(frames.shape[0]),
                     "size": [int(frames.shape[2]), int(frames.shape[1])]}
    with av.open(path) as container:
        if container.streams.audio:
            audio = container.streams.audio[0]
            described |= {"audio_codec": audio.codec_context.name, "audio_rate": audio.rate,
                          "audio_channels": audio.codec_context.channels}
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=audio.rate)
            parts = [out.to_ndarray() for frame in container.decode(audio)
                     for out in resampler.resample(frame)]
            wave = np.concatenate(parts, axis=1)
        else:
            wave = np.zeros((2, 0), "f")
    return {"frames": frames, "wave": wave, "described": described}


def spectrum(wave: np.ndarray) -> np.ndarray:
    mono = wave.mean(0)
    window = np.hanning(1024)
    rows = [np.abs(np.fft.rfft(window * mono[i:i + 1024])) for i in range(0, len(mono) - 1024, 256)]
    return 20 * np.log10(np.array(rows) + 1e-5)


def main() -> int:
    stock, ours = decode(sys.argv[1]), decode(sys.argv[2])
    out: dict = {}
    for name, sample in (("stock", stock), ("dinkster", ours)):
        frames, wave = sample["frames"].astype(np.float64), sample["wave"].astype(np.float64)
        out[name] = sample["described"] | {
            "frame_mean": round(float(frames.mean()), 2),
            "frame_std": round(float(frames.std()), 2),
            "least_frame_std": round(float(frames.std(axis=(1, 2, 3)).min()), 2),
            "mean_abs_change_between_frames": round(float(np.abs(np.diff(frames, axis=0)).mean()), 2),
            "wave_samples": int(wave.shape[1]),
            "wave_rms": round(float(np.sqrt((wave**2).mean())), 4) if wave.size else None,
            "wave_peak": round(float(np.abs(wave).max()), 4) if wave.size else None,
        }
    a, b = stock["frames"].astype(np.float64), ours["frames"].astype(np.float64)
    pair: dict = {"same_shape": a.shape == b.shape}
    if a.shape == b.shape:
        by_frame = ((a - b) ** 2).mean(axis=(1, 2, 3))
        psnr = 10 * np.log10(255**2 / np.maximum(by_frame, 1e-12))
        # For each Dinkster frame, the stock frame it is closest to at one eighth size:
        # a list that counts up means the same shots at the same times.
        small_a, small_b = (x[:, ::8, ::8].reshape(len(x), -1) for x in (a, b))
        nearest = ((small_b[:, None, :] - small_a[None, :, :]) ** 2).mean(-1).argmin(1)
        pair |= {"frame_psnr_db_mean": round(float(psnr.mean()), 2),
                 "frame_psnr_db_median": round(float(np.median(psnr)), 2),
                 "frame_psnr_db_least": round(float(psnr.min()), 2),
                 "frame_psnr_db_by_frame": [round(float(v)) for v in psnr],
                 "nearest_stock_frame_by_frame": [int(i) for i in nearest],
                 "frame_mean_abs_difference": round(float(np.abs(a - b).mean()), 2)}
    n = min(stock["wave"].shape[1], ours["wave"].shape[1])
    if n > 2048:
        x, y = stock["wave"][:, :n].astype(np.float64), ours["wave"][:, :n].astype(np.float64)
        pair |= {"wave_correlation": round(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]), 4),
                 "log_spectrum_mean_abs_db": round(float(np.abs(spectrum(x) - spectrum(y)).mean()), 2)}
    out["pair"] = pair
    picks = [0, 18, 37, stock["frames"].shape[0] - 1]
    sheet = np.concatenate([np.concatenate(list(s["frames"][picks]), axis=1) for s in (stock, ours)], axis=0)
    Image.fromarray(sheet[::2, ::2]).save(sys.argv[3])
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
