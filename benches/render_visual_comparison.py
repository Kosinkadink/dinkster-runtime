#!/usr/bin/env python3
"""Renders side-by-side MP4 videos, WAV audio, keyframe contact sheets, and audio waveform/spectrogram plots
comparing PyTorch reference goldens (`dinkster-inference`) vs `dinkster-infer-rs` (Rust + CUDA)."""

import json
import subprocess
import sys
import wave
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw
from safetensors import safe_open


def save_wav(path: Path, wave_f32: np.ndarray, sr: int = 24000) -> None:
    # wave_f32: [N, 2] or [1, N, 2] or [1, 2, N]
    arr = np.squeeze(wave_f32)
    if arr.ndim == 2 and arr.shape[0] == 2 and arr.shape[1] > 2:
        arr = arr.T
    pcm = np.clip(arr, -1.0, 1.0)
    pcm_i16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(pcm_i16.shape[1] if pcm_i16.ndim == 2 else 1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_i16.tobytes())


def encode_mp4(frames_u8: np.ndarray, audio_f32: np.ndarray, out_mp4: Path, fps: int = 24, sr: int = 24000) -> None:
    arr_a = np.squeeze(audio_f32)
    if arr_a.ndim == 2 and arr_a.shape[1] == 2 and arr_a.shape[0] > 2:
        arr_a = arr_a.T  # [2, N] for fltp planar
    arr_a = np.ascontiguousarray(np.clip(arr_a, -1.0, 1.0), dtype=np.float32)

    t, h, w, _ = frames_u8.shape
    container = av.open(str(out_mp4), mode="w")
    v_stream = container.add_stream("libx264", rate=fps)
    v_stream.width = w
    v_stream.height = h
    v_stream.pix_fmt = "yuv420p"
    v_stream.options = {"crf": "16"}

    a_stream = container.add_stream("aac", rate=sr, layout="stereo")

    for i in range(t):
        vf = av.VideoFrame.from_ndarray(frames_u8[i], format="rgb24")
        for pkt in v_stream.encode(vf):
            container.mux(pkt)
    for pkt in v_stream.encode():
        container.mux(pkt)

    af = av.AudioFrame.from_ndarray(arr_a, format="fltp", layout="stereo")
    af.sample_rate = sr
    for pkt in a_stream.encode(af):
        container.mux(pkt)
    for pkt in a_stream.encode():
        container.mux(pkt)

    container.close()


def make_contact_sheet(
    py_u8: np.ndarray,
    rs_u8: np.ndarray,
    iso_u8: np.ndarray,
    title: str,
    out_png: Path,
) -> None:
    t, h, w, _ = py_u8.shape
    idxs = [0, t // 4, t // 2, (3 * t) // 4, t - 1]
    pad = 12
    header_h = 44
    col_w = w // 2
    col_h = h // 2
    cols = 4  # PyTorch E2E | Rust E2E | |PyTorch - Rust E2E| x4 | Rust Isolated VAE Diff x10
    canvas_w = pad + cols * (col_w + pad)
    canvas_h = header_h + len(idxs) * (col_h + pad) + pad

    img = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(img)
    headers = [
        f"{title}: PyTorch Baseline",
        f"{title}: dinkster-infer-rs (E2E)",
        "Abs Diff x4 (E2E ODE Trajectory)",
        "Isolated Video VAE Diff x16",
    ]
    for ci, text in enumerate(headers):
        x0 = pad + ci * (col_w + pad)
        draw.text((x0 + 6, 14), text, fill=(235, 240, 245))

    for ri, fi in enumerate(idxs):
        y0 = header_h + ri * (col_h + pad)
        p_im = Image.fromarray(py_u8[fi]).resize((col_w, col_h), Image.Resampling.BILINEAR)
        r_im = Image.fromarray(rs_u8[fi]).resize((col_w, col_h), Image.Resampling.BILINEAR)
        diff_e2e = np.clip(np.abs(py_u8[fi].astype(np.int16) - rs_u8[fi].astype(np.int16)) * 4, 0, 255).astype(np.uint8)
        diff_iso = np.clip(np.abs(py_u8[fi].astype(np.int16) - iso_u8[fi].astype(np.int16)) * 16, 0, 255).astype(np.uint8)
        de_im = Image.fromarray(diff_e2e).resize((col_w, col_h), Image.Resampling.BILINEAR)
        di_im = Image.fromarray(diff_iso).resize((col_w, col_h), Image.Resampling.BILINEAR)

        for ci, sub in enumerate([p_im, r_im, de_im, di_im]):
            x0 = pad + ci * (col_w + pad)
            img.paste(sub, (x0, y0))
            draw.text((x0 + 8, y0 + 8), f"f={fi}", fill=(255, 230, 120))

    img.save(out_png)


def make_audio_plot(py_a: np.ndarray, rs_a: np.ndarray, title: str, out_png: Path, sr: int = 24000) -> None:
    py_s = np.squeeze(py_a)
    rs_s = np.squeeze(rs_a)
    if py_s.shape[0] == 2 and py_s.shape[1] > 2:
        py_s = py_s.T
    if rs_s.shape[0] == 2 and rs_s.shape[1] > 2:
        rs_s = rs_s.T

    py_mono = py_s.mean(axis=-1)
    rs_mono = rs_s.mean(axis=-1)

    w_px, h_px = 1400, 640
    img = Image.new("RGB", (w_px, h_px), (18, 20, 24))
    draw = ImageDraw.Draw(img)

    # Top two panels: waveform envelopes
    def draw_wave(y_top: int, h_box: int, sig: np.ndarray, label: str, color: tuple[int, int, int]) -> None:
        draw.rectangle([40, y_top, w_px - 20, y_top + h_box], outline=(60, 65, 75))
        rms = float(np.sqrt(np.mean(sig ** 2)))
        peak = float(np.max(np.abs(sig)))
        draw.text((50, y_top + 6), f"{label}  (RMS={rms:.4f}, peak={peak:.4f})", fill=(235, 240, 245))
        bins = w_px - 80
        chunk = max(1, len(sig) // bins)
        mid = y_top + h_box // 2
        scale = (h_box * 0.42) / max(peak, 1e-4)
        for bx in range(bins):
            seg = sig[bx * chunk : (bx + 1) * chunk]
            if len(seg) == 0:
                continue
            lo, hi = float(np.min(seg)), float(np.max(seg))
            y1 = int(mid - hi * scale)
            y2 = int(mid - lo * scale)
            draw.line([(50 + bx, y1), (50 + bx, max(y1 + 1, y2))], fill=color)

    draw_wave(20, 130, py_mono, f"{title} - PyTorch Audio Waveform (Mono Avg)", (90, 190, 255))
    draw_wave(165, 130, rs_mono, f"{title} - dinkster-infer-rs Audio Waveform (Mono Avg)", (110, 235, 155))

    # Bottom two panels: STFT log-magnitude spectrograms (0..12 kHz)
    def spec_img(sig: np.ndarray, width: int, height: int) -> Image.Image:
        n_fft = 512
        hop = 128
        win = np.hanning(n_fft)
        frames = []
        for start in range(0, len(sig) - n_fft, hop):
            spec = np.abs(np.fft.rfft(sig[start : start + n_fft] * win))
            frames.append(np.log10(spec + 1e-5))
        mat = np.stack(frames, axis=1)[::-1, :]  # high freq at top
        lo, hi = np.percentile(mat, 5), np.percentile(mat, 99.5)
        norm = np.clip((mat - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        # Viridis-like RGB ramp
        rgb = np.zeros((*norm.shape, 3), dtype=np.uint8)
        rgb[..., 0] = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
        rgb[..., 1] = np.clip(np.sin(norm * np.pi * 0.85) * 240.0, 0, 255).astype(np.uint8)
        rgb[..., 2] = np.clip((1.0 - norm * 0.7) * 220.0 * (norm > 0.05), 0, 255).astype(np.uint8)
        return Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)

    sp_w = w_px - 60
    sp_h = 140
    img.paste(spec_img(py_mono, sp_w, sp_h), (40, 325))
    draw.text((50, 307), "PyTorch Log-STFT Spectrogram (0 - 12 kHz)", fill=(235, 240, 245))
    img.paste(spec_img(rs_mono, sp_w, sp_h), (40, 485))
    draw.text((50, 467), "dinkster-infer-rs Log-STFT Spectrogram (0 - 12 kHz)", fill=(235, 240, 245))
    img.save(out_png)


def render_pair(golden_st: Path, raw_dir: Path, out_dir: Path, tag: str, label: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    shapes = json.loads((raw_dir / "shapes.json").read_text())
    v_shape = shapes["video_shape"]  # [1, T, H, W, 3]
    a_shape = shapes["audio_shape"]  # [1, N, 2]

    with safe_open(str(golden_st), framework="numpy") as f:
        py_frames = f.get_tensor("decoded_video_frames").astype(np.float32).reshape(v_shape)[0]
        py_audio = f.get_tensor("decoded_audio_waveform").astype(np.float32)

    rs_frames = np.fromfile(raw_dir / "rust_e2e_frames.f32", dtype=np.float32).reshape(v_shape)[0]
    iso_frames = np.fromfile(raw_dir / "rust_iso_vvae_frames.f32", dtype=np.float32).reshape(v_shape)[0]
    rs_audio = np.fromfile(raw_dir / "rust_e2e_audio.f32", dtype=np.float32).reshape(a_shape)

    py_u8 = np.clip(np.round(py_frames * 255.0), 0, 255).astype(np.uint8)
    rs_u8 = np.clip(np.round(rs_frames * 255.0), 0, 255).astype(np.uint8)
    iso_u8 = np.clip(np.round(iso_frames * 255.0), 0, 255).astype(np.uint8)

    py_wav = out_dir / f"{tag}_pytorch.wav"
    rs_wav = out_dir / f"{tag}_rust.wav"
    save_wav(py_wav, py_audio)
    save_wav(rs_wav, rs_audio)

    py_mp4 = out_dir / f"{tag}_pytorch.mp4"
    rs_mp4 = out_dir / f"{tag}_rust.mp4"
    sbs_mp4 = out_dir / f"{tag}_side_by_side.mp4"
    encode_mp4(py_u8, py_audio, py_mp4)
    encode_mp4(rs_u8, rs_audio, rs_mp4)
    sbs_u8 = np.concatenate([py_u8, rs_u8], axis=2)
    encode_mp4(sbs_u8, rs_audio, sbs_mp4)

    sheet_png = out_dir / f"{tag}_keyframes_comparison.png"
    audio_png = out_dir / f"{tag}_audio_comparison.png"
    make_contact_sheet(py_u8, rs_u8, iso_u8, label, sheet_png)
    make_audio_plot(py_audio, rs_audio, label, audio_png)

    # Compute perceptual/distributional sanity stats
    py_s = np.squeeze(py_audio)
    rs_s = np.squeeze(rs_audio)
    if py_s.shape[0] == 2 and py_s.shape[1] > 2:
        py_s = py_s.T
    if rs_s.shape[0] == 2 and rs_s.shape[1] > 2:
        rs_s = rs_s.T

    # Log-spectral envelope cosine similarity (phase-invariant audio quality comparison!)
    py_spec = np.log1p(np.abs(np.fft.rfft(py_s.mean(-1).reshape(-1, 600), axis=-1)))
    rs_spec = np.log1p(np.abs(np.fft.rfft(rs_s.mean(-1).reshape(-1, 600), axis=-1)))
    spec_cos = float(np.sum(py_spec * rs_spec) / (np.linalg.norm(py_spec) * np.linalg.norm(rs_spec)))

    return {
        "tag": tag,
        "py_frame_mean_std": [float(py_frames.mean()), float(py_frames.std())],
        "rs_frame_mean_std": [float(rs_frames.mean()), float(rs_frames.std())],
        "py_audio_rms_peak": [float(np.sqrt(np.mean(py_s ** 2))), float(np.max(np.abs(py_s)))],
        "rs_audio_rms_peak": [float(np.sqrt(np.mean(rs_s ** 2))), float(np.max(np.abs(rs_s)))],
        "audio_log_spectrogram_cosine": spec_cos,
        "sheet_png": str(sheet_png),
        "audio_png": str(audio_png),
        "sbs_mp4": str(sbs_mp4),
    }


def main() -> None:
    lane = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
    out_dir = lane / "benches" / "visual_comparison"
    res = []
    res.append(
        render_pair(
            lane / "ref-goldens" / "goldens_pruned_int8_lora1_fp16.safetensors",
            out_dir / "raw_pruned_lora8",
            out_dir,
            "pruned_lora8",
            "Pruned INT8 + 8-Step LoRA",
        )
    )
    res.append(
        render_pair(
            lane / "ref-goldens" / "goldens_full_int8_lora0_fp16.safetensors",
            out_dir / "raw_full_nolora4",
            out_dir,
            "full_int8_4step",
            "Full 32GB INT8 (4-Step)",
        )
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
