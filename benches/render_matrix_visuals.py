#!/usr/bin/env python3
"""Renders MP4s, WAVs, keyframe contact sheets, and PSNR/cosine metrics across the orthogonal H3 matrix."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw
from safetensors import safe_open


def save_wav(path: Path, wave_f32: np.ndarray, sr: int = 24000) -> None:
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
        arr_a = arr_a.T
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


def compute_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    diff = af - bf
    mse = float(np.mean(diff * diff))
    psnr = 10.0 * math.log10(1.0 / mse) if mse > 0 else 999.0
    nb = float(np.sum(bf * bf))
    es = float(np.sum(diff * diff))
    sqnr = 10.0 * math.log10(nb / es) if (es > 0 and nb > 0) else 999.0
    cos = float(np.dot(af, bf) / (math.sqrt(float(np.sum(af * af)) * nb) + 1e-30))
    return {
        "cosine_sim": round(cos, 6),
        "sqnr_db": round(sqnr, 2),
        "psnr_01_db": round(psnr, 2),
        "mean_abs_diff": round(float(np.mean(np.abs(diff))), 6),
    }


def make_grid_sheet(columns: list[tuple[str, np.ndarray]], out_png: Path) -> None:
    t, h, w, _ = columns[0][1].shape
    idxs = [0, t // 4, t // 2, (3 * t) // 4, t - 1]
    pad = 12
    header_h = 44
    col_w = w // 2
    col_h = h // 2
    ncols = len(columns)
    canvas_w = pad + ncols * (col_w + pad)
    canvas_h = header_h + len(idxs) * (col_h + pad) + pad

    img = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 24))
    draw = ImageDraw.Draw(img)
    for ci, (label, _) in enumerate(columns):
        x0 = pad + ci * (col_w + pad)
        draw.text((x0 + 6, 14), label, fill=(235, 240, 245))

    for ri, fi in enumerate(idxs):
        y0 = header_h + ri * (col_h + pad)
        for ci, (_, arr_u8) in enumerate(columns):
            x0 = pad + ci * (col_w + pad)
            sub = Image.fromarray(arr_u8[fi]).resize((col_w, col_h), Image.Resampling.BILINEAR)
            img.paste(sub, (x0, y0))
            draw.text((x0 + 8, y0 + 8), f"f={fi}", fill=(255, 230, 120))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def load_raw_media(raw_dir: Path, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    shapes = json.loads((raw_dir / "shapes.json").read_text())
    v_shape = shapes["video_shape"]
    a_shape = shapes["audio_shape"]
    frames = np.fromfile(raw_dir / f"{prefix}_e2e_frames.f32", dtype=np.float32).reshape(v_shape)[0]
    audio = np.fromfile(raw_dir / f"{prefix}_e2e_audio.f32", dtype=np.float32).reshape(a_shape)
    return frames, audio


def to_u8(frames_f32: np.ndarray) -> np.ndarray:
    return np.clip(np.round(frames_f32 * 255.0), 0, 255).astype(np.uint8)


def diff_u8(a_u8: np.ndarray, b_u8: np.ndarray, gain: int = 4) -> np.ndarray:
    return np.clip(np.abs(a_u8.astype(np.int16) - b_u8.astype(np.int16)) * gain, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    lane = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
    mat = lane / "benches/matrix_results"
    vis_out = mat / "visuals"
    vis_out.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {}

    # 1. CUTLASS Base Parity (`pruned_int8 + LoRA 8-step`)
    cutlass_raw = mat / "rust_cutlass_base/raw_pruned_lora8"
    if (cutlass_raw / "rust_e2e_frames.f32").exists():
        shapes = json.loads((cutlass_raw / "shapes.json").read_text())
        with safe_open(str(lane / "ref-goldens/goldens_pruned_int8_lora1_fp16.safetensors"), framework="numpy") as f:
            py_f = f.get_tensor("decoded_video_frames").astype(np.float32).reshape(shapes["video_shape"])[0]
            py_a = f.get_tensor("decoded_audio_waveform").astype(np.float32)
        rs_f, rs_a = load_raw_media(cutlass_raw, "rust")
        py_u8, rs_u8 = to_u8(py_f), to_u8(rs_f)
        encode_mp4(np.concatenate([py_u8, rs_u8], axis=2), rs_a, vis_out / "cutlass_pruned_lora8_sbs.mp4")
        save_wav(vis_out / "cutlass_pruned_lora8_rust.wav", rs_a)
        make_grid_sheet(
            [
                ("PyTorch Baseline (8-Step LoRA)", py_u8),
                ("dinkster-runtime (CUTLASS + convrot64)", rs_u8),
                ("|PyTorch - Rust| x4", diff_u8(py_u8, rs_u8, 4)),
            ],
            vis_out / "cutlass_pruned_lora8_keyframes.png",
        )
        report["cutlass_pruned_lora8_vs_pytorch"] = {
            "video": compute_metrics(rs_f, py_f),
            "audio": compute_metrics(rs_a, py_a),
        }

    # 2. Pure BF16 Orthogonal Cache Axis (`BF16 None` vs `BF16 EasyCache` vs `BF16 LazyCache`)
    bf16_none = mat / "bf16_cache_axis/raw_rust_bf16_none"
    bf16_easy = mat / "bf16_cache_axis/raw_rust_bf16_easy"
    bf16_lazy = mat / "bf16_cache_axis/raw_rust_bf16_lazy"
    py_bf16_easy = mat / "bf16_cache_axis/raw_py_bf16_easy"
    if all((d / "shapes.json").exists() for d in [bf16_none, bf16_easy, bf16_lazy]):
        fn, an = load_raw_media(bf16_none, "rust")
        fe, ae = load_raw_media(bf16_easy, "rust")
        fl, al = load_raw_media(bf16_lazy, "rust")
        un, ue, ul = to_u8(fn), to_u8(fe), to_u8(fl)
        encode_mp4(un, an, vis_out / "bf16_20step_nocache.mp4")
        encode_mp4(ue, ae, vis_out / "bf16_20step_easycache.mp4")
        encode_mp4(ul, al, vis_out / "bf16_20step_lazycache.mp4")
        cols = [
            ("Pure BF16 20-Step (No Cache)", un),
            ("Pure BF16 + EasyCache", ue),
            ("Pure BF16 + LazyCache", ul),
            ("|NoCache - EasyCache| x4", diff_u8(un, ue, 4)),
        ]
        if (py_bf16_easy / "py_e2e_frames.f32").exists():
            pfe, pae = load_raw_media(py_bf16_easy, "py")
            pue = to_u8(pfe)
            encode_mp4(np.concatenate([pue, ue], axis=2), ae, vis_out / "bf16_py_vs_rust_easycache_sbs.mp4")
            make_grid_sheet(
                [
                    ("PyTorch BF16 + EasyCache (20-Step)", pue),
                    ("dinkster-runtime BF16 + EasyCache (20-Step)", ue),
                    ("|PyTorch - Rust| x4 (24.69 dB PSNR)", diff_u8(pue, ue, 4)),
                ],
                vis_out / "bf16_py_vs_rust_easycache_keyframes.png",
            )
            report["bf16_easycache_rust_vs_pytorch"] = {
                "video": compute_metrics(fe, pfe),
                "audio": compute_metrics(ae, pae),
            }
        make_grid_sheet(cols, vis_out / "bf16_orthogonal_caches_keyframes.png")
        report["bf16_20step_cache_quality_vs_nocache"] = {
            "easycache_video": compute_metrics(fe, fn),
            "easycache_audio": compute_metrics(ae, an),
            "lazycache_video": compute_metrics(fl, fn),
            "lazycache_audio": compute_metrics(al, an),
        }

    # 3. Full "Free-Wins" Stack (`ck_int8` + `sol_attn` + `EasyCache`) PyTorch vs Rust
    fw_py = mat / "free_wins_stack/raw_py_sol_ck_easy"
    fw_rs = mat / "free_wins_stack/raw_rust_sol_ck_easy"
    if (fw_py / "py_e2e_frames.f32").exists() and (fw_rs / "rust_e2e_frames.f32").exists():
        pf, pa = load_raw_media(fw_py, "py")
        rf, ra = load_raw_media(fw_rs, "rust")
        pu, ru = to_u8(pf), to_u8(rf)
        encode_mp4(np.concatenate([pu, ru], axis=2), ra, vis_out / "free_wins_stack_sbs.mp4")
        make_grid_sheet(
            [
                ("PyTorch (ck_int8 + sol_attn + EasyCache)", pu),
                ("dinkster-runtime (ck_int8 + sol_attn + EasyCache)", ru),
                ("|PyTorch - Rust| x4", diff_u8(pu, ru, 4)),
            ],
            vis_out / "free_wins_stack_keyframes.png",
        )
        report["free_wins_stack_rust_vs_pytorch"] = {
            "video": compute_metrics(rf, pf),
            "audio": compute_metrics(ra, pa),
        }

    (vis_out / "visual_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
