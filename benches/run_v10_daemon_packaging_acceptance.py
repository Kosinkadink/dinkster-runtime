#!/usr/bin/env python3
"""End-to-End Daemon, Multi-Arch CUDA Fatbin, Universal Wheel, & Residency Acceptance Suite.

Verifies:
1. Multi-arch CUDA fatbin (`sm_80, sm_86, sm_89, sm_90, sm_120, sm_120a` + PTX) embedded inside
   `dinkster-cli` and `libdinkster_ffi.so` via `cuobjdump`.
2. Universal ABI-stable `py3-none-manylinux_2_28_x86_64.whl` wheel integrity (`WHEEL` tags, SHA-256
   `RECORD` verification) and isolated out-of-tree `site-packages` import + FFI load.
3. `dinkster-cli serve` cold-boot readiness (`< 100 ms` target) and `DKSV` v1 `ping` roundtrip over
   a Unix domain socket.
4. Persistent `Qwen3-VL-32B NVFP4-AWQ` prefix KV cache (`Qwen3VlPrefixCache`) across daemon requests
   (miss, hit, trim, rebuild; cosine parity `> 0.9999` vs full encode). Report speedup against a 2x target.
5. Automatic multi-stage `ParkableStage` VMM residency transitions across:
   - `Qwen3-VL-32B NVFP4-AWQ` (`encode_text`)
   - `MiniMax-H3 Pruned INT8` joint multi-stream `comfy.LATENT.video` + `comfy.LATENT.audio` (`forward_diffusion`)
   - `SD1.5` 3-stage `ClipTextEngine -> 4-step CFG ConvUNet -> AutoencoderKL` (`pipeline_prompt_to_image`)
   - `Wan 2.1 3D Causal VAE` (`vae_encode` + `vae_decode`)
   - `park_all()` -> `0` residual `allocated_vmm_bytes` -> graceful `shutdown()`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(os.environ.get("DK_MODELS_DIR", "/home/kosin/Dinkster/Models"))
OUT_JSON = REPO_ROOT / "benches" / "results" / "v10_acceptance" / "v10_summary.json"

SHARED_SYSTEM_PREFIX = (
    "Realistic live-action cinematic look, action movie trailer: practical film photography style, "
    "anamorphic lens, shallow depth of field, restrained theater color grading, coherent physical motion, "
    "rich directional foley and atmospheric score.\n\n"
    "Production notes: shot on 65mm digital cinema camera at 24fps, natural motional blur, "
    "physically plausible reflections, crisp spatial audio separation between foreground footsteps, "
    "ambient weather, and low orchestral brass.\n\n"
    "Scene directive: "
)
PROMPT_SUFFIX_A = "at dusk on rain-slicked neon rooftops, a courier sprints and leaps across a narrow alley."
PROMPT_SUFFIX_B = "at dawn inside a sunlit botanical conservatory, mist rises gently over glass walkways."


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    assert denom > 0.0, "Expected nonzero encoder outputs"
    return float(np.dot(af, bf) / denom)


def verify_wheel_and_extract(whl_path: Path, extract_dir: Path) -> dict[str, Any]:
    assert whl_path.exists(), f"Wheel does not exist: {whl_path}"
    assert "-py3-none-" in whl_path.name, f"Expected universal py3-none-* wheel tag, got {whl_path.name}"

    verified_files = 0
    wheel_tags: list[str] = []
    with zipfile.ZipFile(whl_path, "r") as zf:
        names = set(zf.namelist())
        rec_names = [n for n in names if n.endswith(".dist-info/RECORD")]
        whl_meta_names = [n for n in names if n.endswith(".dist-info/WHEEL")]
        assert len(rec_names) == 1, f"Expected 1 RECORD in wheel, got {rec_names}"
        assert len(whl_meta_names) == 1, f"Expected 1 WHEEL metadata file, got {whl_meta_names}"

        wheel_meta = zf.read(whl_meta_names[0]).decode("utf-8")
        for line in wheel_meta.splitlines():
            if line.startswith("Tag:"):
                wheel_tags.append(line.split(":", 1)[1].strip())

        rec_text = zf.read(rec_names[0]).decode("utf-8")
        for line in rec_text.splitlines():
            if not line.strip():
                continue
            arc_path, hash_spec, size_spec = line.split(",")
            assert arc_path in names, f"RECORD entry missing from archive: {arc_path}"
            if arc_path == rec_names[0]:
                continue
            raw = zf.read(arc_path)
            assert len(raw) == int(size_spec), f"Size mismatch for {arc_path}"
            assert hash_spec.startswith("sha256="), f"Missing sha256= for {arc_path}"
            got_b64 = base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).rstrip(b"=").decode("ascii")
            assert hash_spec == f"sha256={got_b64}", f"SHA-256 mismatch for {arc_path}"
            verified_files += 1

        zf.extractall(extract_dir)

    for bin_rel in [
        Path("dinkster_runtime/_bin/dinkster-cli"),
        Path("dinkster_runtime/_bin/libdinkster_ffi.so"),
    ]:
        bp = extract_dir / bin_rel
        if bp.exists():
            bp.chmod(0o755)

    return {
        "wheel_filename": whl_path.name,
        "wheel_size_mib": round(whl_path.stat().st_size / (1024.0 * 1024.0), 3),
        "wheel_tags": wheel_tags,
        "verified_record_entries": verified_files,
    }


def inspect_cuda_fatbin(binary_path: Path) -> dict[str, Any]:
    cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda-12.9/bin/cuobjdump"
    elf_out = subprocess.check_output([cuobjdump, "--list-elf", str(binary_path)], text=True)
    ptx_out = subprocess.check_output([cuobjdump, "--list-ptx", str(binary_path)], text=True)

    found_archs: set[str] = set()
    for token in ("sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_120a"):
        if f".{token}." in elf_out:
            found_archs.add(token)
    ptx_lines = [ln.strip() for ln in ptx_out.splitlines() if "PTX file" in ln]
    required = {"sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_120a"}
    missing = sorted(required - found_archs)
    assert not missing, f"Fatbin {binary_path} missing required CUDA architectures: {missing}"
    assert len(ptx_lines) > 0, f"Fatbin {binary_path} missing forward-compatible PTX"
    return {
        "embedded_cubin_archs": sorted(found_archs),
        "embedded_ptx_count": len(ptx_lines),
        "elf_object_count": sum(1 for ln in elf_out.splitlines() if "ELF file" in ln),
    }


def main() -> None:
    report: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="dk_wheel_accept_") as tmp_root_s:
        tmp_root = Path(tmp_root_s)
        wheel_out_dir = tmp_root / "wheels"
        site_dir = tmp_root / "site_packages"
        site_dir.mkdir(parents=True, exist_ok=True)

        # 1. Build universal py3-none-manylinux_2_28_x86_64 wheel & verify RECORD + fatbin
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "build_wheel.py"),
                "--out-dir",
                str(wheel_out_dir),
                "--no-cargo-build",
            ],
            check=True,
        )
        wheels = list(wheel_out_dir.glob("*.whl"))
        assert len(wheels) == 1, f"Expected 1 built wheel, found {wheels}"
        wheel_info = verify_wheel_and_extract(wheels[0], site_dir)

        bundled_cli = site_dir / "dinkster_runtime" / "_bin" / "dinkster-cli"
        bundled_ffi = site_dir / "dinkster_runtime" / "_bin" / "libdinkster_ffi.so"
        fatbin_cli = inspect_cuda_fatbin(bundled_cli)
        fatbin_ffi = inspect_cuda_fatbin(bundled_ffi)
        report["packaging_and_fatbin"] = {
            "wheel": wheel_info,
            "dinkster_cli_fatbin": fatbin_cli,
            "libdinkster_ffi_fatbin": fatbin_ffi,
        }
        print(
            f"[accept 1/5] Wheel {wheel_info['wheel_filename']} ({wheel_info['wheel_size_mib']:.2f} MiB, "
            f"{wheel_info['verified_record_entries']} SHA-256 entries) & fatbin archs={fatbin_cli['embedded_cubin_archs']} OK"
        )

        # Import `dinkster_runtime` strictly from the extracted wheel in `site_dir`!
        sys.path.insert(0, str(site_dir))
        import dinkster_runtime as dr

        imported_from = Path(dr.__file__).resolve()
        assert site_dir in imported_from.parents, f"Expected import from {site_dir}, got {imported_from}"
        discovered_cli = dr.find_dinkster_cli_binary().resolve()
        assert discovered_cli == bundled_cli.resolve(), f"Expected wheel CLI {bundled_cli}, got {discovered_cli}"

        # 2. Spawn persistent `dinkster-cli serve` daemon (< 100 ms cold-boot target)
        daemon = dr.spawn_dinkster_daemon(budget_gib=24.0, cli_bin=bundled_cli)
        with daemon as client:
            cold_boot_ms = daemon.cold_boot_ms
            assert cold_boot_ms < 100.0, f"Daemon cold-boot {cold_boot_ms:.2f} ms exceeded 100 ms target!"

            t_p0 = time.perf_counter()
            ping_resp = client.ping()
            ping_rtt_ms = (time.perf_counter() - t_p0) * 1000.0
            assert ping_resp["ok"] is True
            report["daemon_startup"] = {
                "endpoint_scheme": "unix",
                "cold_boot_ready_ms": round(cold_boot_ms, 3),
                "cold_boot_under_100ms": cold_boot_ms < 100.0,
                "ping_rtt_ms": round(ping_rtt_ms, 3),
                "cuda_initialized_at_boot": ping_resp["cuda_initialized"],
            }
            print(
                f"[accept 2/5] Daemon cold-boot ready in {cold_boot_ms:.2f} ms (< 100 ms), "
                f"ping RTT={ping_rtt_ms:.3f} ms OK"
            )

            # 3. Persistent Qwen3-VL-32B NVFP4-AWQ Prefix KV Cache across daemon requests
            qwen_ckpt = MODELS_DIR / "text_encoders" / "research-data3" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
            assert qwen_ckpt.exists(), f"Missing Qwen3-VL checkpoint: {qwen_ckpt}"

            # Warm full encode baseline (un-prefixed) for exact numerical parity check on Prompt B
            r_full_b = client.encode_text(
                "qwen3_vl",
                qwen_ckpt,
                prompt=SHARED_SYSTEM_PREFIX + PROMPT_SUFFIX_B,
            )
            full_b_ms = float(r_full_b.header["exec_ms"])
            full_b_hidden = r_full_b.tensors["hidden_states"].to_numpy()

            # Request 1 with shared `prefix_prompt`: populates persistent Prefix KV Cache (`prefix_cache_hit == False`)
            r_pfx_miss = client.encode_text(
                "qwen3_vl",
                qwen_ckpt,
                prefix_prompt=SHARED_SYSTEM_PREFIX,
                prompt=PROMPT_SUFFIX_A,
            )
            assert r_pfx_miss.header["prefix_cache_hit"] is False
            assert int(r_pfx_miss.header["prefix_cached_tokens"]) > 32

            # Request 2 with same `prefix_prompt` and NEW `PROMPT_SUFFIX_B`: hits persistent Prefix KV Cache!
            r_pfx_hit_warm = client.encode_text(
                "qwen3_vl",
                qwen_ckpt,
                prefix_prompt=SHARED_SYSTEM_PREFIX,
                prompt=PROMPT_SUFFIX_B,
            )
            r_pfx_hit = client.encode_text(
                "qwen3_vl",
                qwen_ckpt,
                prefix_prompt=SHARED_SYSTEM_PREFIX,
                prompt=PROMPT_SUFFIX_B,
            )
            assert r_pfx_hit_warm.header["prefix_cache_hit"] is True
            assert r_pfx_hit.header["prefix_cache_hit"] is True
            hit_b_ms = float(r_pfx_hit.header["exec_ms"])
            hit_b_hidden = r_pfx_hit.tensors["hidden_states"].to_numpy()
            hit_b_tags = r_pfx_hit.tensors["modality_tags"].to_numpy()
            pfx_cos = cosine_sim(full_b_hidden, hit_b_hidden)
            assert pfx_cos > 0.9999, f"Prefix KV cache parity too low: {pfx_cos}"

            stage = next(s for s in client.status()["stages"] if s["kind"] == "qwen3_vl")
            prefix_bytes = stage["meta"]["cached_prefix_bytes"]
            assert prefix_bytes > 0
            assert client.trim_host_cache()["discarded_result_bytes"] == prefix_bytes
            assert client.trim_host_cache()["discarded_result_bytes"] == 0
            rebuilt = client.encode_text(
                "qwen3_vl", qwen_ckpt, prefix_prompt=SHARED_SYSTEM_PREFIX, prompt=PROMPT_SUFFIX_B
            )
            assert rebuilt.header["prefix_cache_hit"] is False
            assert cosine_sim(full_b_hidden, rebuilt.tensors["hidden_states"].to_numpy()) > 0.9999

            report["qwen3vl_persistent_prefix_cache"] = {
                "checkpoint": str(qwen_ckpt),
                "discarded_result_bytes": prefix_bytes,
                "prefix_cached_tokens": int(r_pfx_hit.header["prefix_cached_tokens"]),
                "total_seq_len": int(r_pfx_hit.header["seq_len"]),
                "full_encode_ms": round(full_b_ms, 3),
                "prefix_hit_encode_ms": round(hit_b_ms, 3),
                "speedup": round(full_b_ms / max(hit_b_ms, 1e-6), 3),
                "cosine_sim_vs_full": round(pfx_cos, 6),
                "request1_prefix_cache_hit": bool(r_pfx_miss.header["prefix_cache_hit"]),
                "request2_prefix_cache_hit": bool(r_pfx_hit.header["prefix_cache_hit"]),
            }
            print(
                f"[accept 3/5] Qwen3-VL-32B NVFP4-AWQ persistent prefix cache: "
                f"full={full_b_ms:.2f} ms -> hit={hit_b_ms:.2f} ms ({full_b_ms / hit_b_ms:.2f}x, cos={pfx_cos:.6f}) OK"
            )

            # 4. Multi-stream joint Video+Audio `comfy.LATENT` on MiniMax-H3 (automatically parks Qwen3-VL first!)
            h3_ckpt = MODELS_DIR / "diffusion_models" / "research-data3" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
            assert h3_ckpt.exists(), f"Missing MiniMax-H3 checkpoint: {h3_ckpt}"
            rng = np.random.default_rng(1234)
            vid_in = rng.standard_normal((24, 3, 8, 8), dtype=np.float32) * 0.5
            aud_in = rng.standard_normal((32, 2, 16), dtype=np.float32) * 0.5
            h3_resp = client.forward_diffusion(
                "minimax_h3",
                h3_ckpt,
                [
                    dr.WireTensor.from_array("video", vid_in, stream="comfy.LATENT.video"),
                    dr.WireTensor.from_array("audio", aud_in, stream="comfy.LATENT.audio"),
                    dr.WireTensor.from_array("qwen_hidden", hit_b_hidden, stream="comfy.CONDITIONING"),
                    dr.WireTensor.from_array("modality_tags", hit_b_tags, stream="comfy.CONDITIONING"),
                ],
                sigma=0.65,
            )
            assert "comfy.LATENT.video" in h3_resp.streams
            assert "comfy.LATENT.audio" in h3_resp.streams
            vel_v = h3_resp.streams["comfy.LATENT.video"].to_numpy()
            vel_a = h3_resp.streams["comfy.LATENT.audio"].to_numpy()
            assert vel_v.shape == (24, 3, 8, 8) and np.all(np.isfinite(vel_v))
            assert vel_a.shape == (32, 2, 16) and np.all(np.isfinite(vel_a))
            assert int(h3_resp.header["parked_other_bytes"]) > 0, "Expected Qwen3-VL to be parked automatically!"

            st_after_h3 = client.status()
            qwen_stage_info = [s for s in st_after_h3["stages"] if s["kind"] == "qwen3_vl"]
            assert len(qwen_stage_info) == 1 and qwen_stage_info[0]["is_parked"] is True

            report["multistream_minimax_h3_rpc"] = {
                "checkpoint": str(h3_ckpt),
                "parked_qwen3vl_bytes": int(h3_resp.header["parked_other_bytes"]),
                "exec_ms": round(float(h3_resp.header["exec_ms"]), 3),
                "video_stream_shape": list(vel_v.shape),
                "audio_stream_shape": list(vel_a.shape),
                "all_finite": True,
            }
            print(
                f"[accept 4/5] Multi-stream MiniMax-H3 AV RPC (parked {int(h3_resp.header['parked_other_bytes']) / 1e9:.2f} GB Qwen3-VL, "
                f"video={vel_v.shape}, audio={vel_a.shape}, exec={h3_resp.header['exec_ms']:.2f} ms) OK"
            )

            # 5. Multi-stage `pipeline_prompt_to_image` + 3D Causal `WanVaeEngine` + zero-residual `park_all()`
            sd15_ckpt = MODELS_DIR / "checkpoints" / "DreamShaper_8_pruned.safetensors"
            wan_vae_ckpt = MODELS_DIR / "vae" / "Wan2_1_VAE_bf16.safetensors"
            assert sd15_ckpt.exists() and wan_vae_ckpt.exists()

            pipe_resp = client.pipeline_prompt_to_image(
                sd15_ckpt,
                prompt="A glowing crystal lighthouse standing over turbulent ocean waves at twilight.",
                width=512,
                height=512,
                steps=4,
                cfg=7.5,
                park_on_finish=True,
            )
            rgb = pipe_resp.tensors["rgb"].to_numpy()
            assert rgb.shape == (1, 3, 512, 512) and np.all(np.isfinite(rgb))
            assert int(pipe_resp.header["vmm_between_stages_bytes"]) == 0
            assert int(pipe_resp.header["vmm_after_finish_bytes"]) == 0

            # Second warm invocation reuses cached CLIP, UNet, and VAE stages via `resume_on_gpu`!
            pipe_warm = client.pipeline_prompt_to_image(
                sd15_ckpt,
                prompt="A futuristic high-speed train crossing an alpine viaduct in golden sunlight.",
                width=512,
                height=512,
                steps=4,
                cfg=7.5,
                park_on_finish=True,
            )
            warm_pipe_ms = float(pipe_warm.header["total_ms"])

            # 3D Video VAE encode + decode over binary socket
            vid_3d = np.tanh(rng.standard_normal((1, 3, 9, 128, 128), dtype=np.float32))
            enc3d = client.vae_encode("wan_vae", wan_vae_ckpt, vid_3d)
            lat3d = enc3d.tensors["latent"].to_numpy()
            assert lat3d.shape == (1, 16, 3, 16, 16) and np.all(np.isfinite(lat3d))
            dec3d = client.vae_decode("wan_vae", wan_vae_ckpt, lat3d)
            rec3d = dec3d.tensors["video"].to_numpy()
            assert rec3d.shape == (1, 3, 9, 128, 128) and np.all(np.isfinite(rec3d))

            # Park all 6 cached stages (`qwen3_vl`, `minimax_h3`, `clip`, `unet`, `vae_2d`, `wan_vae`) -> 0 model VMM bytes!
            park_hdr = client.park_all()
            final_status = client.status()
            assert int(final_status["model_allocated_vmm_bytes"]) == 0, (
                f"Expected 0 model VMM bytes after park_all, got {final_status['model_allocated_vmm_bytes']}"
            )
            assert int(final_status["allocated_vmm_bytes"]) == int(final_status["baseline_context_vmm_bytes"])
            assert int(final_status["cached_stage_count"]) == 6
            assert all(s["is_parked"] is True for s in final_status["stages"])

            report["multistage_residency_and_3d_vae"] = {
                "cached_stage_count": int(final_status["cached_stage_count"]),
                "baseline_context_vmm_mib": round(int(final_status["baseline_context_vmm_bytes"]) / 1048576.0, 2),
                "prompt_to_image_cold_ms": round(float(pipe_resp.header["total_ms"]), 3),
                "prompt_to_image_warm_resumed_ms": round(warm_pipe_ms, 3),
                "vmm_during_te_mib": round(int(pipe_warm.header["vmm_during_te_bytes"]) / 1048576.0, 2),
                "vmm_between_stages_bytes": int(pipe_warm.header["vmm_between_stages_bytes"]),
                "vmm_during_unet_mib": round(int(pipe_warm.header["vmm_during_unet_bytes"]) / 1048576.0, 2),
                "vmm_during_vae_mib": round(int(pipe_warm.header["vmm_during_vae_bytes"]) / 1048576.0, 2),
                "wan21_3d_vae_encode_ms": round(float(enc3d.header["exec_ms"]), 3),
                "wan21_3d_vae_decode_ms": round(float(dec3d.header["exec_ms"]), 3),
                "model_allocated_vmm_bytes_after_park_all": int(final_status["model_allocated_vmm_bytes"]),
                "freed_on_final_park_mib": round(int(park_hdr["freed_vmm_bytes"]) / 1048576.0, 2),
            }
            print(
                f"[accept 5/5] 6-stage residency verified: warm prompt->RGB={warm_pipe_ms:.2f} ms, "
                f"Wan2.1 3D VAE enc={enc3d.header['exec_ms']:.2f} ms / dec={dec3d.header['exec_ms']:.2f} ms, "
                f"park_all model_VMM={final_status['model_allocated_vmm_bytes']} B OK"
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[accept] All end-to-end acceptance checks PASSED -> {OUT_JSON}")


if __name__ == "__main__":
    main()
