#!/usr/bin/env python3
"""Baseline MiniMax H3 benchmark & golden extractor for latest dinkster-inference + comfy-aimdo + comfy-kitchen."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
MODELS = Path("/home/kosin/Dinkster/Models")

CLIP_INT8 = MODELS / "text_encoders/data--model-artifacts/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
DIT_PRUNED_INT8 = MODELS / "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
DIT_FULL_INT8 = MODELS / "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors"
LORA_8STEP = MODELS / "loras/ComfyUI2/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
VIDEO_VAE_INT8 = MODELS / "vae/research-data3/minimax_h3_video_vae_int8_convrot.safetensors"
VIDEO_VAE_FP16 = MODELS / "vae/minimax_h3_video_vae_fp16.safetensors"
AUDIO_VAE_FP32 = MODELS / "vae/minimax_h3_audio_vae_fp32.safetensors"

OFFICIAL_PROMPT = (
    "Realistic live-action cinematic look, action movie trailer: practical film photography style, "
    "a post-rain dusk metropolis, anamorphic lens, shallow depth of field, film grain, city volumetric fog, "
    "flying-car traffic between the towers, restrained grading for a premium feel, powerful natural movement.\n\n"
    "Scene overview: at dusk on a cluster of skyscrapers, the protagonist is being chased, sprinting and leaping "
    "across rooftops, jumping from one building's roof to the next with pursuers closing in behind.\n\n"
    "Audio: wind, rapid footsteps, city ambience, low score underneath, an accent hit on each leap."
)


class NvmlMonitor:
    def __init__(self, gpu_uuid: str) -> None:
        import pynvml
        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        self.baseline_used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self.total_bytes = pynvml.nvmlDeviceGetMemoryInfo(self.handle).total
        self.peak_used = self.baseline_used
        self.stage_peak = self.baseline_used
        self._stop = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop:
            used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
            with self._lock:
                if used > self.peak_used:
                    self.peak_used = used
                if used > self.stage_peak:
                    self.stage_peak = used
            time.sleep(0.005)

    def reset_stage(self) -> int:
        used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        with self._lock:
            self.stage_peak = used
        return used

    def read_stage_peak(self) -> tuple[int, int]:
        used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        with self._lock:
            if used > self.stage_peak:
                self.stage_peak = used
            if used > self.peak_used:
                self.peak_used = used
            return self.stage_peak, self.stage_peak - self.baseline_used

    def stop(self) -> int:
        self._stop = True
        self._thread.join(timeout=1.0)
        return self.peak_used - self.baseline_used


def run_worker(args: argparse.Namespace) -> int:
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not gpu_uuid.startswith("GPU-"):
        raise RuntimeError(f"Expected CUDA_VISIBLE_DEVICES=GPU-..., got {gpu_uuid!r}")

    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
    total_bytes = pynvml.nvmlDeviceGetMemoryInfo(handle).total

    budget_bytes = int(args.budget_gib * (1024 ** 3))
    headroom_bytes = max(0, total_bytes - budget_bytes)

    import comfy_aimdo.control
    aimdo_ok = comfy_aimdo.control.init(
        simple_vram_headroom=headroom_bytes if headroom_bytes > 0 else None
    )

    import torch
    from safetensors.torch import save_file
    import dinkster_inference.cli_args as cli_args
    cli_args.args.dynamic_vram = True
    if headroom_bytes > 0:
        cli_args.args.reserve_vram = headroom_bytes / (1024 ** 3)
        frac = min(1.0, max(0.05, budget_bytes / total_bytes))
        torch.cuda.set_per_process_memory_fraction(frac, 0)

    import dinkster_inference.model_management as mm
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd
    import dinkster_inference.utils as utils

    mon = NvmlMonitor(gpu_uuid)
    device = mm.get_torch_device()
    results: dict[str, object] = {
        "budget_gib": args.budget_gib,
        "budget_bytes": budget_bytes,
        "gpu_uuid": gpu_uuid,
        "aimdo_initialized": bool(aimdo_ok),
        "torch_version": torch.__version__,
        "dit_variant": args.dit_variant,
        "use_lora": args.use_lora,
        "steps": args.steps,
        "stages": {},
    }

    # Dimensions: 0.4 MP 16:9 -> 832x480, 2.0s @ 24fps -> 56 frames (17 video latents, 93 audio latents)
    width, height, frames = 832, 480, 56
    vid_t = 2 + ((frames - 5) // 17) * 5  # 17
    aud_t = round(frames / 24 * 40)       # 93
    lat_h, lat_w = height // 16, width // 16  # 30, 52

    try:
        with torch.inference_mode():
            # Stage 1: Qwen3-VL-32B Text Encode
            mon.reset_stage()
            t0 = time.perf_counter()
            clip = sd.load_clip(ckpt_paths=[str(CLIP_INT8)], clip_type=sd.CLIPType.MINIMAX)
            tokens = clip.tokenize(OFFICIAL_PROMPT)
            cond = clip.encode_from_tokens_scheduled(tokens)
            torch.cuda.synchronize()
            t_clip = time.perf_counter() - t0
            _, clip_vram = mon.read_stage_peak()
            results["stages"]["text_encode"] = {
                "wall_s": round(t_clip, 4),
                "peak_nvml_delta_mib": round(clip_vram / (1024 ** 2), 2),
                "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
            }

            if args.save_goldens:
                tok_ids = torch.tensor([t[0] for t in tokens["qwen3vl_32b"][0] if isinstance(t[0], int)], dtype=torch.int64)
                tags = cond[0][1]["minimax_token_tags"].cpu().contiguous()
                qwen_h = cond[0][0].cpu().contiguous()

            del clip
            mm.unload_all_models()
            mm.soft_empty_cache(True)
            torch.cuda.reset_peak_memory_stats()

            # Stage 2: MiniMax H3 DiT Sampling
            mon.reset_stage()
            t0 = time.perf_counter()
            dit_path = DIT_FULL_INT8 if args.dit_variant == "full_int8" else DIT_PRUNED_INT8
            model = sd.load_diffusion_model(str(dit_path))
            if args.use_lora:
                lora_sd = utils.load_torch_file(str(LORA_8STEP), safe_load=True)
                model, _ = sd.load_lora_for_models(model, None, lora_sd, 1.0, 0.0)
                del lora_sd
            t_load_dit = time.perf_counter() - t0

            gen_v = torch.Generator(device="cpu").manual_seed(1064)
            gen_a = torch.Generator(device="cpu").manual_seed(1065)
            noise_v = torch.randn((1, 24, vid_t, lat_h, lat_w), generator=gen_v, dtype=torch.float32)
            noise_a = torch.randn((1, 32, 2, aud_t), generator=gen_a, dtype=torch.float32)
            zeros_v = torch.zeros_like(noise_v)
            zeros_a = torch.zeros_like(noise_a)

            latent_in = nested_tensor.NestedTensor([zeros_v, zeros_a])
            noise_in = nested_tensor.NestedTensor([noise_v, noise_a])

            model_sampling = model.get_model_object("model_sampling")
            sigmas = samplers.simple_scheduler(model_sampling, args.steps)
            sampler = samplers.ksampler("res_multistep")
            guider = samplers.CFGGuider(model)
            guider.set_conds(cond, [])
            guider.set_cfg(1.0)

            step_times: list[float] = []
            step_last = [0.0]
            step0_captured: dict[str, torch.Tensor] = {}

            def cb(step: int, denoised: object, x: object, total_steps: int) -> None:
                torch.cuda.synchronize()
                now = time.perf_counter()
                step_times.append(now - step_last[0])
                if step == 0 and args.save_goldens:
                    if hasattr(denoised, "unbind"):
                        dv, da = denoised.unbind()
                    else:
                        dv, da = utils.unpack_latents(denoised, [(1, 24, vid_t, lat_h, lat_w), (1, 32, 2, aud_t)])
                    step0_captured["step0_denoised_video"] = dv.detach().cpu().float().contiguous()
                    step0_captured["step0_denoised_audio"] = da.detach().cpu().float().contiguous()
                step_last[0] = time.perf_counter()

            torch.cuda.synchronize()
            t_samp0 = time.perf_counter()
            step_last[0] = t_samp0
            out_latent = guider.sample(
                noise_in,
                latent_in,
                sampler,
                sigmas,
                denoise_mask=None,
                callback=cb,
                disable_pbar=True,
                seed=1064,
            )
            torch.cuda.synchronize()
            t_samp = time.perf_counter() - t_samp0
            _, dit_vram = mon.read_stage_peak()

            out_v, out_a = out_latent.unbind()
            out_v_cpu = out_v.detach().cpu().float().contiguous()
            out_a_cpu = out_a.detach().cpu().float().contiguous()

            warm_steps = step_times[1:] if len(step_times) > 1 else step_times
            results["stages"]["dit_sample"] = {
                "load_s": round(t_load_dit, 4),
                "sample_wall_s": round(t_samp, 4),
                "step0_s": round(step_times[0], 4) if step_times else None,
                "warm_step_mean_s": round(sum(warm_steps) / len(warm_steps), 4) if warm_steps else None,
                "step_times_s": [round(x, 4) for x in step_times],
                "peak_nvml_delta_mib": round(dit_vram / (1024 ** 2), 2),
                "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
            }

            del guider, model, out_latent, out_v, out_a
            mm.unload_all_models()
            mm.soft_empty_cache(True)
            torch.cuda.reset_peak_memory_stats()

            # Stage 3: Video VAE Decode
            mon.reset_stage()
            t0 = time.perf_counter()
            vae_path = VIDEO_VAE_FP16 if args.vae_variant == "fp16" else VIDEO_VAE_INT8
            v_vae = sd.VAE(sd=utils.load_torch_file(str(vae_path), safe_load=True))
            frames_out = v_vae.decode(out_v_cpu)
            torch.cuda.synchronize()
            t_vvae = time.perf_counter() - t0
            _, vvae_vram = mon.read_stage_peak()
            results["stages"]["video_vae_decode"] = {
                "wall_s": round(t_vvae, 4),
                "output_shape": list(frames_out.shape),
                "peak_nvml_delta_mib": round(vvae_vram / (1024 ** 2), 2),
                "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
            }
            frames_cpu = frames_out.detach().cpu().float().contiguous()
            del v_vae, frames_out
            mm.unload_all_models()
            mm.soft_empty_cache(True)
            torch.cuda.reset_peak_memory_stats()

            # Stage 4: Audio VAE Decode
            mon.reset_stage()
            t0 = time.perf_counter()
            a_vae = sd.VAE(sd=utils.load_torch_file(str(AUDIO_VAE_FP32), safe_load=True))
            audio_out = a_vae.decode(out_a_cpu)
            torch.cuda.synchronize()
            t_avae = time.perf_counter() - t0
            _, avae_vram = mon.read_stage_peak()
            results["stages"]["audio_vae_decode"] = {
                "wall_s": round(t_avae, 4),
                "output_shape": list(audio_out.shape),
                "peak_nvml_delta_mib": round(avae_vram / (1024 ** 2), 2),
                "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
            }
            audio_cpu = audio_out.detach().cpu().float().contiguous()
            del a_vae, audio_out

            overall_delta = mon.stop()
            total_wall = t_clip + t_load_dit + t_samp + t_vvae + t_avae
            results["status"] = "ok"
            results["total_wall_s"] = round(total_wall, 4)
            results["overall_peak_nvml_delta_mib"] = round(overall_delta / (1024 ** 2), 2)

            if args.save_goldens:
                golden_dir = Path(args.save_goldens)
                golden_dir.mkdir(parents=True, exist_ok=True)
                save_file(
                    {
                        "token_ids": tok_ids,
                        "token_tags": tags,
                        "qwen_hidden_states": qwen_h,
                        "noise_video": noise_v,
                        "noise_audio": noise_a,
                        "sigmas": sigmas.cpu().contiguous(),
                        **step0_captured,
                        "final_video_latent": out_v_cpu,
                        "final_audio_latent": out_a_cpu,
                        "decoded_video_frames": frames_cpu,
                        "decoded_audio_waveform": audio_cpu,
                    },
                    str(golden_dir / f"goldens_{args.dit_variant}_lora{int(args.use_lora)}_{args.vae_variant}.safetensors"),
                )
    except Exception as exc:
        overall_delta = mon.stop()
        results["status"] = "oom_or_error"
        results["error"] = f"{type(exc).__name__}: {exc}"
        results["overall_peak_nvml_delta_mib"] = round(overall_delta / (1024 ** 2), 2)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--budget-gib", type=float, default=96.0)
    p.add_argument("--dit-variant", choices=["pruned_int8", "full_int8"], default="pruned_int8")
    p.add_argument("--vae-variant", choices=["int8", "fp16"], default="fp16")
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--save-goldens", type=str, default="")
    p.add_argument("--out-json", type=str, required=False, default="")
    args = p.parse_args()

    if args.worker:
        return run_worker(args)

    # Orchestrate clean per-budget subprocesses on the already-claimed GPU
    out_dir = LANE / "benches/baseline_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []

    # 1. Golden + 96 GiB -> 8 GiB sweep on Official 8-step LoRA + FP16 4.9GB Video VAE
    for budget in [96.0, 48.0, 24.0, 16.0, 12.0, 8.0]:
        out_json = out_dir / f"pruned_int8_lora8_fp16vae_{int(budget)}gib.json"
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--budget-gib",
            str(budget),
            "--dit-variant",
            "pruned_int8",
            "--vae-variant",
            "fp16",
            "--use-lora",
            "--steps",
            "8",
            "--out-json",
            str(out_json),
        ]
        if budget == 96.0:
            cmd.extend(["--save-goldens", str(LANE / "ref-goldens")])
        print(f"=== Running baseline pruned_int8 + 8step LoRA + FP16 VAE @ {budget} GiB ===", flush=True)
        subprocess.run(cmd, check=False)
        if out_json.exists():
            summary.append(json.loads(out_json.read_text()))

    # 2. Unpruned 32 GiB INT8 DiT sweep @ 96 GiB, 24 GiB, 12 GiB, 8 GiB (4 steps, no LoRA, save golden at 96 GiB)
    for budget in [96.0, 24.0, 12.0, 8.0]:
        out_json = out_dir / f"full_int8_nolora_fp16vae_{int(budget)}gib.json"
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            "--budget-gib",
            str(budget),
            "--dit-variant",
            "full_int8",
            "--vae-variant",
            "fp16",
            "--steps",
            "4",
            "--out-json",
            str(out_json),
        ]
        if budget == 96.0:
            cmd.extend(["--save-goldens", str(LANE / "ref-goldens")])
        print(f"=== Running baseline full_int8 (32GB) @ {budget} GiB ===", flush=True)
        subprocess.run(cmd, check=False)
        if out_json.exists():
            summary.append(json.loads(out_json.read_text()))

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("=== ALL BASELINE RUNS COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
