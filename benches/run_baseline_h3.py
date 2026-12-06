#!/usr/bin/env python3
"""Baseline MiniMax H3 benchmark & parity runner for latest dinkster-inference + comfy-aimdo + comfy-kitchen + dinkster-nodes."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
import types
from pathlib import Path

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
MODELS = Path("/home/kosin/Dinkster/Models")
DINKSTER_NODES_MODELS = Path(
    "/home/kosin/.gemini/antigravity-cli/brain/131b1e74-0a9b-45d4-996d-0c0e005abccd"
    "/scratch/repos/dinkster-nodes/packages/dinkster-nodes-models/src/dinkster_models"
)

CLIP_PATHS = {
    "int8": MODELS / "text_encoders/data--model-artifacts/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    "bf16": MODELS / "text_encoders/research-data3/qwen3vl_32b_minimax_h3_bf16.safetensors",
}
DIT_PATHS = {
    "pruned_int8": MODELS / "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "full_int8": MODELS / "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
    "pruned_bf16": MODELS / "diffusion_models/research-data3/minimax_h3_fl2va_pruned_bf16.safetensors",
    "full_bf16": MODELS / "diffusion_models/minimax_h3_fl2va_bf16.safetensors",
}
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


def _load_dinkster_nodes_modules():
    v1 = types.ModuleType("dinkster_api.v1")
    for name in ["CORE_BOOLEAN", "CORE_COMBO", "CORE_FLOAT", "CORE_INT", "CORE_STRING", "MODEL_TYPE"]:
        setattr(v1, name, name)

    class _Dummy:
        def __init__(self, *a, **kw):
            pass

        @classmethod
        def concrete(cls, *a, **kw):
            return cls()

        @classmethod
        def outputs(cls, **kw):
            return kw

    for name in [
        "ComboOption",
        "ComboWidget",
        "DynamicComboOption",
        "DynamicComboSpec",
        "InputSpec",
        "Node",
        "NodeSchema",
        "NumberWidget",
        "OutputSpec",
        "StringWidget",
        "TypeExpr",
    ]:
        setattr(v1, name, _Dummy)
    v1.initialize_inference_process = lambda: None
    v1.with_identity_replacement = lambda s, *a: s
    sys.modules["dinkster_api"] = types.ModuleType("dinkster_api")
    sys.modules["dinkster_api.v1"] = v1

    def _load(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    cache_mod = _load("dinkster_models.cache", DINKSTER_NODES_MODELS / "cache.py")
    sparse_mod = _load("dinkster_models.sparse_attention", DINKSTER_NODES_MODELS / "sparse_attention.py")
    return cache_mod, sparse_mod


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


def _deterministic_noise_from_golden(torch_mod, st_path: Path, key: str, shape: tuple[int, ...]):
    from safetensors.torch import load_file

    tensors = load_file(str(st_path), device="cpu")
    base = tensors[key].reshape(-1).float()
    numel = 1
    for d in shape:
        numel *= d
    if base.numel() == numel:
        return base.reshape(shape).contiguous()
    if base.numel() > numel:
        return base[:numel].reshape(shape).contiguous()
    chunks = []
    rem = numel
    cycle = 0
    while rem > 0:
        sign = 1.0 if (cycle % 2 == 0) else -1.0
        take = min(rem, base.numel())
        chunks.append(base[:take] * sign)
        rem -= take
        cycle += 1
    return torch_mod.cat(chunks, dim=0).reshape(shape).contiguous()


def run_worker(args: argparse.Namespace) -> int:
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not gpu_uuid.startswith("GPU-"):
        raise RuntimeError(f"Expected CUDA_VISIBLE_DEVICES=GPU-..., got {gpu_uuid!r}")

    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
    total_bytes = pynvml.nvmlDeviceGetMemoryInfo(handle).total

    budget_bytes = int(args.budget_gib * (1024**3))
    headroom_bytes = max(0, total_bytes - budget_bytes)

    import comfy_aimdo.control

    aimdo_ok = comfy_aimdo.control.init(
        simple_vram_headroom=headroom_bytes if headroom_bytes > 0 else None
    )

    import torch
    from safetensors.torch import save_file
    import dinkster_inference.cli_args as cli_args

    cli_args.args.dynamic_vram = True
    if args.attn_mode in ("ck_int8", "sol_ck_int8"):
        cli_args.args.use_ck_attention = True
    if headroom_bytes > 0:
        cli_args.args.reserve_vram = headroom_bytes / (1024**3)
        frac = min(1.0, max(0.05, budget_bytes / total_bytes))
        torch.cuda.set_per_process_memory_fraction(frac, 0)

    import dinkster_inference.model_management as mm
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd
    import dinkster_inference.utils as utils

    cache_mod, sparse_mod = _load_dinkster_nodes_modules()

    mon = NvmlMonitor(gpu_uuid)
    vid_t, lat_h, lat_w, aud_t = args.vid_t, args.lat_h, args.lat_w, args.aud_t

    results: dict[str, object] = {
        "engine": "dinkster-inference",
        "budget_gib": args.budget_gib,
        "budget_bytes": budget_bytes,
        "gpu_uuid": gpu_uuid,
        "aimdo_initialized": bool(aimdo_ok),
        "torch_version": torch.__version__,
        "clip_variant": args.clip_variant,
        "dit_variant": args.dit_variant,
        "vae_variant": args.vae_variant,
        "use_lora": args.use_lora,
        "steps": args.steps,
        "attn_mode": args.attn_mode,
        "cache_mode": args.cache_mode,
        "latent_shape": [vid_t, lat_h, lat_w, aud_t],
        "stages": {},
    }

    try:
        with torch.inference_mode():
            # Stage 1: Qwen3-VL-32B Text Encode
            mon.reset_stage()
            t0 = time.perf_counter()
            clip_path = CLIP_PATHS[args.clip_variant]
            clip = sd.load_clip(ckpt_paths=[str(clip_path)], clip_type=sd.CLIPType.MINIMAX)
            tokens = clip.tokenize(OFFICIAL_PROMPT)
            cond = clip.encode_from_tokens_scheduled(tokens)
            torch.cuda.synchronize()
            t_clip = time.perf_counter() - t0
            _, clip_vram = mon.read_stage_peak()
            results["stages"]["text_encode"] = {
                "wall_s": round(t_clip, 4),
                "peak_nvml_delta_mib": round(clip_vram / (1024**2), 2),
                "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            }

            if args.save_goldens:
                tok_ids = torch.tensor(
                    [t[0] for t in tokens["qwen3vl_32b"][0] if isinstance(t[0], int)],
                    dtype=torch.int64,
                )
                tags = cond[0][1]["minimax_token_tags"].cpu().contiguous()
                qwen_h = cond[0][0].cpu().contiguous()

            del clip
            mm.unload_all_models()
            mm.soft_empty_cache(True)
            torch.cuda.reset_peak_memory_stats()

            # Stage 2: MiniMax H3 DiT Sampling
            mon.reset_stage()
            t0 = time.perf_counter()
            dit_path = DIT_PATHS[args.dit_variant]
            model = sd.load_diffusion_model(str(dit_path))
            if args.use_lora:
                lora_sd = utils.load_torch_file(str(LORA_8STEP), safe_load=True)
                model, _ = sd.load_lora_for_models(model, None, lora_sd, 1.0, 0.0)
                del lora_sd

            # Apply `sol_attn` (`BlockSparseAttention`) if requested (stacks over `ck_int8` or `sdpa`!)
            if args.attn_mode in ("sol_sdpa", "sol_ck_int8"):
                model = sparse_mod.apply_block_sparse_attention(
                    model,
                    tau=args.sol_tau,
                    topk_ratio=args.sol_topk,
                    vsa=False,
                    start_percent=args.sol_start,
                    end_percent=args.sol_end,
                    min_tokens=1024,
                    dense_blocks=sparse_mod.parse_block_list(args.sol_dense_blocks),
                    sink_conditioning="exact_kv_and_rows",
                    extra_tokens=0,
                    verbose=False,
                )

            # Apply orthogonal `EasyCache` or `LazyCache` if requested!
            captured_cache_stats: dict[str, object] | None = None
            skipped_steps: list[int] = []
            current_step_ref = [0]

            if args.cache_mode in ("easy", "lazy"):
                node_cls = cache_mod.EasyCache if args.cache_mode == "easy" else cache_mod.LazyCache
                model = node_cls.execute(
                    model=model,
                    reuse_threshold=args.cache_threshold,
                    start_percent=args.cache_start,
                    end_percent=args.cache_end,
                    verbose=False,
                )["MODEL"]
                holder_proto = model.model_options["transformer_options"]["easycache"]
                orig_reset = holder_proto.__class__.reset

                def _hooked_reset(self_h):
                    nonlocal captured_cache_stats
                    sk = int(getattr(self_h, "total_steps_skipped", 0))
                    if sk > 0:
                        captured_cache_stats = {
                            "total_steps": args.steps,
                            "total_steps_skipped": sk,
                            "skipped_step_indices": list(skipped_steps),
                        }
                    return orig_reset(self_h)

                orig_apply = holder_proto.__class__.apply_cache_diff

                def _hooked_apply(self_h, *a, **kw):
                    prev_sk = int(getattr(self_h, "total_steps_skipped", 0))
                    res = orig_apply(self_h, *a, **kw)
                    if int(getattr(self_h, "total_steps_skipped", 0)) > prev_sk:
                        skipped_steps.append(current_step_ref[0])
                    return res

                holder_proto.__class__.reset = _hooked_reset
                holder_proto.__class__.apply_cache_diff = _hooked_apply

            t_load_dit = time.perf_counter() - t0

            if args.golden_noise_path:
                gnp = Path(args.golden_noise_path)
                noise_v = _deterministic_noise_from_golden(torch, gnp, "noise_video", (1, 24, vid_t, lat_h, lat_w))
                noise_a = _deterministic_noise_from_golden(torch, gnp, "noise_audio", (1, 32, 2, aud_t))
            else:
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
                current_step_ref[0] = step + 1
                if step == 0 and args.save_goldens:
                    if hasattr(denoised, "unbind"):
                        dv, da = denoised.unbind()
                    else:
                        dv, da = utils.unpack_latents(
                            denoised, [(1, 24, vid_t, lat_h, lat_w), (1, 32, 2, aud_t)]
                        )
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
            sk_set = set(skipped_steps)
            comp_warm = [t for idx, t in enumerate(step_times) if idx > 0 and idx not in sk_set]
            results["stages"]["dit_sample"] = {
                "load_s": round(t_load_dit, 4),
                "sample_wall_s": round(t_samp, 4),
                "step0_s": round(step_times[0], 4) if step_times else None,
                "warm_step_mean_s": round(sum(warm_steps) / len(warm_steps), 4) if warm_steps else None,
                "computed_warm_step_mean_s": round(sum(comp_warm) / len(comp_warm), 4) if comp_warm else None,
                "step_times_s": [round(x, 4) for x in step_times],
                "cache_stats": captured_cache_stats,
                "peak_nvml_delta_mib": round(dit_vram / (1024**2), 2),
                "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            }

            del guider, model, out_latent, out_v, out_a
            mm.unload_all_models()
            mm.soft_empty_cache(True)
            torch.cuda.reset_peak_memory_stats()

            t_vvae = 0.0
            t_avae = 0.0
            frames_cpu = None
            audio_cpu = None

            if not args.skip_vae:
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
                    "peak_nvml_delta_mib": round(vvae_vram / (1024**2), 2),
                    "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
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
                    "peak_nvml_delta_mib": round(avae_vram / (1024**2), 2),
                    "torch_max_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
                }
                audio_cpu = audio_out.detach().cpu().float().contiguous()
                del a_vae, audio_out

            overall_delta = mon.stop()
            total_wall = t_clip + t_load_dit + t_samp + t_vvae + t_avae
            results["status"] = "ok"
            results["total_wall_s"] = round(total_wall, 4)
            results["overall_peak_nvml_delta_mib"] = round(overall_delta / (1024**2), 2)

            if args.dump_raw_dir:
                dd = Path(args.dump_raw_dir)
                dd.mkdir(parents=True, exist_ok=True)
                (dd / "py_final_vlat.f32").write_bytes(out_v_cpu.numpy().tobytes())
                (dd / "py_final_alat.f32").write_bytes(out_a_cpu.numpy().tobytes())
                if frames_cpu is not None and audio_cpu is not None:
                    (dd / "py_e2e_frames.f32").write_bytes(frames_cpu.numpy().tobytes())
                    (dd / "py_e2e_audio.f32").write_bytes(audio_cpu.numpy().tobytes())
                    (dd / "shapes.json").write_text(
                        json.dumps(
                            {
                                "video_shape": list(frames_cpu.shape),
                                "audio_shape": list(audio_cpu.shape),
                            },
                            indent=2,
                        )
                        + "\n"
                    )

            if args.save_goldens and frames_cpu is not None and audio_cpu is not None:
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
                    str(
                        golden_dir
                        / f"goldens_{args.dit_variant}_lora{int(args.use_lora)}_{args.vae_variant}.safetensors"
                    ),
                )
    except Exception as exc:
        import traceback

        overall_delta = mon.stop()
        results["status"] = "oom_or_error"
        results["error"] = f"{type(exc).__name__}: {exc}"
        results["traceback"] = traceback.format_exc()
        results["overall_peak_nvml_delta_mib"] = round(overall_delta / (1024**2), 2)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--budget-gib", type=float, default=96.0)
    p.add_argument("--clip-variant", choices=["int8", "bf16"], default="int8")
    p.add_argument(
        "--dit-variant",
        choices=["pruned_int8", "full_int8", "pruned_bf16", "full_bf16"],
        default="pruned_int8",
    )
    p.add_argument("--vae-variant", choices=["int8", "fp16"], default="fp16")
    p.add_argument("--use-lora", action="store_true")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--vid-t", type=int, default=17)
    p.add_argument("--lat-h", type=int, default=30)
    p.add_argument("--lat-w", type=int, default=52)
    p.add_argument("--aud-t", type=int, default=93)
    p.add_argument(
        "--attn-mode",
        choices=["sdpa", "ck_int8", "sol_sdpa", "sol_ck_int8"],
        default="sdpa",
    )
    p.add_argument("--sol-tau", type=float, default=1.0)
    p.add_argument("--sol-topk", type=float, default=0.0)
    p.add_argument("--sol-dense-blocks", type=str, default="0,1")
    p.add_argument("--sol-start", type=float, default=0.0)
    p.add_argument("--sol-end", type=float, default=1.0)
    p.add_argument("--cache-mode", choices=["none", "easy", "lazy"], default="none")
    p.add_argument("--cache-threshold", type=float, default=0.20)
    p.add_argument("--cache-start", type=float, default=0.15)
    p.add_argument("--cache-end", type=float, default=0.95)
    p.add_argument("--golden-noise-path", type=str, default="")
    p.add_argument("--dump-raw-dir", type=str, default="")
    p.add_argument("--skip-vae", action="store_true")
    p.add_argument("--save-goldens", type=str, default="")
    p.add_argument("--out-json", type=str, required=True)
    args = p.parse_args()
    return run_worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
