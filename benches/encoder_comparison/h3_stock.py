"""Run stock ComfyUI's MiniMax-H3 text-to-video path for one prompt and several text
conditionings of it, on one CUDA device.

The steps are the ordinary workflow's: CLIPLoader (type minimax) and CLIP Text Encode,
UNETLoader and LoraLoaderModelOnly, an empty audio-video latent, noise from the seed
(`comfy.sample.prepare_noise`, what RandomNoise calls), a sample at CFG 1 (what
BasicGuider with SamplerCustomAdvanced computes), VAEDecode and VAEDecodeAudio.
ComfyUI is set up as its `main.py` sets it up with no arguments.

For each case of `--cases` the prompt is encoded here, and the sample is then repeated
with each `--cond name=dir`: the same prompt's conditioning from another encoder, read
from `dir/minimax-<case>-<prompt>-cond.f32`. Only the text rows differ between those
samples: the model, seed, sampler and decoders are the same.

Each sample writes its latents (float32), its frames (uint8) and its waveform (float32)
under `--out`, named `stock-<case>-<conditioning>`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", default=["qwen_511"])
    parser.add_argument("--prompt", type=int, default=3)
    parser.add_argument("--cond", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--repeat", action="store_true",
                        help="sample the first case's own conditioning a second time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--length", type=int, default=56, help="video frames")
    parser.add_argument(
        "--model", default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument(
        "--lora", default="loras/research-data3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
    parser.add_argument(
        "--encoder", default="text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    args = parser.parse_args()

    import comfy_aimdo.control as aimdo
    import torch
    from comfy.cli_args import args as comfy_args
    from comfy.cli_args import enables_dynamic_vram

    assert enables_dynamic_vram()
    aimdo.init(simple_vram_headroom=None, nvml_pressure=not comfy_args.disable_nvml_pressure)
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.sample
    import comfy.sd
    import comfy.utils

    assert aimdo.init_devices(
        (device.index, int(comfy_args.vram_headroom * 1024**3))
        for device in mm.get_all_torch_devices()
    )
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True
    assert torch.cuda.device_count() == 1, "Expected one visible CUDA device"
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent

    others = dict(item.split("=", 1) for item in args.cond)
    cases = json.loads(args.prompts.read_text())["minimax"]
    args.out.mkdir(parents=True, exist_ok=True)
    record: dict[str, object] = {
        "side": "stock",
        "comfyui": os.popen(f"git -C {Path(comfy.sd.__file__).parent.parent} rev-parse HEAD").read().strip(),
        "torch": torch.__version__,
        "device_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "settings": {key: getattr(args, key) for key in
                     ("seed", "steps", "width", "height", "length", "model", "lora", "encoder", "prompt")},
        "samples": {},
    }
    with torch.inference_mode():
        clip = comfy.sd.load_clip(ckpt_paths=[str(args.models / args.encoder)],
                                  clip_type=comfy.sd.CLIPType.MINIMAX)
        model = comfy.sd.load_diffusion_model(str(args.models / args.model))
        assert model.is_dynamic()
        lora, metadata = comfy.utils.load_torch_file(
            str(args.models / args.lora), safe_load=True, return_metadata=True)
        model, _ = comfy.sd.load_lora_for_models(model, None, lora, 1.0, 0, lora_metadata=metadata)
        record["inference_dtype"] = str(model.model.get_dtype_inference())
        video_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(
            str(args.models / "vae/minimax_h3_video_vae_fp16.safetensors")))
        audio_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(
            str(args.models / "vae/minimax_h3_audio_vae_fp32.safetensors")))
        record["audio_sample_rate"] = getattr(
            audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", 44100))

        def run(name: str, positive: list) -> None:
            latent, frames = _empty_av_latent(args.width, args.height, args.length)
            empty = latent["samples"]
            noise = comfy.sample.prepare_noise(empty, args.seed)
            began = time.perf_counter()
            out = comfy.sample.sample(
                model, noise, args.steps, 1.0, "res_multistep", "simple", positive, positive,
                empty, seed=args.seed, disable_pbar=True)
            sampled = time.perf_counter()
            video, audio = (x.float().cpu() for x in out.unbind())
            assert video.isfinite().all() and audio.isfinite().all()
            video.numpy().tofile(args.out / f"{name}-video.f32")
            audio.numpy().tofile(args.out / f"{name}-audio.f32")
            # VAEDecode, then VAEDecodeAudio (`vae_decode_audio` of comfy_extras/nodes_audio.py).
            images = video_vae.decode(out.unbind()[0])
            if len(images.shape) == 5:
                images = images.reshape(-1, *images.shape[-3:])
            wave = audio_vae.decode(out.unbind()[-1]).movedim(-1, 1)
            std = torch.std(wave, dim=[1, 2], keepdim=True) * 5.0
            std[std < 1.0] = 1.0
            wave = wave / std
            decoded = time.perf_counter()
            images, wave = images.float().cpu().numpy(), wave.float().cpu().numpy()
            assert np.isfinite(images).all() and np.isfinite(wave).all()
            np.save(args.out / f"{name}-frames.npy",
                    np.rint(images.clip(0, 1) * 255).astype(np.uint8))
            np.save(args.out / f"{name}-wave.npy", wave)
            record["samples"][name] = {
                "frames": frames, "video_latent": list(video.shape), "audio_latent": list(audio.shape),
                "images": list(images.shape), "wave": list(wave.shape),
                "images_out_of_range": float(((images < 0) | (images > 1)).mean()),
                "sample_seconds": sampled - began, "decode_seconds": decoded - sampled,
            }
            print(json.dumps({name: record["samples"][name]}), flush=True)

        for index, label in enumerate(args.cases):
            case = cases[label]
            tokens = clip.tokenize(case["prompts"][args.prompt])
            ((cond, extra),) = clip.encode_from_tokens_scheduled(tokens)
            rows = cond.float().cpu().numpy()
            kept = np.fromfile(
                others["saved-stock"] + f"/minimax-{label}-{args.prompt}-cond.f32", "f"
            ).reshape(rows.shape) if "saved-stock" in others else None
            print(json.dumps({
                "case": label, "rows": list(rows.shape), "extra": sorted(extra),
                "same_bytes_as_saved_stock": None if kept is None else bool(np.array_equal(rows, kept)),
            }), flush=True)
            run(f"stock-{label}-own", [[cond, extra]])
            if args.repeat and index == 0:
                run(f"stock-{label}-own-again", [[cond, extra]])
            for name, folder in others.items():
                if name == "saved-stock":
                    continue
                given = np.fromfile(f"{folder}/minimax-{label}-{args.prompt}-cond.f32", "f")
                given = torch.from_numpy(given.reshape(rows.shape).copy())
                run(f"stock-{label}-{name}", [[given, extra]])
    (args.out / "stock.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
