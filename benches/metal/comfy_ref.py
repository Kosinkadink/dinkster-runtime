"""ComfyUI (PyTorch) reference for end-to-end sampling parity with dinkster-runtime.

Runs the stock ComfyUI CFGGuider + `euler` sampler on real text conditioning and writes, in model
(process_latent_in) space, everything `dinkster-cli serve` `diffusion_sample` needs to replay the
same run: the noised start state `x_init` (= model_sampling.noise_scaling of the seeded Comfy noise,
exactly what the sampler starts from), the per-lane conditioning tensors the diffusion model
actually received on the first step (`pos_*` / `neg_*`, captured through the model function
wrapper), the explicit sigma schedule, and the final latent. Per-step `x_step<i>` / `denoised_step<i>`
are stored too so a divergence can be localized to a step.

Outputs: <out-dir>/ref.safetensors and <out-dir>/ref_meta.json (and ref.png with --decode).
When --device mps is used the whole run holds an exclusive flock on ~/gpu-claims/gpu0.lock.
DK_COMFYUI names the ComfyUI checkout and DK_MODELS its models directory (checkpoints/,
diffusion_models/, text_encoders/, vae/). --repeat N samples N more times after the captured run
and records each run's seconds as `sample_s_runs`, for latency comparisons with dinkster.
"""
import argparse
import contextlib
import fcntl
import json
import math
import os
import subprocess
import sys
import threading
import time

GPU_LOCK = os.path.expanduser("~/gpu-claims/gpu0.lock")
COMFY = os.environ.get("DK_COMFYUI", "ComfyUI")
M = os.environ.get("DK_MODELS", "models")

# kind: "ckpt" = all-in-one checkpoint (model from it), "unet" = diffusion model only.
# dk_ckpt is the file dinkster-cli loads for the same diffusion model.
FAMILIES = {
    "zimage": dict(
        kind="unet", model=f"{M}/diffusion_models/z_image_turbo_bf16.safetensors",
        te=[f"{M}/text_encoders/qwen_3_4b.safetensors"], clip_type="LUMINA2", vae=f"{M}/vae/ae.safetensors",
        channels=16, width=512, height=512, cfg=1.0, guidance=None, scheduler="simple"),
    "flux": dict(
        kind="ckpt", model=f"{M}/checkpoints/flux1-dev-fp8.safetensors",
        te=[f"{M}/text_encoders/clip_l.safetensors", f"{M}/text_encoders/t5xxl_fp8_e4m3fn_scaled.safetensors"],
        clip_type="FLUX", vae=f"{M}/vae/ae.safetensors",
        channels=16, width=512, height=512, cfg=1.0, guidance=3.5, scheduler="simple"),
    "sd15": dict(
        kind="ckpt", model=f"{M}/checkpoints/v1-5-pruned-emaonly-fp16.safetensors", te=None, clip_type=None, vae=None,
        channels=4, width=512, height=512, cfg=7.0, guidance=None, scheduler="normal"),
    "sdxl": dict(
        kind="ckpt", model=f"{M}/checkpoints/sd_xl_base_1.0.safetensors", te=None, clip_type=None,
        vae=f"{M}/vae/sdxl_vae.safetensors",
        channels=4, width=1024, height=1024, cfg=7.0, guidance=None, scheduler="normal"),
    "wan": dict(
        kind="unet", model=f"{M}/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors",
        te=[f"{M}/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"], clip_type="WAN",
        vae=f"{M}/vae/wan_2.1_vae.safetensors",
        channels=16, width=832, height=480, frames=9, cfg=5.0, guidance=None, scheduler="simple"),
}

DEFAULT_PROMPT = "a photo of a red fox sitting in a snowy pine forest at sunrise, highly detailed"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", required=True, choices=sorted(FAMILIES))
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--precision", choices=["fp32", "native"], default="fp32",
                   help="fp32: diffusion model, text encoder and VAE in fp32; native: ComfyUI's default dtypes for the device")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cfg", type=float, default=None)
    p.add_argument("--guidance", type=float, default=None)
    p.add_argument("--scheduler", default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--frames", type=int, default=None, help="pixel frames for wan (latent T = (frames - 1) // 4 + 1)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--negative", default="")
    p.add_argument("--decode", action="store_true", help="also VAE-decode the reference latent to ref.png")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--repeat", type=int, default=0, help="timed samples after the captured run")
    return p.parse_args()


@contextlib.contextmanager
def gpu_claim(device):
    if device != "mps":
        yield
        return
    with open(GPU_LOCK, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def main():
    a = parse_args()
    fam = dict(FAMILIES[a.family])
    for k in ("cfg", "guidance", "scheduler", "width", "height", "frames"):
        v = getattr(a, k)
        if v is not None:
            fam[k] = v
    out_dir = a.out_dir
    os.makedirs(out_dir, exist_ok=True)

    comfy_argv = [sys.argv[0]]
    if a.device == "cpu":
        comfy_argv.append("--cpu")
    if a.precision == "fp32":
        comfy_argv += ["--fp32-unet", "--fp32-text-enc", "--fp32-vae"]
    sys.argv = comfy_argv
    sys.path.insert(0, COMFY)
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.cli_args  # noqa: F401
    import torch
    import safetensors.torch
    import comfy.model_management as mm
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import node_helpers

    with gpu_claim(a.device):
        t0 = time.time()
        if fam["kind"] == "ckpt":
            mp, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(
                fam["model"], output_vae=fam["vae"] is None, output_clip=fam["te"] is None)
        else:
            mp = comfy.sd.load_diffusion_model(fam["model"])
            clip, vae = None, None
        if fam["te"] is not None:
            clip = comfy.sd.load_clip(fam["te"], clip_type=getattr(comfy.sd.CLIPType, fam["clip_type"]))
        if fam["vae"] is not None:
            vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(fam["vae"]))
        load_s = time.time() - t0

        def encode(text):
            return clip.encode_from_tokens_scheduled(clip.tokenize(text))

        pos = encode(a.prompt)
        neg = encode(a.negative)
        if fam["guidance"] is not None:
            pos = node_helpers.conditioning_set_values(pos, {"guidance": fam["guidance"]})
            neg = node_helpers.conditioning_set_values(neg, {"guidance": fam["guidance"]})

        h8, w8 = fam["height"] // 8, fam["width"] // 8
        if a.family == "wan":
            lat_t = (fam["frames"] - 1) // 4 + 1
            latent = torch.zeros([1, fam["channels"], lat_t, h8, w8])
        else:
            latent = torch.zeros([1, fam["channels"], h8, w8])
        noise = comfy.sample.prepare_noise(latent, a.seed)

        ms = mp.get_model_object("model_sampling")
        sigmas = comfy.samplers.calculate_sigmas(ms, fam["scheduler"], a.steps).cpu().float()
        # Same rule as comfy.samplers.KSAMPLER.max_denoise.
        max_denoise = math.isclose(float(ms.sigma_max), float(sigmas[0]), rel_tol=1e-05) or float(sigmas[0]) > float(ms.sigma_max)
        x_init_expected = ms.noise_scaling(sigmas[0], noise.clone(), latent.clone(), max_denoise)

        captured = {}
        meta_conds = {}

        def wrapper(apply_model, args):
            c = args["c"]
            cu = args["cond_or_uncond"]
            sig = args["timestep"]
            if float(sig.flatten()[0]) == float(sigmas[0]):
                n = len(cu)
                for key, val in c.items():
                    if key == "transformer_options":
                        continue
                    for i, lane in enumerate(cu):
                        name = ("pos_" if lane == 0 else "neg_") + key
                        if torch.is_tensor(val):
                            per = val.shape[0] // n if val.shape[0] % n == 0 else val.shape[0]
                            part = val[i * per:(i + 1) * per] if per != val.shape[0] else val
                            captured[name] = part.detach().float().cpu().contiguous()
                        else:
                            meta_conds[name] = repr(val)
            return apply_model(args["input"], args["timestep"], **c)

        mp = mp.clone()
        mp.set_model_unet_function_wrapper(wrapper)
        guider = comfy.samplers.CFGGuider(mp)
        guider.set_conds(pos, neg)
        guider.set_cfg(fam["cfg"])

        steps_x = {}

        def cb(i, x0, x, total):
            steps_x[f"x_step{i}"] = x.detach().float().cpu().contiguous()
            steps_x[f"denoised_step{i}"] = x0.detach().float().cpu().contiguous()

        measure_mps = a.device == "mps" and a.repeat > 0
        if measure_mps:
            # Only the diffusion model stays resident while sampling is timed, as on the dinkster side.
            mm.unload_all_models()
            mm.soft_empty_cache()
        t1 = time.time()
        out = guider.sample(noise, latent, comfy.samplers.ksampler("euler"), sigmas,
                            callback=cb, seed=a.seed, disable_pbar=True)
        final_comfy = out.float().cpu()
        sample_s = time.time() - t1
        sample_s_runs = []
        mps_peak = {"driver": 0, "current": 0}
        stop = threading.Event()

        def poll_mps():
            while not stop.is_set():
                mps_peak["driver"] = max(mps_peak["driver"], torch.mps.driver_allocated_memory())
                mps_peak["current"] = max(mps_peak["current"], torch.mps.current_allocated_memory())
                stop.wait(0.01)

        poller = threading.Thread(target=poll_mps, daemon=True) if measure_mps else None
        if poller:
            poller.start()
        for _ in range(a.repeat):
            t2 = time.time()
            again = guider.sample(noise, latent, comfy.samplers.ksampler("euler"), sigmas, seed=a.seed,
                                  disable_pbar=True)
            again.float().cpu()
            sample_s_runs.append(round(time.time() - t2, 3))
        if poller:
            stop.set()
            poller.join()
        final_model = mp.model.process_latent_in(final_comfy.clone()).float().cpu()

        x_init = steps_x["x_step0"].clone()
        tensors = {
            "noise": noise.float().contiguous(),
            "x_init": x_init,
            "x_init_expected": x_init_expected.float().cpu().contiguous(),
            "sigmas": sigmas.contiguous(),
            "final_latent_model": final_model.contiguous(),
            "final_latent_comfy": final_comfy.contiguous(),
        }
        tensors.update(captured)
        tensors.update(steps_x)
        safetensors.torch.save_file(tensors, os.path.join(out_dir, "ref.safetensors"))

        if a.decode:
            img = vae.decode(final_comfy)
            img = img.reshape(-1, *img.shape[-3:])[0]
            from PIL import Image
            Image.fromarray((img.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(os.path.join(out_dir, "ref.png"))

    comfy_sha = subprocess.run(["git", "-C", COMFY, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {
        "family": a.family,
        "dk_ckpt": fam["model"],
        "text_encoders": fam["te"],
        "vae": fam["vae"],
        "comfyui_sha": comfy_sha,
        "torch": torch.__version__,
        "device": str(mm.get_torch_device()),
        "precision": a.precision,
        "diffusion_dtype": str(mp.model.get_dtype_inference()),
        "seed": a.seed,
        "steps": a.steps,
        "sampler": "euler",
        "scheduler": fam["scheduler"],
        "cfg": fam["cfg"],
        "guidance": fam["guidance"],
        "width": fam["width"],
        "height": fam["height"],
        "frames": fam.get("frames"),
        "prompt": a.prompt,
        "negative": a.negative,
        "max_denoise": bool(max_denoise),
        "x_init_vs_expected_max_abs": float((x_init - x_init_expected.float().cpu()).abs().max()),
        "sigmas": [float(s) for s in sigmas],
        "captured_cond_tensors": {k: list(v.shape) for k, v in captured.items()},
        "captured_cond_values": meta_conds,
        "load_s": round(load_s, 3),
        "sample_s": round(sample_s, 3),
        "sample_s_runs": sample_s_runs,
    }
    if measure_mps:
        # Peaks over the timed runs, polled every 10 ms: MTLDevice allocations of PyTorch's MPS
        # allocator (cached blocks included) and the bytes held by live tensors.
        meta["mps_peak_driver_allocated_bytes"] = mps_peak["driver"]
        meta["mps_peak_current_allocated_bytes"] = mps_peak["current"]
    with open(os.path.join(out_dir, "ref_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
