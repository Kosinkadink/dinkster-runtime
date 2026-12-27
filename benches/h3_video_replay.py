"""Replay the SidePC H3 CK final latent. Run each arm in a fresh process.

Use the comparison lane as cwd (models.sha256, prompt1.txt, controls/req1.safetensors).
Run capture once, then comfy and native with the same latent. Only native needs
DINKSTER_FFI_LIB. The first decode warms code and host weights. --resident
keeps weights on device; otherwise every timed decode starts off device.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def setup_comfy():
    import comfy_aimdo.control as ctrl
    from comfy.cli_args import args, enables_dynamic_vram

    assert enables_dynamic_vram()
    args.use_ck_attention = True
    args.disable_metadata = True
    ctrl.init(simple_vram_headroom=None, nvml_pressure=not args.disable_nvml_pressure)
    import comfy.model_management as mm
    import comfy.sd
    import comfy_kitchen

    assert comfy_kitchen.int8_attention_is_available(mm.get_torch_device())
    assert ctrl.init_devices(
        (dev.index, int(args.vram_headroom * 1024**3))
        for dev in mm.get_all_torch_devices()
    )
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True
    print(comfy.sd.__file__, comfy_kitchen.__file__, flush=True)


def capture(path, ck, te, lora):
    import comfy.sample
    import comfy.sd
    from comfy.nested_tensor import NestedTensor

    if path.exists():
        raise FileExistsError(path)
    clip = comfy.sd.load_clip(ckpt_paths=[te], clip_type=comfy.sd.CLIPType.MINIMAX)
    p = comfy.sd.load_diffusion_model(ck)
    p, _ = comfy.sd.load_lora_for_models(p, None, load_file(lora), 1.0, 0.0)
    assert (
        p.is_dynamic()
        and len(p.patches) == 208
        and p.model.model_sampling.audio_scale == 4
    )
    c = clip.encode_from_tokens(clip.tokenize(Path("prompt1.txt").read_text()))[0]
    gen = torch.Generator().manual_seed(42)
    z = [
        torch.randn(shape, generator=gen)[None]
        for shape in ((24, 22, 82, 46), (32, 2, 122))
    ]
    result = comfy.sample.sample(
        p,
        NestedTensor(z),
        6,
        1.0,
        "euler",
        "simple",
        [[c[None], {}]],
        [[c[None], {}]],
        NestedTensor([torch.zeros_like(x) for x in z]),
        seed=42,
        disable_pbar=True,
        sigmas=load_file("controls/req1.safetensors")["sigmas"],
    )
    video, _ = result.unbind()
    save_file({"video": video.float().cpu().contiguous()}, path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["capture", "native", "comfy"])
    parser.add_argument("latent", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--resident", action="store_true")
    parser.add_argument(
        "--frames", type=Path, help="Save last F32 output outside timing"
    )
    opt = parser.parse_args()
    del sys.argv[1:]
    assert opt.runs > 0 and torch.cuda.device_count() == 1
    torch.set_num_threads(8)
    ck, te, vv, _, lora = [
        str(Path(row.split()[1]).resolve())
        for row in Path("models.sha256").read_text().splitlines()
    ]
    if opt.arm != "native":
        setup_comfy()
    if opt.arm == "capture":
        capture(opt.latent, ck, te, lora)
        return
    x = load_file(opt.latent)["video"]
    assert (
        x.shape == (1, 24, 22, 82, 46)
        and x.dtype == torch.float32
        and x.isfinite().all()
    )
    print(opt.arm, vv, hashlib.sha256(x.numpy()).hexdigest(), flush=True)
    native = opt.arm == "native"
    if native:
        from dinkster_runtime import patcher

        backend = patcher.DinksterBackend()
        decoder = patcher.DinksterMiniMaxVideoVaeDecoder(backend, vv)
        assert Path(decoder._lib._name).samefile(os.environ["DINKSTER_FFI_LIB"])
        print(patcher.__file__, decoder._lib._name, flush=True)

        def state():
            return {
                "parked": decoder.is_parked,
                "mapped": decoder.mapped_vmm_bytes,
                "peak_vmm": backend.peak_vmm_bytes,
            }
    else:
        import comfy.model_management as mm
        import comfy.sd

        decoder = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vv))
        print(decoder.vae_dtype, flush=True)

        def state():
            owner = decoder.patcher
            bar = getattr(owner.model, "dynamic_vbars", {}).get(owner.load_device)
            pages = sum(v & 1 for v in bar.get_residency()) if bar is not None else 0
            return {"loaded": owner.loaded_size(), "pages": pages}

    for i in range(opt.runs + 1):
        if i and not opt.resident:
            if native:
                decoder.park_to_host()
            else:
                mm.unload_all_models()
        before = state()
        if i and not opt.resident:
            assert before["parked"] if native else before["pages"] == 0, before
        torch.cuda.reset_peak_memory_stats()
        free = torch.cuda.mem_get_info()[0]
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        pixels = decoder.decode(x).cpu()
        torch.cuda.synchronize()
        elapsed = time.perf_counter_ns() - start
        after = state()
        assert pixels.shape == (1, 73, 1312, 736, 3) and pixels.dtype == torch.float32
        print(
            json.dumps(
                {
                    "run": i,
                    "start_ns": start,
                    "elapsed_ns": elapsed,
                    "before": before,
                    "after": after,
                    "free_before": free,
                    "free_after": torch.cuda.mem_get_info()[0],
                    "torch_peak": torch.cuda.max_memory_allocated(),
                }
            ),
            flush=True,
        )
        if i == opt.runs:
            for frame in pixels[0]:
                assert frame.isfinite().all()
            array = pixels.contiguous().numpy()
            print("pixels", hashlib.sha256(array).hexdigest(), flush=True)
            if opt.frames:
                with opt.frames.open("xb") as f:
                    array.tofile(f)
            del array, frame
        del pixels
    if native:
        decoder.close()
        backend.close()


if __name__ == "__main__":
    main()
