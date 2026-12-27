"""Stock CK counterpart to the managed Create Video and Save Video graph."""

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import av
import torch
from safetensors.torch import load_file


@torch.inference_mode()
def main():
    tag, policy, *cases = sys.argv[1:]
    del sys.argv[1:]
    assert policy == "ck" and torch.cuda.device_count() == 1
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from h3_video_replay import setup_comfy

    setup_comfy()
    import comfy.ldm.minimax.model as h3
    import comfy.sample
    import comfy.sd
    import folder_paths
    from comfy.ldm.minimax import vae
    from comfy.nested_tensor import NestedTensor
    from comfy_extras.nodes_audio import vae_decode_audio
    from comfy_extras.nodes_video import CreateVideo, SaveVideo

    out = Path(tag).resolve()
    out.mkdir()
    folder_paths.set_output_directory(str(out))
    torch.set_num_threads(8)
    ck, te, vv, audio_path, lora = [
        str(Path(row.split()[1]).resolve())
        for row in Path("models.sha256").read_text().splitlines()
    ]
    torch.cuda.synchronize()
    ready = time.time_ns()
    setup = time.perf_counter()
    clip = comfy.sd.load_clip(ckpt_paths=[te], clip_type=comfy.sd.CLIPType.MINIMAX)
    after_clip = time.perf_counter()
    video, audio = [
        comfy.sd.VAE(sd=comfy.utils.load_torch_file(path)) for path in (vv, audio_path)
    ]
    after_vae = time.perf_counter()
    p = comfy.sd.load_diffusion_model(ck)
    after_dit = time.perf_counter()
    p, _ = comfy.sd.load_lora_for_models(p, None, load_file(lora), 1.0, 0.0)
    after_lora = time.perf_counter()
    assert (
        p.is_dynamic()
        and len(p.patches) == 208
        and p.model.model_sampling.audio_scale == 4
    )
    print(h3.optimized_attention, video.vae_dtype, audio.vae_dtype)
    capture = os.getenv("H3_CAPTURE")
    if capture:
        original = comfy.quant_ops.ck.int8_attention
        fallback = vae.optimized_attention
        dispatch = Counter()

        def record(q, *args, **kwargs):
            dispatch[f"ck {q.dtype} {tuple(q.shape)}"] += 1
            return original(q, *args, **kwargs)

        def other(*args, **kwargs):
            dispatch["optimized"] += 1
            return fallback(*args, **kwargs)

    for index, i in enumerate(map(int, cases)):
        if index:
            ready = time.time_ns()
            setup = time.perf_counter()
        sigmas = load_file(f"controls/req{i}.safetensors")["sigmas"]
        torch.cuda.synchronize()
        start = time.perf_counter()
        tokens = clip.tokenize(Path(f"prompt{i}.txt").read_text())
        tokenized = time.perf_counter()
        c = clip.encode_from_tokens(tokens)[0]
        del tokens
        encoded = time.perf_counter()
        seed = 41 + max(i, 1)
        gen = torch.Generator().manual_seed(seed)
        z = [
            torch.randn(shape, generator=gen)[None]
            for shape in ((24, 22, 82, 46), (32, 2, 122))
        ]
        noise = time.perf_counter()
        torch.cuda.synchronize()
        sample = time.perf_counter()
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
            seed=seed,
            disable_pbar=True,
            sigmas=sigmas,
        )
        torch.cuda.synchronize()
        decode = time.perf_counter()
        x, y = result.unbind()
        if capture:
            dispatch.clear()
            comfy.quant_ops.ck.int8_attention = record
            vae.optimized_attention = other
            begin_ns = time.time_ns()
        pixels = video.decode(x).cpu()[0]
        torch.cuda.synchronize()
        sound = time.perf_counter()
        if capture:
            print("decode_utc_ns", i, begin_ns, time.time_ns())
            comfy.quant_ops.ck.int8_attention = original
            vae.optimized_attention = fallback
            print("decoder", i, dict(dispatch))
            assert dispatch.total() and not dispatch["optimized"]
            for name, value in [("video", x), ("audio", y)]:
                raw = value.cpu().float().contiguous().numpy()
                print(name, i, hashlib.sha256(raw).hexdigest())
                with (Path(capture) / f"{i}-{name}.latent").open("xb") as f:
                    raw.tofile(f)
            with (Path(capture) / f"{i}.f32").open("xb") as f:
                pixels.float().contiguous().numpy().tofile(f)
        track = vae_decode_audio(audio, {"samples": y})
        torch.cuda.synchronize()
        export = time.perf_counter()
        assert track["sample_rate"] == 32000 and pixels.shape == (73, 1312, 736, 3)
        movie = CreateVideo.execute(pixels, 24.0, track)[0]
        SaveVideo.execute(movie, str(i), "mp4", {"codec": "h264"})
        end = time.perf_counter()
        (path,) = out.glob(f"{i}_*.mp4")
        with av.open(str(path)) as container:
            (vs,) = container.streams.video
            (au,) = container.streams.audio
            assert (vs.width, vs.height, vs.frames, au.channels, au.rate) == (
                736,
                1312,
                73,
                2,
                32000,
            )
            assert abs(float(vs.duration * vs.time_base) - 73 / 24) < 1e-5
        times = {
            "ready_ns": ready,
            "clip_load": 0 if index else after_clip - setup,
            "vae_load": 0 if index else after_vae - after_clip,
            "dit_load": 0 if index else after_dit - after_vae,
            "lora_load": 0 if index else after_lora - after_dit,
            "setup": start - setup,
            "tokenize": tokenized - start,
            "encode": encoded - start,
            "noise": noise - encoded,
            "drain": sample - noise,
            "through_save": end - setup,
            "text": sample - start,
            "sample": decode - sample,
            "video": sound - decode,
            "audio": export - sound,
            "save": end - export,
            "total": end - start,
        }
        print(i, times)
        (out / f"{i}.json").write_text(
            json.dumps({"times": times, "capture": bool(capture)})
        )


if __name__ == "__main__":
    main()
