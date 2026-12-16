#!/usr/bin/env python3
"""FP32 reference for Stable Diffusion 1.5, computed with ComfyUI's model code in PyTorch.

Reads a `.safetensors` checkpoint, builds the CLIP-L text model, the UNet and the VAE decoder
from ComfyUI's module definitions with every weight and activation in FP32, and writes what
the CPU gate compares the runtime against:

  <out>.json           shapes, token ids, timesteps and sigmas
  <out>.ids.u32        two rows of 77 token ids: the empty prompt, then the prompt
  <out>.clip.f32       CLIP-L last hidden state after the final norm, [2, 77, 768]
  <out>.latent.f32     the starting latent, [1, 4, h, w]
  <out>.eps.f32        the UNet's output for the first step, [2, 4, h, w]
  <out>.decode_in.f32  the latent after all steps divided by the VAE scale, [1, 4, h, w]
  <out>.image.f32      the VAE decoder's output for it, [1, 3, 8h, 8w]

The sampler is the one `dinkster-cli bench-models --only prompt_to_pixels` runs: Euler over
four sigmas with classifier-free guidance 7.5, the unconditional row first. Nothing here
comes from dinkster-runtime.

usage: sd15_fp32_reference.py --comfy-dir <ComfyUI> --ckpt <sd15.safetensors> --out <prefix>
"""

import argparse
import json
import sys

import numpy as np
import torch

SIGMAS = [14.6146, 6.4745, 2.6875, 0.8442, 0.0]
TIMESTEPS = [999.0, 749.0, 499.0, 249.0]
CFG = 7.5
PROMPT = "A cinematic wide shot of an astronaut walking through a glowing neon forest at night."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=512, help="image height and width in pixels")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    sys.argv = sys.argv[:1]
    sys.path.insert(0, args.comfy_dir)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    import comfy.clip_model
    import comfy.model_detection
    import comfy.ops
    import comfy.sd1_clip
    import comfy.utils
    from comfy.ldm.models.autoencoder import AutoencoderKL
    from comfy.ldm.modules.diffusionmodules.openaimodel import UNetModel

    dev = torch.device(args.device)
    ops = comfy.ops.disable_weight_init
    sd = comfy.utils.load_torch_file(args.ckpt)

    def part(prefix):
        return {k[len(prefix):]: v.to(torch.float32) for k, v in sd.items() if k.startswith(prefix)}

    # Token ids from ComfyUI's CLIP-L tokenizer: start token, the prompt, end token, padded
    # with the end token to 77.
    tok = comfy.sd1_clip.SDTokenizer()
    rows = []
    for text in ("", PROMPT):
        chunk = tok.tokenize_with_weights(text)[0]
        rows.append([int(t[0]) for t in chunk])
    ids = torch.tensor(rows, dtype=torch.long, device=dev)
    assert ids.shape == (2, 77), ids.shape

    clip_cfg = {
        "num_hidden_layers": 12, "hidden_size": 768, "num_attention_heads": 12, "intermediate_size": 3072,
        "hidden_act": "quick_gelu", "max_position_embeddings": 77, "eos_token_id": 49407,
    }
    clip = comfy.clip_model.CLIPTextModel(clip_cfg, torch.float32, dev, ops)
    clip_sd = part("cond_stage_model.transformer.")
    clip_sd.pop("text_model.embeddings.position_ids", None)
    missing, unexpected = clip.load_state_dict(clip_sd, strict=False)
    assert not [k for k in missing if k != "text_projection.weight"], missing
    assert not unexpected, unexpected
    clip.to(dev).eval()

    unet_cfg = dict(comfy.model_detection.model_config_from_unet(sd, "model.diffusion_model.").unet_config)
    unet_cfg.pop("dtype", None)
    unet = UNetModel(**unet_cfg, device=dev, dtype=torch.float32, operations=ops)
    unet.load_state_dict(part("model.diffusion_model."), strict=True)
    unet.to(dev).eval()

    dd = {
        "double_z": True, "z_channels": 4, "resolution": 256, "in_channels": 3, "out_ch": 3, "ch": 128,
        "ch_mult": [1, 2, 4, 4], "num_res_blocks": 2, "attn_resolutions": [], "dropout": 0.0,
    }
    vae = AutoencoderKL(ddconfig=dd, embed_dim=4)
    vae.load_state_dict({k: v for k, v in part("first_stage_model.").items() if not k.startswith("loss.")}, strict=False)
    vae.to(dev, torch.float32).eval()

    lat_hw = args.size // 8
    n = 4 * lat_hw * lat_hw
    i = np.arange(n, dtype=np.uint64)
    lat0 = (((i * np.uint64(2654435761)) % np.uint64(10000)).astype(np.float32) / np.float32(5000.0)
            - np.float32(1.0)) * np.float32(SIGMAS[0])
    lat = torch.from_numpy(lat0).reshape(1, 4, lat_hw, lat_hw).to(dev)

    with torch.no_grad():
        ctx = clip(input_tokens=ids, dtype=torch.float32)[0]
        eps_first = None
        for step in range(4):
            s_cur, s_next = SIGMAS[step], SIGMAS[step + 1]
            x = (lat * (1.0 / (s_cur * s_cur + 1.0) ** 0.5)).expand(2, -1, -1, -1).contiguous()
            t = torch.full((2,), TIMESTEPS[step], device=dev, dtype=torch.float32)
            eps = unet(x, t, context=ctx)
            if eps_first is None:
                eps_first = eps.clone()
            d = eps[0:1] + CFG * (eps[1:2] - eps[0:1])
            lat = lat + (s_next - s_cur) * d
        decode_in = lat / 0.18215
        image = vae.decode(decode_in)

    def write(name, t, dtype=np.float32):
        a = t.detach().cpu().numpy().astype(dtype) if isinstance(t, torch.Tensor) else np.asarray(t, dtype)
        a.tofile(f"{args.out}.{name}")
        return list(a.shape)

    meta = {
        "checkpoint": args.ckpt,
        "prompt": PROMPT,
        "sigmas": SIGMAS,
        "timesteps": TIMESTEPS,
        "cfg": CFG,
        "latent_hw": lat_hw,
        "device": str(dev),
        "torch": torch.__version__,
        "ids": write("ids.u32", ids, np.uint32),
        "clip": write("clip.f32", ctx),
        "latent": write("latent.f32", lat0.reshape(1, 4, lat_hw, lat_hw)),
        "eps": write("eps.f32", eps_first),
        "decode_in": write("decode_in.f32", decode_in),
        "image": write("image.f32", image),
    }
    for k in ("clip", "eps", "image"):
        assert np.isfinite(np.fromfile(f"{args.out}.{k}.f32", np.float32)).all(), k
    with open(f"{args.out}.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
