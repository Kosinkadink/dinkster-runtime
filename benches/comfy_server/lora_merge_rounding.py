#!/usr/bin/env python3
"""Measures how much of a LoRA survives being added to a checkpoint's 16-bit weights.

ComfyUI adds a LoRA to a weight in 16 bits and stores the sum in the weight's own type
(`ModelPatcher.patch_weight_to_device`, `LowVramPatch`). An update smaller than half the
spacing of the 16-bit values around a weight rounds away. An int8 weight is dequantized to
16 bits, the LoRA added, and the sum requantized to int8 with a recalculated scale and
stochastic rounding (`resolve_cast_module_with_vbar` in `comfy/ops.py`), so the patched model
stays int8 size; this script measures the 16-bit rounding only. For each layer named, this adds
the LoRA's update `strength * alpha / rank * up @ down` to the checkpoint's weight in 32
bits, rounds the sum to the checkpoint's type, and compares what the weight actually moved
by with the update: the share of entries that moved, the ratio of the norms, and the cosine
similarity, on the weights and on the outputs for random inputs.

usage: lora_merge_rounding.py <checkpoint> <lora> --layer blocks.7.attn.qkv_proj [--layer ...] --out receipt.json
"""
import argparse
import json

import torch
from safetensors import safe_open


def lora_factors(lora, base: str) -> tuple[torch.Tensor, torch.Tensor, float]:
    """`(up, down, alpha / rank)` of the pair on `base`, in either naming."""
    for up_name, down_name in ((".lora_B.weight", ".lora_A.weight"), (".lora_up.weight", ".lora_down.weight")):
        if base + up_name in lora.keys():
            up = lora.get_tensor(base + up_name).float()
            down = lora.get_tensor(base + down_name).float()
            rank = down.shape[0]
            alpha = lora.get_tensor(base + ".alpha").item() if base + ".alpha" in lora.keys() else float(rank)
            return up, down, alpha / rank
    raise SystemExit(f"the LoRA has no pair on {base}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("lora")
    ap.add_argument("--layer", action="append", required=True, help="layer name without `diffusion_model.` and `.weight`")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    gen = torch.Generator().manual_seed(1064)
    layers = {}
    with safe_open(args.checkpoint, framework="pt") as ckpt, safe_open(args.lora, framework="pt") as lora:
        names = list(ckpt.keys())
        for layer in args.layer:
            key = next(n for n in names if n.endswith(layer + ".weight"))
            stored = ckpt.get_tensor(key)
            weight = stored.float()
            up, down, scale = lora_factors(lora, "diffusion_model." + layer)
            update = (up @ down) * (scale * args.strength)
            moved = (weight + update).to(stored.dtype).float() - weight
            x = torch.randn(64, weight.shape[1], generator=gen)
            y_update, y_moved = x @ update.T, x @ moved.T
            cos = torch.nn.functional.cosine_similarity
            layers[layer] = {
                "weight_dtype": str(stored.dtype),
                "weight_rms": weight.pow(2).mean().sqrt().item(),
                "update_rms": update.pow(2).mean().sqrt().item(),
                "update_largest": update.abs().max().item(),
                "share_of_entries_that_moved": (moved != 0).float().mean().item(),
                "norm_moved_over_norm_update": (moved.norm() / update.norm()).item(),
                "cosine_moved_and_update": cos(moved.flatten(), update.flatten(), dim=0).item(),
                "outputs_norm_ratio": (y_moved.norm() / y_update.norm()).item(),
                "outputs_cosine": cos(y_moved.flatten(), y_update.flatten(), dim=0).item(),
            }
            print(f"{layer}: {layers[layer]['share_of_entries_that_moved']:.4f} of entries moved, "
                  f"norm ratio {layers[layer]['norm_moved_over_norm_update']:.3f}, "
                  f"cosine {layers[layer]['cosine_moved_and_update']:.3f}")
    with open(args.out, "w") as f:
        json.dump({"checkpoint": args.checkpoint, "lora": args.lora, "strength": args.strength, "layers": layers}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
