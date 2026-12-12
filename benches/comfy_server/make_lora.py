#!/usr/bin/env python3
"""Writes a random LoRA for a diffusion model checkpoint, for fidelity rows that need one.

Every two-dimensional weight whose name matches `--match` gets a rank `--rank` pair. The
update `up @ down` has `--relative` times the root mean square of the weight it is added
to, so strength 1.0 changes the output visibly and the same file suits any model. The
random generator is seeded, so the file is the same on every machine.

usage: make_lora.py <full-precision checkpoint> <out.safetensors> [--match REGEX] [--rank N] [--relative X]
"""
import argparse
import re

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--match", default=r"^blocks\.\d+\.(attn\.(qkv_proj|out_proj)|mlp\.fc[12])\.weight$")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--relative", type=float, default=0.1)
    args = ap.parse_args()

    gen = torch.Generator().manual_seed(1064)
    tensors = {}
    with safe_open(args.checkpoint, framework="pt") as f:
        names = sorted(k for k in f.keys() if re.search(args.match, k))
        for name in names:
            weight = f.get_tensor(name)
            if weight.ndim != 2:
                continue
            out_features, in_features = weight.shape
            rms = weight.float().pow(2).mean().sqrt().item()
            # Entries of `up @ down` have variance rank * var(up) * var(down).
            down = torch.randn(args.rank, in_features, generator=gen) / in_features**0.5
            up = torch.randn(out_features, args.rank, generator=gen) * (args.relative * rms * (in_features / args.rank) ** 0.5)
            base = "diffusion_model." + name[: -len(".weight")]
            tensors[base + ".lora_down.weight"] = down.half()
            tensors[base + ".lora_up.weight"] = up.half()
            tensors[base + ".alpha"] = torch.tensor(float(args.rank))
    if not tensors:
        raise SystemExit(f"no weight in {args.checkpoint} matches {args.match}")
    save_file(tensors, args.out)
    print(f"{len(tensors) // 3} layers, rank {args.rank}, written to {args.out}")


if __name__ == "__main__":
    main()
