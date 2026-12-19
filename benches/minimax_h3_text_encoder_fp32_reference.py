#!/usr/bin/env python3
"""FP32 reference for the MiniMax-H3 text encoder, written out from its architecture in PyTorch.

Reads the encoder's `.safetensors` checkpoint one layer at a time, runs the token ids through
its Qwen3 decoder layers with every weight and activation in FP32, and writes what
`hybrid_stage_gate` compares the runtime's backends against:

  <out>.json         prompt ids, shapes
  <out>.hidden.f32   the hidden states after the last layer, without the final norm,
                     `[tokens, hidden_size]` little-endian FP32

Nothing here comes from dinkster-runtime: the forward pass is the published Qwen3 decoder
(RMSNorm, grouped-query causal attention with per-head query and key RMSNorm and split-half
rotary positions, SwiGLU). The checkpoint holds its weights in BF16; an encoder that also
keeps its hidden states in BF16 drifts from this reference with depth, whatever it runs on.
"""

import argparse
import json
import struct

import numpy as np
import torch


class Checkpoint:
    """Tensors of a `.safetensors` file, each read when asked for."""

    def __init__(self, path):
        self.file = open(path, "rb")
        (n,) = struct.unpack("<Q", self.file.read(8))
        self.header = json.loads(self.file.read(n))
        self.base = 8 + n

    def __contains__(self, name):
        return name in self.header

    def shape(self, name):
        return self.header[name]["shape"]

    def get(self, name, device, rows=None):
        meta = self.header[name]
        dtype = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}[meta["dtype"]]
        start, end = meta["data_offsets"]
        self.file.seek(self.base + start)
        t = torch.frombuffer(bytearray(self.file.read(end - start)), dtype=dtype).view(meta["shape"])
        if rows is not None:
            t = t[rows]
        return t.to(device, torch.float32)


def rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def forward(ckpt, prefix, ids, device, rope_theta, eps):
    h = ckpt.get(prefix + "embed_tokens.weight", device, rows=torch.tensor(ids))
    tokens = h.shape[0]
    head_dim = ckpt.shape(prefix + "layers.0.self_attn.q_norm.weight")[0]
    q_heads = ckpt.shape(prefix + "layers.0.self_attn.q_proj.weight")[0] // head_dim
    kv_heads = ckpt.shape(prefix + "layers.0.self_attn.k_proj.weight")[0] // head_dim
    inv_freq = 1.0 / rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.arange(tokens, dtype=torch.float64)[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], -1)
    cos, sin = angles.cos().to(device, torch.float32), angles.sin().to(device, torch.float32)

    def rope(x):
        x1, x2 = x[..., : head_dim // 2], x[..., head_dim // 2 :]
        return x * cos + torch.cat([-x2, x1], -1) * sin

    causal = torch.full((tokens, tokens), float("-inf"), device=device).triu(1)
    layer = 0
    while f"{prefix}layers.{layer}.self_attn.q_proj.weight" in ckpt:
        p = f"{prefix}layers.{layer}."

        def g(name):
            return ckpt.get(p + name, device)

        x = rms_norm(h, g("input_layernorm.weight"), eps)
        q = (x @ g("self_attn.q_proj.weight").T).view(tokens, q_heads, head_dim).transpose(0, 1)
        k = (x @ g("self_attn.k_proj.weight").T).view(tokens, kv_heads, head_dim).transpose(0, 1)
        v = (x @ g("self_attn.v_proj.weight").T).view(tokens, kv_heads, head_dim).transpose(0, 1)
        q = rope(rms_norm(q, g("self_attn.q_norm.weight"), eps))
        k = rope(rms_norm(k, g("self_attn.k_norm.weight"), eps))
        k = k.repeat_interleave(q_heads // kv_heads, 0)
        v = v.repeat_interleave(q_heads // kv_heads, 0)
        attn = torch.softmax(q @ k.transpose(-1, -2) / head_dim**0.5 + causal, -1) @ v
        attn = attn.transpose(0, 1).reshape(tokens, q_heads * head_dim)
        h = h + attn @ g("self_attn.o_proj.weight").T
        x = rms_norm(h, g("post_attention_layernorm.weight"), eps)
        gate = torch.nn.functional.silu(x @ g("mlp.gate_proj.weight").T)
        h = h + (gate * (x @ g("mlp.up_proj.weight").T)) @ g("mlp.down_proj.weight").T
        layer += 1
    return h, layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt-ids-json", required=True)
    ap.add_argument("--out", required=True, help="path prefix of the files written")
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--rope-theta",
        type=float,
        default=5_000_000.0,
        help="5e6 is Qwen3-VL's, which this encoder is; Qwen3's own is 1e6",
    )
    ap.add_argument("--rms-norm-eps", type=float, default=1e-6)
    args = ap.parse_args()

    ckpt = Checkpoint(args.ckpt)
    prefix = next(
        p
        for p in ("model.", "model.language_model.", "language_model.model.", "")
        if p + "embed_tokens.weight" in ckpt
    )
    ids = json.load(open(args.prompt_ids_json))
    with torch.no_grad():
        hidden, layers = forward(ckpt, prefix, ids, args.device, args.rope_theta, args.rms_norm_eps)
    hidden = hidden.cpu().numpy().astype("<f4")
    hidden.tofile(args.out + ".hidden.f32")
    json.dump(
        {
            "ckpt": args.ckpt,
            "dtype": "float32",
            "torch": torch.__version__,
            "num_layers": layers,
            "prompt_ids": ids,
            "hidden_size": int(hidden.shape[1]),
        },
        open(args.out + ".json", "w"),
        indent=1,
    )
    print(f"reference: {layers} layers, {hidden.shape[0]} tokens of {hidden.shape[1]}")


if __name__ == "__main__":
    main()
