#!/usr/bin/env python3
"""FP32 reference for a Qwen3 language model, written out from its architecture in PyTorch.

Reads a `.safetensors` checkpoint, or a llama.cpp `.gguf` whose quantized tensors are decoded
to FP32 by the `gguf` package, runs the prompt with every weight and activation in FP32
(FP64 with --f64), and writes what the CPU gate compares the runtime against:

  <out>.json         prompt ids, greedy continuation, shapes
  <out>.logits.f32   the logits of the token after the prompt, little-endian FP32

Nothing here comes from dinkster-runtime: the forward pass is the published Qwen3 decoder
(RMSNorm, grouped-query attention with per-head query and key RMSNorm and split-half rotary
positions, SwiGLU, tied or separate output embedding).
"""

import argparse
import json
import struct

import numpy as np
import torch


def read_safetensors(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(base + start)
            raw = f.read(end - start)
            dtype = meta["dtype"]
            if dtype == "BF16":
                t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
            elif dtype == "F16":
                t = torch.frombuffer(bytearray(raw), dtype=torch.float16)
            elif dtype == "F32":
                t = torch.frombuffer(bytearray(raw), dtype=torch.float32)
            else:
                raise SystemExit(f"{name}: dtype {dtype} is not a plain float checkpoint")
            out[name] = t.reshape(meta["shape"])
        return out


GGUF_BLOCK_NAMES = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
GGUF_TOP_NAMES = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}


def read_gguf(path):
    import gguf

    out = {}
    for t in gguf.GGUFReader(path).tensors:
        parts = t.name.split(".")
        if parts[0] == "blk":
            name = f"model.layers.{parts[1]}.{GGUF_BLOCK_NAMES[parts[2]]}.{parts[3]}"
        else:
            name = f"{GGUF_TOP_NAMES[parts[0]]}.{parts[1]}"
        values = gguf.quants.dequantize(t.data, t.tensor_type)
        shape = [int(d) for d in reversed(t.shape)]
        out[name] = torch.from_numpy(np.array(values, dtype=np.float32).reshape(shape))
    return out


def rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def forward(w, prefix, ids, dtype, device, rope_theta, eps):
    """Logits `[len(ids), vocab]` for the token ids `ids`."""
    g = lambda name: w[prefix + name].to(device=device, dtype=dtype)
    embed = g("embed_tokens.weight")
    h = embed[torch.tensor(ids, device=device)]
    seq = h.shape[0]
    head_dim = w[prefix + "layers.0.self_attn.q_norm.weight"].shape[0]
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, dtype=torch.float64) * 2 / head_dim))
    ang = torch.arange(seq, dtype=torch.float64)[:, None] * inv_freq[None, :]
    cos, sin = ang.cos().to(device, dtype), ang.sin().to(device, dtype)
    causal = torch.full((seq, seq), float("-inf"), device=device, dtype=dtype).triu(1)

    def rope(x):  # [seq, heads, head_dim]
        x1, x2 = x[..., :half], x[..., half:]
        c, s = cos[:, None, :], sin[:, None, :]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)

    layer = 0
    while prefix + f"layers.{layer}.self_attn.q_proj.weight" in w:
        p = f"layers.{layer}."
        x = rms_norm(h, g(p + "input_layernorm.weight"), eps)
        q = (x @ g(p + "self_attn.q_proj.weight").T).reshape(seq, -1, head_dim)
        k = (x @ g(p + "self_attn.k_proj.weight").T).reshape(seq, -1, head_dim)
        v = (x @ g(p + "self_attn.v_proj.weight").T).reshape(seq, -1, head_dim)
        q = rope(rms_norm(q, g(p + "self_attn.q_norm.weight"), eps))
        k = rope(rms_norm(k, g(p + "self_attn.k_norm.weight"), eps))
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        scores = torch.einsum("ihd,jhd->hij", q, k) / head_dim**0.5 + causal
        attn = torch.einsum("hij,jhd->ihd", scores.softmax(-1), v).reshape(seq, -1)
        h = h + attn @ g(p + "self_attn.o_proj.weight").T
        x = rms_norm(h, g(p + "post_attention_layernorm.weight"), eps)
        gate = torch.nn.functional.silu(x @ g(p + "mlp.gate_proj.weight").T)
        h = h + (gate * (x @ g(p + "mlp.up_proj.weight").T)) @ g(p + "mlp.down_proj.weight").T
        layer += 1
    # GGUF output.weight and Hugging Face's untied head live outside the decoder prefix.
    head = w.get("lm_head.weight", w.get(prefix + "lm_head.weight", embed)).to(device=device, dtype=dtype)
    return rms_norm(h, g("norm.weight"), eps) @ head.T, layer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt-ids-json", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--out", required=True, help="path prefix of the files written")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--f64", action="store_true")
    ap.add_argument("--rope-theta", type=float, default=1_000_000.0)
    ap.add_argument("--rms-norm-eps", type=float, default=1e-6)
    args = ap.parse_args()

    w = read_gguf(args.ckpt) if args.ckpt.endswith(".gguf") else read_safetensors(args.ckpt)
    prefix = next(
        p
        for p in ("model.", "model.language_model.", "language_model.model.", "")
        if p + "embed_tokens.weight" in w
    )
    dtype = torch.float64 if args.f64 else torch.float32
    ids = json.load(open(args.prompt_ids_json))
    generated = []
    first_logits = None
    layers = 0
    with torch.no_grad():
        for _ in range(args.max_new_tokens):
            logits, layers = forward(
                w, prefix, ids + generated, dtype, args.device, args.rope_theta, args.rms_norm_eps
            )
            last = logits[-1].float().cpu()
            if first_logits is None:
                first_logits = last.numpy().astype("<f4")
            generated.append(int(last.argmax()))
    first_logits.tofile(args.out + ".logits.f32")
    top2 = np.sort(first_logits)[-2:]
    json.dump(
        {
            "ckpt": args.ckpt,
            "dtype": "float64" if args.f64 else "float32",
            "torch": torch.__version__,
            "num_layers": layers,
            "prompt_ids": ids,
            "generated_ids": generated,
            "vocab_size": int(first_logits.shape[0]),
            "first_token_margin": float(top2[1] - top2[0]),
        },
        open(args.out + ".json", "w"),
        indent=1,
    )
    print(f"reference: {layers} layers, generated {generated}")


if __name__ == "__main__":
    main()
