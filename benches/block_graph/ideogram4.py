"""Ideogram 4 as a node pack would declare it: BlockGraphBuilder ops, no Rust model code.

Covers the text-to-image path of the fp8 checkpoint without reference latents or a padding
mask. `Ideogram4.forward` takes what `dinkster_inference`'s model takes and returns the same.
"""
import math

import safetensors
import torch

from dinkster_runtime.block_graph import BlockGraphBuilder, BlockGraphEngine, cols

IMAGE_POSITION_OFFSET = 65536


def build_graph(num_layers=34, full_precision_activations=False, dim=4608, heads=18, ffn=12288, adaln=512, llm=53248, patch=128):
    hd = dim // heads
    g = BlockGraphBuilder(num_layers, full_precision_activations)
    g.input("llm_features", llm, "S_text")
    g.input("img_tokens", patch, "S_img")
    g.input("t_emb", dim)
    g.input("indicator", dim, "S")
    g.table_input("cos", hd // 2, "S")
    g.table_input("sin", hd // 2, "S")
    g.output("out", patch, "S_img")

    g.tensor("h", dim, "S")
    g.view("h_text", "h", "S_text")
    g.view("h_img", "h", "S_img", start=("S_text",))
    g.tensor("llm_n", llm, "S_text")
    for name, width in (("t_hid", dim), ("t_act", dim), ("t_cond", dim), ("adaln_raw", adaln), ("adaln", adaln),
                        ("adaln_act", adaln), ("mod", 4 * dim), ("final_scale", dim)):
        g.tensor(name, width)
    g.tensor("nrm", dim, "S")
    g.tensor("qkv", 3 * dim, "S")
    g.tensor("attn", dim, "S")
    g.tensor("w13", 2 * ffn, "S")
    g.tensor("ffn_mid", ffn, "S")
    g.tensor("fin", dim, "S_img")

    s = g.stem
    s.rms_norm("llm_features", "llm_n", "llm_cond_norm.weight", 1e-6)
    s.linear("llm_n", "h_text", "llm_cond_proj")
    s.linear("img_tokens", "h_img", "input_proj")
    s.add("h", "indicator")
    s.linear("t_emb", "t_hid", "t_embedding.mlp_in")
    s.silu("t_hid", "t_act")
    s.linear("t_act", "t_cond", "t_embedding.mlp_out")
    s.linear("t_cond", "adaln_raw", "adaln_proj")
    s.silu("adaln_raw", "adaln")

    b, L = g.block, "layers.{i}."
    b.linear("adaln", "mod", L + "adaln_modulation")  # scale_msa, gate_msa, scale_mlp, gate_mlp
    b.rms_modulate("h", "nrm", L + "attention_norm1.weight", cols("mod", 0), 1e-5)
    b.linear("nrm", "qkv", L + "attention.qkv")
    b.qk_rms_rope_split_half(cols("qkv", 0), cols("qkv", dim), L + "attention.norm_q.weight", L + "attention.norm_k.weight",
                             heads=heads, head_dim=hd, cos="cos", sin="sin", eps=1e-5)
    b.attention(cols("qkv", 0), cols("qkv", dim), cols("qkv", 2 * dim), "attn", heads=heads, head_dim=hd)
    b.linear("attn", "nrm", L + "attention.o")
    b.rms_tanh_gated_residual("h", "nrm", L + "attention_norm2.weight", cols("mod", dim), 1e-5)
    b.rms_modulate("h", "nrm", L + "ffn_norm1.weight", cols("mod", 2 * dim), 1e-5)
    b.linear("nrm", "w13", L + "feed_forward.w1", L + "feed_forward.w3")
    b.swiglu("w13", "ffn_mid")
    b.linear("ffn_mid", "nrm", L + "feed_forward.w2")
    b.rms_tanh_gated_residual("h", "nrm", L + "ffn_norm2.weight", cols("mod", 3 * dim), 1e-5)

    h = g.head
    h.silu("adaln", "adaln_act")
    h.linear("adaln_act", "final_scale", "final_layer.adaln_modulation")
    h.layernorm_modulate("h_img", "fin", cols("final_scale"), 1e-6)
    h.linear("fin", "out", "final_layer.linear")
    return g


class Ideogram4:
    def __init__(self, backend, ckpt, num_layers=34, full_precision_activations=False, reserve=None, dim=4608, heads=18, rope_theta=5_000_000, mrope_section=(24, 20, 20)):
        self.dim, self.hd, self.theta, self.sections = dim, dim // heads, rope_theta, mrope_section
        self.graph = build_graph(num_layers, full_precision_activations)
        if reserve:  # (batch, text tokens, latent height, latent width) of the largest run expected
            b, s_text, gh, gw = reserve
            reserve = (b, {"S_text": s_text, "S_img": gh * gw, "S": s_text + gh * gw})
        self.engine = BlockGraphEngine(backend, self.graph, ckpt, reserve)
        with safetensors.safe_open(ckpt, "pt") as f:
            self.indicator_rows = f.get_tensor("embed_image_indicator.weight")
        self._per_shape = {}

    def _tables(self, s_text, gh, gw, device):
        key = (s_text, gh, gw)
        if key not in self._per_shape:
            text = torch.arange(s_text).view(-1, 1).expand(s_text, 3)
            hi = torch.arange(gh).view(-1, 1).expand(gh, gw).reshape(-1)
            wi = torch.arange(gw).view(1, -1).expand(gh, gw).reshape(-1)
            img = torch.stack([torch.zeros_like(hi), hi, wi], dim=1) + IMAGE_POSITION_OFFSET
            pos = torch.cat([text, img]).double()  # (S, 3)
            inv = 1.0 / (self.theta ** (torch.arange(0, self.hd, 2).float() / self.hd))
            freqs = (pos.float().T[:, :, None] * inv[None, None, :])  # (3, S, hd/2)
            inter = freqs[0].clone()  # Qwen3-VL interleaved MRoPE: H and W take every third frequency
            for axis, offset in ((1, 1), (2, 2)):
                idx = slice(offset, self.sections[axis] * 3, 3)
                inter[..., idx] = freqs[axis][..., idx]
            is_image = torch.zeros(s_text + gh * gw, dtype=torch.long)
            is_image[s_text:] = 1
            self._per_shape[key] = (
                inter.cos().contiguous().to(device), inter.sin().contiguous().to(device),
                self.indicator_rows[is_image].to(device, torch.bfloat16).unsqueeze(0).contiguous(),
            )
        return self._per_shape[key]

    def forward(self, x, timesteps, context, **_):
        B, C, gh, gw = x.shape
        ae = C // 4
        tokens = x.view(B, ae, 2, 2, gh, gw).permute(0, 4, 5, 2, 3, 1).reshape(B, gh * gw, C)
        s_text = context.shape[1]
        cos, sin, indicator = self._tables(s_text, gh, gw, x.device)
        t = (1.0 - timesteps.float()) * 1e4
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, dtype=torch.float32, device=x.device) * -(math.log(1e4) / (half - 1)))
        emb = t.view(B, 1) * freq
        t_emb = torch.cat([emb.sin(), emb.cos()], dim=-1).view(B, 1, self.dim)
        out = self.engine.run(
            B, {"S_text": s_text, "S_img": gh * gw, "S": s_text + gh * gw},
            {
                "llm_features": context.to(torch.bfloat16).contiguous(),
                "img_tokens": tokens.to(torch.bfloat16).contiguous(),
                "t_emb": t_emb.to(torch.bfloat16).contiguous(),
                "indicator": indicator.expand(B, -1, -1).contiguous(),
                "cos": cos, "sin": sin,
            },
        )["out"]
        img = out.reshape(B, gh, gw, 2, 2, ae).permute(0, 5, 3, 4, 1, 2).reshape(B, C, gh, gw)
        return -img.to(x.dtype)
