"""Copies a llama.cpp Qwen3 GGUF under Hugging Face tensor names so the dinkster LLM loader reads it.

The LLM loader looks tensors up by Hugging Face names (`model.layers.N.self_attn.q_proj.weight`)
and needs a BF16, INT8 or FP8 embedding, while llama.cpp GGUFs use `blk.N.attn_q.weight` and a
K-quant `token_embd`. Qwen3 uses NEOX rotary embeddings, so llama.cpp stores Q/K unpermuted and a
rename keeps every linear's quantized blocks byte-identical. Only `token_embd` is rewritten, as
its dequantized values rounded to BF16 (it is also the tied LM head).

Usage: python qwen3_gguf_hf_names.py <in.gguf> <out.gguf>   (needs the `gguf` and `numpy` packages)
"""
import re
import sys

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
from gguf.quants import dequantize

LAYER = {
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
TOP = {"token_embd": "model.embed_tokens", "output_norm": "model.norm", "output": "lm_head"}


def hf_name(name):
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.(weight|bias)", name)
    if m:
        return f"model.layers.{m.group(1)}.{LAYER[m.group(2)]}.{m.group(3)}"
    base, kind = name.rsplit(".", 1)
    return f"{TOP[base]}.{kind}"


def main(src, dst):
    r = GGUFReader(src)
    w = GGUFWriter(dst, arch="qwen3")
    for t in r.tensors:
        name = hf_name(t.name)
        if t.name == "token_embd.weight":
            v = dequantize(t.data, t.tensor_type).astype(np.float32)
            bf16 = ((v.view(np.uint32) + 0x7FFF + ((v.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)
            w.add_tensor(name, bf16, raw_dtype=GGMLQuantizationType.BF16)
        else:
            w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
