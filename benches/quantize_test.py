"""Run with a CUDA dinkster-cli binary and the ComfyUI reference environment."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from comfy_kitchen.backends.eager.w4a8_int8 import (
    dequantize_w4a8_int8_weight,
    quantize_w4a8_int8_weight,
)
from safetensors import safe_open
from safetensors.torch import save_file


def check_export(cli: str, folder: Path) -> None:
    generator = torch.Generator().manual_seed(2374)
    weight = torch.randn(192, 512, generator=generator)
    weight[0].zero_()
    old = "blocks.0.proj"
    new = "blocks.1.proj"
    packed = torch.randint(-127, 128, (128, 256), dtype=torch.int8, generator=generator)
    scale = torch.tensor(0.03125)
    config = {"format": "int8_tensorwise", "convrot": False}
    source = folder / "mixed.safetensors"
    save_file(
        {old + ".weight": packed, old + ".weight_scale": scale, new + ".weight": weight},
        source,
        metadata={"_quantization_metadata": json.dumps({"layers": {old: config}})},
    )
    for fmt in ("nvfp4", "w4a8"):
        output = folder / f"{fmt}.safetensors"
        subprocess.run([cli, "quantize", "--input", source, "--output", output, "--format", fmt], check=True)
        with safe_open(output, framework="pt") as f:
            assert json.loads(f.metadata()["_quantization_metadata"])["layers"][old] == config
            assert torch.equal(f.get_tensor(old + ".weight"), packed)
            assert torch.equal(f.get_tensor(old + ".weight_scale"), scale)
            if fmt == "nvfp4":
                assert f.get_tensor(new + ".weight").dtype == torch.uint8
                continue
            codes = f.get_tensor(new + ".weight")
            relative = f.get_tensor(new + ".weight_s_rel")
            channel = f.get_tensor(new + ".weight_s_channel")
            book = f.get_tensor(new + ".weight_codebook")
            decoded = dequantize_w4a8_int8_weight(codes, relative, channel, book, output_dtype=torch.float32)
            # Compare the same codebook with the reference's unsearched group scales.
            q, rel, ch, _, _ = quantize_w4a8_int8_weight(weight, codebook_tensor=book, scale_search=False)
            baseline = dequantize_w4a8_int8_weight(q, rel, ch, book, output_dtype=torch.float32)
            assert torch.count_nonzero(decoded[0]) == 0
            assert (decoded - weight).square().sum() < (baseline - weight).square().sum()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check_export(sys.argv[1], Path(directory))
