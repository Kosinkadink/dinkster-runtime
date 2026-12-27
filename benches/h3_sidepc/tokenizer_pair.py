"""Run once per isolated inference wheel, from the six-prompt benchmark directory.

Pass output.json for CPU IDs or output.json ENCODER for native conditioning.
Use a fresh interpreter per trial. Do not stack namespace-package installations.
"""

import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import dinkster_inference
from dinkster_minimax.native import NativeClip

assert len(list(dinkster_inference.__path__)) == 1
prompts = [Path(f"prompt{i}.txt").read_text() for i in range(6)]
specials = [
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
]
edges = [
    "",
    " \t  \r\n\n ",
    "  leading\u00a0and trailing   ",
    "caf\u00e9 cafe\u0301 \u4e2d\u6587 \U0001f469\u200d\U0001f52c",
    "<Picture 1>: <Video 2>: <0.0 seconds><Audio 1>: ",
    "<|im_start|>\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>",
    "a" + "".join(specials) + "b",
]
# The shared worker probes devices before the first request. CPU runs instead
# measure tokenizer imports in isolation, without preloading Torch.
if len(sys.argv) == 3:
    from dinkster_models.memory_telemetry import vram_telemetry_snapshot

    assert "vram:cuda:0" in vram_telemetry_snapshot()
clip = NativeClip(None, None)
modules = ("torch", "transformers", "dinkster_inference.model_management")
report = {
    "version": version("dinkster-inference"),
    "before": [m for m in modules if m in sys.modules],
}
ids = []
times = []
conditioning = []
encoder = None
for i, text in enumerate(prompts + specials + edges):
    start = perf_counter()
    tokens = clip.tokenize(text)
    elapsed = perf_counter() - start
    if not i:
        report["after"] = [m for m in modules if m in sys.modules]
        report["standalone"] = (
            "dinkster_inference.text_encoders.tokenizer" in sys.modules
        )
    ids.append(tokens)
    times.append(elapsed)
    if len(sys.argv) == 3 and i < len(prompts):
        if encoder is None:
            from dinkster_runtime import DinksterBackend, DinksterQwen3VlEncoder

            encoder = DinksterQwen3VlEncoder(DinksterBackend(36), Path(sys.argv[2]))
        result = encoder.encode_buffer(tokens)
        end = perf_counter()
        assert result.shape == (len(tokens), 5120) and result.itemsize == 4
        conditioning.append(
            [result.shape, hashlib.sha256(result).hexdigest(), end - start]
        )
if encoder is not None:
    encoder.close()
assert ids[6:13] == [[i] for i in range(151669, 151676)]
assert ids[13] == [151643]
report.update(ids=ids, seconds=times, conditioning=conditioning)
with Path(sys.argv[1]).open("x") as output:
    json.dump(report, output)
