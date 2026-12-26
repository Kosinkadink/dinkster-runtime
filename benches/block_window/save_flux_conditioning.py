"""Encodes two Flux.1 prompts with the lane's earlier runtime build and saves them as raw
float32 for the block window example: text rows [tokens, 4096] and the pooled vector."""
import sys
from pathlib import Path

import dinkster_runtime as runtime
import numpy as np
from dinkster_runtime.flux import DinksterFluxTextEncoder

models, out = Path(sys.argv[1]), Path(sys.argv[2])
backend = runtime.DinksterBackend(device_ordinal=0, budget_gib=runtime.cuda_device_capacity(0) / (1 << 30))
encoder = DinksterFluxTextEncoder(backend, models / "text_encoders/clip_l.safetensors",
                                  models / "text_encoders/t5xxl_fp16.safetensors")
try:
    for name, prompt in (("", "a lighthouse on a cliff at dusk, waves breaking below"),
                         ("_negative", "blurry, low quality")):
        text, pooled = encoder.encode(prompt)
        text, pooled = np.asarray(text, dtype="<f4"), np.asarray(pooled, dtype="<f4")
        print(name or "positive", text.shape, pooled.shape, float(np.abs(text).mean()))
        text.tofile(out / f"flux_text{name}.raw")
        pooled.tofile(out / f"flux_pooled{name}.raw")
finally:
    encoder.close()
    backend.close()
