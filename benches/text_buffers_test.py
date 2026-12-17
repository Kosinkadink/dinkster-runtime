"""Compare in-process text buffers with the torch bridge on the same checkpoints."""

import os
import sys
from array import array
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def main() -> None:
    models = Path(os.environ.get("DK_MODELS_DIR", "/home/kosin/Dinkster/Models"))
    diffusion = models / "diffusion_models"
    with patch.dict(sys.modules, {"torch": None, "numpy": None}):
        import dinkster_runtime as dr

        backend = dr.DinksterBackend(36)
        encoder = dr.DinksterQwen3VlEncoder(
            backend, models / "text_encoders/research-data3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
        )
        hidden = encoder.encode_buffer([1, 7, 90, 234, 13, 42, 99])
        encoder.close()
        h3 = dr.DinksterH3Engine(backend, diffusion / "research-data3/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        ltx = dr.DinksterLtx2Engine(backend, diffusion / "ltx-2.5-22b-dev-transformer-comfy-int8-convrot.safetensors")
        for process in (h3.refine_text_buffer, ltx.preprocess_text_buffer):
            for invalid in (hidden.cast("B"), hidden[::2], hidden.cast("B").cast("f", (5120, 7))):
                try:
                    process(invalid)
                except ValueError:
                    continue
                raise AssertionError(f"Accepted invalid text features: {invalid.shape}")

        refined = h3.refine_text_buffer(hidden)
        context = array("f", ((i % 113 - 55) / 64 for i in range(7 * 6144)))
        rows = memoryview(context).cast("B").cast("f", (7, 6144))
        video, audio = ltx.preprocess_text_buffer(rows.toreadonly())
        assert refined.shape == (7, 5376)
        assert video.shape == (1024, 4096) and audio.shape == (1024, 2048)

    import torch

    for process, features, outputs in (
        (h3.refine_text, hidden, [refined]),
        (ltx.preprocess_text, rows, [video, audio]),
    ):
        x = torch.frombuffer(features, dtype=torch.float32).reshape(features.shape)
        expected = torch.cat([torch.frombuffer(y, dtype=torch.bfloat16).reshape(y.shape) for y in outputs], dim=1)
        assert expected.isfinite().all() and expected.count_nonzero()
        batch = process(torch.stack([x, -x]))
        assert batch.shape == (2, *expected.shape)
        assert torch.equal(batch[0], expected) and not torch.equal(batch[0], batch[1])
        batch.zero_()
        assert torch.equal(process(x)[0], expected)


if __name__ == "__main__":
    main()
