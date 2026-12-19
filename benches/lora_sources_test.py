"""A new hook must see the caller's current factors, including inference tensors."""

import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from dinkster_runtime.patcher import _resolve_weight_hook_source


def test_modified_lora_factors() -> None:
    def read(source):
        pair = source.spec["pairs"][0]
        data = Path(pair["file"]).read_bytes()
        return tuple(struct.unpack_from("f", data, pair[k])[0] for k in ("a_offset", "b_offset"))

    with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
        path = Path(directory) / "weights"
        path.write_bytes(struct.pack("fff", 11, 2, 3))
        with path.open("rb") as f:
            down, up = torch.tensor([[2.0]]), torch.tensor([[3.0]])
            for t, offset in ((down, 4), (up, 8)):
                t.untyped_storage()._comfy_tensor_file_slice = SimpleNamespace(
                    file_ref=f, offset=offset, size=4
                )
            hook = SimpleNamespace(weights={"q.down.weight": down, "q.up.weight": up})
            original = _resolve_weight_hook_source(hook)
            assert original.spec["pairs"][0]["file"] == str(path)
            down.fill_(7)
            changed = _resolve_weight_hook_source(hook)
            assert read(changed) == (7, 3)
            assert _resolve_weight_hook_source(hook) == changed
            up.fill_(-5)
            assert read(_resolve_weight_hook_source(hook)) == (7, -5)
            assert read(changed) == (7, 3)
            assert read(original) == (2, 3)


if __name__ == "__main__":
    test_modified_lora_factors()
