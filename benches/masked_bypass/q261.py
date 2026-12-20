import ctypes as c
import json
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent
P, N, S = c.c_void_p, c.c_size_t, c.c_char_p
LINEARS = [
    "attention.qkv",
    "attention.out",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
]
PAIRS = [
    "attention.to_q",
    "attention.to_k",
    "attention.to_v",
    "attention.to_out.0",
    *LINEARS[2:],
]


def audit(path):
    with safe_open(path, framework="pt") as f:
        keys = set(f.keys())
        expected = {
            f"diffusion_model.layers.{i}.{p}.lora_{ab}.weight"
            for i in range(30)
            for p in PAIRS
            for ab in "AB"
        }
        if expected - keys:
            raise ValueError(f"missing image factors: {sorted(expected - keys)[:3]}")
        excluded = keys - expected
        print(
            f"{path}: 210 mapped pairs, 150 fused sites. Excluded {len(excluded)} tensors:",
            sorted(excluded)[:2],
            flush=True,
        )
        if any(".adaLN_modulation." not in k for k in excluded):
            raise ValueError("unexpected non-image effects")


class Bypass:
    def __init__(self, model, paths):
        for p in paths:
            audit(p)
        self.lib = c.CDLL(str(ROOT / "libdinkster_ffi.so"))
        for name, ret, args in [
            ("dk_last_error_message", S, []),
            ("q261_open", P, [S]),
            ("q261_configure", c.c_int, [P, S]),
            ("q261_linear", c.c_int, [P, N, P, P, N, N, N, N, P]),
            ("q261_close", None, [P]),
        ]:
            fn = getattr(self.lib, name)
            fn.restype = ret
            fn.argtypes = args
        self.handle = self.lib.q261_open(json.dumps(list(map(str, paths))).encode())
        self.check(not self.handle)
        self.hooks = []
        self.calls = 0
        self.disable()
        if model is not None:
            if len(model.layers) != 30:
                raise ValueError("expected 30 joint blocks")
            for i, block in enumerate(model.layers):
                for j, p in enumerate(LINEARS):
                    self.hooks.append(
                        block.get_submodule(p).register_forward_hook(
                            self.hook(5 * i + j)
                        )
                    )

    def check(self, rc):
        if rc:
            raise RuntimeError(self.lib.dk_last_error_message().decode())

    def disable(self):
        self.grid = None
        self.start = None

    def configure(self, masks, strengths, temporal=None, frame=0):
        self.disable()
        h, w = masks[0].shape
        if temporal is None:
            temporal = [[1.0]] * len(masks)
        desc = []
        for m, t in zip(masks, temporal, strict=True):
            if m.shape != (h, w):
                raise ValueError("different patch grids")
            desc.append(
                {
                    "spatial": torch.as_tensor(m).float().flatten().tolist(),
                    "temporal": list(t),
                    "window": [frame],
                }
            )
        self.check(
            self.lib.q261_configure(
                self.handle, json.dumps([h, w, desc, list(strengths)]).encode()
            )
        )
        self.grid = (h, w)

    def rows(self, image_start, height_patches, width_patches):
        if self.grid is None:
            return
        if self.grid != (height_patches, width_patches) or image_start < 0:
            raise ValueError("invalid patch map")
        self.start = int(image_start)

    def hook(self, site):
        def apply(module, args, y):
            if self.grid is None:
                return
            return self.linear(site, args[0], y)

        return apply

    def linear(self, site, x, y):
        if self.start is None:
            raise ValueError("call rows with explicit image span")
        if (
            x.ndim != 3
            or y.ndim != 3
            or x.shape[0] != 1
            or x.shape[:2] != y.shape[:2]
            or x.device != y.device
            or not x.is_cuda
            or x.device.index != 0
            or x.dtype != torch.bfloat16
            or y.dtype != x.dtype
        ):
            raise ValueError(
                f"expected single-image BF16 on claimed device: {x.shape} {y.shape} {x.dtype} {y.dtype} {x.device}"
            )
        x = x.contiguous()
        y = y.contiguous()
        self.check(
            self.lib.q261_linear(
                self.handle,
                site,
                x.data_ptr(),
                y.data_ptr(),
                x.shape[1],
                self.start,
                x.shape[2],
                y.shape[2],
                torch.cuda.current_stream().cuda_stream,
            )
        )
        self.calls += 1
        return y

    def close(self):
        self.disable()
        for hook in self.hooks:
            hook.remove()
        if self.handle:
            self.lib.q261_close(self.handle)
            self.handle = None
