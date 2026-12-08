#!/usr/bin/env python3
"""Universal Per-Layer Mixed Precision & Head-to-Head ComfyUI-GGUF Benchmark Suite (`v13`).

Verifies and benchmarks on real GPU hardware via `dinkster-cli serve` (zero-copy `CUDA IPC`):
  1. 8-Encoding Universal Per-Layer Mixed-Precision DiT Torture Test:
     `FP32 + BF16 + FP16 + FP8 + FP8+SVD + MXFP8 + INT8 + NVFP4` inside ONE single `NextDiT`
     checkpoint (including heterogeneous `MixedSiblings` combining `FP32 + NVFP4` and
     `MXFP8 + FP8` inside fused `[w1, w3]` SwiGLU projections) vs exact `BF16` reference.
  2. Real `flux1-dev-Q8_0.gguf` (`12.7 GB`) Head-to-Head:
     `dinkster-runtime` vs `city96/ComfyUI-GGUF@1.1.4` at `512x512` and `1024x1024`.
  3. Real `umt5-xxl-encoder-Q8_0.gguf` (`6.04 GB`) Head-to-Head:
     `dinkster-runtime` `T5EncoderEngine` (embedded GGUF SentencePiece Unigram vocab +
     on-the-fly row dequantization, `0` embedding VRAM) vs `city96/ComfyUI-GGUF@1.1.4`
     and `umt5_xxl_fp16.safetensors`.
  4. Unsloth Dynamic 2.0-Style Mixed `.gguf` DiT Head-to-Head:
     `dinkster-runtime` vs `city96/ComfyUI-GGUF@1.1.4` on:
       (a) Dynamic K-Quant + Full-Precision Mix (`F32 + F16 + Q8_0 + Q6_K + Q4_K + Q3_K + Q2_K`)
       (b) Unsloth `UD-Q4_K_XL`-Style Mix with `IQ4_XS` & `IQ4_NL` i-quants
"""

from __future__ import annotations

import enum
import gc
import importlib
import importlib.util
import json
import os
import shutil
import statistics
import struct
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
COMFY_ROOT = LANE / "upstream-refs/ComfyUI"
COMFY_GGUF_DIR = Path("/home/kosin/ComfyUI/custom_nodes/.disabled/ComfyUI-GGUF@1_1_4")
CLI_BIN = REPO / "target/release/dinkster-cli"
OUT_DIR = REPO / "benches/results/v13_mixed_and_gguf"

for p in (str(REPO / "python"), str(COMFY_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dinkster_runtime.client import (  # noqa: E402
    _auto_configure_cublaslt_env,
    spawn_dinkster_daemon,
)

_auto_configure_cublaslt_env()


def _cos_and_diff(a: Any, b: Any) -> tuple[float, float]:
    import torch

    af = a.detach().float().cpu().reshape(-1)
    bf = b.detach().float().cpu().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    max_diff = float((af - bf).abs().max().item())
    return cos, max_diff


# ==============================================================================
# Pure-Python Memory-Mapped `gguf` Shim for Read-Only `ComfyUI-GGUF@1.1.4`
# ==============================================================================

_KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def _install_gguf_shim() -> None:
    if "gguf" in sys.modules:
        return
    import numpy as np

    class GGMLQuantizationType(enum.IntEnum):
        F32 = 0
        F16 = 1
        Q4_0 = 2
        Q4_1 = 3
        Q5_0 = 6
        Q5_1 = 7
        Q8_0 = 8
        Q8_1 = 9
        Q2_K = 10
        Q3_K = 11
        Q4_K = 12
        Q5_K = 13
        Q6_K = 14
        Q8_K = 15
        IQ2_XXS = 16
        IQ2_XS = 17
        IQ3_XXS = 18
        IQ1_S = 19
        IQ4_NL = 20
        IQ3_S = 21
        IQ2_S = 22
        IQ4_XS = 23
        I8 = 24
        I16 = 25
        I32 = 26
        I64 = 27
        F64 = 28
        IQ1_M = 29
        BF16 = 30

    class GGUFValueType(enum.IntEnum):
        UINT8 = 0
        INT8 = 1
        UINT16 = 2
        INT16 = 3
        UINT32 = 4
        INT32 = 5
        FLOAT32 = 6
        BOOL = 7
        STRING = 8
        ARRAY = 9
        UINT64 = 10
        INT64 = 11
        FLOAT64 = 12

    GGML_QUANT_SIZES = {
        GGMLQuantizationType.F32: (1, 4),
        GGMLQuantizationType.F16: (1, 2),
        GGMLQuantizationType.Q4_0: (32, 18),
        GGMLQuantizationType.Q4_1: (32, 20),
        GGMLQuantizationType.Q5_0: (32, 22),
        GGMLQuantizationType.Q5_1: (32, 24),
        GGMLQuantizationType.Q8_0: (32, 34),
        GGMLQuantizationType.Q8_1: (32, 36),
        GGMLQuantizationType.Q2_K: (256, 84),
        GGMLQuantizationType.Q3_K: (256, 110),
        GGMLQuantizationType.Q4_K: (256, 144),
        GGMLQuantizationType.Q5_K: (256, 176),
        GGMLQuantizationType.Q6_K: (256, 210),
        GGMLQuantizationType.Q8_K: (256, 292),
        GGMLQuantizationType.IQ4_NL: (32, 18),
        GGMLQuantizationType.IQ4_XS: (256, 136),
        GGMLQuantizationType.BF16: (1, 2),
    }

    class _ScalarPart(list):
        def __int__(self) -> int:
            return int(self[0])

        def __float__(self) -> float:
            return float(self[0])

        def __bool__(self) -> bool:
            return bool(self[0])

    class ReaderField:
        def __init__(self, types_list: list[GGUFValueType], parts: list[Any], data: list[int]) -> None:
            self.types = types_list
            self.parts = parts
            self.data = data

    class ReaderTensor:
        def __init__(
            self,
            name: str,
            tensor_type: GGMLQuantizationType,
            shape: Any,
            data: Any,
        ) -> None:
            self.name = name
            self.tensor_type = tensor_type
            self.shape = shape
            self.data = data

    _SCALAR_FMT = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }

    class GGUFReader:
        def __init__(self, path: str | os.PathLike[str]) -> None:
            self._mm = np.memmap(path, dtype=np.uint8, mode="r")
            mv = memoryview(self._mm)
            pos = 0
            if bytes(mv[0:4]) != b"GGUF":
                raise ValueError(f"Not a GGUF file: {path}")
            _ver, n_tensors, n_kv = struct.unpack_from("<IQQ", mv, 4)
            pos = 24
            self.fields: dict[str, ReaderField] = {}
            alignment = 32

            def read_str(p: int) -> tuple[bytes, int]:
                (slen,) = struct.unpack_from("<Q", mv, p)
                p += 8
                return bytes(mv[p : p + slen]), p + slen

            for _ in range(n_kv):
                k_bytes, pos = read_str(pos)
                key = k_bytes.decode("utf-8")
                (vtype_raw,) = struct.unpack_from("<I", mv, pos)
                pos += 4
                vt = GGUFValueType(vtype_raw)
                if vt == GGUFValueType.STRING:
                    s_bytes, pos = read_str(pos)
                    self.fields[key] = ReaderField([vt], [s_bytes], [0])
                elif vt == GGUFValueType.ARRAY:
                    elem_raw, count = struct.unpack_from("<IQ", mv, pos)
                    pos += 12
                    evt = GGUFValueType(elem_raw)
                    parts: list[Any] = []
                    if evt == GGUFValueType.STRING:
                        for _i in range(count):
                            sb, pos = read_str(pos)
                            parts.append(sb)
                    else:
                        fmt, sz = _SCALAR_FMT[int(evt)]
                        if count > 0 and evt in (GGUFValueType.INT32, GGUFValueType.FLOAT32, GGUFValueType.UINT32):
                            np_dt = {
                                GGUFValueType.INT32: np.int32,
                                GGUFValueType.UINT32: np.uint32,
                                GGUFValueType.FLOAT32: np.float32,
                            }[evt]
                            arr_vals = np.frombuffer(mv, dtype=np_dt, count=count, offset=pos).tolist()
                            parts = [_ScalarPart([v]) for v in arr_vals]
                            pos += count * sz
                        else:
                            for _i in range(count):
                                (val,) = struct.unpack_from(fmt, mv, pos)
                                pos += sz
                                parts.append(_ScalarPart([val]))
                    self.fields[key] = ReaderField([vt, evt], parts, list(range(count)))
                else:
                    fmt, sz = _SCALAR_FMT[int(vt)]
                    (val,) = struct.unpack_from(fmt, mv, pos)
                    pos += sz
                    if key == "general.alignment":
                        alignment = int(val)
                    self.fields[key] = ReaderField([vt], [_ScalarPart([val])], [0])

            t_infos = []
            for _ in range(n_tensors):
                nb, pos = read_str(pos)
                tname = nb.decode("utf-8")
                (n_dims,) = struct.unpack_from("<I", mv, pos)
                pos += 4
                dims = list(struct.unpack_from(f"<{n_dims}Q", mv, pos))
                pos += 8 * n_dims
                ttype_raw, rel_off = struct.unpack_from("<IQ", mv, pos)
                pos += 12
                t_infos.append((tname, GGMLQuantizationType(ttype_raw), dims, rel_off))

            rem = pos % alignment
            data_base = pos if rem == 0 else pos + (alignment - rem)

            self.tensors: list[ReaderTensor] = []
            for tname, qtype, dims, rel_off in t_infos:
                numel = 1
                for d in dims:
                    numel *= int(d)
                blk_elems, blk_bytes = GGML_QUANT_SIZES[qtype]
                nbytes = (numel // blk_elems) * blk_bytes
                start = data_base + rel_off
                raw_slice = self._mm[start : start + nbytes]
                if qtype == GGMLQuantizationType.F32:
                    data_view = raw_slice.view(np.float32)
                elif qtype == GGMLQuantizationType.F16:
                    data_view = raw_slice.view(np.float16)
                else:
                    row_elems = int(dims[0]) if dims else numel
                    row_bytes = (row_elems // blk_elems) * blk_bytes
                    if row_bytes > 0 and nbytes % row_bytes == 0:
                        data_view = raw_slice.reshape((nbytes // row_bytes, row_bytes))
                    else:
                        data_view = raw_slice
                self.tensors.append(
                    ReaderTensor(
                        tname,
                        qtype,
                        np.array(dims, dtype=np.uint32),
                        data_view,
                    )
                )

        def get_field(self, key: str) -> ReaderField | None:
            return self.fields.get(key)

    def _np_dequantize(arr: Any, qtype: int) -> Any:
        lut = np.array(_KVALUES_IQ4NL, dtype=np.float32)
        raw = np.ascontiguousarray(arr).view(np.uint8)
        orig_rows = raw.shape[0] if raw.ndim >= 2 else 1
        if int(qtype) == int(GGMLQuantizationType.IQ4_NL):
            blks = raw.reshape((-1, 18))
            d = blks[:, 0:2].copy().view(np.float16).astype(np.float32)
            qs = blks[:, 2:18]
            lo = lut[qs & 0x0F]
            hi = lut[qs >> 4]
            vals = d * np.concatenate([lo, hi], axis=1)
            return vals.reshape((orig_rows, -1))
        if int(qtype) == int(GGMLQuantizationType.IQ4_XS):
            blks = raw.reshape((-1, 136))
            nb = blks.shape[0]
            d = blks[:, 0:2].copy().view(np.float16).astype(np.float32)
            sh = blks[:, 2:4].copy().view(np.uint16)
            sl_raw = blks[:, 4:8]
            qs = blks[:, 8:136].reshape((nb, 8, 16))
            ib = np.arange(8, dtype=np.uint16)
            sl = np.empty((nb, 8), dtype=np.int32)
            sl[:, 0::2] = sl_raw & 0x0F
            sl[:, 1::2] = (sl_raw >> 4) & 0x0F
            sh_bits = ((sh >> (2 * ib)[None, :]) & 0x03).astype(np.int32)
            ls = (sl | (sh_bits << 4)) - 32
            dl = (d * ls.astype(np.float32))[:, :, None]
            lo = lut[qs & 0x0F]
            hi = lut[qs >> 4]
            vals = dl * np.concatenate([lo, hi], axis=2)
            return vals.reshape((orig_rows, -1))
        raise NotImplementedError(f"NumPy fallback dequant not implemented for qtype={qtype}")

    mod = types.ModuleType("gguf")
    mod.GGMLQuantizationType = GGMLQuantizationType
    mod.GGUFValueType = GGUFValueType
    mod.GGML_QUANT_SIZES = GGML_QUANT_SIZES
    mod.GGUFReader = GGUFReader
    quants_mod = types.ModuleType("gguf.quants")
    quants_mod.dequantize = _np_dequantize
    mod.quants = quants_mod
    sys.modules["gguf"] = mod
    sys.modules["gguf.quants"] = quants_mod

    # Pure-Python wire serializer for `sentencepiece.sentencepiece_model_pb2.ModelProto`
    # when `google.protobuf` is not installed in the venv:
    if "sentencepiece.sentencepiece_model_pb2" not in sys.modules:
        def _varint(val: int) -> bytes:
            if val < 0:
                val += 1 << 64
            out = bytearray()
            while val >= 0x80:
                out.append((val & 0x7F) | 0x80)
                val >>= 7
            out.append(val)
            return bytes(out)

        def _ld_field(field_no: int, payload: bytes) -> bytes:
            return _varint((field_no << 3) | 2) + _varint(len(payload)) + payload

        def _vi_field(field_no: int, val: int) -> bytes:
            return _varint((field_no << 3) | 0) + _varint(int(val))

        class _Piece:
            __slots__ = ("piece", "score", "type")

            def __init__(self) -> None:
                self.piece = ""
                self.score = 0.0
                self.type = 1

        class _TrainerSpec:
            def __init__(self) -> None:
                self.model_type = 1
                self.vocab_size = 8000
                self.max_sentence_length = 4192
                self.byte_fallback = False
                self.eos_id = 2
                self.pad_id = -1

        class _NormalizerSpec:
            def __init__(self) -> None:
                self.add_dummy_prefix = True
                self.remove_extra_whitespaces = True

        class _ModelProto:
            SentencePiece = _Piece

            def __init__(self) -> None:
                self.pieces: list[_Piece] = []
                self.trainer_spec = _TrainerSpec()
                self.normalizer_spec = _NormalizerSpec()

            def SerializeToString(self) -> bytes:
                chunks: list[bytes] = []
                f_pack = struct.Struct("<f").pack
                for p in self.pieces:
                    pb = p.piece.encode("utf-8")
                    body = (
                        b"\x0a" + _varint(len(pb)) + pb
                        + b"\x15" + f_pack(float(p.score))
                        + b"\x18" + _varint(int(p.type))
                    )
                    chunks.append(b"\x0a" + _varint(len(body)) + body)
                ts = self.trainer_spec
                ts_bytes = (
                    _vi_field(3, ts.model_type)
                    + _vi_field(4, ts.vocab_size)
                    + _vi_field(18, ts.max_sentence_length)
                    + _vi_field(35, int(bool(ts.byte_fallback)))
                    + _vi_field(42, ts.eos_id)
                    + _vi_field(43, ts.pad_id)
                )
                chunks.append(_ld_field(2, ts_bytes))
                ns = self.normalizer_spec
                ns_bytes = _vi_field(3, int(bool(ns.add_dummy_prefix))) + _vi_field(
                    4, int(bool(ns.remove_extra_whitespaces))
                )
                chunks.append(_ld_field(3, ns_bytes))
                return b"".join(chunks)

        import sentencepiece as _sp_pkg

        pb2_mod = types.ModuleType("sentencepiece.sentencepiece_model_pb2")
        pb2_mod.ModelProto = _ModelProto
        _sp_pkg.sentencepiece_model_pb2 = pb2_mod
        sys.modules["sentencepiece.sentencepiece_model_pb2"] = pb2_mod


def _load_comfyui_gguf_modules() -> tuple[Any, Any, Any]:
    """Import read-only `city96/ComfyUI-GGUF@1.1.4` (`ops`, `loader`, `dequant`) cleanly."""
    _install_gguf_shim()
    pkg_name = "_comfyui_gguf_1_1_4"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(COMFY_GGUF_DIR)]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg
        for sub in ("dequant", "ops", "loader"):
            spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.{sub}",
                COMFY_GGUF_DIR / f"{sub}.py",
            )
            assert spec is not None and spec.loader is not None
            m = importlib.util.module_from_spec(spec)
            sys.modules[f"{pkg_name}.{sub}"] = m
            spec.loader.exec_module(m)
    return (
        sys.modules[f"{pkg_name}.ops"],
        sys.modules[f"{pkg_name}.loader"],
        sys.modules[f"{pkg_name}.dequant"],
    )


# ==============================================================================
# Quantization Helpers for Mixed-Precision & Dynamic GGUF Builders
# ==============================================================================


def _swizzle_32_4_4_u8(unswizzled_2d: Any) -> Any:
    """Pack `[N, K_blocks]` uint8 scale matrix into `SWIZZLE_32_4_4` layout (`N%128==0, Kb%4==0`)."""
    import torch

    n, kb = unswizzled_2d.shape
    assert n % 128 == 0 and kb % 4 == 0, f"SWIZZLE_32_4_4 expects N%128==0, Kb%4==0, got {(n, kb)}"
    # View [n//128, 4, 32, kb//4, 4] -> permute [0, 3, 2, 1, 4] -> reshape [n, kb]
    t = unswizzled_2d.reshape(n // 128, 4, 32, kb // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return t.reshape(n, kb)


def _quantize_mxfp8(w_f32: Any) -> dict[str, tuple[str, list[int], bytes]]:
    """Quantize `[N, K]` float32 weight into Blackwell `MXFP8` (`F8_E4M3` + `SWIZZLE_32_4_4` `E8M0`)."""
    import torch

    n, k = w_f32.shape
    assert n % 128 == 0 and k % 128 == 0
    kb = k // 32
    blks = w_f32.reshape(n, kb, 32)
    amax = blks.abs().amax(dim=-1).clamp(min=1e-12)
    raw_exp = torch.ceil(torch.log2(amax / 448.0)).to(torch.int32) + 127
    e8m0 = raw_exp.clamp(1, 254).to(torch.uint8)
    scale = torch.pow(2.0, e8m0.to(torch.float32) - 127.0).unsqueeze(-1)
    q_f8 = (blks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(n, k)
    e8m0_swiz = _swizzle_32_4_4_u8(e8m0)
    qjson = b'{"format":"mxfp8"}'
    return {
        ".weight": ("F8_E4M3", [n, k], bytes(q_f8.view(torch.uint8).cpu().numpy().tobytes())),
        ".weight_scale": ("U8", [n, kb], bytes(e8m0_swiz.cpu().numpy().tobytes())),
        ".comfy_quant": ("U8", [len(qjson)], qjson),
    }


def _quantize_nvfp4(w_f32: Any) -> dict[str, tuple[str, list[int], bytes]]:
    """Quantize `[N, K]` float32 weight into Blackwell `NVFP4` (`E2M1` + `F8_E4M3` block scale + `F32` global scale)."""
    import torch

    n, k = w_f32.shape
    assert n % 128 == 0 and k % 64 == 0
    kb = k // 16
    g_amax = float(w_f32.abs().max().item())
    # weight_scale_2 * f8_scale * e2m1_val = w => f8_max=448, e2m1_max=6
    ws2 = max(g_amax / (448.0 * 6.0), 1e-12)
    blks = w_f32.reshape(n, kb, 16)
    b_amax = blks.abs().amax(dim=-1)
    s_f8 = (b_amax / (6.0 * ws2)).clamp(1e-6, 448.0).to(torch.float8_e4m3fn)
    s_eff = (s_f8.to(torch.float32) * ws2).clamp(min=1e-12).unsqueeze(-1)
    scaled = blks / s_eff
    # Nearest E2M1 magnitude lookup: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    mags = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w_f32.device)
    abs_s = scaled.abs().unsqueeze(-1)
    idx = (abs_s - mags).abs().argmin(dim=-1).to(torch.uint8)
    sign = ((scaled < 0) & (idx > 0)).to(torch.uint8) << 3
    nib = (idx | sign).reshape(n, k)
    lo = nib[:, 0::2]
    hi = nib[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()
    s_swiz = _swizzle_32_4_4_u8(s_f8.view(torch.uint8))
    qjson = b'{"format":"nvfp4"}'
    ws2_bytes = struct.pack("<f", ws2)
    return {
        ".weight": ("U8", [n, k // 2], bytes(packed.cpu().numpy().tobytes())),
        ".weight_scale": ("F8_E4M3", [n, kb], bytes(s_swiz.cpu().numpy().tobytes())),
        ".weight_scale_2": ("F32", [], ws2_bytes),
        ".comfy_quant": ("U8", [len(qjson)], qjson),
    }


def _write_raw_safetensors(path: Path, entries: dict[str, tuple[str, list[int], bytes]]) -> None:
    header: dict[str, Any] = {}
    offset = 0
    blobs: list[bytes] = []
    for k, (dt_str, shape, raw) in entries.items():
        header[k] = {
            "dtype": dt_str,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)


def _gguf_quantize_tensor(w_f32: Any, qtype: int) -> bytes:
    """Quantize a PyTorch tensor to GGUF raw block bytes (`F32`, `F16`, `Q8_0`, `Q6_K`, `Q4_K`, `Q3_K`, `Q2_K`, `IQ4_NL`, `IQ4_XS`)."""
    import numpy as np
    import torch

    wf = w_f32.detach().float().contiguous()
    if qtype == 0:  # F32
        return wf.cpu().numpy().astype(np.float32).tobytes()
    if qtype == 1:  # F16
        return wf.to(torch.float16).cpu().numpy().tobytes()
    if qtype == 30:  # BF16
        return wf.to(torch.bfloat16).view(torch.uint16).cpu().numpy().tobytes()

    flat = wf.reshape(-1)
    numel = flat.numel()
    if qtype == 8:  # Q8_0 (32 elems -> 34 bytes: f16 d + 32 int8)
        blks = flat.reshape(-1, 32)
        nb = blks.shape[0]
        d = (blks.abs().amax(dim=1) / 127.0).clamp(min=1e-12).to(torch.float16)
        df = d.float().unsqueeze(1).clamp(min=1e-12)
        q = torch.round(blks / df).clamp(-127, 127).to(torch.int8)
        out = np.empty((nb, 34), dtype=np.uint8)
        out[:, 0:2] = d.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        out[:, 2:34] = q.view(torch.uint8).cpu().numpy()
        return out.tobytes()

    if qtype == 14:  # Q6_K (256 elems -> 210 bytes: ql[128] + qh[64] + scales[16] + f16 d)
        blks = flat.reshape(-1, 256)
        nb = blks.shape[0]
        sub = blks.reshape(nb, 16, 16)
        sub_amax = sub.abs().amax(dim=2)  # [nb, 16], max q mag is 31
        req_sc = sub_amax / 31.0
        d = (req_sc.amax(dim=1) / 127.0).clamp(min=1e-12).to(torch.float16)
        df = d.float().clamp(min=1e-12)
        sc_i8 = torch.round(req_sc / df[:, None]).clamp(1, 127).to(torch.int8)
        eff = (df[:, None] * sc_i8.float()).unsqueeze(2)
        q = (torch.round(sub / eff).clamp(-32, 31).to(torch.int32) + 32).to(torch.uint8)  # [0..63]
        q2 = q.reshape(nb, 2, 128)
        q0 = q2[:, :, 0:32]
        q1 = q2[:, :, 32:64]
        q2s = q2[:, :, 64:96]
        q3 = q2[:, :, 96:128]
        ql_lo = torch.cat([q0 & 0x0F, q1 & 0x0F], dim=2)  # [nb, 2, 64]
        ql_hi = torch.cat([q2s & 0x0F, q3 & 0x0F], dim=2)
        ql = (ql_lo | (ql_hi << 4)).reshape(nb, 128)
        qh = (
            ((q0 >> 4) & 3)
            | (((q1 >> 4) & 3) << 2)
            | (((q2s >> 4) & 3) << 4)
            | (((q3 >> 4) & 3) << 6)
        ).reshape(nb, 64)
        out = np.empty((nb, 210), dtype=np.uint8)
        out[:, 0:128] = ql.cpu().numpy()
        out[:, 128:192] = qh.cpu().numpy()
        out[:, 192:208] = sc_i8.view(torch.uint8).cpu().numpy()
        out[:, 208:210] = d.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        return out.tobytes()

    if qtype == 12:  # Q4_K (256 elems -> 144 bytes: f16 d, f16 dmin, scales[12], qs[128])
        # Symmetric-min encoding with dmin=0, positive scales in [1..63], centered via min shift:
        blks = flat.reshape(-1, 256)
        nb = blks.shape[0]
        sub = blks.reshape(nb, 8, 32)
        mn = (-sub.amin(dim=2)).clamp(min=0.0)  # [nb, 8], subtracted as dm
        shifted = (sub + mn.unsqueeze(2)).clamp(min=0.0)
        mx = shifted.amax(dim=2)
        d = (mx.amax(dim=1) / (63.0 * 15.0)).clamp(min=1e-12).to(torch.float16)
        dmin = (mn.amax(dim=1) / 63.0).clamp(min=1e-12).to(torch.float16)
        df = d.float().clamp(min=1e-12)
        dmf = dmin.float().clamp(min=1e-12)
        sc = torch.round((mx / 15.0) / df[:, None]).clamp(1, 63).to(torch.uint8)  # [nb, 8]
        m = torch.round(mn / dmf[:, None]).clamp(0, 63).to(torch.uint8)  # [nb, 8]
        dl = (df[:, None] * sc.float()).unsqueeze(2)
        dm = (dmf[:, None] * m.float()).unsqueeze(2)
        q = torch.round((sub + dm) / dl).clamp(0, 15).to(torch.uint8)  # [nb, 8, 32]
        q_pair = q.reshape(nb, 4, 2, 32)
        qs = (q_pair[:, :, 0, :] | (q_pair[:, :, 1, :] << 4)).reshape(nb, 128)
        # Pack 6-bit sc[8] and m[8] into scales[12]
        scales = torch.zeros((nb, 12), dtype=torch.uint8, device=wf.device)
        scales[:, 0:4] = sc[:, 0:4] & 0x3F
        scales[:, 4:8] = m[:, 0:4] & 0x3F
        scales[:, 8:12] = (sc[:, 4:8] & 0x0F) | ((m[:, 4:8] & 0x0F) << 4)
        scales[:, 0:4] |= ((sc[:, 4:8] >> 4) & 0x03) << 6
        scales[:, 4:8] |= ((m[:, 4:8] >> 4) & 0x03) << 6
        out = np.empty((nb, 144), dtype=np.uint8)
        out[:, 0:2] = d.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        out[:, 2:4] = dmin.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        out[:, 4:16] = scales.cpu().numpy()
        out[:, 16:144] = qs.cpu().numpy()
        return out.tobytes()

    if qtype == 11:  # Q3_K (256 elems -> 110 bytes: hmask[32], qs[64], scales[12], f16 d)
        blks = flat.reshape(-1, 256)
        nb = blks.shape[0]
        sub = blks.reshape(nb, 16, 16)
        req_sc = sub.abs().amax(dim=2) / 3.0  # q in [-4..3]
        d = (req_sc.amax(dim=1) / 31.0).clamp(min=1e-12).to(torch.float16)
        df = d.float().clamp(min=1e-12)
        sc_s = torch.round(req_sc / df[:, None]).clamp(1, 31).to(torch.int32)  # signed [1..31]
        sc_u = (sc_s + 32).to(torch.uint8)  # [33..63], 6-bit
        dl = (df[:, None] * sc_s.float()).unsqueeze(2)
        q_s = torch.round(sub / dl).clamp(-4, 3).to(torch.int32)  # [-4..3]
        q_u = (q_s + 4).to(torch.uint8).reshape(nb, 2, 4, 32)  # [0..7], [nb, n=2, s=4, l=32]
        qs = (
            (q_u[:, :, 0, :] & 3)
            | ((q_u[:, :, 1, :] & 3) << 2)
            | ((q_u[:, :, 2, :] & 3) << 4)
            | ((q_u[:, :, 3, :] & 3) << 6)
        ).reshape(nb, 64)
        qh_bits = ((q_u >> 2) & 1).reshape(nb, 8, 32)
        hmask = torch.zeros((nb, 32), dtype=torch.uint8, device=wf.device)
        for hb in range(8):
            hmask |= qh_bits[:, hb, :] << hb
        lsc = (sc_u[:, 0:8] & 0x0F) | ((sc_u[:, 8:16] & 0x0F) << 4)  # [nb, 8]
        hsc = (
            ((sc_u[:, 0:4] >> 4) & 3)
            | (((sc_u[:, 4:8] >> 4) & 3) << 2)
            | (((sc_u[:, 8:12] >> 4) & 3) << 4)
            | (((sc_u[:, 12:16] >> 4) & 3) << 6)
        )  # [nb, 4]
        out = np.empty((nb, 110), dtype=np.uint8)
        out[:, 0:32] = hmask.cpu().numpy()
        out[:, 32:96] = qs.cpu().numpy()
        out[:, 96:104] = lsc.cpu().numpy()
        out[:, 104:108] = hsc.cpu().numpy()
        out[:, 108:110] = d.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        return out.tobytes()

    if qtype == 10:  # Q2_K (256 elems -> 84 bytes: scales[16], qs[64], f16 d, f16 dmin)
        blks = flat.reshape(-1, 256)
        nb = blks.shape[0]
        sub = blks.reshape(nb, 16, 16)
        mn = (-sub.amin(dim=2)).clamp(min=0.0)
        shifted = (sub + mn.unsqueeze(2)).clamp(min=0.0)
        mx = shifted.amax(dim=2)
        d = (mx.amax(dim=1) / (15.0 * 3.0)).clamp(min=1e-12).to(torch.float16)
        dmin = (mn.amax(dim=1) / 15.0).clamp(min=1e-12).to(torch.float16)
        df = d.float().clamp(min=1e-12)
        dmf = dmin.float().clamp(min=1e-12)
        sc = torch.round((mx / 3.0) / df[:, None]).clamp(1, 15).to(torch.uint8)
        m = torch.round(mn / dmf[:, None]).clamp(0, 15).to(torch.uint8)
        dl = (df[:, None] * sc.float()).unsqueeze(2)
        dm = (dmf[:, None] * m.float()).unsqueeze(2)
        q = torch.round((sub + dm) / dl).clamp(0, 3).to(torch.uint8).reshape(nb, 2, 4, 32)
        qs = (
            q[:, :, 0, :]
            | (q[:, :, 1, :] << 2)
            | (q[:, :, 2, :] << 4)
            | (q[:, :, 3, :] << 6)
        ).reshape(nb, 64)
        scales = sc | (m << 4)
        out = np.empty((nb, 84), dtype=np.uint8)
        out[:, 0:16] = scales.cpu().numpy()
        out[:, 16:80] = qs.cpu().numpy()
        out[:, 80:82] = d.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        out[:, 82:84] = dmin.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        return out.tobytes()

    lut = torch.tensor(_KVALUES_IQ4NL, dtype=torch.float32, device=wf.device)
    if qtype == 20:  # IQ4_NL (32 elems -> 18 bytes: f16 d + qs[16])
        blks = flat.reshape(-1, 32)
        nb = blks.shape[0]
        d = (blks.abs().amax(dim=1) / 127.0).clamp(min=1e-12).to(torch.float16)
        df = d.float().clamp(min=1e-12).unsqueeze(1)
        norm = blks / df
        idx = (norm.unsqueeze(2) - lut).abs().argmin(dim=2).to(torch.uint8)
        qs = idx[:, 0:16] | (idx[:, 16:32] << 4)
        out = np.empty((nb, 18), dtype=np.uint8)
        out[:, 0:2] = d.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        out[:, 2:18] = qs.cpu().numpy()
        return out.tobytes()

    if qtype == 23:  # IQ4_XS (256 elems -> 136 bytes: f16 d, u16 scales_h, scales_l[4], qs[128])
        blks = flat.reshape(-1, 256)
        nb = blks.shape[0]
        sub = blks.reshape(nb, 8, 32)
        req_sc = sub.abs().amax(dim=2) / 127.0
        d = (req_sc.amax(dim=1) / 31.0).clamp(min=1e-12).to(torch.float16)
        df = d.float().clamp(min=1e-12)
        ls_s = torch.round(req_sc / df[:, None]).clamp(1, 31).to(torch.int32)
        ls_u = ls_s + 32  # [33..63], 6-bit in int32 (PyTorch CUDA lacks bitwise ops on uint16)
        dl = (df[:, None] * ls_s.float()).unsqueeze(2)
        norm = sub / dl
        idx = (norm.unsqueeze(3) - lut).abs().argmin(dim=3).to(torch.uint8)  # [nb, 8, 32]
        qs = (idx[:, :, 0:16] | (idx[:, :, 16:32] << 4)).reshape(nb, 128)
        scales_l = ((ls_u[:, 0::2] & 0x0F) | ((ls_u[:, 1::2] & 0x0F) << 4)).to(torch.uint8)
        scales_h_i32 = torch.zeros((nb,), dtype=torch.int32, device=wf.device)
        for ib in range(8):
            scales_h_i32 |= ((ls_u[:, ib] >> 4) & 0x03) << (2 * ib)
        scales_h = scales_h_i32.to(torch.uint16)
        out = np.empty((nb, 136), dtype=np.uint8)
        out[:, 0:2] = d.view(torch.uint16).cpu().numpy().view(np.uint8).reshape(nb, 2)
        out[:, 2:4] = scales_h.cpu().numpy().view(np.uint8).reshape(nb, 2)
        out[:, 4:8] = scales_l.cpu().numpy()
        out[:, 8:136] = qs.cpu().numpy()
        return out.tobytes()

    raise ValueError(f"Unsupported GGUF quant type {qtype}")


def _write_gguf_v3(
    path: Path,
    arch: str,
    tensors: list[tuple[str, int, list[int], bytes]],
) -> None:
    """Write a standard GGUF v3 file (`general.architecture = arch`). `shape` is PyTorch order."""
    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), 1))
    # KV 0: general.architecture = arch
    kb = b"general.architecture"
    vb = arch.encode("utf-8")
    hdr.extend(struct.pack("<Q", len(kb)))
    hdr.extend(kb)
    hdr.extend(struct.pack("<IQ", 8, len(vb)))
    hdr.extend(vb)

    data_chunks: list[bytes] = []
    rel_off = 0
    for name, qtype, pt_shape, raw in tensors:
        pad = (32 - (rel_off % 32)) % 32
        if pad:
            data_chunks.append(b"\x00" * pad)
            rel_off += pad
        nb = name.encode("utf-8")
        ne = list(reversed(pt_shape)) if pt_shape else [1]
        hdr.extend(struct.pack("<Q", len(nb)))
        hdr.extend(nb)
        hdr.extend(struct.pack("<I", len(ne)))
        for d in ne:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", int(qtype), rel_off))
        data_chunks.append(raw)
        rel_off += len(raw)

    while len(hdr) % 32 != 0:
        hdr.append(0)

    with open(path, "wb") as f:
        f.write(hdr)
        for c in data_chunks:
            f.write(c)


# ==============================================================================
# Suite 1: 8-Encoding Mixed-Precision DiT Torture Test
# ==============================================================================


def run_suite1_mixed_precision_torture(client: Any, tmp_dir: Path) -> dict[str, Any]:
    import torch
    from safetensors import safe_open

    print("[v13] Suite 1: 8-Encoding Mixed-Precision DiT Torture Test (FP32+BF16+FP16+FP8+FP8_SVD+MXFP8+INT8+NVFP4)...")
    src_path = MODELS / "diffusion_models/z_image_turbo_bf16.safetensors"

    # Keep 1 noise_refiner + 1 context_refiner + 2 main joint layers of real Z-Image-Turbo (dim=3840)
    keep_prefixes = (
        "x_embedder.",
        "t_embedder.",
        "cap_embedder.",
        "final_layer.",
        "x_pad_token",
        "cap_pad_token",
        "noise_refiner.0.",
        "context_refiner.0.",
        "layers.0.",
        "layers.1.",
    )

    ref_entries: dict[str, tuple[str, list[int], bytes]] = {}
    mix_entries: dict[str, tuple[str, list[int], bytes]] = {}
    format_counts: dict[str, int] = {
        "FP32": 0,
        "BF16": 0,
        "FP16": 0,
        "FP8": 0,
        "FP8_SVD": 0,
        "MXFP8": 0,
        "INT8": 0,
        "NVFP4": 0,
    }

    with safe_open(str(src_path), framework="pt", device="cuda") as f:
        for k in f.keys():
            ks = k[len("model.diffusion_model.") :] if k.startswith("model.diffusion_model.") else k
            if not ks.startswith(keep_prefixes):
                continue
            t = f.get_tensor(k)
            # Reference file keeps original BF16/F32 tensors
            if t.dtype == torch.bfloat16:
                ref_entries[k] = ("BF16", list(t.shape), bytes(t.view(torch.uint16).cpu().numpy().tobytes()))
            else:
                tf = t.float().contiguous()
                ref_entries[k] = ("F32", list(tf.shape), bytes(tf.cpu().numpy().tobytes()))

            # Assign distinct storage/compute formats across layers & fused SwiGLU [w1, w3] siblings!
            if not k.endswith(".weight") or t.ndim != 2:
                mix_entries[k] = ref_entries[k]
                continue

            base = k[: -len(".weight")]
            wf = t.float().contiguous()
            n, kk = wf.shape

            if any(
                ks.startswith(p)
                for p in (
                    "final_layer.",
                    "t_embedder.",
                    "layers.0.attention.out.",
                    "layers.1.feed_forward.w1.",  # Fused via MixedSiblings with NVFP4 w3!
                )
            ):
                mix_entries[k] = ("F32", [n, kk], bytes(wf.cpu().numpy().tobytes()))
                format_counts["FP32"] += 1
            elif ks.startswith("context_refiner.0.attention."):
                wh = wf.to(torch.float16).contiguous()
                mix_entries[k] = ("F16", [n, kk], bytes(wh.view(torch.uint16).cpu().numpy().tobytes()))
                format_counts["FP16"] += 1
            elif ks in ("layers.0.attention.qkv.weight", "layers.0.feed_forward.w3.weight"):
                # Standard FP8 (note w3 is fused via MixedSiblings with MXFP8 w1!)
                sc = float((wf.abs().max().item() / 448.0) or 1e-6)
                qf8 = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                mix_entries[k] = ("F8_E4M3", [n, kk], bytes(qf8.view(torch.uint8).cpu().numpy().tobytes()))
                mix_entries[base + ".weight_scale"] = ("F32", [1], struct.pack("<f", sc))
                format_counts["FP8"] += 1
            elif ks == "layers.1.attention.qkv.weight":
                # FP8 + learned SVD residual (.scale_weight + .svd_up + .svd_down)
                sc = float((wf.abs().max().item() / 448.0) or 1e-6)
                qf8 = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                resid = wf - qf8.float() * sc
                u, s, vh = torch.linalg.svd(resid, full_matrices=False)
                r = 16
                svd_up = (u[:, :r] * s[:r].unsqueeze(0)).to(torch.bfloat16).contiguous()
                svd_dn = vh[:r, :].to(torch.bfloat16).contiguous()
                mix_entries[k] = ("F8_E4M3", [n, kk], bytes(qf8.view(torch.uint8).cpu().numpy().tobytes()))
                mix_entries[base + ".scale_weight"] = ("F32", [1], struct.pack("<f", sc))
                mix_entries[base + ".svd_up"] = (
                    "BF16",
                    [n, r],
                    bytes(svd_up.view(torch.uint16).cpu().numpy().tobytes()),
                )
                mix_entries[base + ".svd_down"] = (
                    "BF16",
                    [r, kk],
                    bytes(svd_dn.view(torch.uint16).cpu().numpy().tobytes()),
                )
                format_counts["FP8_SVD"] += 1
            elif ks == "layers.0.feed_forward.w1.weight":
                # Blackwell MXFP8 (fused via MixedSiblings with FP8 w3!)
                for suf, entry in _quantize_mxfp8(wf).items():
                    mix_entries[base + suf] = entry
                format_counts["MXFP8"] += 1
            elif ks in ("layers.0.feed_forward.w2.weight", "context_refiner.0.feed_forward.w2.weight"):
                # Per-channel INT8 (ConvRot / W8A8)
                row_sc = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
                qi8 = torch.round(wf / row_sc.unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
                mix_entries[k] = ("I8", [n, kk], bytes(qi8.view(torch.uint8).cpu().numpy().tobytes()))
                mix_entries[base + ".weight_scale"] = (
                    "F32",
                    [n],
                    bytes(row_sc.float().cpu().numpy().tobytes()),
                )
                format_counts["INT8"] += 1
            elif ks in ("layers.1.feed_forward.w3.weight", "layers.1.feed_forward.w2.weight"):
                # Blackwell NVFP4 (w3 is fused via MixedSiblings with FP32 w1!)
                for suf, entry in _quantize_nvfp4(wf).items():
                    mix_entries[base + suf] = entry
                format_counts["NVFP4"] += 1
            else:
                mix_entries[k] = ref_entries[k]
                format_counts["BF16"] += 1

    assert all(v > 0 for v in format_counts.values()), f"Missing format in torture test: {format_counts}"

    ref_ckpt = tmp_dir / "nextdit_ref_bf16.safetensors"
    mix_ckpt = tmp_dir / "nextdit_8way_mixed.safetensors"
    _write_raw_safetensors(ref_ckpt, ref_entries)
    _write_raw_safetensors(mix_ckpt, mix_entries)

    torch.manual_seed(202613)
    x = torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.float32)
    ctx = torch.randn(1, 48, 2560, device="cuda", dtype=torch.float32)

    r_ref = client.diffusion_step(ref_ckpt, x, ctx, timesteps=[0.6], zero_copy_cuda_ipc=True)
    out_ref = r_ref.ipc_output.clone()
    ref_vmm = int(r_ref.header["allocated_vmm_bytes"])
    client.evict()

    r_mix_cold = client.diffusion_step(mix_ckpt, x, ctx, timesteps=[0.6], zero_copy_cuda_ipc=True)
    _ = client.diffusion_step(mix_ckpt, x, ctx, timesteps=[0.6], zero_copy_cuda_ipc=True)
    r_mix = client.diffusion_step(mix_ckpt, x, ctx, timesteps=[0.6], zero_copy_cuda_ipc=True)
    out_mix = r_mix.ipc_output.clone()
    mix_vmm = int(r_mix.header["allocated_vmm_bytes"])
    client.evict()

    cos, max_diff = _cos_and_diff(out_mix, out_ref)
    assert cos > 0.995, f"8-way mixed DiT torture test cosine {cos} < 0.995"

    res = {
        "family": r_mix.header["family"],
        "format_layer_counts": format_counts,
        "mixed_siblings_pairs_tested": [
            "layers.0.feed_forward.[w1=MXFP8, w3=FP8]",
            "layers.1.feed_forward.[w1=FP32, w3=NVFP4]",
        ],
        "cold_load_and_step_ms": float(r_mix_cold.header["total_ms"]),
        "warm_step_exec_ms": float(r_mix.header["exec_ms"]),
        "mixed_vmm_mib": mix_vmm / (1024**2),
        "bf16_ref_vmm_mib": ref_vmm / (1024**2),
        "cosine_vs_bf16_ref": cos,
        "max_abs_diff_vs_bf16_ref": max_diff,
    }
    print("  ->", json.dumps(res, indent=2))
    return res


# ==============================================================================
# Suite 2: Real `flux1-dev-Q8_0.gguf` Head-to-Head vs `ComfyUI-GGUF@1.1.4`
# ==============================================================================


def run_suite2_flux_gguf_vs_comfy(budget_gib: float) -> dict[str, Any]:
    import torch
    import comfy.model_management as mm
    import comfy.sd

    print("[v13] Suite 2: Real flux1-dev-Q8_0.gguf (12.7 GB) dinkster-runtime vs ComfyUI-GGUF@1.1.4...")
    flux_gguf = MODELS / "diffusion_models/flux1-dev-Q8_0.gguf"

    torch.manual_seed(777)
    x_512 = torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.bfloat16)
    x_1024 = torch.randn(1, 16, 128, 128, device="cuda", dtype=torch.bfloat16)
    ctx = torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(1, 768, device="cuda", dtype=torch.bfloat16)
    t_val = 0.75
    g_val = 3.5

    # 1. Measure dinkster-runtime (zero-copy CUDA IPC BF16 in & out!)
    with spawn_dinkster_daemon(budget_gib=budget_gib, cli_bin=CLI_BIN) as client:
        t0 = time.perf_counter()
        r_cold = client.diffusion_step(
            flux_gguf,
            x_512,
            ctx,
            pooled=y,
            guidance=g_val,
            timesteps=[t_val],
            zero_copy_cuda_ipc=True,
        )
        dk_cold_ms = (time.perf_counter() - t0) * 1000.0

        # Warm 512x512
        for _ in range(2):
            _ = client.diffusion_step(
                flux_gguf, x_512, ctx, pooled=y, guidance=g_val, timesteps=[t_val], zero_copy_cuda_ipc=True
            )
        dk_512_times = []
        dk_512_exec = []
        out_dk_512 = None
        for _ in range(5):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            r = client.diffusion_step(
                flux_gguf, x_512, ctx, pooled=y, guidance=g_val, timesteps=[t_val], zero_copy_cuda_ipc=True
            )
            torch.cuda.synchronize()
            dk_512_times.append((time.perf_counter() - ts) * 1000.0)
            dk_512_exec.append(float(r.header["exec_ms"]))
            out_dk_512 = r.ipc_output.clone()
        dk_vmm_512 = int(r.header["allocated_vmm_bytes"])

        # Warm 1024x1024
        for _ in range(2):
            _ = client.diffusion_step(
                flux_gguf, x_1024, ctx, pooled=y, guidance=g_val, timesteps=[t_val], zero_copy_cuda_ipc=True
            )
        dk_1024_times = []
        dk_1024_exec = []
        out_dk_1024 = None
        for _ in range(5):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            r = client.diffusion_step(
                flux_gguf, x_1024, ctx, pooled=y, guidance=g_val, timesteps=[t_val], zero_copy_cuda_ipc=True
            )
            torch.cuda.synchronize()
            dk_1024_times.append((time.perf_counter() - ts) * 1000.0)
            dk_1024_exec.append(float(r.header["exec_ms"]))
            out_dk_1024 = r.ipc_output.clone()
        dk_vmm_1024 = int(r.header["allocated_vmm_bytes"])
        client.evict()

    # 2. Measure upstream ComfyUI + city96/ComfyUI-GGUF@1.1.4
    gguf_ops, gguf_loader, _ = _load_comfyui_gguf_modules()
    from _comfyui_gguf_1_1_4.ops import GGMLOps

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t_vec = torch.tensor([t_val], device="cuda", dtype=torch.float32)
    g_vec = torch.tensor([g_val], device="cuda", dtype=torch.float32)

    with torch.inference_mode():
        t_c0 = time.perf_counter()
        ops = GGMLOps()
        sd = gguf_loader.gguf_sd_loader(str(flux_gguf))
        patcher = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"custom_operations": ops})
        mm.load_models_gpu([patcher])
        dm = patcher.model.diffusion_model
        _ = dm(x_512, timestep=t_vec, context=ctx, y=y, guidance=g_vec)
        torch.cuda.synchronize()
        comfy_cold_ms = (time.perf_counter() - t_c0) * 1000.0

        # Warm 512x512
        for _ in range(2):
            _ = dm(x_512, timestep=t_vec, context=ctx, y=y, guidance=g_vec)
        torch.cuda.synchronize()
        comfy_512_times = []
        out_comfy_512 = None
        for _ in range(5):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out_comfy_512 = dm(x_512, timestep=t_vec, context=ctx, y=y, guidance=g_vec)
            torch.cuda.synchronize()
            comfy_512_times.append((time.perf_counter() - ts) * 1000.0)
        comfy_peak_512 = int(torch.cuda.max_memory_allocated())

        # Warm 1024x1024
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            _ = dm(x_1024, timestep=t_vec, context=ctx, y=y, guidance=g_vec)
        torch.cuda.synchronize()
        comfy_1024_times = []
        out_comfy_1024 = None
        for _ in range(5):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            out_comfy_1024 = dm(x_1024, timestep=t_vec, context=ctx, y=y, guidance=g_vec)
            torch.cuda.synchronize()
            comfy_1024_times.append((time.perf_counter() - ts) * 1000.0)
        comfy_peak_1024 = int(torch.cuda.max_memory_allocated())

    cos_512, diff_512 = _cos_and_diff(out_dk_512, out_comfy_512)
    cos_1024, diff_1024 = _cos_and_diff(out_dk_1024, out_comfy_1024)
    assert cos_512 > 0.9995, f"Flux GGUF 512x512 parity vs ComfyUI-GGUF cos={cos_512}"
    assert cos_1024 > 0.9995, f"Flux GGUF 1024x1024 parity vs ComfyUI-GGUF cos={cos_1024}"

    del dm, patcher, sd, out_comfy_512, out_comfy_1024
    mm.unload_all_models()
    gc.collect()
    torch.cuda.empty_cache()

    dk_512_med = statistics.median(dk_512_exec)
    dk_512_ipc_med = statistics.median(dk_512_times)
    cf_512_med = statistics.median(comfy_512_times)

    dk_1024_med = statistics.median(dk_1024_exec)
    dk_1024_ipc_med = statistics.median(dk_1024_times)
    cf_1024_med = statistics.median(comfy_1024_times)

    res = {
        "checkpoint": str(flux_gguf.name),
        "dinkster_cold_load_and_step_ms": dk_cold_ms,
        "comfyui_gguf_cold_load_and_step_ms": comfy_cold_ms,
        "cold_load_speedup": comfy_cold_ms / max(dk_cold_ms, 1e-6),
        "res_512x512": {
            "dinkster_exec_median_ms": dk_512_med,
            "dinkster_ipc_wall_median_ms": dk_512_ipc_med,
            "comfyui_gguf_median_ms": cf_512_med,
            "speedup_exec_vs_comfyui_gguf": cf_512_med / max(dk_512_med, 1e-6),
            "speedup_ipc_wall_vs_comfyui_gguf": cf_512_med / max(dk_512_ipc_med, 1e-6),
            "dinkster_vmm_gib": dk_vmm_512 / (1024**3),
            "comfyui_gguf_peak_vram_gib": comfy_peak_512 / (1024**3),
            "cosine_vs_comfyui_gguf": cos_512,
            "max_abs_diff": diff_512,
        },
        "res_1024x1024": {
            "dinkster_exec_median_ms": dk_1024_med,
            "dinkster_ipc_wall_median_ms": dk_1024_ipc_med,
            "comfyui_gguf_median_ms": cf_1024_med,
            "speedup_exec_vs_comfyui_gguf": cf_1024_med / max(dk_1024_med, 1e-6),
            "speedup_ipc_wall_vs_comfyui_gguf": cf_1024_med / max(dk_1024_ipc_med, 1e-6),
            "dinkster_vmm_gib": dk_vmm_1024 / (1024**3),
            "comfyui_gguf_peak_vram_gib": comfy_peak_1024 / (1024**3),
            "cosine_vs_comfyui_gguf": cos_1024,
            "max_abs_diff": diff_1024,
        },
    }
    print("  ->", json.dumps(res, indent=2))
    return res


# ==============================================================================
# Suite 3: Real `umt5-xxl-encoder-Q8_0.gguf` Head-to-Head vs `ComfyUI-GGUF@1.1.4`
# ==============================================================================


def run_suite3_umt5_gguf_vs_comfy(budget_gib: float) -> dict[str, Any]:
    import torch
    import comfy.model_management as mm
    import comfy.sd

    print("[v13] Suite 3: Real umt5-xxl-encoder-Q8_0.gguf (6.04 GB) dinkster-runtime vs ComfyUI-GGUF@1.1.4...")
    umt5_gguf = MODELS / "text_encoders/umt5-xxl-encoder-Q8_0.gguf"
    umt5_fp16 = MODELS / "text_encoders/umt5_xxl_fp16.safetensors"
    prompt = (
        "A cinematic wide establishing shot of a neon-lit cyberpunk night market in heavy rain, "
        "reflections shimmering across wet cobblestones, volumetric steam rising from street food stalls, "
        "anachronistic brass clockwork signage, crisp shallow depth of field, shot on 65mm film."
    )

    # 1. Measure dinkster-runtime (standalone embedded GGUF SentencePiece Unigram vocab + 0 embedding VRAM!)
    with spawn_dinkster_daemon(budget_gib=budget_gib, cli_bin=CLI_BIN) as client:
        t0 = time.perf_counter()
        r_cold = client.encode_text("t5", umt5_gguf, prompt=prompt)
        dk_cold_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(2):
            _ = client.encode_text("t5", umt5_gguf, prompt=prompt)
        dk_wall_times = []
        dk_exec_times = []
        out_dk_gguf = None
        for _ in range(5):
            ts = time.perf_counter()
            r = client.encode_text("t5", umt5_gguf, prompt=prompt)
            dk_wall_times.append((time.perf_counter() - ts) * 1000.0)
            dk_exec_times.append(float(r.header["exec_ms"]))
            out_dk_gguf = r.tensors["hidden_states"].to_torch()
        dk_vmm = int(r.header.get("allocated_vmm_bytes", client.status()["allocated_vmm_bytes"]))
        client.evict()

        r_fp16 = client.encode_text("t5", umt5_fp16, prompt=prompt)
        out_dk_fp16 = r_fp16.tensors["hidden_states"].to_torch()
        client.evict()

    # 2. Measure upstream ComfyUI + city96/ComfyUI-GGUF@1.1.4 (CLIPLoaderGGUF, type="wan")
    gguf_ops, gguf_loader, _ = _load_comfyui_gguf_modules()
    from _comfyui_gguf_1_1_4.ops import GGMLOps

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        t_c0 = time.perf_counter()
        sd = gguf_loader.gguf_clip_loader(str(umt5_gguf))
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type=comfy.sd.CLIPType.WAN,
            state_dicts=[sd],
            model_options={
                "custom_operations": GGMLOps,
                "initial_device": mm.text_encoder_offload_device(),
            },
        )
        tokens = clip.tokenize(prompt)
        out_comfy = clip.encode_from_tokens(tokens)
        torch.cuda.synchronize()
        comfy_cold_ms = (time.perf_counter() - t_c0) * 1000.0

        for _ in range(2):
            toks = clip.tokenize(prompt)
            _ = clip.encode_from_tokens(toks)
        torch.cuda.synchronize()

        comfy_times = []
        for _ in range(5):
            torch.cuda.synchronize()
            ts = time.perf_counter()
            toks = clip.tokenize(prompt)
            out_comfy = clip.encode_from_tokens(toks)
            torch.cuda.synchronize()
            comfy_times.append((time.perf_counter() - ts) * 1000.0)
        comfy_peak = int(torch.cuda.max_memory_allocated())

    cos_vs_comfy, diff_vs_comfy = _cos_and_diff(out_dk_gguf, out_comfy)
    cos_vs_fp16, diff_vs_fp16 = _cos_and_diff(out_dk_gguf, out_dk_fp16)
    assert cos_vs_comfy > 0.999, f"UMT5 GGUF parity vs ComfyUI-GGUF cos={cos_vs_comfy}"
    assert cos_vs_fp16 > 0.999, f"UMT5 GGUF parity vs FP16 cos={cos_vs_fp16}"

    del clip, sd, out_comfy
    mm.unload_all_models()
    gc.collect()
    torch.cuda.empty_cache()

    dk_exec_med = statistics.median(dk_exec_times)
    dk_wall_med = statistics.median(dk_wall_times)
    cf_med = statistics.median(comfy_times)

    res = {
        "checkpoint": str(umt5_gguf.name),
        "output_shape": list(out_dk_gguf.shape),
        "dinkster_cold_load_and_encode_ms": dk_cold_ms,
        "comfyui_gguf_cold_load_and_encode_ms": comfy_cold_ms,
        "cold_load_speedup": comfy_cold_ms / max(dk_cold_ms, 1e-6),
        "dinkster_exec_median_ms": dk_exec_med,
        "dinkster_wall_median_ms": dk_wall_med,
        "comfyui_gguf_median_ms": cf_med,
        "speedup_exec_vs_comfyui_gguf": cf_med / max(dk_exec_med, 1e-6),
        "speedup_wall_vs_comfyui_gguf": cf_med / max(dk_wall_med, 1e-6),
        "dinkster_vmm_gib": dk_vmm / (1024**3),
        "comfyui_gguf_peak_vram_gib": comfy_peak / (1024**3),
        "vram_savings_ratio_vs_comfyui_gguf": comfy_peak / max(dk_vmm, 1),
        "cosine_vs_comfyui_gguf": cos_vs_comfy,
        "max_abs_diff_vs_comfyui_gguf": diff_vs_comfy,
        "cosine_vs_umt5_fp16": cos_vs_fp16,
        "max_abs_diff_vs_umt5_fp16": diff_vs_fp16,
    }
    print("  ->", json.dumps(res, indent=2))
    return res


# ==============================================================================
# Suite 4: Unsloth Dynamic 2.0-Style Mixed `.gguf` DiT vs `ComfyUI-GGUF@1.1.4`
# ==============================================================================


def _build_dynamic_flux_ggufs(tmp_dir: Path) -> tuple[Path, Path, dict[str, int], dict[str, int]]:
    """Build two 2-double + 4-single block Flux `.gguf` files from real `flux1-dev.safetensors`."""
    from safetensors import safe_open

    src_path = MODELS / "diffusion_models/flux1-dev.safetensors"
    keep_prefixes = (
        "img_in.",
        "txt_in.",
        "time_in.",
        "vector_in.",
        "guidance_in.",
        "final_layer.",
        "double_blocks.0.",
        "double_blocks.1.",
        "single_blocks.0.",
        "single_blocks.1.",
        "single_blocks.2.",
        "single_blocks.3.",
    )

    tensors_k: list[tuple[str, int, list[int], bytes]] = []
    tensors_iq: list[tuple[str, int, list[int], bytes]] = []
    counts_k: dict[str, int] = {}
    counts_iq: dict[str, int] = {}

    qname = {
        0: "F32",
        1: "F16",
        8: "Q8_0",
        10: "Q2_K",
        11: "Q3_K",
        12: "Q4_K",
        14: "Q6_K",
        20: "IQ4_NL",
        23: "IQ4_XS",
    }

    with safe_open(str(src_path), framework="pt", device="cuda") as f:
        for k in f.keys():
            ks = k[len("model.diffusion_model.") :] if k.startswith("model.diffusion_model.") else k
            if not ks.startswith(keep_prefixes):
                continue
            t = f.get_tensor(k)
            shape = list(t.shape)

            # Biases, 1D norms, & stems stay in F32 (matching Unsloth UD-Q4_K_XL sensitivity policy!)
            if t.ndim != 2 or not ks.endswith(".weight"):
                qt_k = 0
                qt_iq = 0
            elif ks.startswith(("img_in.", "txt_in.", "time_in.", "vector_in.", "guidance_in.", "final_layer.")):
                qt_k = 0  # F32 full-precision stems & final head
                qt_iq = 0
            elif ".img_mod." in ks or ".txt_mod." in ks or ".modulation." in ks:
                qt_k = 1  # F16 AdaLN modulation
                qt_iq = 1
            elif ".img_attn." in ks:
                qt_k = 8  # Q8_0 image attention QKV & out proj
                qt_iq = 8
            elif ".txt_attn." in ks or ks.startswith("single_blocks.0.linear1"):
                qt_k = 14  # Q6_K text attention & entry single-stream linear1
                qt_iq = 14
            elif ks in ("double_blocks.0.img_mlp.0.weight", "single_blocks.1.linear1.weight"):
                qt_k = 12  # Q4_K in K-quant mix
                qt_iq = 23  # IQ4_XS in Unsloth UD i-quant mix!
            elif ks in ("double_blocks.1.img_mlp.0.weight", "single_blocks.2.linear1.weight"):
                qt_k = 11  # Q3_K in K-quant mix
                qt_iq = 20  # IQ4_NL in Unsloth UD i-quant mix!
            elif ks.endswith(".linear2.weight"):
                qt_k = 12  # Q4_K down-projections
                qt_iq = 12
            elif ks in ("double_blocks.0.img_mlp.2.weight", "double_blocks.1.img_mlp.2.weight"):
                qt_k = 11  # Q3_K
                qt_iq = 11
            else:
                qt_k = 10  # Q2_K on least-sensitive txt_mlp & tail single_blocks.3.linear1
                qt_iq = 10

            raw_k = _gguf_quantize_tensor(t, qt_k)
            raw_iq = raw_k if qt_iq == qt_k else _gguf_quantize_tensor(t, qt_iq)
            tensors_k.append((ks, qt_k, shape, raw_k))
            tensors_iq.append((ks, qt_iq, shape, raw_iq))
            counts_k[qname[qt_k]] = counts_k.get(qname[qt_k], 0) + 1
            counts_iq[qname[qt_iq]] = counts_iq.get(qname[qt_iq], 0) + 1

    path_k = tmp_dir / "flux_unsloth_dynamic_kquant_mix.gguf"
    path_iq = tmp_dir / "flux_unsloth_dynamic_ud_iq4_mix.gguf"
    _write_gguf_v3(path_k, "flux", tensors_k)
    _write_gguf_v3(path_iq, "flux", tensors_iq)
    return path_k, path_iq, counts_k, counts_iq


def run_suite4_dynamic_gguf_vs_comfy(budget_gib: float, tmp_dir: Path) -> dict[str, Any]:
    import torch
    import comfy.model_management as mm
    import comfy.sd

    print("[v13] Suite 4: Unsloth Dynamic 2.0-Style Mixed .gguf DiT dinkster-runtime vs ComfyUI-GGUF@1.1.4...")
    path_k, path_iq, counts_k, counts_iq = _build_dynamic_flux_ggufs(tmp_dir)
    torch.cuda.empty_cache()

    torch.manual_seed(909)
    x = torch.randn(1, 16, 128, 128, device="cuda", dtype=torch.bfloat16)
    ctx = torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(1, 768, device="cuda", dtype=torch.bfloat16)
    t_val = 0.75
    g_val = 3.5

    dk_outs: dict[str, Any] = {}
    dk_stats: dict[str, dict[str, float]] = {}

    with spawn_dinkster_daemon(budget_gib=budget_gib, cli_bin=CLI_BIN) as client:
        for tag, ckpt in (("dynamic_kquant_mix", path_k), ("dynamic_ud_iq4_mix", path_iq)):
            for _ in range(2):
                _ = client.diffusion_step(
                    ckpt, x, ctx, pooled=y, guidance=g_val, timesteps=[t_val], zero_copy_cuda_ipc=True
                )
            wall_t = []
            exec_t = []
            out = None
            for _ in range(5):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                r = client.diffusion_step(
                    ckpt, x, ctx, pooled=y, guidance=g_val, timesteps=[t_val], zero_copy_cuda_ipc=True
                )
                torch.cuda.synchronize()
                wall_t.append((time.perf_counter() - ts) * 1000.0)
                exec_t.append(float(r.header["exec_ms"]))
                out = r.ipc_output.clone()
            dk_outs[tag] = out
            dk_stats[tag] = {
                "exec_ms": statistics.median(exec_t),
                "ipc_wall_ms": statistics.median(wall_t),
                "vmm_mib": int(r.header["allocated_vmm_bytes"]) / (1024**2),
            }
            client.evict()

    gguf_ops, gguf_loader, _ = _load_comfyui_gguf_modules()
    from _comfyui_gguf_1_1_4.ops import GGMLOps

    t_vec = torch.tensor([t_val], device="cuda", dtype=torch.float32)
    g_vec = torch.tensor([g_val], device="cuda", dtype=torch.float32)

    out_summary: dict[str, Any] = {}
    for tag, ckpt, qcounts, n_iters in (
        ("dynamic_kquant_mix", path_k, counts_k, 5),
        ("dynamic_ud_iq4_mix", path_iq, counts_iq, 3),
    ):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            ops = GGMLOps()
            sd = gguf_loader.gguf_sd_loader(str(ckpt))
            patcher = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"custom_operations": ops})
            mm.load_models_gpu([patcher])
            dm = patcher.model.diffusion_model
            _ = dm(x, timestep=t_vec, context=ctx, y=y, guidance=g_vec)
            torch.cuda.synchronize()
            cf_t = []
            out_cf = None
            for _ in range(n_iters):
                torch.cuda.synchronize()
                ts = time.perf_counter()
                out_cf = dm(x, timestep=t_vec, context=ctx, y=y, guidance=g_vec)
                torch.cuda.synchronize()
                cf_t.append((time.perf_counter() - ts) * 1000.0)
            cf_peak = int(torch.cuda.max_memory_allocated())

        cos, diff = _cos_and_diff(dk_outs[tag], out_cf)
        assert cos > 0.9995, f"Dynamic GGUF {tag} parity vs ComfyUI-GGUF cos={cos}"
        cf_med = statistics.median(cf_t)
        dks = dk_stats[tag]
        out_summary[tag] = {
            "qtype_tensor_counts": qcounts,
            "resolution": "1024x1024 (2 double + 4 single Flux blocks)",
            "dinkster_exec_median_ms": dks["exec_ms"],
            "dinkster_ipc_wall_median_ms": dks["ipc_wall_ms"],
            "comfyui_gguf_median_ms": cf_med,
            "speedup_exec_vs_comfyui_gguf": cf_med / max(dks["exec_ms"], 1e-6),
            "speedup_ipc_wall_vs_comfyui_gguf": cf_med / max(dks["ipc_wall_ms"], 1e-6),
            "dinkster_vmm_mib": dks["vmm_mib"],
            "comfyui_gguf_peak_vram_mib": cf_peak / (1024**2),
            "cosine_vs_comfyui_gguf": cos,
            "max_abs_diff": diff,
        }
        del dm, patcher, sd, out_cf
        mm.unload_all_models()
        gc.collect()
        torch.cuda.empty_cache()

    print("  ->", json.dumps(out_summary, indent=2))
    return out_summary


def main() -> None:
    import torch

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.startswith("GPU-"):
        raise RuntimeError(f"Must run inside gpu-claim (CUDA_VISIBLE_DEVICES={vis!r})")

    budget_gib = 82.0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="dk_v13_bench_"))
    try:
        summary: dict[str, Any] = {
            "cuda_visible_devices": vis,
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "comfyui_gguf_version": "city96/ComfyUI-GGUF@1.1.4",
        }
        with spawn_dinkster_daemon(budget_gib=budget_gib, cli_bin=CLI_BIN) as client:
            summary["suite1_mixed_precision_8way_torture"] = run_suite1_mixed_precision_torture(client, tmp_dir)
            client.evict()
        torch.cuda.empty_cache()

        summary["suite2_flux1_dev_q8_0_gguf_vs_comfyui_gguf"] = run_suite2_flux_gguf_vs_comfy(budget_gib)
        summary["suite3_umt5_xxl_q8_0_gguf_vs_comfyui_gguf"] = run_suite3_umt5_gguf_vs_comfy(budget_gib)
        summary["suite4_unsloth_dynamic_gguf_vs_comfyui_gguf"] = run_suite4_dynamic_gguf_vs_comfy(
            budget_gib, tmp_dir
        )

        out_path = OUT_DIR / "v13_summary.json"
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
        print(f"\n[v13] Saved complete benchmark summary to {out_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
