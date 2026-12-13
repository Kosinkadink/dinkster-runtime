"""Declare a model as a stem, one repeated block and a head, and run it on dinkster-runtime.

A node pack describes its transformer with `BlockGraphBuilder`: named token tensors and macro
ops bound to checkpoint keys. `BlockGraphEngine` checks the description against the checkpoint
before it takes any device memory, then runs it with the runtime's kernels and block streaming.
No Rust is written for the model.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any

from .patcher import DinksterBackend, _get_ffi


class BlockGraphValidationError(ValueError):
    """The graph does not fit itself or the checkpoint. Nothing was allocated on the device."""

    def __init__(self, detail: dict[str, Any]):
        self.code: str = detail.get("code", "")
        self.op_index: int | None = detail.get("op_index")
        self.op_kind: str | None = detail.get("op_kind")
        where = "" if self.op_index is None else f" (op {self.op_index}, {self.op_kind})"
        super().__init__(f"{self.code}{where}: {detail.get('message', '')}")


def _bind(lib: ctypes.CDLL) -> ctypes.CDLL:
    if getattr(lib, "_block_graph_bound", False):
        return lib
    lib.dk_block_graph_validate.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.dk_block_graph_validate.restype = ctypes.c_int32
    lib.dk_block_graph_create.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.dk_block_graph_create.restype = ctypes.c_void_p
    lib.dk_block_graph_destroy.argtypes = [ctypes.c_void_p]
    lib.dk_block_graph_destroy.restype = None
    lib.dk_block_graph_num_resident.argtypes = [ctypes.c_void_p]
    lib.dk_block_graph_num_resident.restype = ctypes.c_size_t
    lib.dk_block_graph_park.argtypes = [ctypes.c_void_p]
    lib.dk_block_graph_park.restype = ctypes.c_int32
    lib.dk_block_graph_run.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_block_graph_run.restype = ctypes.c_int32
    lib._block_graph_bound = True
    return lib


def _raise(lib: ctypes.CDLL, context: str) -> None:
    raw = lib.dk_last_error_message()
    msg = raw.decode("utf-8", errors="replace") if raw else "unknown error"
    marker = "BlockGraphValidationError "
    if marker in msg:
        raise BlockGraphValidationError(json.loads(msg[msg.index(marker) + len(marker) :]))
    raise RuntimeError(f"dinkster-runtime ({context}): {msg}")


def cols(tensor: str, col: int = 0) -> dict[str, Any]:
    """Columns of `tensor` starting at `col`; the op that takes them knows how many."""
    return {"t": tensor, "col": col}


class _Ops:
    def __init__(self) -> None:
        self.ops: list[dict[str, Any]] = []

    def _add(self, op: str, **fields: Any) -> None:
        self.ops.append({"op": op, **fields})

    def linear(self, x: str, out: str, *weights: str) -> None:
        """`out = x @ W^T + b`. Several prefixes are layers on the same input, run as one."""
        self._add("linear", x=x, out=out, weights=list(weights))

    def rms_norm(self, x: str, out: str, weight: str, eps: float) -> None:
        self._add("rms_norm", x=x, out=out, weight=weight, eps=eps)

    def silu(self, x: str, out: str) -> None:
        self._add("silu", x=x, out=out)

    def swiglu(self, x: str, out: str) -> None:
        """`out = silu(first half of x) * second half of x`."""
        self._add("swiglu", x=x, out=out)

    def rms_modulate(self, x: str, out: str, weight: str, scale: dict[str, Any], eps: float) -> None:
        """`out = rms_norm(x) * (1 + scale)`."""
        self._add("rms_modulate", x=x, out=out, weight=weight, scale=scale, eps=eps)

    def rms_tanh_gated_residual(self, x: str, branch: str, weight: str, gate: dict[str, Any], eps: float) -> None:
        """`x += tanh(gate) * rms_norm(branch)`."""
        self._add("rms_tanh_gated_residual", x=x, branch=branch, weight=weight, gate=gate, eps=eps)

    def qk_rms_rope_split_half(
        self,
        q: dict[str, Any],
        k: dict[str, Any],
        q_weight: str,
        k_weight: str,
        *,
        heads: int,
        head_dim: int,
        cos: str,
        sin: str,
        eps: float,
        kv_heads: int | None = None,
    ) -> None:
        """Per-head RMSNorm, then split-half rotary embedding, of queries and keys in place."""
        self._add(
            "qk_rms_rope_split_half",
            q=q, k=k, q_weight=q_weight, k_weight=k_weight, heads=heads,
            kv_heads=heads if kv_heads is None else kv_heads, head_dim=head_dim, cos=cos, sin=sin, eps=eps,
        )

    def attention(
        self, q: dict[str, Any], k: dict[str, Any], v: dict[str, Any], out: str, *, heads: int, head_dim: int,
        kv_heads: int | None = None,
    ) -> None:
        self._add(
            "attention", q=q, k=k, v=v, out=out, heads=heads,
            kv_heads=heads if kv_heads is None else kv_heads, head_dim=head_dim,
        )

    def layernorm_modulate(self, x: str, out: str, scale: dict[str, Any], eps: float) -> None:
        """`out = layer_norm(x) * (1 + scale)`, the norm without learned weights."""
        self._add("layernorm_modulate", x=x, out=out, scale=scale, eps=eps)

    def add(self, dst: str, src: str) -> None:
        self._add("add", dst=dst, src=src)


class BlockGraphBuilder:
    """Collects tensors and ops. `stem`, `block` and `head` take the ops of each part; checkpoint
    keys in `block` ops carry `{i}` for the block index."""

    def __init__(self, num_blocks: int, full_precision_activations: bool = False) -> None:
        self.num_blocks = num_blocks
        # True multiplies FP8 weights at full activation precision, as PyTorch does. False follows
        # the checkpoint, which on cards with FP8 matrix cores also rounds activations to FP8.
        self.full_precision_activations = full_precision_activations
        self.tensors: dict[str, dict[str, Any]] = {}
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self.stem = _Ops()
        self.block = _Ops()
        self.head = _Ops()

    def tensor(self, name: str, width: int, seq: str = "1") -> str:
        """A bf16 tensor `[batch, seq, width]`; `seq` names a length given at each run."""
        self.tensors[name] = {"width": width, "seq": seq}
        return name

    def view(self, name: str, of: str, seq: str, start: tuple[str, ...] = ()) -> str:
        """Rows `sum(start) .. + seq` of tensor `of`, as a tensor of its own."""
        self.tensors[name] = {"width": self.tensors[of]["width"], "seq": seq, "view_of": of, "start": list(start)}
        return name

    def input(self, name: str, width: int, seq: str = "1") -> str:
        self.inputs.append(name)
        return self.tensor(name, width, seq)

    def table_input(self, name: str, width: int, seq: str) -> str:
        """An f32 `[seq, width]` table shared by the batch, such as rotary cos and sin."""
        self.inputs.append(name)
        self.tensors[name] = {"width": width, "seq": seq, "dtype": "f32", "per_batch": False}
        return name

    def output(self, name: str, width: int, seq: str = "1") -> str:
        self.outputs.append(name)
        return self.tensor(name, width, seq)

    def to_json(self, reserve: tuple[int, dict[str, int]] | None = None) -> str:
        return json.dumps(
            {
                **({"reserve": {"batch": reserve[0], "seqs": reserve[1]}} if reserve else {}),
                "tensors": self.tensors, "inputs": self.inputs, "outputs": self.outputs,
                "stem": self.stem.ops, "block": self.block.ops, "num_blocks": self.num_blocks, "head": self.head.ops,
                "full_precision_activations": self.full_precision_activations,
            }
        )

    def validate(self, checkpoint_path: str | Path) -> None:
        """Raises `BlockGraphValidationError` if the graph does not fit the checkpoint. Needs no device."""
        lib = _bind(_get_ffi())
        if lib.dk_block_graph_validate(self.to_json().encode(), str(checkpoint_path).encode()) != 0:
            _raise(lib, "dk_block_graph_validate")


class BlockGraphEngine:
    def __init__(
        self,
        backend: DinksterBackend,
        graph: BlockGraphBuilder,
        checkpoint_path: str | Path,
        reserve: tuple[int, dict[str, int]] | None = None,
    ) -> None:
        """`reserve` is the `(batch, seqs)` of the largest run expected. Its working memory is
        taken before the blocks are placed; without it, a model that does not fit moves blocks
        off the device at its first run instead."""
        self._lib = _bind(_get_ffi())
        self.backend = backend
        self._graph = graph
        self._handle = self._lib.dk_block_graph_create(
            backend._handle, graph.to_json(reserve).encode(), str(checkpoint_path).encode()
        )
        if not self._handle:
            _raise(self._lib, "dk_block_graph_create")
        try:
            import torch

            if torch.cuda.is_available():
                free_now, _ = torch.cuda.mem_get_info(torch.cuda.current_device())
                pytorch_headroom = 256 << 20
                if free_now < pytorch_headroom:
                    self.backend.reclaim_vram(pytorch_headroom - int(free_now))
        except Exception:
            pass

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.dk_block_graph_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    @property
    def num_resident_blocks(self) -> int:
        return int(self._lib.dk_block_graph_num_resident(self._handle))

    def park(self) -> None:
        if getattr(self, "_handle", None):
            if self._lib.dk_block_graph_park(self._handle) != 0:
                _raise(self._lib, "dk_block_graph_park")

    def run(self, batch: int, seqs: dict[str, int], inputs: dict[str, Any]) -> dict[str, Any]:
        """Runs one forward pass. `inputs` maps every input name to a contiguous device tensor
        (`[batch, seq, width]` bfloat16, or `[seq, width]` float32 for a table). Returns the
        outputs as bfloat16 tensors."""
        import torch

        graph = self._graph
        device = next(iter(inputs.values())).device
        io: dict[str, Any] = {}
        for name in graph.inputs:
            decl = graph.tensors[name]
            t = inputs[name]
            is_table = decl.get("dtype") == "f32"
            shape = (seqs[decl["seq"]], decl["width"]) if is_table else (batch, seqs.get(decl["seq"], 1), decl["width"])
            want = torch.float32 if is_table else torch.bfloat16
            if tuple(t.shape) != shape or t.dtype != want or not t.is_contiguous():
                raise ValueError(f"input '{name}' must be a contiguous {want} tensor of shape {shape}, got {t.dtype} {tuple(t.shape)}")
            io[name] = t
        outputs = {}
        for name in graph.outputs:
            decl = graph.tensors[name]
            out_shape = (batch, seqs.get(decl["seq"], 1), decl["width"])
            try:
                outputs[name] = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
            except torch.OutOfMemoryError:
                need = batch * seqs.get(decl["seq"], 1) * decl["width"] * 2
                self.backend.reclaim_vram(max(need * 2, 128 << 20))
                outputs[name] = torch.empty(out_shape, dtype=torch.bfloat16, device=device)
        io.update(outputs)

        seq_names = (ctypes.c_char_p * len(seqs))(*[k.encode() for k in seqs])
        seq_lens = (ctypes.c_size_t * len(seqs))(*seqs.values())
        io_names = (ctypes.c_char_p * len(io))(*[k.encode() for k in io])
        io_ptrs = (ctypes.c_void_p * len(io))(*[t.data_ptr() for t in io.values()])
        rc = self._lib.dk_block_graph_run(
            self._handle, batch, seq_names, seq_lens, len(seqs), io_names, io_ptrs, len(io),
            ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream),
        )
        if rc != 0:
            _raise(self._lib, "dk_block_graph_run")
        return outputs
