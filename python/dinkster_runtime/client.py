"""Zero-dependency Python client and process supervisor for `dinkster-cli serve` (`DKSV` v1).

Communicates over Unix domain sockets (`unix:///path/to/sock`) or TCP loopback (`tcp://127.0.0.1:port`)
using 20-byte binary `DKSV` frame headers + UTF-8 JSON metadata + aligned raw binary tensor buffers
(supporting multi-stream `comfy.LATENT.video` + `comfy.LATENT.audio` payloads without JSON/base64 copies).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from typing import Any

DKSV_MAGIC = b"DKSV"
DKSV_VERSION = 1
_PREAMBLE_STRUCT = struct.Struct("<4sIIQ")
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_PAYLOAD_BYTES = 4 * 1024 * 1024 * 1024
_ELEMENT_BYTES = {"f32": 4, "bf16": 2, "f16": 2, "i64": 8, "u32": 4, "u8": 1}


def _auto_configure_cublaslt_env() -> None:
    if not os.environ.get("DK_CUBLASLT_LIB"):
        try:
            import importlib.util

            spec = importlib.util.find_spec("nvidia.cu13")
            if spec and spec.submodule_search_locations:
                base = Path(next(iter(spec.submodule_search_locations)))
                cand_names = ["cublasLt64_13.dll"] if sys.platform == "win32" else ["libcublasLt.so.13"]
                for sub in ("bin", "lib"):
                    for nm in cand_names:
                        p = base / sub / nm
                        if p.exists():
                            os.environ["DK_CUBLASLT_LIB"] = str(p)
                            lib_dir = str(p.parent)
                            env_key = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
                            cur = os.environ.get(env_key, "")
                            if lib_dir not in cur.split(os.pathsep):
                                os.environ[env_key] = f"{lib_dir}{os.pathsep}{cur}" if cur else lib_dir
                            break
                    if os.environ.get("DK_CUBLASLT_LIB"):
                        break
        except Exception:
            pass

    if not os.environ.get("DK_CUDNN_LIB") and os.environ.get("DK_DISABLE_CUDNN") != "1":
        try:
            import importlib.util

            spec = importlib.util.find_spec("nvidia.cudnn")
            if spec and spec.submodule_search_locations:
                base = Path(next(iter(spec.submodule_search_locations)))
                cand_names = (
                    ["cudnn64_9.dll", "cudnn_graph64_9.dll"]
                    if sys.platform == "win32"
                    else ["libcudnn.so.9", "libcudnn_graph.so.9"]
                )
                for sub in ("bin", "lib"):
                    for nm in cand_names:
                        p = base / sub / nm
                        if p.exists():
                            os.environ["DK_CUDNN_LIB"] = str(p)
                            return
        except Exception:
            pass


def find_dinkster_cli_binary() -> Path:
    """Locates the `dinkster-cli` binary from env, bundled wheel `_bin`, Cargo target, or PATH."""
    _auto_configure_cublaslt_env()
    pkg_dir = Path(__file__).resolve().parent
    bundled_tok = pkg_dir / "assets" / "tokenizer"
    if bundled_tok.is_dir():
        os.environ.setdefault("DK_TOKENIZER_DIR", str(bundled_tok))

    env_bin = os.environ.get("DINKSTER_CLI_BIN")
    if env_bin and Path(env_bin).exists():
        return Path(env_bin)

    exe_name = "dinkster-cli.exe" if sys.platform == "win32" else "dinkster-cli"
    candidates: list[Path] = [
        pkg_dir / "_bin" / exe_name,
        pkg_dir / exe_name,
    ]
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        candidates.append(Path(cargo_target) / "release" / exe_name)

    repo_root = pkg_dir.parents[1]
    candidates.append(repo_root / "target" / "release" / exe_name)
    candidates.append(repo_root.parent / "target" / "release" / exe_name)

    for cand in candidates:
        if cand.exists():
            return cand

    which_p = shutil.which(exe_name)
    if which_p:
        return Path(which_p)

    raise FileNotFoundError(
        f"Could not locate {exe_name}. Build with `cargo build --release -p dinkster-cli` "
        f"or set DINKSTER_CLI_BIN=/path/to/{exe_name}."
    )


_CUDA_DRIVER_LIB: Any = None


def _get_cuda_driver_lib() -> Any:
    global _CUDA_DRIVER_LIB
    if _CUDA_DRIVER_LIB is not None:
        return _CUDA_DRIVER_LIB
    names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
    for nm in names:
        try:
            _CUDA_DRIVER_LIB = ctypes.CDLL(nm)
            return _CUDA_DRIVER_LIB
        except OSError:
            continue
    raise OSError("Could not load CUDA driver library (libcuda.so.1 / nvcuda.dll)")


def cuda_device_capacity(ordinal: int) -> int:
    """Addressable bytes on a visible CUDA device, without creating a context."""
    driver = _get_cuda_driver_lib()
    device = ctypes.c_int()
    total = ctypes.c_size_t()
    for call, args in (
        (driver.cuInit, (0,)),
        (driver.cuDeviceGet, (ctypes.byref(device), ordinal)),
        (driver.cuDeviceTotalMem_v2, (ctypes.byref(total), device)),
    ):
        status = call(*args)
        if status:
            raise RuntimeError(f"{call.__name__} failed for cuda:{ordinal} (CUDA error {status})")
    return total.value


@dataclasses.dataclass
class WireTensor:
    """Typed binary tensor carried in a `DKSV` v1 request or response frame (in-band or zero-copy `CUDA IPC`)."""

    name: str
    shape: tuple[int, ...]
    dtype: str  # "f32" | "bf16" | "f16" | "i64" | "u32" | "u8"
    data: bytes
    stream: str = "default"
    cuda_ipc_handle_hex: str | None = None
    ipc_offset_bytes: int = 0
    _ipc_release_fn: Any = dataclasses.field(default=None, repr=False, compare=False)

    def release_ipc(self) -> None:
        fn = self._ipc_release_fn
        if fn is not None:
            self._ipc_release_fn = None
            fn()

    @classmethod
    def from_cuda_ipc(
        cls,
        name: str,
        tensor: Any,
        *,
        stream: str = "default",
        sync_stream: bool = True,
        allow_fallback: bool = False,
    ) -> "WireTensor":
        """Exports a contiguous CUDA `torch.Tensor` via zero-copy 64-byte `CUipcMemHandle` (`0` wire payload bytes)."""
        import torch

        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
            if allow_fallback:
                return cls.from_array(name, tensor, stream=stream)
            raise ValueError(f"WireTensor.from_cuda_ipc('{name}') requires a CUDA torch.Tensor")

        dt_map = {
            torch.float32: "f32",
            torch.bfloat16: "bf16",
            torch.float16: "f16",
        }
        if tensor.dtype not in dt_map:
            tensor = tensor.to(torch.float32)
        t = tensor.detach()
        if not t.is_contiguous():
            t = t.contiguous()
        if t.numel() == 0:
            return cls.from_array(name, t, stream=stream)
        if sync_stream:
            torch.cuda.current_stream(t.device).synchronize()

        try:
            libcuda = _get_cuda_driver_lib()
            ptr = int(t.data_ptr())
            base = ctypes.c_uint64(0)
            alloc_sz = ctypes.c_size_t(0)
            rc_r = libcuda.cuMemGetAddressRange_v2(
                ctypes.byref(base), ctypes.byref(alloc_sz), ctypes.c_uint64(ptr)
            )
            if rc_r != 0 or base.value == 0:
                raise RuntimeError(f"cuMemGetAddressRange_v2 failed with CUresult={rc_r}")
            raw_handle = (ctypes.c_ubyte * 64)()
            rc_h = libcuda.cuIpcGetMemHandle(ctypes.byref(raw_handle), ctypes.c_uint64(base.value))
            if rc_h != 0:
                raise RuntimeError(f"cuIpcGetMemHandle failed with CUresult={rc_h}")
            handle_hex = bytes(raw_handle).hex()
            ipc_off = ptr - int(base.value)
        except Exception:
            if allow_fallback:
                return cls.from_array(name, t, stream=stream)
            raise

        def _release(_keep_alive: Any = t) -> None:
            return None

        return cls(
            name=name,
            shape=tuple(int(d) for d in t.shape),
            dtype=dt_map[t.dtype],
            data=b"",
            stream=stream,
            cuda_ipc_handle_hex=handle_hex,
            ipc_offset_bytes=ipc_off,
            _ipc_release_fn=_release,
        )

    @classmethod
    def from_array(
        cls,
        name: str,
        arr: Any,
        *,
        stream: str = "default",
        dtype: str | None = None,
    ) -> "WireTensor":
        """Wraps a `WireTensor`, `torch.Tensor`, or `numpy.ndarray` into a `WireTensor`."""
        if isinstance(arr, cls):
            return arr
        mod_name = type(arr).__module__
        if mod_name.startswith("torch"):
            t = arr.detach().cpu().contiguous()
            import torch

            if t.dtype == torch.bfloat16:
                raw = bytes(
                    (ctypes.c_ubyte * (t.numel() * 2)).from_address(t.data_ptr())
                ) if t.numel() > 0 else b""
                return cls(name=name, shape=tuple(int(d) for d in t.shape), dtype="bf16", data=raw, stream=stream)
            dt_map = {
                torch.float32: "f32",
                torch.float16: "f16",
                torch.int64: "i64",
                torch.int32: "u32",
                torch.uint8: "u8",
            }
            if t.dtype not in dt_map:
                t = t.to(torch.float32)
            np_view = t.numpy()
            return cls(
                name=name,
                shape=tuple(int(d) for d in t.shape),
                dtype=dtype or dt_map[t.dtype],
                data=np_view.tobytes(),
                stream=stream,
            )

        if hasattr(arr, "__array_interface__") or mod_name.startswith("numpy"):
            import numpy as np

            a = np.ascontiguousarray(arr)
            np_map = {
                "float32": "f32",
                "float16": "f16",
                "int64": "i64",
                "uint32": "u32",
                "uint8": "u8",
            }
            dt_str = dtype or np_map.get(str(a.dtype))
            if dt_str is None:
                a = np.ascontiguousarray(a, dtype=np.float32)
                dt_str = "f32"
            return cls(
                name=name,
                shape=tuple(int(d) for d in a.shape),
                dtype=dt_str,
                data=a.tobytes(),
                stream=stream,
            )

        raise TypeError(f"Unsupported tensor object type for WireTensor '{name}': {type(arr)!r}")

    def to_numpy(self) -> Any:
        import numpy as np

        dt_map = {
            "f32": np.float32,
            "f16": np.float16,
            "i64": np.int64,
            "u32": np.uint32,
            "u8": np.uint8,
        }
        if self.dtype == "bf16":
            u16 = np.frombuffer(self.data, dtype=np.uint16).astype(np.uint32) << 16
            return u16.view(np.float32).reshape(self.shape).copy()
        np_dt = dt_map.get(self.dtype)
        if np_dt is None:
            raise ValueError(f"Unsupported WireTensor dtype '{self.dtype}'")
        return np.frombuffer(self.data, dtype=np_dt).reshape(self.shape).copy()

    def to_torch(self) -> Any:
        import torch

        if self.dtype == "bf16":
            buf = bytearray(self.data)
            if not buf:
                return torch.empty(self.shape, dtype=torch.bfloat16)
            return torch.frombuffer(buf, dtype=torch.bfloat16).reshape(self.shape).clone()
        return torch.from_numpy(self.to_numpy())


import ctypes  # noqa: E402


@dataclasses.dataclass
class DaemonResponse:
    header: dict[str, Any]
    tensors: dict[str, WireTensor]
    streams: dict[str, WireTensor]
    ipc_output: Any = None
    request_payload_bytes: int = 0
    response_payload_bytes: int = 0
    progress_events: list[dict[str, Any]] = dataclasses.field(default_factory=list)


class DinksterCancelledError(RuntimeError):
    """Raised when an in-flight DKSV request is aborted via `op='cancel'`."""

    def __init__(self, header: dict[str, Any]) -> None:
        self.header = header
        super().__init__(f"Request cancelled: {header.get('error', 'DK_REQUEST_CANCELLED')}")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = BytesIO()
    while buf.tell() < n:
        chunk = sock.recv(min(n - buf.tell(), 256 * 1024))
        if not chunk:
            raise EOFError(f"Daemon socket closed mid-frame ({buf.tell()}/{n} bytes received)")
        buf.write(chunk)
    return buf.getvalue()


def _response_descriptors(header: dict[str, Any], size: int) -> list[dict[str, Any]]:
    # PayloadBuilder emits aligned, consecutive tensors. Check the whole
    # layout before reading, so overlapping slices cannot amplify the frame.
    tensors = header.get("tensors", [])
    if not isinstance(tensors, list):
        raise ValueError("Invalid DKSV tensor list")
    end = 0
    names: set[str] = set()
    for td in tensors:
        if not isinstance(td, dict):
            raise ValueError("Invalid DKSV tensor descriptor")
        name, dtype, shape = td.get("name"), td.get("dtype"), td.get("shape")
        offset, length = td.get("byte_offset"), td.get("byte_len")
        if (
            not isinstance(name, str)
            or name in names
            or not isinstance(td.get("stream", "default"), str)
            or not isinstance(dtype, str)
            or dtype not in _ELEMENT_BYTES
            or not isinstance(shape, list)
            or type(offset) is not int
            or offset != (end + 7) & ~7
            or type(length) is not int
            or length < 0
            or offset + length > size
            or td.get("cuda_ipc_handle_hex") is not None
        ):
            raise ValueError("Invalid DKSV response tensor")
        names.add(name)
        expected = _ELEMENT_BYTES[dtype]
        for dim in shape:
            if type(dim) is not int or not 0 <= dim <= _MAX_PAYLOAD_BYTES:
                raise ValueError("Invalid DKSV tensor dimension")
            expected *= dim
            if expected > _MAX_PAYLOAD_BYTES:
                raise ValueError("Oversized DKSV tensor")
        if length != expected:
            raise ValueError("DKSV tensor size mismatch")
        end = offset + length
    if end != size:
        raise ValueError("DKSV payload size mismatch")
    return tensors


class DinksterDaemonClient:
    """Persistent binary-framed RPC client for `dinkster-cli serve`."""

    def __init__(self, endpoint: str, *, timeout: float | None = 300.0) -> None:
        self.endpoint = endpoint
        if endpoint.startswith("unix://"):
            if not hasattr(socket, "AF_UNIX"):
                raise RuntimeError("Unix domain sockets are not supported on this platform")
            sock_path = endpoint[len("unix://") :]
            self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self._sock.settimeout(timeout)
            self._sock.connect(sock_path)
        elif endpoint.startswith("tcp://"):
            host_port = endpoint[len("tcp://") :]
            host, port_s = host_port.rsplit(":", 1)
            self._sock = socket.create_connection((host, int(port_s)), timeout=timeout)
            self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        else:
            raise ValueError(f"Expected endpoint starting with 'unix://' or 'tcp://', got '{endpoint}'")

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> "DinksterDaemonClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def request(
        self,
        header: dict[str, Any],
        tensors: list[WireTensor] | dict[str, Any] | None = None,
        *,
        on_progress: Any | None = None,
    ) -> DaemonResponse:
        with ExitStack() as exports:
            for tensor in tensors.values() if isinstance(tensors, dict) else tensors or []:
                if isinstance(tensor, WireTensor):
                    exports.callback(tensor.release_ipc)
            if isinstance(tensors, dict):
                wire_list = [
                    v if isinstance(v, WireTensor) else WireTensor.from_array(k, v) for k, v in tensors.items()
                ]
            else:
                wire_list = list(tensors or [])
            response = self._exchange(header, wire_list, on_progress)
        if not response.header.get("ok", False):
            if response.header.get("cancelled", False):
                raise DinksterCancelledError(response.header)
            raise RuntimeError(f"dinkster-serve error: {response.header.get('error', 'unknown error')}")
        return response

    def _exchange(self, header: dict[str, Any], wire_list: list[WireTensor], on_progress: Any) -> DaemonResponse:
        payload_chunks: list[bytes] = []
        descs: list[dict[str, Any]] = []
        offset = 0
        for wt in wire_list:
            rem = offset & 7
            if rem != 0 and len(wt.data) > 0:
                pad = 8 - rem
                payload_chunks.append(b"\x00" * pad)
                offset += pad
            desc_obj: dict[str, Any] = {
                "name": wt.name,
                "stream": wt.stream,
                "dtype": wt.dtype,
                "shape": list(wt.shape),
                "byte_offset": offset,
                "byte_len": len(wt.data),
            }
            if wt.cuda_ipc_handle_hex is not None:
                desc_obj["cuda_ipc_handle_hex"] = wt.cuda_ipc_handle_hex
                if wt.ipc_offset_bytes != 0:
                    desc_obj["ipc_offset_bytes"] = int(wt.ipc_offset_bytes)
            descs.append(desc_obj)
            if wt.data:
                payload_chunks.append(wt.data)
                offset += len(wt.data)

        req_hdr = dict(header)
        req_hdr["tensors"] = descs
        hdr_bytes = json.dumps(req_hdr).encode("utf-8")
        if len(hdr_bytes) > _MAX_HEADER_BYTES or offset > _MAX_PAYLOAD_BYTES:
            raise ValueError("DKSV request exceeds frame limit")
        preamble = _PREAMBLE_STRUCT.pack(DKSV_MAGIC, DKSV_VERSION, len(hdr_bytes), offset)
        try:
            self._sock.sendall(preamble)
            self._sock.sendall(hdr_bytes)
            for chunk in payload_chunks:
                self._sock.sendall(chunk)
            return self._receive(offset, on_progress)
        except BaseException:
            # A partially consumed frame cannot be reused for the next call.
            self.close()
            raise

    def _receive(self, offset: int, on_progress: Any) -> DaemonResponse:
        progress_events: list[dict[str, Any]] = []
        progress_bytes = 0
        while True:
            resp_pre = _recv_exact(self._sock, _PREAMBLE_STRUCT.size)
            magic, ver, resp_hdr_len, resp_pay_len = _PREAMBLE_STRUCT.unpack(resp_pre)
            if magic != DKSV_MAGIC or ver != DKSV_VERSION:
                raise RuntimeError(f"Invalid DKSV response frame preamble: magic={magic!r}, version={ver}")
            if resp_hdr_len > _MAX_HEADER_BYTES or resp_pay_len > _MAX_PAYLOAD_BYTES:
                raise ValueError("DKSV response exceeds frame limit")
            resp_hdr = json.loads(_recv_exact(self._sock, resp_hdr_len).decode("utf-8"))
            if not isinstance(resp_hdr, dict):
                raise ValueError("Invalid DKSV response header")
            descriptors = _response_descriptors(resp_hdr, resp_pay_len)
            if resp_hdr.get("event") == "progress":
                progress_bytes += resp_hdr_len
                if descriptors or progress_bytes > _MAX_HEADER_BYTES:
                    raise ValueError("Invalid or oversized DKSV progress stream")
                progress_events.append(resp_hdr)
                if on_progress is not None:
                    on_progress(resp_hdr)
                continue
            break

        out_tensors: dict[str, WireTensor] = {}
        out_streams: dict[str, WireTensor] = {}
        end = 0
        for td in descriptors:
            _recv_exact(self._sock, td["byte_offset"] - end)
            end = td["byte_offset"] + td["byte_len"]
            wt = WireTensor(
                name=td["name"],
                stream=td.get("stream", "default"),
                dtype=td["dtype"],
                shape=tuple(td["shape"]),
                data=_recv_exact(self._sock, td["byte_len"]),
            )
            out_tensors[wt.name] = wt
            out_streams[wt.stream] = wt
        return DaemonResponse(
            header=resp_hdr,
            tensors=out_tensors,
            streams=out_streams,
            request_payload_bytes=offset,
            response_payload_bytes=resp_pay_len,
            progress_events=progress_events,
        )

    def clone_connection(self, *, timeout: float | None = 300.0) -> "DinksterDaemonClient":
        """Opens an independent concurrent socket connection to the same daemon cluster."""
        return DinksterDaemonClient(self.endpoint, timeout=timeout)

    def ping(self) -> dict[str, Any]:
        return self.request({"op": "ping"}).header

    def hello(self) -> dict[str, Any]:
        return self.request({"op": "hello"}).header

    def health(self) -> dict[str, Any]:
        return self.request({"op": "health"}).header

    def check_version_compatibility(
        self,
        *,
        expected_wire_abi: int = DKSV_VERSION,
        expected_runtime_version: str | None = None,
        expected_git_sha: str | None = None,
    ) -> dict[str, Any]:
        """Queries `hello` and indicates whether the running daemon matches the active Dinkster snapshot."""
        info = self.hello()
        wire_ok = int(info.get("wire_abi_version", info.get("protocol_version", -1))) == int(expected_wire_abi)
        rt_ok = expected_runtime_version is None or info.get("runtime_version") == expected_runtime_version
        sha_ok = expected_git_sha is None or info.get("git_sha") == expected_git_sha
        info["compatible"] = bool(wire_ok and rt_ok and sha_ok)
        return info

    def swap_adapters(
        self,
        ckpt_path: str | Path,
        adapter_hooks: list[dict[str, Any]] | None = None,
        *,
        clear: bool = False,
        load_if_missing: bool = True,
        device: int | None = None,
    ) -> dict[str, Any]:
        """Hot-swaps or clears LoRA / `AdapterHook` weights on a resident model without reloading base weights."""
        hdr: dict[str, Any] = {
            "op": "swap_adapters",
            "ckpt_path": str(ckpt_path),
            "load_if_missing": bool(load_if_missing),
        }
        if clear or adapter_hooks is None:
            hdr["clear_adapter_hooks"] = True
            hdr["adapter_hooks"] = []
        else:
            hdr["adapter_hooks"] = adapter_hooks
        if device is not None:
            hdr["device"] = int(device)
        return self.request(hdr).header

    def status(self) -> dict[str, Any]:
        return self.request({"op": "status"}).header

    def cancel(self, request_id: str | None = None, *, cancel_all: bool = False) -> dict[str, Any]:
        hdr: dict[str, Any] = {"op": "cancel"}
        if cancel_all:
            hdr["cancel_all"] = True
        elif request_id is not None:
            hdr["request_id"] = str(request_id)
        else:
            raise ValueError("cancel() requires request_id or cancel_all=True")
        return self.request(hdr).header

    def park_all(self, *, device: int | None = None) -> dict[str, Any]:
        hdr: dict[str, Any] = {"op": "park_all"}
        if device is not None:
            hdr["device"] = int(device)
        return self.request(hdr).header

    def park_models(self, *, device: int | None = None) -> dict[str, Any]:
        hdr: dict[str, Any] = {"op": "park_models"}
        if device is not None:
            hdr["device"] = int(device)
        return self.request(hdr).header

    def unload_models(
        self,
        *,
        device: int | None = None,
        asset_digest: str | None = None,
    ) -> dict[str, Any]:
        hdr: dict[str, Any] = {"op": "unload_models"}
        if device is not None:
            hdr["device"] = int(device)
        if asset_digest is not None:
            hdr["asset_digest"] = str(asset_digest)
        return self.request(hdr).header

    def set_vram_budget(self, budget_gib: float, *, device: int | None = None) -> dict[str, Any]:
        hdr: dict[str, Any] = {"op": "set_vram_budget", "budget_gib": float(budget_gib)}
        if device is not None:
            hdr["device"] = int(device)
        return self.request(hdr).header

    def trim_host_cache(self) -> dict[str, Any]:
        return self.request({"op": "trim_host_cache"}).header

    def evict(self) -> dict[str, Any]:
        return self.request({"op": "evict"}).header

    def shutdown(self) -> dict[str, Any]:
        return self.request({"op": "shutdown"}).header

    def encode_text(
        self,
        kind: str,
        ckpt_path: str | Path,
        *,
        prompt: str | None = None,
        prefix_prompt: str | None = None,
        prefix_token_len: int | None = None,
        min_length: int | None = None,
        token_ids: Any | None = None,
        modality_tags: Any | None = None,
    ) -> DaemonResponse:
        hdr: dict[str, Any] = {
            "op": "encode_text",
            "kind": kind,
            "ckpt_path": str(ckpt_path),
        }
        if prompt is not None:
            hdr["prompt"] = prompt
        if prefix_prompt is not None:
            hdr["prefix_prompt"] = prefix_prompt
        if prefix_token_len is not None:
            hdr["prefix_token_len"] = int(prefix_token_len)
        if min_length is not None:
            hdr["min_length"] = int(min_length)
        tensors: dict[str, Any] = {}
        if token_ids is not None:
            tensors["token_ids"] = token_ids
        if modality_tags is not None:
            tensors["modality_tags"] = modality_tags
        return self.request(hdr, tensors)

    def encode_vision(
        self,
        ckpt_path: str | Path,
        *,
        image: Any | None = None,
        pixel_values: Any | None = None,
        crop_center: bool = True,
        zero_copy_cuda_ipc: bool = True,
    ) -> DaemonResponse:
        """Encodes RGB images `[B, H, W, C]` (`[0, 1]`) or preprocessed `[B, 3, H, W]` via CLIPVision / SigLIP."""
        hdr: dict[str, Any] = {
            "op": "encode_vision",
            "ckpt_path": str(ckpt_path),
            "crop_center": bool(crop_center),
        }

        def _wrap(name: str, val: Any) -> WireTensor:
            if isinstance(val, WireTensor):
                return val
            if zero_copy_cuda_ipc and type(val).__module__.startswith("torch") and getattr(val, "is_cuda", False):
                return WireTensor.from_cuda_ipc(name, val, allow_fallback=True)
            return WireTensor.from_array(name, val)

        wire_list: list[WireTensor] = []
        if pixel_values is not None:
            wire_list.append(_wrap("pixel_values", pixel_values))
        elif image is not None:
            wire_list.append(_wrap("image", image))
        else:
            raise ValueError("encode_vision requires either 'image' or 'pixel_values'")
        return self.request(hdr, wire_list)

    @staticmethod
    def _pack_control_slots(
        control_slots: list[dict[str, Any]],
        wrap_fn: Any,
        wire_list: list[WireTensor],
    ) -> list[dict[str, Any]]:
        json_slots: list[dict[str, Any]] = []
        tensor_fields = (
            ("hint", "hint"),
            ("uncond_hint", "uncond_hint"),
            ("inpaint", "inpaint"),
            ("mask", "mask"),
            ("weight_mask", "weight_mask"),
        )
        for idx, raw_slot in enumerate(control_slots):
            slot_meta: dict[str, Any] = {}
            for k, v in raw_slot.items():
                if k in ("hint", "uncond_hint", "inpaint", "mask", "weight_mask"):
                    continue
                if isinstance(v, Path):
                    slot_meta[k] = str(v)
                else:
                    slot_meta[k] = v
            for key_name, suffix in tensor_fields:
                t_val = raw_slot.get(key_name)
                if t_val is not None:
                    t_wire_name = f"control_slot_{idx}_{suffix}"
                    wire_list.append(wrap_fn(t_wire_name, t_val))
                    slot_meta[f"{suffix}_tensor"] = t_wire_name
            json_slots.append(slot_meta)
        return json_slots

    def forward_diffusion(
        self,
        kind: str,
        ckpt_path: str | Path,
        tensors: list[WireTensor] | dict[str, Any],
        *,
        control_slots: list[dict[str, Any]] | None = None,
        **extra_header: Any,
    ) -> DaemonResponse:
        hdr: dict[str, Any] = {
            "op": "forward_diffusion",
            "kind": kind,
            "ckpt_path": str(ckpt_path),
        }
        wire_list: list[WireTensor] = []
        if isinstance(tensors, dict):
            for k, v in tensors.items():
                wire_list.append(v if isinstance(v, WireTensor) else WireTensor.from_array(k, v))
        else:
            wire_list = list(tensors)
        if control_slots is not None:
            hdr["control_slots"] = self._pack_control_slots(
                control_slots,
                lambda nm, arr: arr if isinstance(arr, WireTensor) else WireTensor.from_array(nm, arr),
                wire_list,
            )
        hdr.update(extra_header)
        return self.request(hdr, wire_list)

    def diffusion_step(
        self,
        ckpt_path: str | Path,
        x: Any,
        context: Any,
        *,
        sigma: float | None = None,
        timesteps: Any | None = None,
        pooled: Any | None = None,
        guidance: float | None = None,
        clip_fea: Any | None = None,
        vace_context: Any | None = None,
        vace_strength: float | None = None,
        adapter_hooks: list[dict[str, Any]] | None = None,
        control_slots: list[dict[str, Any]] | None = None,
        window_layers: list[dict[str, Any]] | None = None,
        attention_policy: str | None = None,
        attention_options: dict[str, Any] | str | None = None,
        zero_copy_cuda_ipc: bool = True,
        ipc_output: Any | None = None,
        out_channels: int | None = None,
        **extra_header: Any,
    ) -> DaemonResponse:
        """Model-agnostic single-step evaluator across all diffusion families & quant formats."""
        hdr: dict[str, Any] = {
            "op": "diffusion_step",
            "ckpt_path": str(ckpt_path),
        }
        if sigma is not None:
            hdr["sigma"] = float(sigma)
        if guidance is not None:
            hdr["guidance"] = float(guidance)
        if vace_strength is not None:
            hdr["vace_strength"] = float(vace_strength)
        if adapter_hooks is not None:
            hdr["adapter_hooks"] = adapter_hooks
        if window_layers is not None:
            hdr["window_layers"] = window_layers
        if attention_policy is not None:
            hdr["attention_policy"] = str(attention_policy)
        if attention_options is not None:
            hdr["attention_options"] = attention_options

        def _wrap(name: str, val: Any) -> WireTensor:
            if isinstance(val, WireTensor):
                return val
            if zero_copy_cuda_ipc and type(val).__module__.startswith("torch") and getattr(val, "is_cuda", False):
                return WireTensor.from_cuda_ipc(name, val, allow_fallback=True)
            return WireTensor.from_array(name, val)

        wire_list: list[WireTensor] = []
        if x is not None:
            wire_list.append(_wrap("x", x))
        if context is None:
            raise ValueError("diffusion_sample requires 'context' conditioning tensor")
        wire_list.append(_wrap("context", context))
        if timesteps is not None:
            if isinstance(timesteps, (list, tuple)):
                hdr["timesteps"] = [float(t) for t in timesteps]
            else:
                wire_list.append(_wrap("timesteps", timesteps))
        if pooled is not None:
            wire_list.append(_wrap("pooled", pooled))
        if clip_fea is not None:
            wire_list.append(_wrap("clip_fea", clip_fea))
        if vace_context is not None:
            wire_list.append(_wrap("vace_context", vace_context))
        if control_slots is not None:
            hdr["control_slots"] = self._pack_control_slots(control_slots, _wrap, wire_list)

        out_tensor = ipc_output
        if out_tensor is None and zero_copy_cuda_ipc and type(x).__module__.startswith("torch") and getattr(x, "is_cuda", False):
            import torch

            if not x.is_contiguous():
                x = x.contiguous()
            out_shape = list(x.shape)
            if out_channels is not None and len(out_shape) >= 2:
                out_shape[1] = int(out_channels)
            out_dt = x.dtype if x.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
            out_tensor = torch.empty(out_shape, dtype=out_dt, device=x.device)

        ipc_out_exported = False
        if out_tensor is not None:
            try:
                wire_list.append(WireTensor.from_cuda_ipc("ipc_output", out_tensor, sync_stream=False))
                ipc_out_exported = True
            except Exception:
                ipc_out_exported = False

        hdr.update(extra_header)
        resp = self.request(hdr, wire_list)
        if out_tensor is not None and not ipc_out_exported and "output" in resp.tensors:
            out_tensor.copy_(resp.tensors["output"].to_torch())
        resp.ipc_output = out_tensor
        return resp

    def diffusion_sample(
        self,
        ckpt_path: str | Path,
        x: Any | None = None,
        context: Any = None,
        sigmas: list[float] | Any | None = None,
        *,
        shape: list[int] | tuple[int, ...] | None = None,
        seed: int | None = None,
        seed_mode: str = "comfy_cpu_torch",
        add_noise: bool | None = None,
        batch_inds: list[int] | None = None,
        secondary_cfg_scale: float | None = None,
        cfg_rescale: float | None = None,
        slg: dict[str, Any] | None = None,
        pag: dict[str, Any] | None = None,
        stg: dict[str, Any] | None = None,
        modality_guidance: dict[str, Any] | None = None,
        audio_x: Any | None = None,
        tags: Any | None = None,
        neg_tags: Any | None = None,
        h3_refs: list[dict[str, Any]] | None = None,
        h3_keyframes: list[dict[str, Any]] | None = None,
        neg_context: Any | None = None,
        pooled: Any | None = None,
        neg_pooled: Any | None = None,
        clip_fea: Any | None = None,
        guidance: float | None = None,
        cfg: float = 1.0,
        sampler: str = "euler",
        scheduler: str | None = None,
        steps: int | None = None,
        shift: float | None = None,
        eta: float | None = None,
        s_noise: float | None = None,
        sub_stage_noise: bool | None = None,
        denoise_mask: Any | None = None,
        audio_denoise_mask: Any | None = None,
        orig_clean_latent: Any | None = None,
        differential_diffusion_softness: float | None = None,
        device: int | None = None,
        num_gpus: int = 1,
        device_ordinals: list[int] | None = None,
        mgpu_mode: str = "auto",
        adapter_hooks: list[dict[str, Any]] | None = None,
        control_slots: list[dict[str, Any]] | None = None,
        window_layers: list[dict[str, Any]] | None = None,
        attention_policy: str | None = None,
        attention_options: dict[str, Any] | str | None = None,
        step_cache: dict[str, Any] | str | bool | None = None,
        request_id: str | None = None,
        stream_progress: bool = False,
        on_progress: Any | None = None,
        zero_copy_cuda_ipc: bool = False,
        ipc_output: Any | None = None,
        **extra_header: Any,
    ) -> DaemonResponse:
        """Model-agnostic 1-GPU or Multi-GPU (`num_gpus >= 2`) multi-step sampler."""
        hdr: dict[str, Any] = {
            "op": "diffusion_sample",
            "ckpt_path": str(ckpt_path),
            "cfg": float(cfg),
            "sampler": sampler,
            "seed_mode": str(seed_mode),
            "num_gpus": int(num_gpus),
            "mgpu_mode": mgpu_mode,
        }
        if shape is not None:
            hdr["shape"] = [int(d) for d in shape]
        if seed is not None:
            hdr["seed"] = int(seed)
        if add_noise is not None:
            hdr["add_noise"] = bool(add_noise)
        if batch_inds is not None:
            hdr["batch_inds"] = [int(i) for i in batch_inds]
        if secondary_cfg_scale is not None:
            hdr["secondary_cfg_scale"] = float(secondary_cfg_scale)
        if cfg_rescale is not None:
            hdr["cfg_rescale"] = float(cfg_rescale)
        if slg is not None:
            hdr["slg"] = slg
        if pag is not None:
            hdr["pag"] = pag
        if stg is not None:
            hdr["stg"] = stg
        if modality_guidance is not None:
            hdr["modality_guidance"] = modality_guidance
        if device is not None:
            hdr["device"] = int(device)
        if device_ordinals is not None:
            hdr["device_ordinals"] = [int(o) for o in device_ordinals]
        if scheduler is not None:
            hdr["scheduler"] = str(scheduler)
        if steps is not None:
            hdr["steps"] = int(steps)
        if shift is not None:
            hdr["shift"] = float(shift)
        if eta is not None:
            hdr["eta"] = float(eta)
        if s_noise is not None:
            hdr["s_noise"] = float(s_noise)
        if sub_stage_noise is not None:
            hdr["sub_stage_noise"] = bool(sub_stage_noise)
        if differential_diffusion_softness is not None:
            hdr["differential_diffusion_softness"] = float(differential_diffusion_softness)
        if request_id is not None:
            hdr["request_id"] = str(request_id)
        if stream_progress or on_progress is not None:
            hdr["stream_progress"] = True
        if guidance is not None:
            hdr["guidance"] = float(guidance)
        if adapter_hooks is not None:
            hdr["adapter_hooks"] = adapter_hooks
        if window_layers is not None:
            hdr["window_layers"] = window_layers
        if attention_policy is not None:
            hdr["attention_policy"] = str(attention_policy)
        if attention_options is not None:
            hdr["attention_options"] = attention_options
        if step_cache is not None:
            hdr["step_cache"] = step_cache

        def _wrap(name: str, val: Any) -> WireTensor:
            if isinstance(val, WireTensor):
                return val
            if zero_copy_cuda_ipc and type(val).__module__.startswith("torch") and getattr(val, "is_cuda", False):
                return WireTensor.from_cuda_ipc(name, val, allow_fallback=True)
            return WireTensor.from_array(name, val)

        wire_list: list[WireTensor] = []
        if x is not None:
            wire_list.append(_wrap("x", x))
        if context is None:
            raise ValueError("diffusion_sample requires 'context' conditioning tensor")
        wire_list.append(_wrap("context", context))
        if sigmas is not None:
            if isinstance(sigmas, (list, tuple)):
                hdr["sigmas"] = [float(s) for s in sigmas]
            else:
                wire_list.append(_wrap("sigmas", sigmas))
        if audio_x is not None:
            wire_list.append(_wrap("audio_x", audio_x))
        if tags is not None:
            wire_list.append(WireTensor.from_array("tags", tags))
        if neg_tags is not None:
            wire_list.append(WireTensor.from_array("neg_tags", neg_tags))
        if h3_refs is not None:
            json_refs: list[dict[str, Any]] = []
            for ri, raw_ref in enumerate(h3_refs):
                rmeta = {
                    k: (str(v) if isinstance(v, Path) else v)
                    for k, v in raw_ref.items()
                    if k not in ("video", "audio")
                }
                if raw_ref.get("video") is not None:
                    v_nm = f"ref_{ri}_video"
                    wire_list.append(_wrap(v_nm, raw_ref["video"]))
                    rmeta["video_tensor"] = v_nm
                if raw_ref.get("audio") is not None:
                    a_nm = f"ref_{ri}_audio"
                    wire_list.append(_wrap(a_nm, raw_ref["audio"]))
                    rmeta["audio_tensor"] = a_nm
                json_refs.append(rmeta)
            hdr["h3_refs"] = json_refs
        if h3_keyframes is not None:
            json_kfs: list[dict[str, Any]] = []
            for ki, raw_kf in enumerate(h3_keyframes):
                kmeta = {
                    k: (str(v) if isinstance(v, Path) else v)
                    for k, v in raw_kf.items()
                    if k not in ("video", "audio")
                }
                if raw_kf.get("video") is not None:
                    v_nm = f"keyframe_{ki}_video"
                    wire_list.append(_wrap(v_nm, raw_kf["video"]))
                    kmeta["video_tensor"] = v_nm
                if raw_kf.get("audio") is not None:
                    a_nm = f"keyframe_{ki}_audio"
                    wire_list.append(_wrap(a_nm, raw_kf["audio"]))
                    kmeta["audio_tensor"] = a_nm
                json_kfs.append(kmeta)
            hdr["h3_keyframes"] = json_kfs
        if denoise_mask is not None:
            wire_list.append(_wrap("denoise_mask", denoise_mask))
        if audio_denoise_mask is not None:
            wire_list.append(_wrap("audio_denoise_mask", audio_denoise_mask))
        if orig_clean_latent is not None:
            wire_list.append(_wrap("orig_clean_latent", orig_clean_latent))
        if neg_context is not None:
            wire_list.append(_wrap("neg_context", neg_context))
        if pooled is not None:
            wire_list.append(_wrap("pooled", pooled))
        if neg_pooled is not None:
            wire_list.append(_wrap("neg_pooled", neg_pooled))
        if clip_fea is not None:
            wire_list.append(_wrap("clip_fea", clip_fea))
        if control_slots is not None:
            hdr["control_slots"] = self._pack_control_slots(control_slots, _wrap, wire_list)

        out_tensor = ipc_output
        if out_tensor is None and zero_copy_cuda_ipc and type(x).__module__.startswith("torch") and getattr(x, "is_cuda", False):
            import torch

            out_dt = x.dtype if x.dtype in (torch.float32, torch.bfloat16, torch.float16) else torch.float32
            out_tensor = torch.empty_like(x, dtype=out_dt)
        ipc_out_exported = False
        if out_tensor is not None:
            try:
                wire_list.append(WireTensor.from_cuda_ipc("ipc_output", out_tensor, sync_stream=False))
                ipc_out_exported = True
            except Exception:
                ipc_out_exported = False

        for ek, ev in extra_header.items():
            if ev is None:
                continue
            if (
                isinstance(ev, WireTensor)
                or hasattr(ev, "__array_interface__")
                or type(ev).__module__.startswith(("numpy", "torch"))
            ):
                wire_list.append(_wrap(ek, ev))
            else:
                hdr[ek] = ev
        resp = self.request(hdr, wire_list, on_progress=on_progress)
        if out_tensor is not None and not ipc_out_exported and "output" in resp.tensors:
            out_tensor.copy_(resp.tensors["output"].to_torch())
        resp.ipc_output = out_tensor
        return resp

    def vae_decode(
        self,
        kind: str,
        ckpt_path: str | Path,
        latent: Any,
        *,
        tiled: bool = False,
        tile_size: int | None = None,
        overlap: int | None = None,
        **extra_header: Any,
    ) -> DaemonResponse:
        wt = latent if isinstance(latent, WireTensor) else WireTensor.from_array("latent", latent, stream="comfy.LATENT")
        hdr: dict[str, Any] = {
            "op": "vae_decode",
            "kind": kind,
            "ckpt_path": str(ckpt_path),
            "tiled": bool(tiled),
        }
        if tile_size is not None:
            hdr["tile_size"] = int(tile_size)
        if overlap is not None:
            hdr["overlap"] = int(overlap)
        hdr.update(extra_header)
        return self.request(hdr, [wt])

    def vae_encode(
        self,
        kind: str,
        ckpt_path: str | Path,
        media: Any,
        *,
        tiled: bool = False,
        tile_size: int | None = None,
        overlap: int | None = None,
        **extra_header: Any,
    ) -> DaemonResponse:
        if kind in ("wan_vae", "ltx_video_vae", "hunyuan_video_vae", "seedvr2_vae"):
            tname = "video"
        elif kind in ("ltx_audio_vae", "music_dcae", "ace_v1_vae"):
            tname = "mel"
        elif kind in ("oobleck", "oobleck_vae", "ace15_vae", "stable_audio_vae"):
            tname = "waveform"
        else:
            tname = "image"
        wt = media if isinstance(media, WireTensor) else WireTensor.from_array(tname, media, stream="comfy.IMAGE")
        hdr: dict[str, Any] = {
            "op": "vae_encode",
            "kind": kind,
            "ckpt_path": str(ckpt_path),
            "tiled": bool(tiled),
        }
        if tile_size is not None:
            hdr["tile_size"] = int(tile_size)
        if overlap is not None:
            hdr["overlap"] = int(overlap)
        hdr.update(extra_header)
        return self.request(hdr, [wt])

    def latent_upscale(
        self,
        ckpt_path: str | Path,
        latent: Any,
        *,
        vae_ckpt_path: str | Path | None = None,
    ) -> DaemonResponse:
        wt = latent if isinstance(latent, WireTensor) else WireTensor.from_array("latent", latent, stream="comfy.LATENT.video")
        hdr: dict[str, Any] = {
            "op": "latent_upscale",
            "ckpt_path": str(ckpt_path),
        }
        if vae_ckpt_path is not None:
            hdr["vae_ckpt_path"] = str(vae_ckpt_path)
        return self.request(hdr, [wt])

    def pixel_upscale(
        self,
        ckpt_path: str | Path,
        image: Any,
        *,
        layout: str | None = None,
        tiled: bool = False,
        tile_size: int | None = None,
        overlap: int | None = None,
    ) -> DaemonResponse:
        wt = image if isinstance(image, WireTensor) else WireTensor.from_array("image", image, stream="comfy.IMAGE")
        hdr: dict[str, Any] = {
            "op": "pixel_upscale",
            "ckpt_path": str(ckpt_path),
            "tiled": bool(tiled),
        }
        if layout is not None:
            hdr["layout"] = str(layout)
        if tile_size is not None:
            hdr["tile_size"] = int(tile_size)
        if overlap is not None:
            hdr["overlap"] = int(overlap)
        return self.request(hdr, [wt])

    def seedvr2_restore(
        self,
        ckpt_path: str | Path,
        vae_ckpt_path: str | Path,
        media: Any,
        *,
        scale: float = 2.0,
        out_height: int | None = None,
        out_width: int | None = None,
        steps: int = 1,
        cfg: float = 1.0,
        seed: int = 42,
        seed_mode: str = "comfy_cpu_torch",
        color_fix: str = "wavelet",
    ) -> DaemonResponse:
        wt = media if isinstance(media, WireTensor) else WireTensor.from_array("video", media, stream="comfy.IMAGE")
        hdr: dict[str, Any] = {
            "op": "seedvr2_restore",
            "ckpt_path": str(ckpt_path),
            "vae_ckpt_path": str(vae_ckpt_path),
            "scale": float(scale),
            "steps": int(steps),
            "cfg": float(cfg),
            "seed": int(seed),
            "seed_mode": str(seed_mode),
            "color_fix": str(color_fix),
        }
        if out_height is not None:
            hdr["out_height"] = int(out_height)
        if out_width is not None:
            hdr["out_width"] = int(out_width)
        return self.request(hdr, [wt])

    def vision_preprocess(
        self,
        ckpt_path: str | Path,
        image: Any,
        *,
        target_size: int | None = None,
        **extra_header: Any,
    ) -> DaemonResponse:
        """Return a normalized relative depth map from Depth Anything V2."""
        wt = image if isinstance(image, WireTensor) else WireTensor.from_array("image", image, stream="comfy.IMAGE")
        hdr: dict[str, Any] = {
            "op": "vision_preprocess",
            "ckpt_path": str(ckpt_path),
        }
        if target_size is not None:
            hdr["target_size"] = int(target_size)
        hdr.update(extra_header)
        return self.request(hdr, [wt])

    def pipeline_prompt_to_image(
        self,
        ckpt_path: str | Path,
        *,
        prompt: str = "A cinematic wide shot of an astronaut walking through a glowing neon forest at night.",
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        cfg: float = 7.5,
        seed: int = 42,
        park_on_finish: bool = True,
    ) -> DaemonResponse:
        return self.request(
            {
                "op": "pipeline_prompt_to_image",
                "ckpt_path": str(ckpt_path),
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "width": int(width),
                "height": int(height),
                "steps": int(steps),
                "cfg": float(cfg),
                "seed": int(seed),
                "park_on_finish": bool(park_on_finish),
            }
        )


class DinksterDaemonProcess:
    """Managed `dinkster-cli serve` child process with atomic `--ready-file` startup."""

    def __init__(
        self,
        *,
        budget_gib: float = 24.0,
        devices: str | None = None,
        use_tcp: bool = False,
        cli_bin: str | Path | None = None,
        startup_timeout_s: float = 10.0,
    ) -> None:
        _auto_configure_cublaslt_env()
        self.budget_gib = budget_gib
        self.devices = devices
        self.use_tcp = use_tcp or (sys.platform == "win32")
        self.cli_bin = Path(cli_bin) if cli_bin is not None else find_dinkster_cli_binary()
        self.startup_timeout_s = startup_timeout_s
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.endpoint: str = ""
        self.cold_boot_ms: float = 0.0
        self.client: DinksterDaemonClient | None = None

    def start(self) -> DinksterDaemonClient:
        self._tmpdir = tempfile.TemporaryDirectory(prefix="dk_serve_")
        tdir = Path(self._tmpdir.name)
        ready_file = tdir / "ready.json"

        cmd = [
            str(self.cli_bin),
            "serve",
            "--budget-gib",
            f"{self.budget_gib}",
            "--ready-file",
            str(ready_file),
        ]
        if self.devices is not None:
            cmd.extend(["--devices", str(self.devices)])
        if self.use_tcp:
            cmd.extend(["--bind", "127.0.0.1:0"])
        else:
            cmd.extend(["--unix-socket", str(tdir / "dinkster.sock")])

        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = t0 + self.startup_timeout_s
        while time.perf_counter() < deadline:
            if ready_file.exists():
                try:
                    meta = json.loads(ready_file.read_text(encoding="utf-8"))
                    ep = str(meta["endpoint"])
                except (OSError, json.JSONDecodeError, KeyError):
                    time.sleep(0.001)
                    continue
                self.endpoint = ep
                self.client = DinksterDaemonClient(self.endpoint)
                self.cold_boot_ms = (time.perf_counter() - t0) * 1000.0
                return self.client
            rc = self.proc.poll()
            if rc is not None:
                err_txt = (
                    self.proc.stderr.read().decode("utf-8", errors="replace")
                    if self.proc.stderr
                    else ""
                )
                raise RuntimeError(f"dinkster-cli serve exited early (code={rc}): {err_txt}")
            time.sleep(0.0005)

        self.stop()
        raise TimeoutError(f"dinkster-cli serve did not become ready within {self.startup_timeout_s}s")

    def stop(self, *, dump_stderr: bool = False) -> None:
        if self.client is not None:
            try:
                self.client.shutdown()
            except Exception:
                pass
            self.client.close()
            self.client = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)
            if self.proc.stderr is not None:
                if dump_stderr:
                    try:
                        err_txt = self.proc.stderr.read().decode("utf-8", errors="replace").strip()
                        if err_txt:
                            import sys as _sys

                            print(f"[dinkster-serve stderr]\n{err_txt}", file=_sys.stderr)
                    except Exception:
                        pass
                self.proc.stderr.close()
            self.proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> DinksterDaemonClient:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop(dump_stderr=exc is not None)


def spawn_dinkster_daemon(
    *,
    budget_gib: float = 24.0,
    devices: str | None = None,
    use_tcp: bool = False,
    cli_bin: str | Path | None = None,
    startup_timeout_s: float = 10.0,
) -> DinksterDaemonProcess:
    """Creates a managed `DinksterDaemonProcess` context manager (`with spawn_dinkster_daemon(...) as client:`)."""
    return DinksterDaemonProcess(
        budget_gib=budget_gib,
        devices=devices,
        use_tcp=use_tcp,
        cli_bin=cli_bin,
        startup_timeout_s=startup_timeout_s,
    )
