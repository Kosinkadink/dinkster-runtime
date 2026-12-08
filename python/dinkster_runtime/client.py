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
from pathlib import Path
from typing import Any

DKSV_MAGIC = b"DKSV"
DKSV_VERSION = 1
_PREAMBLE_STRUCT = struct.Struct("<4sIIQ")


def _auto_configure_cublaslt_env() -> None:
    if os.environ.get("DK_CUBLASLT_LIB"):
        return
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


@dataclasses.dataclass
class WireTensor:
    """Typed binary tensor carried in a `DKSV` v1 request or response frame."""

    name: str
    shape: tuple[int, ...]
    dtype: str  # "f32" | "bf16" | "f16" | "i64" | "u32" | "u8"
    data: bytes
    stream: str = "default"

    @classmethod
    def from_array(
        cls,
        name: str,
        arr: Any,
        *,
        stream: str = "default",
        dtype: str | None = None,
    ) -> "WireTensor":
        """Wraps a `torch.Tensor`, `numpy.ndarray`, or `(shape, flat_sequence)` into a `WireTensor`."""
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


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    mv = memoryview(buf)
    pos = 0
    while pos < n:
        got = sock.recv_into(mv[pos:], n - pos)
        if got == 0:
            raise EOFError(f"Daemon socket closed mid-frame ({pos}/{n} bytes received)")
        pos += got
    return bytes(buf)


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
    ) -> DaemonResponse:
        wire_list: list[WireTensor] = []
        if isinstance(tensors, dict):
            for k, v in tensors.items():
                if isinstance(v, WireTensor):
                    wire_list.append(v)
                else:
                    wire_list.append(WireTensor.from_array(k, v))
        elif tensors is not None:
            wire_list = list(tensors)

        payload_chunks: list[bytes] = []
        descs: list[dict[str, Any]] = []
        offset = 0
        for wt in wire_list:
            rem = offset & 7
            if rem != 0:
                pad = 8 - rem
                payload_chunks.append(b"\x00" * pad)
                offset += pad
            descs.append(
                {
                    "name": wt.name,
                    "stream": wt.stream,
                    "dtype": wt.dtype,
                    "shape": list(wt.shape),
                    "byte_offset": offset,
                    "byte_len": len(wt.data),
                }
            )
            payload_chunks.append(wt.data)
            offset += len(wt.data)

        req_hdr = dict(header)
        req_hdr["tensors"] = descs
        hdr_bytes = json.dumps(req_hdr).encode("utf-8")
        preamble = _PREAMBLE_STRUCT.pack(DKSV_MAGIC, DKSV_VERSION, len(hdr_bytes), offset)
        self._sock.sendall(preamble)
        self._sock.sendall(hdr_bytes)
        for chunk in payload_chunks:
            if chunk:
                self._sock.sendall(chunk)

        resp_pre = _recv_exact(self._sock, _PREAMBLE_STRUCT.size)
        magic, ver, resp_hdr_len, resp_pay_len = _PREAMBLE_STRUCT.unpack(resp_pre)
        if magic != DKSV_MAGIC or ver != DKSV_VERSION:
            raise RuntimeError(f"Invalid DKSV response frame preamble: magic={magic!r}, version={ver}")
        resp_hdr = json.loads(_recv_exact(self._sock, resp_hdr_len).decode("utf-8"))
        resp_pay = _recv_exact(self._sock, resp_pay_len)
        if not resp_hdr.get("ok", False):
            raise RuntimeError(f"dinkster-serve error: {resp_hdr.get('error', 'unknown error')}")

        out_tensors: dict[str, WireTensor] = {}
        out_streams: dict[str, WireTensor] = {}
        for td in resp_hdr.get("tensors") or []:
            bo = int(td["byte_offset"])
            bl = int(td["byte_len"])
            wt = WireTensor(
                name=str(td["name"]),
                stream=str(td.get("stream", "default")),
                dtype=str(td["dtype"]),
                shape=tuple(int(x) for x in td["shape"]),
                data=resp_pay[bo : bo + bl],
            )
            out_tensors[wt.name] = wt
            out_streams[wt.stream] = wt
        return DaemonResponse(header=resp_hdr, tensors=out_tensors, streams=out_streams)

    def ping(self) -> dict[str, Any]:
        return self.request({"op": "ping"}).header

    def status(self) -> dict[str, Any]:
        return self.request({"op": "status"}).header

    def park_all(self) -> dict[str, Any]:
        return self.request({"op": "park_all"}).header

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

    def forward_diffusion(
        self,
        kind: str,
        ckpt_path: str | Path,
        tensors: list[WireTensor] | dict[str, Any],
        **extra_header: Any,
    ) -> DaemonResponse:
        hdr: dict[str, Any] = {
            "op": "forward_diffusion",
            "kind": kind,
            "ckpt_path": str(ckpt_path),
        }
        hdr.update(extra_header)
        return self.request(hdr, tensors)

    def vae_decode(
        self,
        kind: str,
        ckpt_path: str | Path,
        latent: Any,
    ) -> DaemonResponse:
        wt = latent if isinstance(latent, WireTensor) else WireTensor.from_array("latent", latent, stream="comfy.LATENT")
        return self.request(
            {
                "op": "vae_decode",
                "kind": kind,
                "ckpt_path": str(ckpt_path),
            },
            [wt],
        )

    def vae_encode(
        self,
        kind: str,
        ckpt_path: str | Path,
        media: Any,
    ) -> DaemonResponse:
        tname = "video" if kind == "wan_vae" else "image"
        wt = media if isinstance(media, WireTensor) else WireTensor.from_array(tname, media, stream="comfy.IMAGE")
        return self.request(
            {
                "op": "vae_encode",
                "kind": kind,
                "ckpt_path": str(ckpt_path),
            },
            [wt],
        )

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
        use_tcp: bool = False,
        cli_bin: str | Path | None = None,
        startup_timeout_s: float = 10.0,
    ) -> None:
        self.budget_gib = budget_gib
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
                meta = json.loads(ready_file.read_text(encoding="utf-8"))
                self.endpoint = str(meta["endpoint"])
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

    def stop(self) -> None:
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
                self.proc.stderr.close()
            self.proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def __enter__(self) -> DinksterDaemonClient:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


def spawn_dinkster_daemon(
    *,
    budget_gib: float = 24.0,
    use_tcp: bool = False,
    cli_bin: str | Path | None = None,
    startup_timeout_s: float = 10.0,
) -> DinksterDaemonProcess:
    """Creates a managed `DinksterDaemonProcess` context manager (`with spawn_dinkster_daemon(...) as client:`)."""
    return DinksterDaemonProcess(
        budget_gib=budget_gib,
        use_tcp=use_tcp,
        cli_bin=cli_bin,
        startup_timeout_s=startup_timeout_s,
    )
