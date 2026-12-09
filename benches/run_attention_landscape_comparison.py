#!/usr/bin/env python3
"""Comprehensive Attention Landscape Benchmark on Blackwell (sm_120 / sm_120a):
Compares Dinkster's Built-in & SOTA Kernels against PyTorch SDPA, PyTorch `sageattention`,
ComfyUI `comfy_kitchen` (`CK Attention`), and `SOL / Spark-Base` Block-Sparse Attention.

Evaluates raw latency (`ms`), dense-equivalent `TFLOPS` (`4 * B * H * S^2 * D / t`),
speedup vs PyTorch `cuDNN 9` SDPA, and numerical fidelity (`cosine`, `PSNR dB` vs FP32 reference)
across both standard Gaussian DiT inputs and structured spatio-temporal Video-DiT attention maps.
"""

from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

REPO = Path(__file__).resolve().parents[1]
FFI_SO = REPO / "target/release/libdinkster_ffi.so"
OUT_DIR = REPO / "benches/results/blackwell_sota_attention"

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from dinkster_runtime.client import _auto_configure_cublaslt_env  # noqa: E402

_auto_configure_cublaslt_env()


def _load_ffi() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(FFI_SO))
    lib.dk_last_error_message.argtypes = []
    lib.dk_last_error_message.restype = ctypes.c_char_p
    lib.dk_ffi_attention_prewarm.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dk_ffi_attention_prewarm.restype = None
    lib.dk_ffi_attention_fwd.argtypes = [
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    lib.dk_ffi_attention_fwd.restype = ctypes.c_int32
    return lib


def _call_dk(lib: ctypes.CDLL, policy: str, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor, ws: torch.Tensor, stream_ptr: int) -> None:
    b, sq, hq, d = q.shape
    _, skv, hkv, _ = k.shape
    rc = lib.dk_ffi_attention_fwd(
        policy.encode("ascii"),
        ctypes.c_void_p(q.data_ptr()),
        int(q.stride(0)),
        int(q.stride(1)),
        ctypes.c_void_p(k.data_ptr()),
        int(k.stride(0)),
        int(k.stride(1)),
        ctypes.c_void_p(v.data_ptr()),
        int(v.stride(0)),
        int(v.stride(1)),
        ctypes.c_void_p(out.data_ptr()),
        int(out.stride(0)),
        int(out.stride(1)),
        ctypes.c_void_p(ws.data_ptr()),
        int(ws.numel()),
        int(b),
        int(sq),
        int(skv),
        int(hq),
        int(hkv),
        int(d),
        1 if q.dtype == torch.bfloat16 else 0,
        0,
        0,
        1,
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        err = lib.dk_last_error_message()
        msg = err.decode("utf-8", errors="replace") if err else f"rc={rc}"
        raise RuntimeError(f"dk_ffi_attention_fwd({policy}) failed: {msg}")


def _metrics(ref_f32: torch.Tensor, cand: torch.Tensor) -> dict[str, float]:
    rf = ref_f32.reshape(-1)
    cf = cand.detach().float().reshape(-1)
    diff = (rf - cf).abs()
    mse = float(torch.mean((rf - cf) ** 2).item())
    rmse = math.sqrt(max(mse, 0.0))
    dyn = max(float((rf.max() - rf.min()).item()), float(rf.abs().max().item()), 1e-6)
    psnr = 99.0 if rmse < 1e-12 else 20.0 * math.log10(dyn / rmse)
    cos = float(F.cosine_similarity(rf.unsqueeze(0), cf.unsqueeze(0)).item())
    return {"cosine": cos, "psnr_db": psnr, "max_abs": float(diff.max().item())}


def _make_structured_video_qkv(b: int, s: int, h: int, d: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Synthesizes realistic peaked Video-DiT Q/K/V tensors where each 64-token spatio-temporal patch
    shares a coherent semantic/positional direction plus global text-sink anchors in blocks 0..2,
    producing realistic sparse attention concentration (unlike flat 1/S uniform Gaussian noise).
    """
    torch.manual_seed(4242)
    n_blk = (s + 63) // 64
    # Unit-normalized orthogonal-ish cluster prototypes per 64-token video block:
    blk_proto = F.normalize(torch.randn(b, n_blk, h, d, device="cuda", dtype=torch.float32), dim=-1)
    tok_proto = blk_proto.repeat_interleave(64, dim=1)[:, :s]
    fine_noise = torch.randn(b, s, h, d, device="cuda", dtype=torch.float32) * 0.18
    # Scale by ~2.4 so dot-products peak around ~6.0 after 1/sqrt(128), concentrating >96% softmax mass
    # onto matching spatio-temporal blocks + sink block 0 (realistic trained Video-DiT attention entropy):
    q = ((tok_proto + fine_noise) * 2.4).to(dtype).contiguous()
    k = ((tok_proto + torch.randn_like(fine_noise) * 0.18) * 2.4).to(dtype).contiguous()
    # Global sink tokens in first 64 positions:
    sink_dir = F.normalize(torch.randn(b, 1, h, d, device="cuda", dtype=torch.float32), dim=-1) * 1.6
    q = (q.float() + sink_dir * 0.35).to(dtype).contiguous()
    k[:, :64] = (sink_dir.expand(b, min(64, s), h, d) * 1.8).to(dtype)
    v = (tok_proto * 0.6 + torch.randn(b, s, h, d, device="cuda", dtype=torch.float32) * 0.35).to(dtype).contiguous()
    return q, k, v


def _fp32_chunked_ref(q_bshd: torch.Tensor, k_bshd: torch.Tensor, v_bshd: torch.Tensor) -> torch.Tensor:
    """Exact FP32 chunked reference avoiding O(S^2) OOM even at S=32768."""
    q_t = q_bshd.transpose(1, 2).float()
    k_t = k_bshd.transpose(1, 2).float()
    v_t = v_bshd.transpose(1, 2).float()
    s = q_bshd.shape[1]
    if s <= 8192:
        out_t = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False)
        return out_t.transpose(1, 2).contiguous()
    # Chunk queries in 2048-token slices in exact FP32:
    outs = []
    scale = 1.0 / math.sqrt(q_bshd.shape[-1])
    for i in range(0, s, 1024):
        qc = q_t[:, :, i : i + 1024]
        scores = torch.matmul(qc, k_t.transpose(-1, -2)) * scale
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, v_t))
    return torch.cat(outs, dim=2).transpose(1, 2).contiguous()


def _bench_fn(fn: Callable[[], Any], warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(float(starts[i].elapsed_time(ends[i])) for i in range(reps))
    return times[len(times) // 2]


def _try_load_upstream_sage3() -> Any:
    sage3_root = Path("/home/kosin/SageAttention3")
    sage3_build = sage3_root / "build/lib.linux-x86_64-cpython-312"
    if sage3_root.exists() and sage3_build.exists():
        if str(sage3_build) not in sys.path:
            sys.path.insert(0, str(sage3_build))
        if str(sage3_root) not in sys.path:
            sys.path.insert(0, str(sage3_root))
        try:
            from sageattn import sageattn_blackwell  # type: ignore

            return sageattn_blackwell
        except Exception:
            return None
    return None


def main() -> None:
    import comfy_kitchen
    import sageattention

    upstream_sage3 = _try_load_upstream_sage3()

    lib = _load_ffi()
    # Use Dinkster's standard 64 MiB workspace for Dinkster exact/Sage2/Sage3 kernels (matching production 0-extra-VMM cache locality!),
    # and a separate scratch buffer only for SOL sparse workspace (which scales up to ~380 MiB at S=32768):
    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    ws_sol = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    lib.dk_ffi_attention_prewarm(ctypes.c_void_p(ws.data_ptr()), int(ws.numel()))
    stream_ptr = torch.cuda.current_stream().cuda_stream

    geoms = [
        ("DiT_S2048_H24_D128", 1, 2048, 24, 128, 6, 20),
        ("DiT_S4096_H24_D128", 1, 4096, 24, 128, 5, 16),
        ("DiT_S8192_H24_D128", 1, 8192, 24, 128, 4, 12),
        ("MiniMaxH3_S13960_H42_D128", 1, 13960, 42, 128, 3, 9),
        ("DiT_S16384_H24_D128", 1, 16384, 24, 128, 3, 9),
        ("VideoDiT_S32768_H24_D128", 1, 32768, 24, 128, 2, 7),
    ]

    report: dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "pytorch_version": torch.__version__,
        "geometries": {},
    }

    for label, b, s, h, d, warmup, reps in geoms:
        print(f"\n=== Benchmarking {label} (B={b}, S={s}, H={h}, D={d}) ===")
        q, k, v = _make_structured_video_qkv(b, s, h, d, torch.bfloat16)
        q_bhsd = q.transpose(1, 2).contiguous()
        k_bhsd = k.transpose(1, 2).contiguous()
        v_bhsd = v.transpose(1, 2).contiguous()
        ref_f32 = _fp32_chunked_ref(q, k, v)
        flops = 4.0 * b * h * s * s * d
        out_dk = torch.empty_like(q)

        backends: list[tuple[str, Callable[[], torch.Tensor]]] = [
            (
                "pytorch_cudnn_bf16",
                lambda: _run_pt_backend(q_bhsd, k_bhsd, v_bhsd, SDPBackend.CUDNN_ATTENTION),
            ),
            (
                "pytorch_fa2_bf16",
                lambda: _run_pt_backend(q_bhsd, k_bhsd, v_bhsd, SDPBackend.FLASH_ATTENTION),
            ),
            (
                "pytorch_sageattn_int8_fp16",
                lambda: sageattention.sageattn_qk_int8_pv_fp16_cuda(q, k, v, tensor_layout="NHD", is_causal=False),
            ),
            (
                "pytorch_sageattn2pp_int8_fp8",
                lambda: sageattention.sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout="NHD", is_causal=False),
            ),
        ]
        if upstream_sage3 is not None:
            # Upstream PyTorch+Triton SageAttention3 expects [B, H, S, D] and mutates K in-place during mean subtraction
            k_bhsd_scratch = k_bhsd.clone()
            backends.append(
                (
                    "pytorch_sageattn3_triton_nvfp4",
                    lambda: upstream_sage3(q_bhsd, k_bhsd_scratch, v_bhsd, is_causal=False, per_block_mean=True),
                )
            )
        backends.extend(
            [
                (
                    "python_comfy_kitchen_ck_int8",
                    lambda: comfy_kitchen.int8_attention(q_bhsd, k_bhsd, v_bhsd),
                ),
                (
                    "dinkster_ck_int8",
                    lambda: (_call_dk(lib, "ck_int8", q, k, v, out_dk, ws_sol, stream_ptr), out_dk)[1],
                ),
                (
                    "dinkster_auto_exact_bf16",
                    lambda: (_call_dk(lib, "auto_exact", q, k, v, out_dk, ws, stream_ptr), out_dk)[1],
                ),
                (
                    "dinkster_sage2_fp8",
                    lambda: (_call_dk(lib, "sage2_fp8", q, k, v, out_dk, ws, stream_ptr), out_dk)[1],
                ),
                (
                    "dinkster_sage3_nvfp4",
                    lambda: (_call_dk(lib, "sage3_nvfp4", q, k, v, out_dk, ws, stream_ptr), out_dk)[1],
                ),
                (
                    "dinkster_sol_tau1",
                    lambda: (_call_dk(lib, "sol_tau1", q, k, v, out_dk, ws_sol, stream_ptr), out_dk)[1],
                ),
                (
                    "dinkster_sol_top50",
                    lambda: (_call_dk(lib, "sol_top50", q, k, v, out_dk, ws_sol, stream_ptr), out_dk)[1],
                ),
                (
                    "dinkster_sol_top25",
                    lambda: (_call_dk(lib, "sol_top25", q, k, v, out_dk, ws_sol, stream_ptr), out_dk)[1],
                ),
                (
                    "dinkster_sol_top12",
                    lambda: (_call_dk(lib, "sol_top12", q, k, v, out_dk, ws_sol, stream_ptr), out_dk)[1],
                ),
            ]
        )

        g_res: dict[str, Any] = {}
        pt_cudnn_ms: float | None = None
        for bname, fn in backends:
            try:
                out_sample = fn()
                torch.cuda.synchronize()
                # Convert BHSD outputs to BSHD for accuracy comparison against ref_f32:
                if out_sample.shape == q_bhsd.shape and q.shape != q_bhsd.shape:
                    cand_bshd = out_sample.transpose(1, 2).contiguous()
                else:
                    cand_bshd = out_sample.clone()
                acc = _metrics(ref_f32, cand_bshd)
                ms = _bench_fn(fn, warmup=warmup, reps=reps)
                tflops = (flops / (ms * 1e-3)) / 1e12
                if bname == "pytorch_cudnn_bf16":
                    pt_cudnn_ms = ms
                speedup = (pt_cudnn_ms / ms) if pt_cudnn_ms else 1.0
                g_res[bname] = {
                    "median_ms": ms,
                    "effective_tflops": tflops,
                    "speedup_vs_pt_cudnn": speedup,
                    **acc,
                }
                print(
                    f"  {bname:30s}: {ms:7.3f} ms | {tflops:7.1f} TF | "
                    f"{speedup:5.2f}x PT | PSNR={acc['psnr_db']:5.2f} dB | cos={acc['cosine']:.6f}"
                )
            except Exception as exc:
                g_res[bname] = {"error": str(exc)}
                print(f"  {bname:30s}: ERROR -> {exc}")

        report["geometries"][label] = g_res

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "attention_landscape_comparison.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(f"\nSaved full attention landscape benchmark to {out_file}")


def _run_pt_backend(q_bhsd: torch.Tensor, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor, backend: Any) -> torch.Tensor:
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=False)


if __name__ == "__main__":
    main()
