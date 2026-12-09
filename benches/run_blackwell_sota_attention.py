#!/usr/bin/env python3
"""Blackwell SOTA Attention Verification, Microbenchmark, and End-to-End DiT Suite.

Evaluates all attention backends on RTX PRO 6000 Blackwell (sm_120 / sm_120a):
  1. Exhaustive Numerical Parity, Read-Only Input Integrity, CUgraph Replay & No-cuDNN Fallback:
     - Built-in cp.async FlashAttention-2 (`builtin_fa2_bf16`)
     - Built-in zero-DLL TMA + Warp-Specialized FMHA (`builtin_tma_bf16`)
     - Optional dynamic `libcudnn.so.9` C-Graph SDPA (`cudnn_bf16`)
     - Adaptive exact selector (`auto_exact`)
     - SageAttention2++ FP8+FP8 (`sage2_fp8`)
     - Native Blackwell sm_120a SageAttention3 Microscaling NVFP4 (`sage3_nvfp4`)
     - Boundary-exact + interior-NVFP4 hybrid schedule (`hybrid_lossless`)
  2. Head-to-Head Raw Kernel TFLOPS & Latency Microbenchmark vs PyTorch cuDNN 9 SDPA:
     - Sequence lengths S in {512, 1024, 2048, 4096, 8192, 16384, 32768}
     - DiT MHA (H=24, D=128 and H=32, D=64) + Causal GQA (Hq=32, Hkv=8, D=128)
  3. End-to-End Persistent Daemon (`dinkster-cli serve`) Multi-Step DiT Sampling:
     - High-token Image DiT (`Z-Image-Turbo BF16`, 1536x1536 = 9,216 tokens, 8 steps)
     - Joint Audio-Video DiT (`MiniMax-H3 Ref2VA INT8`, 8 steps)
     - Verifies step speedup, output PSNR / cosine parity vs exact BF16, and 0 B extra VMM allocation.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
FFI_SO = REPO / "target/release/libdinkster_ffi.so"
CLI_BIN = REPO / "target/release/dinkster-cli"
OUT_DIR = REPO / "benches/results/blackwell_sota_attention"

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from dinkster_runtime.client import (  # noqa: E402
    _auto_configure_cublaslt_env,
    spawn_dinkster_daemon,
)

_auto_configure_cublaslt_env()

Z_IMAGE_BF16 = MODELS / "diffusion_models/z_image_turbo_bf16.safetensors"
H3_REF2VA_INT8 = MODELS / "diffusion_models/research-data3/minimax_h3_ref2va_pruned_int8_convrot.safetensors"


def _load_ffi() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(FFI_SO))
    lib.dk_last_error_message.argtypes = []
    lib.dk_last_error_message.restype = ctypes.c_char_p

    lib.dk_ffi_attention_capabilities.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.dk_ffi_attention_capabilities.restype = None

    lib.dk_ffi_attention_prewarm.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.dk_ffi_attention_prewarm.restype = None

    lib.dk_ffi_attention_fwd.argtypes = [
        ctypes.c_char_p,  # policy_name
        ctypes.c_void_p,  # q
        ctypes.c_size_t,  # q_stride_b
        ctypes.c_size_t,  # q_stride_s
        ctypes.c_void_p,  # k
        ctypes.c_size_t,  # k_stride_b
        ctypes.c_size_t,  # k_stride_s
        ctypes.c_void_p,  # v
        ctypes.c_size_t,  # v_stride_b
        ctypes.c_size_t,  # v_stride_s
        ctypes.c_void_p,  # out
        ctypes.c_size_t,  # o_stride_b
        ctypes.c_size_t,  # o_stride_s
        ctypes.c_void_p,  # workspace_ptr
        ctypes.c_size_t,  # workspace_bytes
        ctypes.c_size_t,  # b
        ctypes.c_size_t,  # sq
        ctypes.c_size_t,  # skv
        ctypes.c_size_t,  # hq
        ctypes.c_size_t,  # hkv
        ctypes.c_size_t,  # head_dim
        ctypes.c_int32,   # is_bf16
        ctypes.c_int32,   # is_causal
        ctypes.c_size_t,  # step_idx
        ctypes.c_size_t,  # total_steps
        ctypes.c_void_p,  # stream
    ]
    lib.dk_ffi_attention_fwd.restype = ctypes.c_int32
    return lib


def _metrics(ref: Any, cand: Any) -> dict[str, float]:
    import torch

    rf = ref.detach().float().reshape(-1)
    cf = cand.detach().float().reshape(-1)
    diff = (rf - cf).abs()
    mse = float(torch.mean((rf - cf) ** 2).item())
    rmse = math.sqrt(max(mse, 0.0))
    peak = float(rf.abs().max().item())
    dyn_range = max(float((rf.max() - rf.min()).item()), peak, 1e-6)
    psnr = 99.0 if rmse < 1e-12 else 20.0 * math.log10(dyn_range / rmse)
    cos = float(torch.nn.functional.cosine_similarity(rf.unsqueeze(0), cf.unsqueeze(0)).item())
    return {
        "cosine": cos,
        "psnr_db": psnr,
        "rmse": rmse,
        "max_abs": float(diff.max().item()),
    }


def _call_dk_attn(
    lib: ctypes.CDLL,
    policy: str,
    q_bshd: Any,
    k_bshd: Any,
    v_bshd: Any,
    out_bshd: Any,
    ws: Any,
    *,
    is_causal: bool = False,
    step_idx: int = 0,
    total_steps: int = 1,
    stream_ptr: int | None = None,
) -> None:
    import torch

    b, sq, hq, d = q_bshd.shape
    _, skv, hkv, _ = k_bshd.shape
    is_bf16 = 1 if q_bshd.dtype == torch.bfloat16 else 0
    if stream_ptr is None:
        stream_ptr = torch.cuda.current_stream().cuda_stream
    rc = lib.dk_ffi_attention_fwd(
        policy.encode("ascii"),
        ctypes.c_void_p(q_bshd.data_ptr()),
        int(q_bshd.stride(0)),
        int(q_bshd.stride(1)),
        ctypes.c_void_p(k_bshd.data_ptr()),
        int(k_bshd.stride(0)),
        int(k_bshd.stride(1)),
        ctypes.c_void_p(v_bshd.data_ptr()),
        int(v_bshd.stride(0)),
        int(v_bshd.stride(1)),
        ctypes.c_void_p(out_bshd.data_ptr()),
        int(out_bshd.stride(0)),
        int(out_bshd.stride(1)),
        ctypes.c_void_p(ws.data_ptr()),
        int(ws.numel()),
        int(b),
        int(sq),
        int(skv),
        int(hq),
        int(hkv),
        int(d),
        int(is_bf16),
        1 if is_causal else 0,
        int(step_idx),
        int(total_steps),
        ctypes.c_void_p(stream_ptr),
    )
    if rc != 0:
        err = lib.dk_last_error_message()
        msg = err.decode("utf-8", errors="replace") if err else f"rc={rc}"
        raise RuntimeError(f"dk_ffi_attention_fwd({policy}) failed: {msg}")


def _pt_sdpa_ref(q_bshd: Any, k_bshd: Any, v_bshd: Any, *, is_causal: bool) -> Any:
    import torch
    import torch.nn.functional as F

    # PyTorch F.scaled_dot_product_attention expects [B, H, S, D].
    # Note on causal rectangular (sq != skv): FA2 / cuDNN lower-right causal mask aligns
    # row `r` with `col <= r + skv - sq`. When sq == skv, standard is_causal=True matches identically.
    q_t = q_bshd.transpose(1, 2)
    k_t = k_bshd.transpose(1, 2)
    v_t = v_bshd.transpose(1, 2)
    sq = q_bshd.shape[1]
    skv = k_bshd.shape[1]
    enable_gqa = q_bshd.shape[2] != k_bshd.shape[2]
    if is_causal and sq != skv:
        r = torch.arange(sq, device=q_bshd.device).unsqueeze(1)
        c = torch.arange(skv, device=q_bshd.device).unsqueeze(0)
        mask = c <= (r + skv - sq)
        out_t = F.scaled_dot_product_attention(
            q_t.float(), k_t.float(), v_t.float(), attn_mask=mask, enable_gqa=enable_gqa
        ).to(q_bshd.dtype)
    else:
        if sq >= 4096:
            out_t = F.scaled_dot_product_attention(
                q_t, k_t, v_t, is_causal=is_causal, enable_gqa=enable_gqa
            )
        else:
            out_t = F.scaled_dot_product_attention(
                q_t.float(), k_t.float(), v_t.float(), is_causal=is_causal, enable_gqa=enable_gqa
            ).to(q_bshd.dtype)
    return out_t.transpose(1, 2).contiguous()


def run_suite_1_parity_and_cugraph(lib: ctypes.CDLL, ws: Any) -> dict[str, Any]:
    import torch

    print("[Suite 1] Verifying capabilities, numerical parity, strided QKV read-only safety & CUgraph...")
    has_cudnn = ctypes.c_int32(0)
    cudnn_ver = ctypes.c_size_t(0)
    has_sage3 = ctypes.c_int32(0)
    lib.dk_ffi_attention_capabilities(
        ctypes.byref(has_cudnn), ctypes.byref(cudnn_ver), ctypes.byref(has_sage3)
    )
    caps = {
        "has_cudnn_sdpa": bool(has_cudnn.value),
        "cudnn_version": int(cudnn_ver.value),
        "has_sage3_nvfp4": bool(has_sage3.value),
        "gpu_name": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
    }
    print(f"  Capabilities: {caps}")
    assert caps["has_cudnn_sdpa"], "Expected dynamic libcudnn.so.9 discovery to succeed"
    assert caps["has_sage3_nvfp4"], "Expected native sm_120a SageAttention3 NVFP4 support"

    lib.dk_ffi_attention_prewarm(ctypes.c_void_p(ws.data_ptr()), int(ws.numel()))

    cases = [
        # (name, b, sq, skv, hq, hkv, d, dtype, causal, strided_qkv)
        ("mha_bf16_d128_s1024", 1, 1024, 1024, 24, 24, 128, torch.bfloat16, False, False),
        ("mha_fp16_d128_s1024", 1, 1024, 1024, 24, 24, 128, torch.float16, False, False),
        ("mha_bf16_d64_s1024_fused_qkv", 2, 1024, 1024, 16, 16, 64, torch.bfloat16, False, True),
        ("mha_bf16_d96_s512", 1, 512, 512, 16, 16, 96, torch.bfloat16, False, False),
        ("gqa_causal_bf16_d128_s1024", 1, 1024, 1024, 24, 4, 128, torch.bfloat16, True, False),
        ("ragged_noncausal_bf16_d128", 1, 371, 519, 16, 4, 128, torch.bfloat16, False, False),
        ("ragged_causal_bf16_d64", 1, 519, 519, 16, 4, 64, torch.bfloat16, True, False),
        ("minimax_h3_geom_bf16_d128_s13960_fused_qkv", 1, 13960, 13960, 42, 42, 128, torch.bfloat16, False, True),
    ]

    parity_results: dict[str, Any] = {}
    for name, b, sq, skv, hq, hkv, d, dt, causal, fused in cases:
        torch.manual_seed(2026)
        if fused and sq == skv and hq == hkv:
            qkv = (torch.randn(b, sq, 3, hq, d, device="cuda", dtype=dt) * 0.5)
            qkv_snapshot = qkv.clone()
            q = qkv[:, :, 0]
            k = qkv[:, :, 1]
            v = qkv[:, :, 2]
        else:
            qkv = None
            qkv_snapshot = None
            q = torch.randn(b, sq, hq, d, device="cuda", dtype=dt) * 0.5
            k = torch.randn(b, skv, hkv, d, device="cuda", dtype=dt) * 0.5
            v = torch.randn(b, skv, hkv, d, device="cuda", dtype=dt) * 0.5
            q_snap, k_snap, v_snap = q.clone(), k.clone(), v.clone()

        ref = _pt_sdpa_ref(q, k, v, is_causal=causal)
        case_out: dict[str, Any] = {}

        for pol in (
            "builtin_fa2_bf16",
            "builtin_tma_bf16",
            "cudnn_bf16",
            "auto_exact",
            "sage2_fp8",
            "sage3_nvfp4",
        ):
            out = torch.zeros(b, sq, hq, d, device="cuda", dtype=dt)
            _call_dk_attn(lib, pol, q, k, v, out, ws, is_causal=causal)
            torch.cuda.synchronize()
            m = _metrics(ref, out)
            case_out[pol] = m

            # Verify read-only Q/K/V integrity (no in-place mean subtraction mutation!).
            if qkv is not None:
                assert torch.equal(qkv, qkv_snapshot), f"{pol} mutated fused QKV input!"
            else:
                assert torch.equal(q, q_snap) and torch.equal(k, k_snap) and torch.equal(v, v_snap), (
                    f"{pol} mutated Q/K/V inputs!"
                )

            if pol in ("builtin_fa2_bf16", "builtin_tma_bf16", "cudnn_bf16", "auto_exact"):
                assert m["cosine"] > 0.99995, f"{name} {pol} exact cosine too low: {m}"
                assert m["max_abs"] < 0.05, f"{name} {pol} exact max_abs too high: {m}"
            elif pol == "sage2_fp8":
                if dt == torch.bfloat16 and d in (64, 128):
                    assert m["cosine"] > 0.9985, f"{name} {pol} cosine too low: {m}"
            elif pol == "sage3_nvfp4":
                if d in (64, 128):
                    assert m["cosine"] > 0.985 and m["psnr_db"] > 33.0, (
                        f"{name} {pol} accuracy too low: {m}"
                    )

        parity_results[name] = case_out
        print(
            f"  {name}: tma_cos={case_out['builtin_tma_bf16']['cosine']:.6f} "
            f"cudnn_cos={case_out['cudnn_bf16']['cosine']:.6f} "
            f"sage2_cos={case_out['sage2_fp8']['cosine']:.6f} "
            f"sage3_cos={case_out['sage3_nvfp4']['cosine']:.6f}"
        )

    # Verify HybridLossless step routing (step 0 & 3 -> AutoExact, step 1 & 2 -> Sage3NvFp4):
    q_h = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16)
    k_h = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16)
    v_h = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16)
    o_exact = torch.empty_like(q_h)
    o_s3 = torch.empty_like(q_h)
    o_hyb0 = torch.empty_like(q_h)
    o_hyb1 = torch.empty_like(q_h)
    o_hyb3 = torch.empty_like(q_h)
    _call_dk_attn(lib, "auto_exact", q_h, k_h, v_h, o_exact, ws)
    _call_dk_attn(lib, "sage3_nvfp4", q_h, k_h, v_h, o_s3, ws)
    _call_dk_attn(lib, "hybrid_lossless", q_h, k_h, v_h, o_hyb0, ws, step_idx=0, total_steps=4)
    _call_dk_attn(lib, "hybrid_lossless", q_h, k_h, v_h, o_hyb1, ws, step_idx=1, total_steps=4)
    _call_dk_attn(lib, "hybrid_lossless", q_h, k_h, v_h, o_hyb3, ws, step_idx=3, total_steps=4)
    torch.cuda.synchronize()
    assert torch.equal(o_hyb0, o_exact), "HybridLossless step 0 must be bit-identical to AutoExact"
    assert torch.equal(o_hyb3, o_exact), "HybridLossless step N-1 must be bit-identical to AutoExact"
    assert torch.equal(o_hyb1, o_s3), "HybridLossless interior step must be bit-identical to Sage3NvFp4"

    # Verify CUDA Graph capture & replay across all 4 accelerated backends!
    cugraph_checks: dict[str, float] = {}
    for pol in ("builtin_tma_bf16", "cudnn_bf16", "sage2_fp8", "sage3_nvfp4"):
        qg = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16)
        kg = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16)
        vg = torch.randn(1, 1024, 16, 128, device="cuda", dtype=torch.bfloat16)
        og = torch.zeros_like(qg)
        # Warmup plan outside capture:
        _call_dk_attn(lib, pol, qg, kg, vg, og, ws)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        s_cap = torch.cuda.Stream()
        with torch.cuda.stream(s_cap):
            _call_dk_attn(lib, pol, qg, kg, vg, og, ws, stream_ptr=s_cap.cuda_stream)
        s_cap.synchronize()
        with torch.cuda.graph(g, stream=s_cap):
            _call_dk_attn(lib, pol, qg, kg, vg, og, ws, stream_ptr=s_cap.cuda_stream)

        # Mutate inputs in-place and compare graph replay vs eager execution:
        qg.copy_(torch.randn_like(qg))
        kg.copy_(torch.randn_like(kg))
        vg.copy_(torch.randn_like(vg))
        og.zero_()
        g.replay()
        torch.cuda.synchronize()
        o_eager = torch.zeros_like(qg)
        _call_dk_attn(lib, pol, qg, kg, vg, o_eager, ws)
        torch.cuda.synchronize()
        max_diff = float((og.float() - o_eager.float()).abs().max().item())
        cugraph_checks[pol] = max_diff
        assert max_diff == 0.0, f"CUgraph replay mismatch for {pol}: max_diff={max_diff}"
    print(f"  CUgraph bit-exact replay verified: {cugraph_checks}")

    # Verify standalone zero-DLL fallback when DK_DISABLE_CUDNN=1:
    sub_code = (
        "import ctypes, torch; "
        f"lib = ctypes.CDLL({str(FFI_SO)!r}); "
        "hc = ctypes.c_int32(1); cv = ctypes.c_size_t(0); hs = ctypes.c_int32(0); "
        "lib.dk_ffi_attention_capabilities(ctypes.byref(hc), ctypes.byref(cv), ctypes.byref(hs)); "
        "assert hc.value == 0, f'expected cudnn disabled, got {hc.value}'; "
        "print('OK_NO_CUDNN')"
    )
    env_nocudnn = dict(os.environ)
    env_nocudnn["DK_DISABLE_CUDNN"] = "1"
    sub_out = subprocess.check_output([sys.executable, "-c", sub_code], env=env_nocudnn, text=True)
    assert "OK_NO_CUDNN" in sub_out

    # Optional head-to-head check against upstream /home/kosin/SageAttention3 (read-only import):
    upstream_sage3_cmp: dict[str, Any] = {}
    sage3_root = Path("/home/kosin/SageAttention3")
    sage3_build = sage3_root / "build/lib.linux-x86_64-cpython-312"
    if sage3_root.exists() and sage3_build.exists():
        sys.path.insert(0, str(sage3_build))
        sys.path.insert(0, str(sage3_root))
        try:
            from sageattn import sageattn_blackwell  # type: ignore

            torch.manual_seed(2026)
            qu = torch.randn(1, 1024, 24, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            ku = torch.randn(1, 1024, 24, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            vu = torch.randn(1, 1024, 24, 128, device="cuda", dtype=torch.bfloat16) * 0.5
            ref_u = _pt_sdpa_ref(qu, ku, vu, is_causal=False)

            out_dk = torch.empty_like(qu)
            _call_dk_attn(lib, "sage3_nvfp4", qu, ku, vu, out_dk, ws, is_causal=False)
            # Upstream expects [B, H, S, D] and mutates K in-place, so pass clones!
            out_up = sageattn_blackwell(
                qu.transpose(1, 2).contiguous().clone(),
                ku.transpose(1, 2).contiguous().clone(),
                vu.transpose(1, 2).contiguous().clone(),
                is_causal=False,
                per_block_mean=True,
            ).transpose(1, 2).contiguous()
            torch.cuda.synchronize()
            m_dk_vs_ref = _metrics(ref_u, out_dk)
            m_up_vs_ref = _metrics(ref_u, out_up)
            m_dk_vs_up = _metrics(out_up, out_dk)
            upstream_sage3_cmp = {
                "dinkster_sage3_vs_fp32_ref": m_dk_vs_ref,
                "upstream_sage3_vs_fp32_ref": m_up_vs_ref,
                "dinkster_vs_upstream_sage3": m_dk_vs_up,
            }
            print(
                f"  Upstream SageAttention3 parity (S=1024, D=128): "
                f"dk_cos={m_dk_vs_ref['cosine']:.6f} ({m_dk_vs_ref['psnr_db']:.2f} dB) vs "
                f"upstream_cos={m_up_vs_ref['cosine']:.6f} ({m_up_vs_ref['psnr_db']:.2f} dB) | "
                f"dk_vs_up_cos={m_dk_vs_up['cosine']:.6f}"
            )
        except Exception as exc:
            upstream_sage3_cmp = {"skipped": str(exc)}

    return {
        "capabilities": caps,
        "parity": parity_results,
        "upstream_sage3_comparison": upstream_sage3_cmp,
        "hybrid_step_routing_exact": True,
        "cugraph_replay_max_diff": cugraph_checks,
        "standalone_no_cudnn_fallback_ok": True,
    }


def _bench_fn_ms(fn: Any, *, warmup: int = 8, rep: int = 25) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    times = sorted(starts[i].elapsed_time(ends[i]) for i in range(rep))
    return float(times[len(times) // 2])


def run_suite_2_microbenchmarks(lib: ctypes.CDLL, ws: Any) -> list[dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    print("[Suite 2] Running raw kernel TFLOPS microbenchmarks vs PyTorch cuDNN 9 SDPA...")
    configs = [
        # (label, b, s, hq, hkv, d, causal)
        ("DiT_D128_S512", 1, 512, 24, 24, 128, False),
        ("DiT_D128_S1024", 1, 1024, 24, 24, 128, False),
        ("DiT_D128_S2048", 1, 2048, 24, 24, 128, False),
        ("DiT_D128_S4096", 1, 4096, 24, 24, 128, False),
        ("DiT_D128_S8192", 1, 8192, 24, 24, 128, False),
        ("DiT_D128_S16384", 1, 16384, 24, 24, 128, False),
        ("DiT_D128_S32768", 1, 32768, 24, 24, 128, False),
        ("DiT_D64_S4096", 1, 4096, 32, 32, 64, False),
        ("DiT_D64_S16384", 1, 16384, 32, 32, 64, False),
        ("GQA_Causal_D128_S8192", 1, 8192, 32, 8, 128, True),
    ]

    rows: list[dict[str, Any]] = []
    for label, b, s, hq, hkv, d, causal in configs:
        torch.manual_seed(42)
        q = torch.randn(b, s, hq, d, device="cuda", dtype=torch.bfloat16) * 0.5
        k = torch.randn(b, s, hkv, d, device="cuda", dtype=torch.bfloat16) * 0.5
        v = torch.randn(b, s, hkv, d, device="cuda", dtype=torch.bfloat16) * 0.5
        out = torch.empty_like(q)

        # Contiguous [B, H, S, D] views so PyTorch SDPA pays zero transpose overhead in its timing!
        q_bhsd = q.transpose(1, 2).contiguous()
        k_bhsd = k.transpose(1, 2).contiguous()
        v_bhsd = v.transpose(1, 2).contiguous()
        enable_gqa = hq != hkv

        flops = 4.0 * b * hq * float(s) * float(s) * d
        if causal:
            flops *= 0.5
        rep = 15 if s >= 16384 else 30

        pt_ms = _bench_fn_ms(
            lambda: F.scaled_dot_product_attention(
                q_bhsd, k_bhsd, v_bhsd, is_causal=causal, enable_gqa=enable_gqa
            ),
            rep=rep,
        )

        row: dict[str, Any] = {
            "config": label,
            "b": b,
            "s": s,
            "hq": hq,
            "hkv": hkv,
            "d": d,
            "causal": causal,
            "pytorch_sdpa_ms": pt_ms,
            "pytorch_sdpa_tflops": (flops / (pt_ms * 1e-3)) / 1e12,
        }

        for pol in (
            "builtin_fa2_bf16",
            "builtin_tma_bf16",
            "cudnn_bf16",
            "auto_exact",
            "sage2_fp8",
            "sage3_nvfp4",
        ):
            ms = _bench_fn_ms(
                lambda p=pol: _call_dk_attn(lib, p, q, k, v, out, ws, is_causal=causal),
                rep=rep,
            )
            tflops = (flops / (ms * 1e-3)) / 1e12
            row[f"{pol}_ms"] = ms
            row[f"{pol}_tflops"] = tflops
            row[f"{pol}_vs_pytorch"] = pt_ms / ms
            row[f"{pol}_vs_fa2"] = row.get("builtin_fa2_bf16_ms", ms) / ms

        print(
            f"  {label:22s} | PT={row['pytorch_sdpa_tflops']:6.1f} TF ({pt_ms:6.3f} ms) "
            f"| FA2={row['builtin_fa2_bf16_tflops']:6.1f} TF "
            f"| TMA={row['builtin_tma_bf16_tflops']:6.1f} TF "
            f"| cuDNN={row['cudnn_bf16_tflops']:6.1f} TF "
            f"| Sage2={row['sage2_fp8_tflops']:6.1f} TF "
            f"| Sage3={row['sage3_nvfp4_tflops']:7.1f} TF ({row['sage3_nvfp4_vs_pytorch']:.2f}x PT)"
        )
        rows.append(row)

    return rows


def run_suite_3_e2e_daemon_models() -> dict[str, Any]:
    import torch

    print("[Suite 3] Running end-to-end persistent daemon multi-step DiT sampling benchmarks...")
    results: dict[str, Any] = {}
    policies = [
        "builtin_fa2_bf16",
        "builtin_tma_bf16",
        "cudnn_bf16",
        "auto_exact",
        "sage2_fp8",
        "sage3_nvfp4",
        "hybrid_lossless",
    ]

    with spawn_dinkster_daemon(budget_gib=36.0, cli_bin=CLI_BIN, startup_timeout_s=15.0) as client:
        st0 = client.status()
        results["daemon_status_capabilities"] = st0

        # 3a. High-resolution NextDiT (`Z-Image-Turbo BF16`, 2048x2048 -> [1, 16, 256, 256] -> 16,384 patch tokens, 12 steps)
        if Z_IMAGE_BF16.exists():
            print("  [3a] Z-Image-Turbo BF16 2048x2048 (16,384 tokens, 12 steps)...")
            torch.manual_seed(1601)
            x_z = torch.randn(1, 16, 256, 256, dtype=torch.float32)
            # Unit-RMS normalized structured text conditioning matching Qwen3 / Gemma hidden scale:
            ctx_raw = torch.randn(1, 64, 2560, dtype=torch.float32)
            ctx_z = ctx_raw / ctx_raw.pow(2).mean(dim=-1, keepdim=True).sqrt()

            z_runs: dict[str, Any] = {}
            ref_lat = None
            base_ms = None
            base_vmm = None
            for pol in policies:
                # 2 warmup runs (1st uncaptured warmup + 2nd whole-step CUgraph capture) + 1 timed run:
                for _ in range(2):
                    _ = client.diffusion_sample(
                        Z_IMAGE_BF16,
                        x_z,
                        ctx_z,
                        scheduler="simple",
                        steps=12,
                        shift=3.0,
                        sampler="euler",
                        cfg=1.0,
                        attention_policy=pol,
                    )
                r = client.diffusion_sample(
                    Z_IMAGE_BF16,
                    x_z,
                    ctx_z,
                    scheduler="simple",
                    steps=12,
                    shift=3.0,
                    sampler="euler",
                    cfg=1.0,
                    attention_policy=pol,
                )
                lat = r.tensors["latent"].to_torch()
                exec_ms = float(r.header["exec_ms"])
                vmm_b = int(r.header["allocated_vmm_bytes"])
                if ref_lat is None:
                    ref_lat = lat
                    base_ms = exec_ms
                    base_vmm = vmm_b
                m = _metrics(ref_lat, lat)
                z_runs[pol] = {
                    "exec_ms": exec_ms,
                    "ms_per_step": exec_ms / 12.0,
                    "speedup_vs_fa2": float(base_ms / exec_ms),
                    "allocated_vmm_bytes": vmm_b,
                    "extra_vmm_bytes": vmm_b - int(base_vmm),
                    **m,
                }
                assert vmm_b == base_vmm, f"Expected 0 extra VMM bytes for {pol}, got {vmm_b - base_vmm}"
                print(
                    f"    {pol:18s}: {exec_ms:7.1f} ms ({exec_ms / 12.0:6.1f} ms/step, "
                    f"{base_ms / exec_ms:5.2f}x vs FA2) | PSNR={m['psnr_db']:5.2f} dB | cos={m['cosine']:.6f}"
                )
            results["z_image_2048_12step"] = z_runs
            client.unload_models()

        # 3b. MiniMax-H3 Ref2VA AV INT8 (Joint Video+Audio DiT, vid_f=9, 768x512 -> [1, 24, 9, 64, 96] -> 13,824 tokens, 12 steps)
        if H3_REF2VA_INT8.exists():
            print("  [3b] MiniMax-H3 Ref2VA AV INT8 (vid_f=9, 64x96 latents = 13,824 video tokens + audio, 12 steps)...")
            torch.manual_seed(1602)
            x_h3 = torch.randn(1, 24, 9, 64, 96, dtype=torch.float32)
            aud_h3 = torch.randn(1, 32, 2, 72, dtype=torch.float32)
            ctx_h3_raw = torch.randn(1, 64, 5120, dtype=torch.float32)
            ctx_h3 = ctx_h3_raw / ctx_h3_raw.pow(2).mean(dim=-1, keepdim=True).sqrt()
            tags_h3 = torch.ones(64, dtype=torch.int64)

            h3_runs: dict[str, Any] = {}
            ref_v_h3 = None
            base_h3_ms = None
            base_h3_vmm = None
            for pol in policies:
                _ = client.diffusion_sample(
                    H3_REF2VA_INT8,
                    x_h3,
                    ctx_h3,
                    audio_x=aud_h3,
                    tags=tags_h3,
                    scheduler="simple",
                    steps=12,
                    shift=3.0,
                    sampler="euler",
                    cfg=1.0,
                    attention_policy=pol,
                )
                r = client.diffusion_sample(
                    H3_REF2VA_INT8,
                    x_h3,
                    ctx_h3,
                    audio_x=aud_h3,
                    tags=tags_h3,
                    scheduler="simple",
                    steps=12,
                    shift=3.0,
                    sampler="euler",
                    cfg=1.0,
                    attention_policy=pol,
                )
                lat_v = r.tensors["latent"].to_torch()
                exec_ms = float(r.header["exec_ms"])
                vmm_b = int(r.header["allocated_vmm_bytes"])
                if ref_v_h3 is None:
                    ref_v_h3 = lat_v
                    base_h3_ms = exec_ms
                    base_h3_vmm = vmm_b
                m = _metrics(ref_v_h3, lat_v)
                h3_runs[pol] = {
                    "exec_ms": exec_ms,
                    "ms_per_step": exec_ms / 12.0,
                    "speedup_vs_fa2": float(base_h3_ms / exec_ms),
                    "allocated_vmm_bytes": vmm_b,
                    "extra_vmm_bytes": vmm_b - int(base_h3_vmm),
                    **m,
                }
                assert vmm_b == base_h3_vmm, f"Expected 0 extra VMM bytes for {pol}, got {vmm_b - base_h3_vmm}"
                print(
                    f"    {pol:18s}: {exec_ms:7.1f} ms ({exec_ms / 12.0:6.1f} ms/step, "
                    f"{base_h3_ms / exec_ms:5.2f}x vs FA2) | PSNR={m['psnr_db']:5.2f} dB | cos={m['cosine']:.6f}"
                )
            results["minimax_h3_av_13824tok_12step"] = h3_runs
            client.unload_models()

    return results


def main() -> None:
    import torch

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lib = _load_ffi()
    # Preallocate 64 MiB GPU workspace matching CudaBackend::lt_workspace
    ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    s1 = run_suite_1_parity_and_cugraph(lib, ws)
    s2 = run_suite_2_microbenchmarks(lib, ws)
    del ws
    torch.cuda.empty_cache()
    s3 = run_suite_3_e2e_daemon_models()

    summary = {
        "suite_1_parity_and_cugraph": s1,
        "suite_2_microbenchmarks": s2,
        "suite_3_e2e_daemon_models": s3,
    }
    out_json = OUT_DIR / "blackwell_sota_attention_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark results to {out_json}")


if __name__ == "__main__":
    main()
