#!/usr/bin/env python3
"""Production-grade v4 Superiority Benchmark & Parity Suite for `dinkster-runtime`:
  1. CuTe FlashAttention-2 (`FlashBf16`) vs PyTorch cuDNN 9 `SDPA` (`MiniMax H3` BF16/INT8 & `LTX-2.5 22B`)
  2. Zero-Copy GPU Device-Pointer Python Bridge (`patch_dinkster_model` + `PREPARE_SAMPLING` preload +
     fused `LTX-2.5` `dk_strided_rms_split_rope_bf16` / `UniformGateBf16` + single-open `SafetensorsFile`)
  3. SOTA Autoregressive LLM / VLM Decode Engine (`Qwen3-0.6B BF16`, `Qwen3-4B BF16`, `Qwen3-VL-8B INT8 ConvRot`)
     vs `dinkster-inference` (`CLIP.generate`: `FixedKV` + `flash_attention_decode` + `malloc_graph`)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
CLI_BIN = LANE / "target/release/dinkster-cli"
FFI_SO = LANE / "target/release/libdinkster_ffi.so"

H3_GOLDEN = LANE / "ref-goldens/goldens_pruned_int8_lora1_fp16.safetensors"
LTX_INPUTS = LANE / "scratch-v3/ltx25_inputs_8step.safetensors"
H3_FL2VA_REF = LANE / "scratch-v3/h3_fl2va_guide_py_ref.safetensors"
H3_REF2VA_REF = LANE / "scratch-v3/h3_ref2va_py_ref.safetensors"
H3_WIN_REF = LANE / "scratch-v3/h3_win_py_ref.safetensors"

LLM_MODELS = {
    "qwen3_0.6b_bf16": {
        "ckpt": MODELS / "text_encoders/ComfyUIOld-relocated/qwen_3_06b_base.safetensors",
        "weight_bytes": (151936 * 1024 + 28 * ((2048 + 2048) * 1024 + 1024 * 2048 + 2 * 3072 * 1024 + 1024 * 3072 + 2 * 1024 + 2 * 128)) * 2,
    },
    "qwen3_4b_bf16": {
        "ckpt": MODELS / "text_encoders/qwen_3_4b.safetensors",
        "weight_bytes": (151936 * 2560 + 36 * ((4096 + 2048) * 2560 + 2560 * 4096 + 2 * 9728 * 2560 + 2560 * 9728 + 2 * 2560 + 2 * 128)) * 2,
    },
    "qwen3vl_8b_int8": {
        "ckpt": MODELS / "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        "weight_bytes": (2 * 151936 * 4096) * 1 + 36 * (((4096 + 2048) * 4096 + 4096 * 4096 + 2 * 12288 * 4096 + 4096 * 12288) * 1 + (2 * 4096 + 2 * 128) * 2),
    },
}

LLM_BENCH_PROMPT = (
    "<|im_start|>system\n"
    "You are an expert GPU systems architect specializing in CUDA Tensor Core kernels, "
    "virtual memory management, and high-throughput generative inference.<|im_end|>\n"
    "<|im_start|>user\n"
    "Explain in technical detail why memory-bandwidth-bound autoregressive token decoding "
    "benefits from fusing sibling projections, RMSNorm prologues, residual epilogues, "
    "split-KV GQA FlashDecoding, on-device token sampling, and whole-model CUDA Graph capture "
    "into a single zero-sync execution loop across 8 GB to 96 GB GPUs.<|im_end|>\n"
    "<|im_start|>assistant\n"
)

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))


class NvmlMonitor:
    def __init__(self, gpu_uuid: str) -> None:
        import pynvml

        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        self.baseline_used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self.total_bytes = pynvml.nvmlDeviceGetMemoryInfo(self.handle).total
        self.peak_used = self.baseline_used
        self.stage_peak = self.baseline_used
        self._stop = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop:
            used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
            with self._lock:
                if used > self.peak_used:
                    self.peak_used = used
                if used > self.stage_peak:
                    self.stage_peak = used
            time.sleep(0.005)

    def reset_stage(self) -> None:
        used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        with self._lock:
            self.stage_peak = used

    def read_stage_delta_mib(self) -> float:
        used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        with self._lock:
            if used > self.stage_peak:
                self.stage_peak = used
            if used > self.peak_used:
                self.peak_used = used
            return round((self.stage_peak - self.baseline_used) / (1024**2), 2)

    def stop_delta_mib(self) -> float:
        self._stop = True
        self._thread.join(timeout=1.0)
        return round((self.peak_used - self.baseline_used) / (1024**2), 2)


def _init_gpu_budget(budget_gib: float) -> tuple[str, int]:
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not gpu_uuid.startswith("GPU-"):
        raise RuntimeError(f"Expected CUDA_VISIBLE_DEVICES=GPU-..., got {gpu_uuid!r}")
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
    total_bytes = pynvml.nvmlDeviceGetMemoryInfo(handle).total
    budget_bytes = int(budget_gib * (1024**3))
    headroom_bytes = max(0, total_bytes - budget_bytes)

    import comfy_aimdo.control

    comfy_aimdo.control.init(simple_vram_headroom=headroom_bytes if headroom_bytes > 0 else None)

    import torch
    import dinkster_inference.cli_args as cli_args

    cli_args.args.dynamic_vram = True
    if headroom_bytes > 0:
        cli_args.args.reserve_vram = headroom_bytes / (1024**3)
        frac = min(1.0, max(0.05, budget_bytes / total_bytes))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    return gpu_uuid, budget_bytes


def worker_prep_llm_prompt(args: argparse.Namespace) -> None:
    from transformers import Qwen2Tokenizer
    import dinkster_inference

    tok_dir = Path(list(dinkster_inference.__path__)[0]) / "text_encoders/qwen25_tokenizer"
    tok = Qwen2Tokenizer.from_pretrained(str(tok_dir))
    ids = tok.encode(LLM_BENCH_PROMPT, add_special_tokens=False)
    while len(ids) < args.prompt_len:
        ids = ids + tok.encode(
            "\nProvide concrete roofline arithmetic intensity and HBM bandwidth analysis.",
            add_special_tokens=False,
        )
    ids = [int(x) for x in ids[: args.prompt_len]]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(ids) + "\n")
    print(f"[prep-llm-prompt] wrote {len(ids)} tokens to {out_p}")


def worker_llm_py(args: argparse.Namespace) -> None:
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["DINKSTER_FFI_LIB"] = str(FFI_SO)
    prompt_ids: list[int] = json.loads(Path(args.prompt_ids_json).read_text())
    m_info = LLM_MODELS[args.model]
    ckpt_path = Path(m_info["ckpt"])
    weight_bytes = int(m_info["weight_bytes"])

    if args.engine == "rust_py_ffi":
        # Test DinksterLlmEngine Python FFI wrapper directly
        import pynvml
        from dinkster_runtime import DinksterBackend, DinksterLlmEngine

        gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        mon = NvmlMonitor(gpu_uuid)
        mon.reset_stage()
        be = DinksterBackend(budget_gib=args.budget_gib)
        t0 = time.perf_counter()
        eng = DinksterLlmEngine(
            be,
            ckpt_path,
            max_seq_len=max(2048, len(prompt_ids) + args.max_new_tokens + 16),
            max_prefill_len=max(128, len(prompt_ids)),
        )
        load_wall_s = time.perf_counter() - t0
        # Warmup
        _ = eng.generate(prompt_ids, max_new_tokens=min(16, args.max_new_tokens), do_sample=args.do_sample)
        # Timed run
        gen_ids_ffi, res = eng.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
        stage_nvml = mon.read_stage_delta_mib()
        vmm_peak_mib = round(be.peak_vmm_bytes / (1024**2), 2)
        eng.close()
        be.close()
        overall_nvml = mon.stop_delta_mib()
        out = {
            "engine": "dinkster-runtime-py-ffi",
            "model": args.model,
            "ckpt_path": str(ckpt_path),
            "status": "ok",
            "budget_gib": args.budget_gib,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids_ffi),
            "do_sample": args.do_sample,
            "load_s": round(load_wall_s, 4),
            "prefill_ms": round(res["prefill_ms"], 4),
            "decode_ms": round(res["decode_ms"], 4),
            "total_gen_ms": round(res["prefill_ms"] + res["decode_ms"], 4),
            "prefill_tok_per_s": round(res["prefill_tok_per_s"], 4),
            "decode_tok_per_s": round(res["decode_tok_per_s"], 4),
            "decode_ms_per_tok": round(res["decode_ms_per_tok"], 4),
            "effective_gb_per_s": round(res["effective_gb_per_s"], 4),
            "hbm_bandwidth_util_pct": round((res["effective_gb_per_s"] / 1792.0) * 100.0, 4),
            "whole_model_cuda_graph": res["whole_model_cuda_graph"],
            "vmm_peak_mib": vmm_peak_mib,
            "peak_nvml_delta_mib": stage_nvml,
            "overall_peak_nvml_delta_mib": overall_nvml,
            "generated_ids": gen_ids_ffi,
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
        print(
            f"[llm-rust-py-ffi] model={args.model} budget={args.budget_gib}GiB "
            f"prefill={out['prefill_ms']:.2f}ms ({out['prefill_tok_per_s']:.1f} tok/s) "
            f"decode={out['decode_ms']:.2f}ms ({out['decode_tok_per_s']:.1f} tok/s, {out['effective_gb_per_s']:.1f} GB/s)"
        )
        return

    # Native `dinkster-inference` (`CLIP.generate`: `FixedKV` + `flash_attention_decode` + `malloc_graph`)
    gpu_uuid, budget_bytes = _init_gpu_budget(args.budget_gib)
    import torch
    import dinkster_inference.model_management as mm
    import dinkster_inference.sd as sd

    mon = NvmlMonitor(gpu_uuid)
    mon.reset_stage()
    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        t0 = time.perf_counter()
        clip = sd.load_clip([str(ckpt_path)], clip_type=sd.CLIPType.LUMINA2)
        clip_key = clip.cond_stage_model.clip
        inner_clip = getattr(clip.cond_stage_model, clip_key)
        transformer = inner_clip.transformer
        # Disable early EOS stopping so exact `max_new_tokens` are decoded on both engines
        transformer.model.config.stop_tokens = []

        tokens = {clip_key: [[(int(tid), 1.0) for tid in prompt_ids]]}
        if clip_key == "qwen3_06b":
            tokens["t5xxl"] = [[(0, 1.0)]]

        # Ensure model is resident on GPU before warmup so load_s vs generate is cleanly separated
        clip.load_model(tokens)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t0

        # Warmup (captures `malloc_graph` per-block decode CUDA graphs and warms Triton/CUTLASS JIT)
        _ = clip.generate(
            tokens,
            do_sample=args.do_sample,
            max_length=min(16, max(2, args.max_new_tokens)),
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=0.0,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            seed=args.seed,
            state=None,
        )
        torch.cuda.synchronize()

        # Hook `transformer.prefill` (called ONCE on step == 0) to split prefill_ms vs decode_ms
        # with zero overhead on decode steps 1..N-1!
        orig_prefill = transformer.prefill
        prefill_timing: dict[str, float] = {}

        def _timed_prefill(*p_args, **p_kw):
            torch.cuda.synchronize()
            tp0 = time.perf_counter()
            res_p = orig_prefill(*p_args, **p_kw)
            torch.cuda.synchronize()
            tp1 = time.perf_counter()
            prefill_timing["t0"] = tp0
            prefill_timing["t1"] = tp1
            return res_p

        transformer.prefill = _timed_prefill
        torch.cuda.synchronize()
        tg0 = time.perf_counter()
        gen_ids = clip.generate(
            tokens,
            do_sample=args.do_sample,
            max_length=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=0.0,
            repetition_penalty=1.0,
            presence_penalty=0.0,
            seed=args.seed,
            state=None,
        )
        torch.cuda.synchronize()
        tg1 = time.perf_counter()
        transformer.prefill = orig_prefill

        total_gen_ms = (tg1 - tg0) * 1000.0
        # Note: step 0 in BaseGenerate.generate runs prefill() + logits() + sample_token() + .item().
        # Use (t1 - tg0) as prefill_ms and (tg1 - t1) as pure decode_ms across (max_new_tokens - 1) decode tokens
        # (matching `Qwen3LlmModel::generate` where `ev_prefill_end -> ev_decode_end` times the `N - 1` decode tokens!).
        if "t1" in prefill_timing:
            prefill_ms = (prefill_timing["t1"] - tg0) * 1000.0
            decode_ms = (tg1 - prefill_timing["t1"]) * 1000.0
        else:
            prefill_ms = 0.0
            decode_ms = total_gen_ms

        decode_steps = max(1, len(gen_ids) - 1)
        prefill_tok_s = len(prompt_ids) / max(1e-9, prefill_ms / 1000.0)
        decode_tok_s = decode_steps / max(1e-9, decode_ms / 1000.0)
        ms_per_tok = decode_ms / decode_steps
        eff_gb_s = (weight_bytes * decode_steps) / max(1e-9, decode_ms / 1000.0) / 1e9

        torch_max_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        stage_nvml = mon.read_stage_delta_mib()
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache(True)
        overall_nvml = mon.stop_delta_mib()

    out = {
        "engine": "dinkster-inference-python",
        "model": args.model,
        "ckpt_path": str(ckpt_path),
        "status": "ok",
        "budget_gib": args.budget_gib,
        "budget_bytes": budget_bytes,
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": len(gen_ids),
        "do_sample": args.do_sample,
        "load_s": round(load_s, 4),
        "prefill_ms": round(prefill_ms, 4),
        "decode_ms": round(decode_ms, 4),
        "total_gen_ms": round(total_gen_ms, 4),
        "prefill_tok_per_s": round(prefill_tok_s, 4),
        "decode_tok_per_s": round(decode_tok_s, 4),
        "decode_ms_per_tok": round(ms_per_tok, 4),
        "effective_gb_per_s": round(eff_gb_s, 4),
        "hbm_bandwidth_util_pct": round((eff_gb_s / 1792.0) * 100.0, 4),
        "torch_max_alloc_mib": torch_max_alloc_mib,
        "peak_nvml_delta_mib": stage_nvml,
        "overall_peak_nvml_delta_mib": overall_nvml,
        "generated_ids": [int(x) for x in gen_ids],
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"[llm-python] model={args.model} budget={args.budget_gib}GiB load={load_s:.2f}s "
        f"prefill={prefill_ms:.2f}ms ({prefill_tok_s:.1f} tok/s) "
        f"decode={decode_ms:.2f}ms ({decode_tok_s:.1f} tok/s, {ms_per_tok:.3f} ms/tok, {eff_gb_s:.1f} GB/s) "
        f"nvml_peak={overall_nvml:.1f}MiB"
    )


def _run_cmd(cmd: list[str]) -> None:
    print(f"\n>>> RUNNING: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def _run_if_missing(out_json: Path, cmd: list[str]) -> None:
    if out_json.exists():
        print(f"--- SKIPPING (exists): {out_json.name}", flush=True)
        return
    _run_cmd(cmd)


def run_smoke(out_dir: Path) -> None:
    py = sys.executable
    self_script = str(Path(__file__).resolve())
    modes_script = str((REPO / "benches/run_modes_and_ltx2.py").resolve())
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_json = out_dir / "prompt_ids_128.json"
    if not prompt_json.exists():
        _run_cmd([py, self_script, "prep-llm-prompt", "--prompt-len", "128", "--out-json", str(prompt_json)])

    # 1. Smoke test LLM decode: Qwen3-4B BF16 & Qwen3-VL-8B INT8 @ 24 GiB (Rust CLI vs Python)
    for m_name in ["qwen3_0.6b_bf16", "qwen3_4b_bf16", "qwen3vl_8b_int8"]:
        ckpt = str(LLM_MODELS[m_name]["ckpt"])
        rs_j = out_dir / f"llm_{m_name}_rust_24gib.json"
        py_j = out_dir / f"llm_{m_name}_python_24gib.json"
        _run_cmd(
            [
                str(CLI_BIN),
                "bench-llm",
                "--budget-gib",
                "24",
                "--ckpt-path",
                ckpt,
                "--prompt-ids-json",
                str(prompt_json),
                "--max-new-tokens",
                "256",
                "--out-json",
                str(rs_j),
            ]
        )
        _run_cmd(
            [
                py,
                self_script,
                "llm-py",
                "--engine",
                "python",
                "--model",
                m_name,
                "--budget-gib",
                "24",
                "--prompt-ids-json",
                str(prompt_json),
                "--max-new-tokens",
                "256",
                "--out-json",
                str(py_j),
            ]
        )
        rs_d = json.loads(rs_j.read_text())
        py_d = json.loads(py_j.read_text())
        rs_ids = rs_d["generated_ids"]
        py_ids = py_d["generated_ids"]
        prefix_match = 0
        for a, b in zip(rs_ids, py_ids):
            if a == b:
                prefix_match += 1
            else:
                break
        exact_rate = sum(1 for a, b in zip(rs_ids, py_ids) if a == b) / max(1, len(py_ids))
        speedup = rs_d["decode_tok_per_s"] / max(1e-9, py_d["decode_tok_per_s"])
        print(
            f"=== [LLM SMOKE {m_name} @ 24 GiB] Rust={rs_d['decode_tok_per_s']:.1f} tok/s "
            f"({rs_d['effective_gb_per_s']:.1f} GB/s) vs Py={py_d['decode_tok_per_s']:.1f} tok/s "
            f"-> {speedup:.2f}x speedup | greedy prefix_match={prefix_match}/{len(py_ids)} (token_match={exact_rate:.1%}) ==="
        )

    # 2. Smoke test CuTe FA2 (`flash`) + Fused LTX-2.5 (`96 GiB`) + Zero-Copy Bridge (`24 GiB`)
    _run_cmd(
        [
            str(CLI_BIN),
            "bench-ltx2",
            "--budget-gib",
            "96",
            "--attn-mode",
            "flash",
            "--inputs-path",
            str(LTX_INPUTS),
            "--out-json",
            str(out_dir / "ltx2_rust_cli_96gib_flash.json"),
        ]
    )
    _run_cmd(
        [
            py,
            modes_script,
            "ltx2-py",
            "--engine",
            "rust_bridge",
            "--budget-gib",
            "24",
            "--attn-mode",
            "ck_int8",
            "--inputs-path",
            str(LTX_INPUTS),
            "--out-json",
            str(out_dir / "ltx2_rust_bridge_24gib_ck_int8.json"),
        ]
    )


def run_full_sweep(out_dir: Path) -> None:
    py = sys.executable
    self_script = str(Path(__file__).resolve())
    modes_script = str((REPO / "benches/run_modes_and_ltx2.py").resolve())
    base_script = str((REPO / "benches/run_baseline_h3.py").resolve())
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_json = out_dir / "prompt_ids_128.json"
    if not prompt_json.exists():
        _run_cmd([py, self_script, "prep-llm-prompt", "--prompt-len", "128", "--out-json", str(prompt_json)])

    # =========================================================================
    # SUITE 1: Autoregressive LLM / VLM Superiority (96 GiB, 24 GiB, 8 GiB)
    # =========================================================================
    for m_name in ["qwen3_0.6b_bf16", "qwen3_4b_bf16", "qwen3vl_8b_int8"]:
        ckpt = str(LLM_MODELS[m_name]["ckpt"])
        for budget in [96, 24, 8]:
            rs_j = out_dir / f"llm_{m_name}_rust_{budget}gib.json"
            _run_if_missing(
                rs_j,
                [
                    str(CLI_BIN),
                    "bench-llm",
                    "--budget-gib",
                    str(budget),
                    "--ckpt-path",
                    ckpt,
                    "--prompt-ids-json",
                    str(prompt_json),
                    "--max-new-tokens",
                    "256",
                    "--out-json",
                    str(rs_j),
                ],
            )
            py_j = out_dir / f"llm_{m_name}_python_{budget}gib.json"
            _run_if_missing(
                py_j,
                [
                    py,
                    self_script,
                    "llm-py",
                    "--engine",
                    "python",
                    "--model",
                    m_name,
                    "--budget-gib",
                    str(budget),
                    "--prompt-ids-json",
                    str(prompt_json),
                    "--max-new-tokens",
                    "256",
                    "--out-json",
                    str(py_j),
                ],
            )

    # Also verify Python FFI `DinksterLlmEngine` + Top-K/Top-P sampling (`--do-sample`) at 24 GiB
    for m_name in ["qwen3_4b_bf16", "qwen3vl_8b_int8"]:
        ckpt = str(LLM_MODELS[m_name]["ckpt"])
        ffi_j = out_dir / f"llm_{m_name}_rust_py_ffi_24gib.json"
        _run_if_missing(
            ffi_j,
            [
                py,
                self_script,
                "llm-py",
                "--engine",
                "rust_py_ffi",
                "--model",
                m_name,
                "--budget-gib",
                "24",
                "--prompt-ids-json",
                str(prompt_json),
                "--max-new-tokens",
                "256",
                "--out-json",
                str(ffi_j),
            ],
        )
        samp_j = out_dir / f"llm_{m_name}_rust_sampled_24gib.json"
        _run_if_missing(
            samp_j,
            [
                str(CLI_BIN),
                "bench-llm",
                "--budget-gib",
                "24",
                "--ckpt-path",
                ckpt,
                "--prompt-ids-json",
                str(prompt_json),
                "--max-new-tokens",
                "256",
                "--do-sample",
                "--out-json",
                str(samp_j),
            ],
        )

    # =========================================================================
    # SUITE 2: CuTe FA2 (`FlashBf16`) vs PyTorch cuDNN 9 `SDPA`
    # =========================================================================
    # 2A. Seam-by-seam numerical parity with CuTe FA2 (`--attn-mode flash`)
    _run_if_missing(
        out_dir / "parity_h3_cute_fa2_flash.json",
        [
            str(CLI_BIN),
            "verify-parity",
            "--budget-gib",
            "48",
            "--dit-variant",
            "pruned_int8",
            "--use-lora",
            "--steps",
            "8",
            "--attn-mode",
            "flash",
            "--golden-path",
            str(H3_GOLDEN),
            "--out-json",
            str(out_dir / "parity_h3_cute_fa2_flash.json"),
        ],
    )

    # 2B. MiniMax H3 Pruned INT8 & Pruned BF16 (`flash` vs PyTorch `sdpa`)
    for dit_var, budgets in [("pruned_int8", [96, 24, 8]), ("pruned_bf16", [96, 24])]:
        for budget in budgets:
            rs_j = out_dir / f"h3_{dit_var}_rust_flash_{budget}gib.json"
            _run_if_missing(
                rs_j,
                [
                    str(CLI_BIN),
                    "bench-worker",
                    "--budget-gib",
                    str(budget),
                    "--dit-variant",
                    dit_var,
                    "--use-lora",
                    "--steps",
                    "8",
                    "--attn-mode",
                    "flash",
                    "--skip-vae",
                    "--golden-noise-path",
                    str(H3_GOLDEN),
                    "--out-json",
                    str(rs_j),
                ],
            )
            py_j = out_dir / f"h3_{dit_var}_py_sdpa_{budget}gib.json"
            _run_if_missing(
                py_j,
                [
                    py,
                    base_script,
                    "--worker",
                    "--budget-gib",
                    str(budget),
                    "--dit-variant",
                    dit_var,
                    "--use-lora",
                    "--steps",
                    "8",
                    "--attn-mode",
                    "sdpa",
                    "--skip-vae",
                    "--golden-noise-path",
                    str(H3_GOLDEN),
                    "--out-json",
                    str(py_j),
                ],
            )

    # =========================================================================
    # SUITE 3: Fused LTX-2.5 22B & Zero-Copy Device-Pointer Python Bridge
    # =========================================================================
    for budget in [96, 24, 8]:
        for attn_py, attn_rs in [("sdpa", "flash"), ("ck_int8", "ck_int8")]:
            _run_if_missing(
                out_dir / f"ltx2_py_{budget}gib_{attn_py}.json",
                [
                    py,
                    modes_script,
                    "ltx2-py",
                    "--engine",
                    "python",
                    "--budget-gib",
                    str(budget),
                    "--attn-mode",
                    attn_py,
                    "--inputs-path",
                    str(LTX_INPUTS),
                    "--out-json",
                    str(out_dir / f"ltx2_py_{budget}gib_{attn_py}.json"),
                ],
            )
            _run_if_missing(
                out_dir / f"ltx2_rust_cli_{budget}gib_{attn_rs}.json",
                [
                    str(CLI_BIN),
                    "bench-ltx2",
                    "--budget-gib",
                    str(budget),
                    "--attn-mode",
                    attn_rs,
                    "--inputs-path",
                    str(LTX_INPUTS),
                    "--out-json",
                    str(out_dir / f"ltx2_rust_cli_{budget}gib_{attn_rs}.json"),
                ],
            )
        _run_if_missing(
            out_dir / f"ltx2_rust_bridge_{budget}gib_ck_int8.json",
            [
                py,
                modes_script,
                "ltx2-py",
                "--engine",
                "rust_bridge",
                "--budget-gib",
                str(budget),
                "--attn-mode",
                "ck_int8",
                "--inputs-path",
                str(LTX_INPUTS),
                "--out-json",
                str(out_dir / f"ltx2_rust_bridge_{budget}gib_ck_int8.json"),
            ],
        )

    # Zero-copy Python Bridge on MiniMax H3 (`fl2va_guide`, `ref2va`, `ctxwin`) across 96 / 24 / 8 GiB
    for mode, ref_p, steps in [
        ("fl2va_guide", H3_FL2VA_REF, "8"),
        ("ref2va", H3_REF2VA_REF, "4"),
    ]:
        for budget in [96, 24, 8]:
            for eng in ["python", "rust_bridge"]:
                _run_if_missing(
                    out_dir / f"h3_{mode}_{eng}_{budget}gib.json",
                    [
                        py,
                        modes_script,
                        "h3-mode",
                        "--mode",
                        mode,
                        "--engine",
                        eng,
                        "--budget-gib",
                        str(budget),
                        "--attn-mode",
                        "ck_int8",
                        "--steps",
                        steps,
                        "--ref-latents",
                        str(ref_p),
                        "--out-json",
                        str(out_dir / f"h3_{mode}_{eng}_{budget}gib.json"),
                    ],
                )

    for budget in [96, 24, 8]:
        for eng in ["python", "rust_bridge"]:
            _run_if_missing(
                out_dir / f"h3_ctxwin_{eng}_{budget}gib.json",
                [
                    py,
                    modes_script,
                    "h3-windows",
                    "--engine",
                    eng,
                    "--budget-gib",
                    str(budget),
                    "--attn-mode",
                    "ck_int8",
                    "--steps",
                    "8",
                    "--ref-latents",
                    str(H3_WIN_REF),
                    "--out-json",
                    str(out_dir / f"h3_ctxwin_{eng}_{budget}gib.json"),
                ],
            )


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pp = sub.add_parser("prep-llm-prompt")
    p_pp.add_argument("--prompt-len", type=int, default=128)
    p_pp.add_argument("--out-json", required=True)

    p_lp = sub.add_parser("llm-py")
    p_lp.add_argument("--engine", choices=["python", "rust_py_ffi"], default="python")
    p_lp.add_argument("--model", choices=list(LLM_MODELS.keys()), required=True)
    p_lp.add_argument("--budget-gib", type=float, default=24.0)
    p_lp.add_argument("--prompt-ids-json", required=True)
    p_lp.add_argument("--max-new-tokens", type=int, default=256)
    p_lp.add_argument("--do-sample", action="store_true")
    p_lp.add_argument("--temperature", type=float, default=0.7)
    p_lp.add_argument("--top-k", type=int, default=50)
    p_lp.add_argument("--top-p", type=float, default=0.9)
    p_lp.add_argument("--seed", type=int, default=42)
    p_lp.add_argument("--out-json", required=True)

    p_sm = sub.add_parser("smoke")
    p_sm.add_argument("--out-dir", required=True)

    p_fs = sub.add_parser("full-sweep")
    p_fs.add_argument("--out-dir", required=True)

    args = p.parse_args()
    if args.cmd == "prep-llm-prompt":
        worker_prep_llm_prompt(args)
    elif args.cmd == "llm-py":
        worker_llm_py(args)
    elif args.cmd == "smoke":
        run_smoke(Path(args.out_dir))
    elif args.cmd == "full-sweep":
        run_full_sweep(Path(args.out_dir))


if __name__ == "__main__":
    main()
